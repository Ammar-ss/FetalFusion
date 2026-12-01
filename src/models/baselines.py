"""The ten comparison models of Table I (FETALFusion itself is in fetalfusion.py).

    unet                 U-Net (Ronneberger et al., 2015), 64-1024 channels, BatchNorm
    attention_unet       the same U-Net with attention gates on the skips (Oktay et al., 2018)
    resunet              residual U-Net with nnU-Net's 2D choices: InstanceNorm, LeakyReLU,
                         strided-conv downsampling, channels 32-64-128-256-320, deep supervision
    umamba               U-Mamba (Ma et al., 2024): resunet with a Mamba block appended to each
                         residual encoder stage at 64^2 and below
    resnet34_unet        U-Net with a ResNet-34 encoder (segmentation_models_pytorch)
    resnet34_unetpp      UNet++ with a ResNet-34 encoder (segmentation_models_pytorch)
    transunet_lite       TransUNet (Chen et al., 2021) in a lite configuration: CNN encoder,
                         transformer at 16^2, U-Net decoder
    vmunet               VM-UNet (Ruan et al., 2024): 4x4 patch embedding, four-directional
                         selective-scan (VSS) blocks, trained from scratch
    resnet34_unet_imagenet  the ResNet-34 U-Net from ImageNet weights

Every model returns {"seg": logits} plus, for the deep-supervised residual U-Nets,
"aux": [(weight, logits at full size), ...].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import Mamba


# --------------------------------------------------------------------------- U-Net family

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    """Additive attention gate. g is the upsampled decoder feature, x the encoder skip."""

    def __init__(self, ch, inter):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(ch, inter, 1), nn.BatchNorm2d(inter))
        self.W_x = nn.Sequential(nn.Conv2d(ch, inter, 1), nn.BatchNorm2d(inter))
        self.psi = nn.Sequential(nn.Conv2d(inter, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.W_g(g) + self.W_x(x), inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=1, base=64, attention=False):
        super().__init__()
        f = [base, base * 2, base * 4, base * 8]
        self.attention = attention
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList()
        c = in_ch
        for ch in f:
            self.enc.append(UNetBlock(c, ch))
            c = ch
        self.bottleneck = UNetBlock(f[-1], f[-1] * 2)
        self.up = nn.ModuleList(nn.ConvTranspose2d(ch * 2, ch, 2, stride=2) for ch in reversed(f))
        self.gates = nn.ModuleList(AttentionGate(ch, ch // 2) for ch in reversed(f)) if attention else None
        self.dec = nn.ModuleList(UNetBlock(ch * 2, ch) for ch in reversed(f))
        self.head = nn.Conv2d(f[0], num_classes, 1)

    def forward(self, x, domain=None):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for i, s in enumerate(reversed(skips)):
            x = self.up[i](x)
            if self.attention:
                s = self.gates[i](x, s)
            x = self.dec[i](torch.cat([x, s], dim=1))
        return {"seg": self.head(x)}


# --------------------------------------------------------------------------- residual U-Net and U-Mamba

class ResBlock(nn.Module):
    """nnU-Net style residual block: (Conv, InstanceNorm, LeakyReLU) x 2 with a projected shortcut."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.in1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.in2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.lrelu = nn.LeakyReLU(0.01, inplace=True)
        self.skip = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                                      nn.InstanceNorm2d(out_ch, affine=True))

    def forward(self, x):
        out = self.lrelu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        return self.lrelu(out + self.skip(x))


class MambaLayer(nn.Module):
    """Mamba over the flattened feature map with a residual connection (U-Mamba style)."""

    def __init__(self, channels, d_state=16):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.mamba = Mamba(channels, d_state=d_state)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        z = x.flatten(2).transpose(1, 2)
        z = self.out_proj(self.mamba(self.norm(z))) + z
        return z.transpose(1, 2).reshape(b, c, h, w)


class ResUNet(nn.Module):
    """Encoder 32 (256^2) -> 64 (128^2) -> 128 (64^2) -> 256 (32^2) -> 320 (16^2), bilinear decoder,
    deep supervision at 64^2 and 128^2. mamba_from=2 appends Mamba layers to the encoder
    stages at 64^2, 32^2 and 16^2 (U-Mamba)."""

    def __init__(self, in_ch=1, num_classes=1, channels=(32, 64, 128, 256, 320), mamba_from=None):
        super().__init__()
        ch = channels
        self.stages = nn.ModuleList([ResBlock(in_ch, ch[0])] +
                                    [ResBlock(ch[i - 1], ch[i], stride=2) for i in range(1, len(ch))])
        self.mamba = nn.ModuleDict()
        if mamba_from is not None:
            for i in range(mamba_from, len(ch)):
                self.mamba[str(i)] = MambaLayer(ch[i])
        self.dec = nn.ModuleList(ResBlock(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(len(ch) - 1)))
        self.head = nn.Conv2d(ch[0], num_classes, 1)
        self.ds = nn.ModuleList([nn.Conv2d(ch[2], num_classes, 1), nn.Conv2d(ch[1], num_classes, 1)])

    def forward(self, x, domain=None):
        size = x.shape[2:]
        skips = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if str(i) in self.mamba:
                x = self.mamba[str(i)](x)
            skips.append(x)
        x = skips[-1]
        aux = []
        for j, dec in enumerate(self.dec):
            s = skips[-2 - j]
            x = F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
            if j in (1, 2):   # deep supervision at 64^2 (weight 0.4) and 128^2 (weight 0.2)
                weight, conv = (0.4, self.ds[0]) if j == 1 else (0.2, self.ds[1])
                aux.append((weight, F.interpolate(conv(x), size=size, mode="bilinear", align_corners=False)))
        return {"seg": self.head(x), "aux": aux}


# --------------------------------------------------------------------------- TransUNet-lite

class TransUNetLite(nn.Module):
    """CNN encoder to 16^2 (64-512 channels), a transformer over the 256 tokens at 16^2,
    and a U-Net decoder. No pretrained ViT."""

    def __init__(self, in_ch=1, num_classes=1, base=64, embed_dim=512, heads=8, layers=3):
        super().__init__()
        b = base
        f = [b, b * 2, b * 4, b * 8]
        self.pool = nn.MaxPool2d(2)
        self.enc = nn.ModuleList([UNetBlock(in_ch, f[0]), UNetBlock(f[0], f[1]), UNetBlock(f[1], f[2]),
                                  UNetBlock(f[2], f[3])])
        self.pre = nn.Conv2d(f[3], embed_dim, 1)
        self.pos = nn.Parameter(torch.zeros(1, 16 * 16, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(embed_dim, heads, dim_feedforward=embed_dim * 4, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.post = nn.Conv2d(embed_dim, f[3], 1)
        self.up = nn.ModuleList([nn.ConvTranspose2d(f[3], f[2], 2, stride=2), nn.ConvTranspose2d(f[2], f[1], 2, stride=2),
                                 nn.ConvTranspose2d(f[1], f[0], 2, stride=2), nn.ConvTranspose2d(f[0], f[0], 2, stride=2)])
        self.dec = nn.ModuleList([UNetBlock(f[2] + f[3], f[2]), UNetBlock(f[1] + f[2], f[1]),
                                  UNetBlock(f[0] + f[1], f[0]), UNetBlock(f[0] + f[0], f[0])])
        self.head = nn.Conv2d(f[0], num_classes, 1)

    def forward(self, x, domain=None):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        b, _, h, w = x.shape
        t = self.pre(x).flatten(2).transpose(1, 2)
        pos = self.pos if t.shape[1] == self.pos.shape[1] else F.interpolate(
            self.pos.transpose(1, 2).reshape(1, -1, 16, 16), size=(h, w), mode="bilinear",
            align_corners=False).flatten(2).transpose(1, 2)
        t = self.transformer(t + pos)
        x = self.post(t.transpose(1, 2).reshape(b, -1, h, w))
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return {"seg": self.head(x)}


# --------------------------------------------------------------------------- VM-UNet

class SS2D(nn.Module):
    """Four-directional selective scan with a learned merge (as in FETALFusion's SSM block)."""

    def __init__(self, dim, d_state=16):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.ssm = nn.ModuleList(Mamba(dim, d_state=d_state) for _ in range(4))
        self.merge = nn.Linear(4 * dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.in_proj(self.norm(x.flatten(2).transpose(1, 2)))
        zc = z.reshape(b, h, w, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
        lr = self.ssm[0](z)
        rl = self.ssm[1](z.flip(1)).flip(1)
        tb = self.ssm[2](zc).reshape(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
        bt = self.ssm[3](zc.flip(1)).flip(1).reshape(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
        out = self.out_proj(self.merge(torch.cat([lr, rl, tb, bt], -1)))
        return out.transpose(1, 2).reshape(b, c, h, w)


class VSSBlock(nn.Module):
    def __init__(self, dim, d_state=16, mlp_ratio=2):
        super().__init__()
        self.ss2d = SS2D(dim, d_state)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        b, c, h, w = x.shape
        x = x + self.ss2d(x)
        z = x.flatten(2).transpose(1, 2)
        z = z + self.mlp(self.norm(z))
        return z.transpose(1, 2).reshape(b, c, h, w)


class VMUNet(nn.Module):
    """4x4 patch embedding to 64^2, VSS stages at 64^2, 32^2, 16^2, 8^2 with patch merging,
    and a convolutional decoder back to full size."""

    def __init__(self, in_ch=1, num_classes=1, dims=(64, 128, 256, 512), depths=(2, 2, 2, 2), d_state=16):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, dims[0], 4, stride=4)
        self.embed_norm = nn.LayerNorm(dims[0])
        self.stages = nn.ModuleList(nn.Sequential(*[VSSBlock(d, d_state) for _ in range(n)]) for d, n in zip(dims, depths))
        self.merges = nn.ModuleList(nn.Sequential(nn.LayerNorm(4 * d), nn.Linear(4 * d, 2 * d, bias=False)) for d in dims[:-1])

        def dec(a, b, o):
            return nn.Sequential(
                nn.Conv2d(a + b, o, 3, padding=1), nn.InstanceNorm2d(o, affine=True), nn.GELU(),
                nn.Conv2d(o, o, 3, padding=1), nn.InstanceNorm2d(o, affine=True), nn.GELU())

        self.dec = nn.ModuleList([dec(dims[3], dims[2], dims[2]), dec(dims[2], dims[1], dims[1]), dec(dims[1], dims[0], dims[0])])
        self.final = nn.Sequential(
            nn.Conv2d(dims[0], dims[0] // 2, 3, padding=1), nn.InstanceNorm2d(dims[0] // 2, affine=True), nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0] // 2, 3, padding=1), nn.InstanceNorm2d(dims[0] // 2, affine=True), nn.GELU())
        self.head = nn.Conv2d(dims[0] // 2, num_classes, 1)

    def _merge(self, i, x):
        b, c, h, w = x.shape
        x = torch.cat([x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]], 1)
        z = self.merges[i](x.flatten(2).transpose(1, 2))
        return z.transpose(1, 2).reshape(b, 2 * c, h // 2, w // 2)

    def forward(self, x, domain=None):
        size = x.shape[2:]
        x = self.embed(x)
        b, c, h, w = x.shape
        x = self.embed_norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
        skips = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            skips.append(x)
            if i < len(self.merges):
                x = self._merge(i, x)
        x = skips[-1]
        for d, s in zip(self.dec, reversed(skips[:-1])):
            x = d(torch.cat([F.interpolate(x, size=s.shape[2:], mode="bilinear", align_corners=False), s], 1))
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        x = self.final(x)
        return {"seg": F.interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)}


# --------------------------------------------------------------------------- ResNet-34 encoders

class SMPModel(nn.Module):
    """segmentation_models_pytorch U-Net or UNet++ with a ResNet-34 encoder."""

    def __init__(self, arch="Unet", imagenet=False, in_ch=1, num_classes=1):
        super().__init__()
        import segmentation_models_pytorch as smp
        cls = {"Unet": smp.Unet, "UnetPlusPlus": smp.UnetPlusPlus}[arch]
        self.net = cls(encoder_name="resnet34", encoder_weights="imagenet" if imagenet else None,
                       in_channels=in_ch, classes=num_classes)

    def forward(self, x, domain=None):
        return {"seg": self.net(x)}
