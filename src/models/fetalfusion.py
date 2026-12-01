"""FETALFusion (paper, Section II and Fig. 1).

    input 256 x 256
      |-- full-resolution conv: 2 layers, 32 channels at 256^2 ------------------------------+
      stem: stride-2 conv -> 64 channels at 128^2                                            |
      encoder stage i = 1..4 (channels 64, 128, 256, 320; skips at 128^2, 64^2, 32^2, 16^2):  |
          h = Proj_i(h)                            1x1 conv, identity if channels match      |
          s_i = CNN_res(h) + SSM_Di(h)             Eq. (1)                                   |
          h = Down(s_i)                            stride-2 3x3 conv                         |
      CDFR bottleneck at 8^2, 320 channels         Eq. (3)                                   |
      decoder stage i = 4..1:                                                                |
          h = DPAF(s_i, Up(h))                     Eq. (4), then four 3x3 convs              |
          h = SSM_Di(h)                            same scan setting as encoder stage i      |
      concat [Up(h); full-res map] -> refine -> segmentation head  <-------------------------+

SSM_D is the resolution-aware state-space block: four Mamba scans (left-right,
right-left, top-bottom, bottom-top) merged by a learned projection when D = 4,
one left-to-right scan when D = 1 (Eq. 2). The schedule D = (4, 4, 1, 1) gives
four-directional scans at 128^2 and 64^2 only, 20 scan instances in total.

Training-only outputs: auxiliary masks from decoder stages 4 and 3 and the four
boundary extrema from decoder stage 4 (landmark head).

Ablation switches (Table II): ssm=False removes every state-space block,
dpaf=False replaces DPAF by plain concatenation, landmarks=False removes the
landmark head, cdfr=False uses one shared gate instead of one per domain.
Scan schedules (Table III): schedule=(1,1,1,1), (4,1,1,1), (4,4,1,1), (4,4,4,4).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import Mamba

CHANNELS = (64, 128, 256, 320)
DOMAINS = ("hc18", "psfhs")


def _norm(ch):
    return nn.InstanceNorm2d(ch, affine=True)


class StemBlock(nn.Module):
    """Stride-2 convolution to 128^2, then a 3x3 convolution to 64 channels."""

    def __init__(self, in_channels=1, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, 3, stride=2, padding=1)
        self.bn1 = _norm(out_channels // 2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels, 3, stride=1, padding=1)
        self.bn2 = _norm(out_channels)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)))


class CNNResidualBlock(nn.Module):
    """CNN_res: (3x3 conv, InstanceNorm, ReLU) x 2 with an identity shortcut."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = _norm(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = _norm(channels)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)


class SSMBlock(nn.Module):
    """Resolution-aware state-space block (Eq. 2), with a residual connection.

    directions=4: left-right, right-left, top-bottom and bottom-top scans of the
    flattened map, merged by W_m (4d -> d). directions=1: one left-to-right scan.
    Each Mamba has state dimension 16, convolution width 4 and expansion factor 2.
    """

    def __init__(self, d_model, directions=4, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if directions not in (1, 4):
            raise ValueError("directions must be 1 or 4")
        self.directions = directions
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model)
        mk = dict(d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_lr = Mamba(d_model, **mk)
        if directions == 4:
            self.mamba_rl = Mamba(d_model, **mk)
            self.mamba_tb = Mamba(d_model, **mk)
            self.mamba_bt = Mamba(d_model, **mk)
            self.merge = nn.Linear(4 * d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        b, c, h, w = x.shape
        z = x.flatten(2).transpose(1, 2)                      # (b, hw, c), row-major
        res = z
        z = self.in_proj(self.norm(z))
        if self.directions == 4:
            lr = self.mamba_lr(z)
            rl = self.mamba_rl(z.flip(1)).flip(1)
            zc = z.reshape(b, h, w, c).permute(0, 2, 1, 3).reshape(b, h * w, c)   # column-major
            tb = self.mamba_tb(zc)
            bt = self.mamba_bt(zc.flip(1)).flip(1)
            tb = tb.reshape(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
            bt = bt.reshape(b, w, h, c).permute(0, 2, 1, 3).reshape(b, h * w, c)
            y = self.merge(torch.cat([lr, rl, tb, bt], dim=-1))
        else:
            y = self.mamba_lr(z)
        out = self.out_proj(y) + res
        return out.transpose(1, 2).reshape(b, c, h, w)


class Zero(nn.Module):
    """Stands in for a removed branch: contributes nothing to a sum."""

    def forward(self, x):
        return torch.zeros_like(x)


class DualPathEncoderBlock(nn.Module):
    """Encoder stage (Fig. 1b): f = CNN_res(x) + SSM(x) after a 1x1 projection, then a stride-2 conv."""

    def __init__(self, in_channels, out_channels, directions=4, ssm=True):
        super().__init__()
        self.input_proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.cnn_block = CNNResidualBlock(out_channels)
        self.mamba_block = SSMBlock(out_channels, directions) if ssm else Zero()
        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x):
        x = self.input_proj(x)
        skip = self.cnn_block(x) + self.mamba_block(x)
        return skip, self.downsample(skip)


class DPAF(nn.Module):
    """Dual-Path Attention Fusion (Eq. 4): concatenate skip and decoder features, apply
    channel attention (reduction 8) then spatial attention (7x7 conv on max and mean),
    then two 3x3 convolutions. attention=False keeps only concatenation and the convolutions."""

    def __init__(self, enc_ch, dec_ch, attention=True):
        super().__init__()
        tot = enc_ch + dec_ch
        self.attention = attention
        if attention:
            self.chan_att = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(tot, tot // 8, 1), nn.ReLU(inplace=True),
                nn.Conv2d(tot // 8, tot, 1), nn.Sigmoid())
            self.spat_att = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
        self.refine = nn.Sequential(
            nn.Conv2d(tot, dec_ch, 3, padding=1), _norm(dec_ch), nn.ReLU(inplace=True),
            nn.Conv2d(dec_ch, dec_ch, 3, padding=1), _norm(dec_ch), nn.ReLU(inplace=True))

    def forward(self, enc, dec):
        if enc.shape[2:] != dec.shape[2:]:
            enc = F.interpolate(enc, dec.shape[2:], mode="bilinear", align_corners=False)
        f = torch.cat([enc, dec], dim=1)
        if self.attention:
            f = f * self.chan_att(f)
            f = f * self.spat_att(torch.cat([f.max(1, keepdim=True)[0], f.mean(1, keepdim=True)], dim=1))
        return self.refine(f)


class DecoderStage(nn.Module):
    """Decoder stage (Fig. 1c): bilinear x2 upsampling, DPAF with the skip, two more 3x3 convs, SSM block."""

    def __init__(self, in_ch, skip_ch, out_ch, directions=4, ssm=True, dpaf=True):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dpaf = DPAF(skip_ch, in_ch, attention=dpaf)
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), _norm(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), _norm(out_ch), nn.ReLU(inplace=True))
        self.mamba = SSMBlock(out_ch, directions) if ssm else nn.Identity()

    def forward(self, x, skip):
        x = self.dpaf(skip, self.up(x))
        return self.mamba(self.cnn(x))


class CDFRBottleneck(nn.Module):
    """Conditional Domain Feature Routing (Eq. 3 and Algorithm 1, lines 7-13).

    c = Conv(x_b); e = MLP(GAP(c)) with C -> C/4 -> C/4; one sigmoid gate head per
    acquisition type. Training: the true domain picks the head. Inference (domain
    None): the gates of all heads are averaged, so no label is needed.
    Output: c * w + x_b. shared=True keeps a single head (the "shared gate" ablation).
    """

    def __init__(self, channels, num_domains=2, shared=False):
        super().__init__()
        self.shared = shared
        self.central = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), _norm(channels), nn.ReLU(inplace=True))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // 4), nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels // 4), nn.ReLU(inplace=True))
        n_heads = 1 if shared else num_domains
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(channels // 4, channels), nn.Sigmoid())
                                   for _ in range(n_heads))

    def gates(self, x):
        """Gate vector of every head for every image: (heads, b, C)."""
        b, c = x.shape[:2]
        e = self.mlp(self.gap(self.central(x)).view(b, c))
        return torch.stack([h(e) for h in self.heads])

    def forward(self, x, domain=None):
        b, c = x.shape[:2]
        cf = self.central(x)
        e = self.mlp(self.gap(cf).view(b, c))
        if self.shared:
            w = self.heads[0](e)
        elif domain is None:
            w = torch.stack([h(e) for h in self.heads]).mean(0)
        else:
            w = torch.zeros(b, c, device=x.device, dtype=cf.dtype)
            for k, head in enumerate(self.heads):
                m = domain == k
                if m.any():
                    w[m] = head(e[m])
        return cf * w.view(b, c, 1, 1) + x


class SegmentationHead(nn.Module):
    def __init__(self, in_ch, num_classes=1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, 3, padding=1), _norm(in_ch // 2), nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 2, num_classes, 1))

    def forward(self, x, size):
        return F.interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)


class LandmarkHead(nn.Module):
    """Regresses the four boundary extrema of the mask, (y, x) each, normalised to [0, 1]."""

    def __init__(self, in_ch, num_landmarks=4):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // 2), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(in_ch // 2, num_landmarks * 2))

    def forward(self, x):
        return self.fc(self.gap(x).flatten(1))


class FETALFusion(nn.Module):
    def __init__(self, in_channels=1, num_classes=1, schedule=(4, 4, 1, 1), ssm=True, dpaf=True,
                 landmarks=True, cdfr=True):
        super().__init__()
        C = CHANNELS
        d1, d2, d3, d4 = schedule
        self.schedule = tuple(schedule)
        self.config = dict(schedule=list(schedule), ssm=ssm, dpaf=dpaf, landmarks=landmarks, cdfr=cdfr)

        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, C[0] // 2, 3, padding=1), _norm(C[0] // 2), nn.ReLU(inplace=True),
            nn.Conv2d(C[0] // 2, C[0] // 2, 3, padding=1), _norm(C[0] // 2), nn.ReLU(inplace=True))
        self.final_refine = nn.Sequential(
            nn.Conv2d(C[0] + C[0] // 2, C[0], 3, padding=1), _norm(C[0]), nn.ReLU(inplace=True),
            nn.Conv2d(C[0], C[0], 3, padding=1), _norm(C[0]), nn.ReLU(inplace=True))

        self.stem = StemBlock(in_channels, C[0])
        self.encoder1 = DualPathEncoderBlock(C[0], C[0], d1, ssm)      # skip at 128^2
        self.encoder2 = DualPathEncoderBlock(C[0], C[1], d2, ssm)      # 64^2
        self.encoder3 = DualPathEncoderBlock(C[1], C[2], d3, ssm)      # 32^2
        self.encoder4 = DualPathEncoderBlock(C[2], C[3], d4, ssm)      # 16^2

        self.bottleneck = CDFRBottleneck(C[3], num_domains=len(DOMAINS), shared=not cdfr)   # 8^2

        self.decoder4 = DecoderStage(C[3], C[3], C[2], d4, ssm, dpaf)   # -> 16^2
        self.decoder3 = DecoderStage(C[2], C[2], C[1], d3, ssm, dpaf)   # -> 32^2
        self.decoder2 = DecoderStage(C[1], C[1], C[0], d2, ssm, dpaf)   # -> 64^2
        self.decoder1 = DecoderStage(C[0], C[0], C[0], d1, ssm, dpaf)   # -> 128^2

        self.seg_head = SegmentationHead(C[0], num_classes)
        self.lm_head = LandmarkHead(C[2]) if landmarks else None
        self.aux4 = nn.Conv2d(C[2], num_classes, 1)    # deep supervision, decoder stage 4 (16^2)
        self.aux3 = nn.Conv2d(C[1], num_classes, 1)    # deep supervision, decoder stage 3 (32^2)

    def forward(self, x, domain=None):
        size = x.shape[2:]
        u = self.input_proj(x)
        h = self.stem(x)
        s1, h = self.encoder1(h)
        s2, h = self.encoder2(h)
        s3, h = self.encoder3(h)
        s4, h = self.encoder4(h)
        h = self.bottleneck(h, domain)
        h = self.decoder4(h, s4)
        aux4 = F.interpolate(self.aux4(h), size=size, mode="bilinear", align_corners=False)
        lm = self.lm_head(h) if self.lm_head is not None else None
        h = self.decoder3(h, s3)
        aux3 = F.interpolate(self.aux3(h), size=size, mode="bilinear", align_corners=False)
        h = self.decoder2(h, s2)
        h = self.decoder1(h, s1)
        h = F.interpolate(h, size, mode="bilinear", align_corners=False)
        h = self.final_refine(torch.cat([h, u], dim=1))
        out = {"seg": self.seg_head(h, size), "aux": [(0.4, aux4), (0.2, aux3)]}
        if lm is not None:
            out["landmarks"] = lm
        return out

    @torch.no_grad()
    def bottleneck_input(self, x):
        """Encoder output that enters CDFR (used to inspect the domain gates)."""
        h = self.stem(x)
        for enc in (self.encoder1, self.encoder2, self.encoder3, self.encoder4):
            _, h = enc(h)
        return h

    def ssm_parameters(self):
        return sum(p.numel() for m in self.modules() if isinstance(m, SSMBlock) for p in m.parameters())


def initialize_weights(model):
    """Kaiming-normal convolutions, unit InstanceNorm, N(0, 0.01) linear layers (the
    training notebooks' initialisation; it also resets the linear layers inside Mamba)."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def remap_legacy_keys(state):
    """Load weights saved by the spring-2026 notebook (legacy/): MMAF -> DPAF, aux heads renamed,
    the unused third gate head and the domain classifier dropped."""
    out = {}
    for k, v in state.items():
        if k.startswith("bottleneck.dom_cls.") or k.startswith("bottleneck.heads.2."):
            continue
        k = k.replace(".mmaf.", ".dpaf.")
        if k.startswith("aux3.0."):
            k = "aux4." + k[len("aux3.0."):]
        elif k.startswith("aux2.0."):
            k = "aux3." + k[len("aux2.0."):]
        out[k] = v
    return out
