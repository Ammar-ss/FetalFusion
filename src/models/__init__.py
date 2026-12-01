"""Model registry: build_model("fetalfusion"), build_model("umamba"), ..."""
from .baselines import SMPModel, TransUNetLite, UNet, ResUNet, VMUNet
from .fetalfusion import FETALFusion, initialize_weights

# name -> (Table I label, constructor)
MODELS = {
    "unet": ("U-Net", lambda: UNet()),
    "attention_unet": ("Att. U-Net", lambda: UNet(attention=True)),
    "resunet": ("ResU-Net (nnU-Net-style)", lambda: ResUNet()),
    "resnet34_unet": ("ResNet-34 U-Net", lambda: SMPModel("Unet")),
    "resnet34_unetpp": ("UNet++ (ResNet-34)", lambda: SMPModel("UnetPlusPlus")),
    "transunet_lite": ("TransUNet-lite", lambda: TransUNetLite()),
    "vmunet": ("VM-UNet", lambda: VMUNet()),
    "umamba": ("U-Mamba", lambda: ResUNet(mamba_from=2)),
    "fetalfusion": ("FETALFusion", None),
    "resnet34_unet_imagenet": ("ResNet-34 U-Net, ImageNet", lambda: SMPModel("Unet", imagenet=True)),
}

# FETALFusion ablation variants (Table II)
VARIANTS = {
    "full": {},
    "no_ssm": {"ssm": False},
    "no_dpaf": {"dpaf": False},
    "no_landmarks": {"landmarks": False},
    "shared_gate": {"cdfr": False},
}

# Parameter counts in Table I of the paper (millions), for checking
PAPER_PARAMS = {"unet": 31.0, "attention_unet": 31.4, "resunet": 5.9, "resnet34_unet": 24.4, "resnet34_unetpp": 26.1,
                "transunet_lite": 18.8, "vmunet": 30.0, "umamba": 7.3, "fetalfusion": 16.8, "resnet34_unet_imagenet": 24.4}


def parse_schedule(s):
    """'4-4-1-1' -> (4, 4, 1, 1)"""
    if isinstance(s, (list, tuple)):
        return tuple(int(v) for v in s)
    return tuple(int(v) for v in str(s).split("-"))


def build_model(name, variant="full", schedule="4-4-1-1"):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'; choose from {', '.join(MODELS)}")
    if name == "fetalfusion":
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant '{variant}'; choose from {', '.join(VARIANTS)}")
        return initialize_weights(FETALFusion(schedule=parse_schedule(schedule), **VARIANTS[variant]))
    if variant != "full":
        raise ValueError("variants apply to fetalfusion only")
    return MODELS[name][1]()


def label(name):
    return MODELS[name][0] if name in MODELS else name
