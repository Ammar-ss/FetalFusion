import pytest
import torch

from src.models import MODELS, PAPER_PARAMS, VARIANTS, build_model
from src.models.fetalfusion import FETALFusion, remap_legacy_keys


def n(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("schedule,ssm", [("1-1-1-1", 2.44), ("4-1-1-1", 2.67), ("4-4-1-1", 3.20), ("4-4-4-4", 9.20)])
def test_state_space_parameters_match_table3(schedule, ssm):
    m = build_model("fetalfusion", schedule=schedule)
    assert round(m.ssm_parameters() / 1e6, 2) == ssm


def test_fetalfusion_size_matches_table1():
    assert round(n(build_model("fetalfusion")) / 1e6, 1) == 16.8


@pytest.mark.parametrize("name", ["unet", "attention_unet", "resunet", "umamba", "resnet34_unet", "resnet34_unetpp"])
def test_baseline_sizes_match_table1(name):
    assert round(n(build_model(name)) / 1e6, 1) == PAPER_PARAMS[name]


def test_baselines_rebuilt_from_the_description_only():
    # no code from the paper's runs for these two; documented in docs/paper_and_code.md
    assert round(n(build_model("transunet_lite")) / 1e6, 2) == 18.72
    assert round(n(build_model("vmunet")) / 1e6, 2) == 29.06


@pytest.mark.parametrize("name", [m for m in MODELS if m != "resnet34_unet_imagenet"])
def test_forward_shapes(name):
    m = build_model(name).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 1, 64, 64))
    assert out["seg"].shape == (2, 1, 64, 64)
    for _, aux in out.get("aux", []):
        assert aux.shape == (2, 1, 64, 64)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variants_build_and_run(variant):
    m = build_model("fetalfusion", variant=variant).eval()
    with torch.no_grad():
        out = m(torch.rand(1, 1, 64, 64), torch.tensor([1]))
    assert ("landmarks" in out) == (variant != "no_landmarks")
    if variant == "no_ssm":
        assert m.ssm_parameters() == 0


def test_gates_label_free_is_the_average():
    torch.manual_seed(0)
    m = build_model("fetalfusion").eval()
    x = torch.rand(1, 320, 2, 2)
    b = m.bottleneck
    with torch.no_grad():
        g = b.gates(x)[:, 0]
        cf = b.central(x)
        assert torch.allclose(b(x), cf * g.mean(0).view(1, -1, 1, 1) + x, atol=1e-6)
        assert torch.allclose(b(x, torch.tensor([1])), cf * g[1].view(1, -1, 1, 1) + x, atol=1e-6)


def test_legacy_checkpoint_keys_load():
    m = FETALFusion()
    legacy = {}
    for k, v in m.state_dict().items():
        k = k.replace(".dpaf.", ".mmaf.")
        if k.startswith("aux4."):
            k = "aux3.0." + k[len("aux4."):]
        elif k.startswith("aux3."):
            k = "aux2.0." + k[len("aux3."):]
        legacy[k] = v
    legacy["bottleneck.dom_cls.weight"] = torch.zeros(3, 80)
    legacy["bottleneck.heads.2.0.weight"] = torch.zeros(320, 80)
    FETALFusion().load_state_dict(remap_legacy_keys(legacy))
