"""Test configuration of MLIP calculators."""

from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError, URLError
from zipfile import BadZipFile

import pytest

from janus_core.helpers.mlip_calculators import add_dispersion, choose_calculator
from tests.utils import skip_extras

MODEL_PATH = Path(__file__).parent / "models"

MACE_MP_PATH = MODEL_PATH / "mace_mp_small.model"

MACE_OFF_PATH = MODEL_PATH / "MACE-OFF23_small.model"

CHGNET_PATH = MODEL_PATH / "chgnet_0.3.0_e29f68s314m37.pth.tar"

try:
    from chgnet.model.model import CHGNet

    CHGNET_MODEL = CHGNet.from_file(path=CHGNET_PATH)
except ImportError:
    CHGNET_MODEL = None

DPA3_PATH = MODEL_PATH / "extra" / "DPA-3.3-1M.pt"

DPA4_MODEL = "DPA4-Nano-OMat24-v20260805"

NEP_PATH = MODEL_PATH / "nep_nacl.txt"

NEQUIP_PATH = MODEL_PATH / "toluene.nequip.pth"

ORB_WEIGHTS_PATH = MODEL_PATH / "orb-d3-xs-v2-20241011.ckpt"

try:
    from orb_models.forcefield.pretrained import orb_d3_xs_v2

    ORB_MODEL, ORB_ADAPTER = orb_d3_xs_v2(weights_path=ORB_WEIGHTS_PATH)
except ImportError:
    ORB_MODEL = ORB_ADAPTER = None

SEVENNET_PATH = MODEL_PATH / "sevennet_0.pth"

UMA_LABEL = "uma-s-1p1"

try:
    from fairchem.core import pretrained_mlip
    from huggingface_hub.errors import GatedRepoError

    try:
        UMA_PREDICT_UNIT = pretrained_mlip.get_predict_unit(
            model_name=UMA_LABEL, device="cpu"
        )
    except GatedRepoError:
        UMA_PREDICT_UNIT = None

except ImportError:
    UMA_PREDICT_UNIT = None


PET_MAD_CHECKPOINT = (
    "https://huggingface.co/lab-cosmo/upet/resolve/main/models/pet-mad-s-v1.1.0.ckpt"
)

MACE_POLAR_MODEL = "polar-1-s"


@pytest.mark.parametrize(
    "arch, device, kwargs",
    [
        ("chgnet", "cpu", {}),
        ("chgnet", "cpu", {"model": "0.2.0"}),
        ("chgnet", "cpu", {"model": CHGNET_PATH}),
        ("chgnet", "cpu", {"model": CHGNET_MODEL}),
        pytest.param(
            "deepmd",
            "cpu",
            {"model": DPA3_PATH, "head": "MPTrj"},
            marks=pytest.mark.skipif(
                not DPA3_PATH.exists(),
                reason=f"Extra model: {DPA3_PATH} not downloaded.",
            ),
        ),
        ("deepmd", "cpu", {"model": DPA4_MODEL}),
        ("grace", "cpu", {}),
        ("grace", "cpu", {"model": "GRACE-1L-OMAT"}),
        ("mace", "cpu", {"model": MACE_MP_PATH}),
        ("mace", "cpu", {"model_paths": MACE_MP_PATH}),
        ("mace_mp", "cpu", {}),
        ("mace_mp", "cpu", {"model": "small"}),
        ("mace_mp", "cpu", {"model": MACE_MP_PATH}),
        ("mace_off", "cpu", {}),
        ("mace_off", "cpu", {"model": "medium"}),
        ("mace_off", "cpu", {"model": MACE_OFF_PATH}),
        ("mace_omol", "cpu", {}),
        ("mace_omol", "cpu", {"model": "extra_large"}),
        ("mace_polar", "cpu", {}),
        ("mace_polar", "cpu", {"model": MACE_POLAR_MODEL}),
        ("mattersim", "cpu", {}),
        ("mattersim", "cpu", {"model": "mattersim-v1.0.0-1m"}),
        ("nep", "cpu", {"model": NEP_PATH}),
        ("nep", "cpu", {"model_filename": NEP_PATH}),
        ("nep", "cuda", {"model": NEP_PATH}),
        ("nequip", "cpu", {"model": NEQUIP_PATH}),
        ("orb", "cpu", {}),
        ("orb", "cpu", {"model": ORB_MODEL, "atoms_adapter": ORB_ADAPTER}),
        ("upet", "cpu", {}),
        ("upet", "cpu", {"model": PET_MAD_CHECKPOINT}),
        ("upet", "cpu", {"checkpoint_path": PET_MAD_CHECKPOINT}),
        ("sevennet", "cpu", {"model": SEVENNET_PATH}),
        ("sevennet", "cpu", {"path": SEVENNET_PATH}),
        ("sevennet", "cpu", {}),
        ("sevennet", "cpu", {"model": "sevennet-0"}),
        ("fairchem", "cpu", {"model": UMA_LABEL}),
        ("fairchem", "cpu", {"model_name": UMA_LABEL}),
        ("fairchem", "cpu", {"model": UMA_PREDICT_UNIT}),
        ("fairchem", "cpu", {"predict_unit": UMA_PREDICT_UNIT}),
    ],
)
def test_mlips(arch, device, kwargs):
    """Test calculators can be configured."""
    skip_extras(arch)

    try:
        calculator = choose_calculator(arch=arch, device=device, **kwargs)
        assert calculator.parameters["version"] is not None
        assert calculator.parameters["model"] is not None
    except BadZipFile:
        pytest.skip("Model download failed")
    except HTTPError as err:  # Inherits from URLError, so check first
        if "Service Unavailable" in err.msg or "Too Many Requests" in err.msg:
            pytest.skip("Model download failed")
        raise err
    except URLError as err:
        if "Connection timed out" in err.reason:
            pytest.skip("Model download failed")
    except RuntimeError as err:
        if "Model download failed" in str(err):
            pytest.skip("Model download failed")
        raise err


def test_invalid_arch():
    """Test error raised for invalid architecture."""
    with pytest.raises(ValueError):
        choose_calculator(arch="invalid")


def test_dpa3_deprecated():
    """Test deprecated dpa3 architecture still configures a deepmd calculator."""
    skip_extras("deepmd")

    with pytest.warns(FutureWarning, match="`dpa3` has been deprecated"):
        calculator = choose_calculator(arch="dpa3", model=DPA4_MODEL)

    assert calculator.parameters["arch"] == "dpa3"


@pytest.mark.parametrize(
    "arch, model",
    [
        ("chgnet", "/invalid/path"),
        ("deepmd", "/invalid/path"),
        ("grace", "/invalid/path"),
        ("mace", "/invalid/path"),
        ("mace_mp", "/invalid/path"),
        ("mace_off", "/invalid/path"),
        ("mace_polar", "/invalid/path"),
        ("mattersim", "/invalid/path"),
        ("nep", "/invalid/path"),
        ("nep", None),
        ("nequip", "/invalid/path"),
        ("orb", "/invalid/path"),
        ("upet", "/invalid/path"),
        ("sevenn", "/invalid/path"),
        ("uma", "/invalid/path"),
    ],
)
def test_invalid_model(arch, model):
    """Test error raised for invalid model."""
    skip_extras(arch)
    with pytest.raises(
        (ValueError, RuntimeError, KeyError, AssertionError, FileNotFoundError)
    ):
        choose_calculator(arch=arch, model=model)


@pytest.mark.parametrize("arch", ["mace_mp", "mace_off"])
def test_invalid_device(arch):
    """Test error raised if invalid device is specified."""
    with pytest.raises(ValueError):
        choose_calculator(arch=arch, device="invalid")


def test_nep_unsupported_device():
    """Test error raised if unsupported device is specified for nep."""
    skip_extras("nep")
    with pytest.raises(ValueError, match="`device` must be 'cpu' or 'cuda'"):
        choose_calculator(arch="nep", model=NEP_PATH, device="mps")


def test_d3():
    """Test adding D3 dispersion calculator automatically."""
    skip_extras("mace_mp")

    calculator = choose_calculator(arch="mace_mp", dispersion=True)
    assert calculator.parameters["version"] is not None
    assert calculator.parameters["model"] is not None
    assert calculator.parameters["arch"] == "mace_mp_d3"


def test_d3_manual():
    """Test adding D3 dispersion calculator manually."""
    skip_extras("mace_mp")

    calculator = choose_calculator(arch="mace_mp")
    calculator = add_dispersion(calculator)
    assert calculator.parameters["version"] is not None
    assert calculator.parameters["model"] is not None
    assert calculator.parameters["arch"] == "mace_mp_d3"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arch": "chgnet", "model": CHGNET_PATH, "path": CHGNET_PATH},
        {"arch": "deepmd", "model": DPA3_PATH, "path": DPA3_PATH},
        {"arch": "mace", "model": MACE_MP_PATH, "model_paths": MACE_MP_PATH},
        {"arch": "mace", "model": MACE_MP_PATH, "model_paths": MACE_MP_PATH},
        {"arch": "mace", "model": MACE_MP_PATH, "potential": MACE_MP_PATH},
        {
            "arch": "mattersim",
            "model": "mattersim-v1.0.0-1m",
            "path": "mattersim-v1.0.0-1m",
        },
        {"arch": "nep", "model": NEP_PATH, "model_filename": NEP_PATH},
        {"arch": "nequip", "model": NEQUIP_PATH, "path": NEQUIP_PATH},
        {"arch": "orb", "model": ORB_MODEL, "path": ORB_MODEL},
        {
            "arch": "upet",
            "model": PET_MAD_CHECKPOINT,
            "checkpoint_path": PET_MAD_CHECKPOINT,
        },
        {"arch": "sevennet", "model": SEVENNET_PATH, "path": SEVENNET_PATH},
    ],
)
def test_duplicate_model_input(kwargs):
    """Test error raised if model is specified in multiple ways."""
    skip_extras(kwargs["arch"])
    with pytest.raises(ValueError):
        choose_calculator(**kwargs)
