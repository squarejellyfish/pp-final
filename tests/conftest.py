"""Shared pytest options for the GPU tests.

    pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pytest_addoption(parser):
    parser.addoption("--device", action="store", default="cuda:0", help="CUDA device for GPU tests")
    parser.addoption("--fixture", action="store", default=str(ROOT / "fixtures" / "pilot_tiny_v1.npz"),
                     help="Impl-B pilot fixture npz (pilot_tiny_v1.npz)")


@pytest.fixture(scope="session")
def device(request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("flashinfer")
    dev = request.config.getoption("--device")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return dev


@pytest.fixture(scope="session")
def fixture_path(request):
    return Path(request.config.getoption("--fixture"))
