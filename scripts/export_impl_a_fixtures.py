"""Export Impl-A's self-check cases in the proposed pilot npz layout (format example for Impl-B).

    python scripts/export_impl_a_fixtures.py --out fixtures/impl_a_selfcheck_v1.npz
    pytest -v tests/test_pilot_equivalence.py --fixture fixtures/impl_a_selfcheck_v1.npz

Goldens are from Impl-A's own fp64 semantic reference, so passing this file is NOT Gate P1;
Gate P1 requires Impl-B's independently produced pilot_tiny_v1.npz.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from impl_a_fixtures import export_selfcheck_npz  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "fixtures" / "impl_a_selfcheck_v1.npz"))
a = ap.parse_args()
cases = export_selfcheck_npz(a.out)
print(f"wrote {len(cases)} cases -> {a.out}")
