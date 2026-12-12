"""Instant Meshes / QuadriFlow option variants at 20k on the remeshed body (2026-12-12): both default runs fail the
validity gate (IM: 3 pieces, 64 boundary edges; QF: 6 degenerate faces). Each variant is saved as
<method>_<variant>_q<B>.npz in $DQ_LAYOUT_DIR; check with repair_layouts.py + check_layouts.py.

    DQ_REMESH=1 DQ_LAYOUT_DIR=layouts_rm .venv/bin/python remesher_variants.py
"""
import baselines as BS
from common import Base

B = 20000
IM_VARIANTS = {"intr": ["-i"], "smooth6": ["-S", "6"], "intr_smooth6": ["-i", "-S", "6"], "crease60": ["-c", "60"]}
QF_VARIANTS = {"seed1": ["-seed", "1"], "seed2": ["-seed", "2"], "mcf": ["-mcf", "-seed", "0"],
               "sharp": ["-sharp", "-seed", "0"]}


def main():
    base = Base()
    for v, extra in IM_VARIANTS.items():
        run = lambda req, out, extra=extra: BS.sh([BS.IM, "-d", *extra, "-f", req, "-o", out, BS.BODY], timeout=900)
        best = BS.matched(run, B, B // 4)
        if best is not None:
            V, P, got, req, dt = best
            BS.save_layout(base, f"instant_meshes_{v}", B, V, P, {"requested": req, "seconds": dt, "options": extra})
    for v, extra in QF_VARIANTS.items():
        run = lambda req, out, extra=extra: BS.sh([BS.QF, "-i", BS.BODY, "-o", out, "-f", req, *extra], timeout=900)
        best = BS.matched(run, B, B)
        if best is not None:
            V, P, got, req, dt = best
            BS.save_layout(base, f"quadriflow_{v}", B, V, P, {"requested": req, "seconds": dt, "options": extra})


if __name__ == "__main__":
    main()
