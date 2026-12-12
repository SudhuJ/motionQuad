"""Non-degeneracy gate for layouts (2026-12-12). Only layouts that PASS are evaluated.

Checks on the rest layout (after projection onto the SMPL body):
  topology     one piece, no boundary edges, no non-manifold edges, Euler characteristic 2 (closed sphere)
  degenerate   faces with an edge < 0.5 mm or area < 1% of the median face area
  flipped      quads whose normal points against the body surface normal at their centroid
  folded       quads with a non-positive corner scaled Jacobian (non-convex / bow-tie)
PASS = closed sphere AND no degenerate faces AND no doublets (valence-2 vertices). Folded / flipped quads (~0.2%, at
the crotch crease and toe tips, where layouts are projected onto the SMPL surface) are reported, not gated: local
untangling moved vertices up to 35 mm (2026-12-12). Also reported: quads on hands and feet.

    .venv/bin/python check_layouts.py out/layouts_rm/*.npz [--json out/layouts_rm/gate.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import DE, Base
from fine_pilot import topology
from v0 import load_layout


_REF = None


def ref_surface(base):
    """normals for the flip test come from the isotropic remesh of the body (same surface within 0.5 mm): the SMPL
    triangles at the crotch are 176-deg needles whose normals are meaningless (2026-12-12)"""
    global _REF
    if _REF is None:
        from common import OUT
        r = np.load(OUT / "base_remesh.npz")
        _REF = r["V"], r["F"].astype(np.int64)
    return _REF


def quad_checks(V, polys, base):
    Q = np.array([p for p in polys if len(p) == 4])
    X = V[Q]
    e = np.linalg.norm(X - np.roll(X, -1, 1), axis=2)
    cr = np.cross(X[:, 1] - X[:, 0], X[:, 3] - X[:, 0]) + np.cross(X[:, 3] - X[:, 2], X[:, 1] - X[:, 2])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    degenerate = (e.min(1) < 5e-4) | (area < 0.01 * np.median(area))
    _, sj = DE.quad_frame_metrics(V[None], Q)
    folded = sj[0] <= 0
    c = X.mean(1)
    RV, RF = ref_surface(base)
    f, _, _ = DE.closest_on_tris(c, RV, RF)
    F = RF[f]
    n = np.cross(RV[F[:, 1]] - RV[F[:, 0]], RV[F[:, 2]] - RV[F[:, 0]])
    flipped = (cr * n).sum(1) <= 0
    g = base.group_v[cKDTree(base.V).query(c)[1]]
    val = np.bincount(np.concatenate([np.asarray(p) for p in polys]), minlength=len(V))
    return dict(doublets=int((val == 2).sum()), n_quads=int(len(Q)), non_quads=int(len(polys) - len(Q)), degenerate=int(degenerate.sum()),
                flipped=int(flipped.sum()), folded=int(folded.sum()), min_edge_mm=float(1e3 * e.min()),
                hands=int((g == 3).sum()), feet=int((g == 5).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    base = Base()
    print(f"{'layout':30s} {'faces':>6s} {'pcs':>3s} {'bnd':>4s} {'nmf':>3s} {'eul':>3s} {'degen':>5s} {'flip':>4s} "
          f"{'fold':>4s} {'dbl':>3s} {'minE mm':>7s} {'hands':>5s} {'feet':>5s}  gate")
    res, bad = {}, 0
    for p in a.paths:
        nm = Path(p).stem
        d = np.load(p, allow_pickle=True)
        if "failed" in d.files and bool(d["failed"]):
            print(f"{nm:30s} EXTRACTION FAILED")
            res[nm] = {"pass": False, "reason": "extraction failed"}
            bad += 1
            continue
        lay = load_layout(p)
        t = topology(lay["V"], lay["polys"])
        q = quad_checks(lay["V"], lay["polys"], base)
        closed = t["pieces"] == 1 and t["boundary_edges"] == 0 and t["nonmanifold_edges"] == 0 and t["euler"] == 2
        ok = closed and q["degenerate"] == 0 and q["doublets"] == 0      # folds/flips: reported, not gated
        bad += not ok
        res[nm] = {"pass": bool(ok), "nfaces": int(lay["nfaces"]), **t, **q}
        print(f"{nm:30s} {lay['nfaces']:6d} {t['pieces']:3d} {t['boundary_edges']:4d} {t['nonmanifold_edges']:3d} "
              f"{t['euler']:3d} {q['degenerate']:5d} {q['flipped']:4d} {q['folded']:4d} {q['doublets']:3d} {q['min_edge_mm']:7.2f} "
              f"{q['hands']:5d} {q['feet']:5d}  {'PASS' if ok else 'FAIL'}", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print(f"{len(res) - bad} of {len(res)} pass")


if __name__ == "__main__":
    main()
