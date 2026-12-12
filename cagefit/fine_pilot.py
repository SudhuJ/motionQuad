"""Pilot for the high-fidelity rerun (2026-12-11): one layout at a uniform budget fine enough for fingers.

Why: at 1k / 2.5k quads (4.2 / 2.7 cm edges) fingers (1.1-1.8 cm thick) cannot be wrapped; MIQ folds there and QEx
emits boundary edges and islands. Four quads around the thinnest finger sections needs ~0.9-0.95 cm edges, i.e. a
uniform budget of ~20k quads on the 1.77 m^2 body (measured from ray-cast thickness of the SMPL base mesh).

This builds ONE singularity set with the unchanged stage 2 (TC field, uniform size, MIQ/QEx) and reports:
extraction success and time, closed-manifold check (pieces, boundary edges, Euler characteristic), quads on the hands
and feet, and peak memory. Output goes to out/layouts_fine/ (the existing layouts are not touched).

    .venv/bin/python fine_pilot.py --set artist --budget 20000
"""
import argparse
import resource
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import build_layouts as BL
from common import OUT, Base
from v0 import load_layout

FINE = BL.LAY if "DQ_LAYOUT_DIR" in __import__("os").environ else OUT / "layouts_fine"


def topology(V, polys):
    """pieces, boundary edges, Euler characteristic of the used part of a polygon mesh"""
    E = {}
    for f in polys:
        f = list(f)
        for a, b in zip(f, f[1:] + f[:1]):
            k = (min(a, b), max(a, b))
            E[k] = E.get(k, 0) + 1
    e = np.array(list(E))
    used = np.unique(np.concatenate([np.asarray(f) for f in polys]))
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2)
    _, lab = connected_components(A + A.T)
    return dict(pieces=int(len(np.unique(lab[used]))), boundary_edges=int(sum(1 for k in E.values() if k == 1)),
                nonmanifold_edges=int(sum(1 for k in E.values() if k > 2)),
                euler=int(len(used) - len(E) + len(polys)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="artist")
    ap.add_argument("--budget", type=int, default=20000)
    ap.add_argument("--tol", type=float, default=0.10)
    a = ap.parse_args()
    FINE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = Base()
    sets, rot = BL.singularity_sets(base, 1)
    n0 = sets[a.set]
    h = np.sqrt(base.mesh.area.sum() / a.budget)
    n = BL.stage2_set(base, n0, h)
    print(f"budget {a.budget}: target edge {100 * h:.2f} cm, singularities {int((n0 != 0).sum())} -> {int((n != 0).sum())}",
          flush=True)
    qm, t = BL.matched_extract(base, n, rot, a.budget, f"fine_{a.set}_q{a.budget}", a.tol)
    if qm is None:
        print(f"EXTRACTION FAILED after {time.time() - t0:.0f}s", flush=True)
        return
    Q = [p for p in qm["P"]]
    P, _ = BL.project_rest(base, qm["V"])
    path = FINE / f"{a.set}_q{a.budget}.npz"
    np.savez(path, V=P, faces=np.concatenate(Q).astype(np.int64), sizes=[len(p) for p in Q], budget=a.budget,
             group=a.set, nsing=int((n != 0).sum()), nsing_input=int((n0 != 0).sum()), target_quads=t, failed=False)
    lay = load_layout(path)
    topo = topology(lay["V"], lay["polys"])
    kd = cKDTree(base.V)
    cen = np.array([lay["V"][list(f)].mean(0) for f in lay["polys"]])
    fg = base.group_v[kd.query(cen)[1]]
    m = qm["metrics"]
    print(f"extracted {m['quads']} quads (+{m['non_quads']} non-quads) at request {t}, {time.time() - t0:.0f}s", flush=True)
    print(f"topology: {topo}  (closed manifold sphere = 1 piece, 0 boundary, 0 non-manifold, euler 2)", flush=True)
    print(f"faces on hands {int((fg == 3).sum())}, feet {int((fg == 5).sum())}", flush=True)
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.2f} GB "
          f"(QEx child {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
