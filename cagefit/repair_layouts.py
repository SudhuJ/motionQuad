"""Standard quad post-processing, applied identically to every layout before evaluation (2026-12-12).

Why: about 0.3% of quads of every layout (ours, artist, QuadriFlow, ...; also the 1k/2.5k layouts behind the 2026-12-11
tables) are folded or flipped on the body at rest: angle sums 310-327 deg instead of 360, 75-95% of them touching an
irregular vertex. Two causes: QEx doublets (valence-2 vertices: two quads sharing two edges) and folds introduced
when the layout is projected onto the curved body next to singularities.

Steps (topology changes only in step 1):
  1. dissolve doublets: a valence-2 vertex v with quads (v,a,x,b) and (v,b,y,a) -> one quad (a,x,b,y); repeat
  2. untangle: vertices of folded/flipped quads and their RINGS rings move toward their neighbours' centroid,
     tangentially, re-projected onto the SMPL body each step, until no quad is folded or flipped (or MAX_ITERS)
Writes <dir>_fixed/<name>.npz in the layout format, plus a per-layout report (repair.json).

    .venv/bin/python repair_layouts.py out/layouts_rm/*.npz        -> out/layouts_rm_fixed/
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from common import DE, Base
from v0 import load_layout
from check_layouts import ref_surface

RINGS = 2
MAX_ITERS = int(__import__('os').environ.get('UNTANGLE_ITERS', 0))   # 0 = doublets only (2026-12-12: untangling moved vertices up to 35 mm)
STEP = 0.5


def dissolve_doublets(polys):
    polys = [list(p) for p in polys]
    removed = 0
    while True:
        inc = defaultdict(list)
        for i, p in enumerate(polys):
            if p is None:
                continue
            for v in p:
                inc[v].append(i)
        done = True
        for v, fs in inc.items():
            if len(fs) != 2:
                continue
            f1, f2 = polys[fs[0]], polys[fs[1]]
            if len(f1) != 4 or len(f2) != 4:
                continue
            i = f1.index(v)
            r1 = f1[i + 1:] + f1[:i]                 # f1 from after v: a, x, b
            j = f2.index(v)
            r2 = f2[j + 1:] + f2[:j]                 # f2 from after v: b, y, a
            if r1[0] != r2[2] or r1[2] != r2[0]:
                continue
            polys[fs[0]] = [r1[0], r1[1], r1[2], r2[1]]
            polys[fs[1]] = None
            removed += 1
            done = False
            break
        if done:
            return [p for p in polys if p is not None], removed


def bad_quads(V, Q, base):
    RV, RF = ref_surface(base)
    X = V[Q]
    _, sj = DE.quad_frame_metrics(V[None], Q)
    cr = np.cross(X[:, 1] - X[:, 0], X[:, 3] - X[:, 0]) + np.cross(X[:, 3] - X[:, 2], X[:, 1] - X[:, 2])
    f, _, _ = DE.closest_on_tris(X.mean(1), RV, RF)
    F = RF[f]
    n = np.cross(RV[F[:, 1]] - RV[F[:, 0]], RV[F[:, 2]] - RV[F[:, 0]])
    return (sj[0] <= 0) | ((cr * n).sum(1) <= 0)


def untangle(V, Q, base):
    nV = len(V)
    E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nV, nV)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(1)).ravel()
    V = V.copy()
    for it in range(MAX_ITERS):
        bad = bad_quads(V, Q, base)
        if not bad.any():
            return V, it, 0
        mv = np.zeros(nV, bool)
        mv[Q[bad].ravel()] = True
        for _ in range(RINGS):
            mv |= (A @ mv.astype(float)) > 0
        idx = np.where(mv)[0]
        c = (A @ V)[idx] / deg[idx, None]
        RV, RF = ref_surface(base)
        f, b, _ = DE.closest_on_tris(V[idx], RV, RF)
        F = RF[f]
        n = np.cross(RV[F[:, 1]] - RV[F[:, 0]], RV[F[:, 2]] - RV[F[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        d = c - V[idx]
        d -= (d * n).sum(1, keepdims=True) * n
        V[idx] += STEP * d
        f, b, _ = DE.closest_on_tris(V[idx], RV, RF)
        V[idx] = (RV[RF[f]] * b[..., None]).sum(1)
    return V, MAX_ITERS, int(bad_quads(V, Q, base).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args()
    base = Base()
    report = {}
    outdir = None
    for p in a.paths:
        p = Path(p)
        outdir = p.parent.parent / (p.parent.name + "_fixed")
        outdir.mkdir(exist_ok=True)
        d = dict(np.load(p, allow_pickle=True))
        if "failed" in d and bool(d["failed"]):
            continue
        lay = load_layout(p)
        polys, nd = dissolve_doublets(lay["polys"])
        used = np.unique(np.concatenate([np.asarray(q) for q in polys]))
        remap = np.full(len(lay["V"]), -1)
        remap[used] = np.arange(len(used))
        V = lay["V"][used]
        polys = [list(remap[q]) for q in polys]
        quads = all(len(q) == 4 for q in polys)
        Q = np.array([q for q in polys if len(q) == 4])
        b0 = int(bad_quads(V, Q, base).sum())
        V, iters, b1 = untangle(V, Q, base)
        moved = float(1e3 * np.linalg.norm(V - lay["V"][used], axis=1).max())
        d.update(V=V, faces=np.concatenate(polys).astype(np.int64), sizes=[len(q) for q in polys])
        np.savez(outdir / p.name, **d)
        report[p.stem] = dict(doublets=nd, bad_before=b0, bad_after=b1, iters=iters, max_move_mm=moved, all_quads=quads)
        print(f"{p.stem:30s} doublets {nd:3d}  folded/flipped {b0:3d} -> {b1:3d}  ({iters} it, max move {moved:.1f} mm)",
              flush=True)
    if outdir is not None:
        old = json.load(open(outdir / "repair.json")) if (outdir / "repair.json").exists() else {}
        old.update(report)
        json.dump(old, open(outdir / "repair.json", "w"), indent=1)


if __name__ == "__main__":
    main()
