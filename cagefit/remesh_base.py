"""Isotropic remesh of the SMPL body as the stage-2 input mesh (2026-12-12). Runs in the neurcross env (pymeshlab).

Why: the official SMPL template has sliver triangles at the crotch midline seam (quality 0.02, angles up to 176 deg)
and on the feet (0.05-0.09). At 20k quads (9 mm edges) MIQ resolves them, folds, and QEx leaves holes. Local repair
(flips + capped relaxation, clean_base.py) still left folds, so the whole body is remeshed instead: isotropic
remeshing at TARGET_MM edges, well below the 9 mm quad size, so fingers (11-18 mm thick) stay resolved.

The remeshed body is ONLY the stage-2 input (field, MIQ, QEx, and the external remeshers' input). Singularity sets are
still computed on the original SMPL triangles and mapped to the nearest remeshed vertex (common.Base, DQ_REMESH=1);
finished layouts are projected onto, and evaluated against, the original SMPL surface.

    ~/miniconda3/envs/neurcross/bin/python remesh_base.py      -> out/base_remesh.npz (V, F) + report
"""
import sys
from pathlib import Path

import numpy as np
import pymeshlab

import os
TARGET_MM = float(os.environ.get("REMESH_MM", 5.0))
ITERS = 10

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def quality(V, F):
    e = np.linalg.norm(V[F] - V[np.roll(F, 1, 1)], axis=2)
    A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return 4 * np.sqrt(3) * A / (e ** 2).sum(1), e


def main():
    src = np.load(sys.argv[1] if len(sys.argv) > 1 else OUT / "base_orig.npz")
    V0, F0 = src["V"].astype(float), src["F"].astype(np.int64)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(V0, F0))
    ms.meshing_isotropic_explicit_remeshing(iterations=ITERS, targetlen=pymeshlab.PureValue(TARGET_MM / 1000),
                                            featuredeg=180, checksurfdist=True,
                                            maxsurfdist=pymeshlab.PureValue(0.0005), reprojectflag=True)
    m = ms.current_mesh()
    V, F = m.vertex_matrix().astype(float), m.face_matrix().astype(np.int64)
    q0, e0 = quality(V0, F0)
    q, e = quality(V, F)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    print(f"original: V {len(V0)} F {len(F0)}  quality min {q0.min():.3f} p1 {np.percentile(q0, 1):.3f}  "
          f"edge median {1e3 * np.median(e0):.1f} mm")
    print(f"remeshed: V {len(V)} F {len(F)}  quality min {q.min():.3f} p1 {np.percentile(q, 1):.3f}  "
          f"edge min/median {1e3 * e.min():.2f}/{1e3 * np.median(e):.1f} mm")
    print(f"closed manifold: edges used other than twice {int((cnt != 2).sum())}, euler {len(V) - len(cnt) + len(F)}")
    np.savez(os.environ.get("REMESH_OUT", OUT / "base_remesh.npz"), V=V, F=F, target_mm=TARGET_MM)  # REMESH_OUT: coarser NeurCross inputs (2026-12-12)


if __name__ == "__main__":
    main()
