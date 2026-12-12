"""Why does QEx fail? Diagnose the integer-grid maps (IGMs) handed to it.

For each layout's IGM (out/qex/<name>_igm.obj: per-corner uv on the SMPL triangle mesh) and its singularity set:
  flipped      triangles with negative signed uv area (map folds over), % of body triangles and of body 3D area
  degenerate   |uv area| < 1e-3 grid cells (collapsed)
  uv area      sum of positive signed uv areas = how many unit grid cells (~ quads) the map covers;
               ratio to the quad count QEx was asked for
  scale spread std of log(uv scale) over triangles (uv scale = sqrt(|uv area| / 3D area)): how far the map is from
               the uniform size MIQ was asked for
  H spread     std / p1-p99 range of H on the body, where -lap H = K - (pi/2) sum k delta (Jezdimirovic et al.):
               the log-scale an *integrable* field with these singularities must have. Large H spread = the
               singularities leave curvature uncancelled, so a uniform-size map is impossible.
  sing off-grid singular vertices whose corners are not at integer uv (rounding failed)
  min sing gap closest pair of singularities, in target quad edge lengths h

    uv run diag_igm.py [name ...]
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

import build_layouts as BL
from common import OUT, Base


def read_igm(path):
    V, T, F, FT = [], [], [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            T.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            c = [t.split("/") for t in line.split()[1:]]
            F.append([int(a) - 1 for a, _ in c])
            FT.append([int(b) - 1 for _, b in c])
    return np.array(V), np.array(T), np.array(F), np.array(FT)


def main():
    base = Base()
    sets, _ = BL.singularity_sets(base, 3)
    names = sys.argv[1:] or ["artist_q1000", "artist_q2500", "artist_q7000", "perturbed_r4_s0_q1000",
                             "perturbed_r4_s0_q2500", "static_curvature_q2500", "spaced_random_s0_q1000",
                             "spaced_random_s0_q2500", "spaced_random_s0_q7000", "random_s0_q2500"]
    fb, mesh = base.fb, base.mesh
    bodyF = base.body_v[base.F].all(1)
    print(f"{'layout':26s} {'quads':>6s} {'asked':>6s} {'uvArea/asked':>12s} {'flip%tri':>8s} {'flip%area':>9s} "
          f"{'degen%':>6s} {'scaleSD':>7s} {'H sd':>5s} {'H p1-p99':>8s} {'offgrid':>7s} {'gap/h':>6s}")
    for nm in names:
        stem, B = nm.rsplit("_q", 1)
        B = int(B)
        lay = np.load(OUT / "layouts" / f"{nm}.npz")
        V, T, F, FT = read_igm(OUT / "qex" / f"{nm}_igm.obj")
        uv = T[FT]
        sa = 0.5 * ((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                    - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
        a3 = mesh.area
        asked = int(lay["target_quads"]) if "target_quads" in lay else B
        flip = sa < 0
        degen = np.abs(sa) < 1e-3
        scale = np.sqrt(np.abs(sa) / a3)
        ls = np.log(np.maximum(scale[bodyF & ~degen], 1e-12))
        n = BL.cancel_dipoles(sets[stem], base.V, np.sqrt(mesh.area.sum() / B))
        _, H = fb.remacle_connection(n)
        Hb = H[base.body_v]
        sv = np.where(n != 0)[0]
        off = 0
        for v in sv:
            corners = uv[F == v]
            off += int(np.abs(corners - np.rint(corners)).max() > 1e-6)
        gap = cKDTree(base.V[sv]).query(base.V[sv], k=2)[0][:, 1].min() / np.sqrt(mesh.area.sum() / B)
        print(f"{nm:26s} {len(lay['sizes']):6d} {asked:6d} {sa[sa > 0].sum() / asked:12.2f} "
              f"{100 * flip[bodyF].mean():8.2f} {100 * a3[flip & bodyF].sum() / a3[bodyF].sum():9.2f} "
              f"{100 * degen[bodyF].mean():6.2f} {ls.std():7.2f} {Hb.std():5.2f} "
              f"{np.subtract(*np.percentile(Hb, [99, 1])):8.2f} {off:7d} {gap:6.2f}")


if __name__ == "__main__":
    main()
