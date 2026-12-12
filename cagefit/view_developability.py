"""Viewer for the developability test (run developability.py first: it writes out/developable_flow.npz).

Left: rest SMPL body.  Right: the same body after the developability flow (shifted along x).
Heat maps (pick in the structure's quantity list):
  rest:    developability energy E_v (log10), |angle defect| (log10)
  flowed:  |angle defect| (log10)  -- where curvature concentrated
Points (toggle in the left panel):
  artist valence 3 (red) / valence 5 (blue)      on both bodies
  flowed cones (+ orange, - cyan)                 on the flowed body
  rest-curvature peaks (+ orange, - cyan)         on the rest body
Body-only singularities/cones (head, hands, feet excluded), as in the scores.

    uv run view_developability.py
"""
import numpy as np
import polyscope as ps

import developability as D
from common import A, OUT, Base


def main():
    base = Base()
    V, F = base.V, base.F
    d = np.load(OUT / "developable_flow.npz")
    X = d["V"]
    body = base.body_v
    nbr = [set() for _ in range(len(V))]
    for f in F:
        for i in range(3):
            nbr[f[i]].update((f[(i + 1) % 3], f[(i + 2) % 3]))
    art = A.load_artist(len(V))
    art[~body] = 0
    nart = int((art != 0).sum())
    E0, _ = D.energy_grad(V, F, False)
    K0 = D.angle_defect(V, F)
    K1 = D.angle_defect(X, F)
    rest_peaks = D.cones(K0, nbr, body, nart)
    flow_cones = D.cones(K1, nbr, body, nart)

    shift = np.array([0.9, 0, 0])
    Xs = X + shift
    lg = lambda x: np.log10(np.maximum(np.abs(x), 1e-6))

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    m0 = ps.register_surface_mesh("rest body", V, F, smooth_shade=True)
    m0.add_scalar_quantity("developability energy E_v (log10)", lg(E0), enabled=True, cmap="viridis",
                           vminmax=(np.percentile(lg(E0[body]), 2), np.percentile(lg(E0[body]), 99)))
    m0.add_scalar_quantity("|angle defect| (log10)", lg(K0), cmap="viridis",
                           vminmax=(np.percentile(lg(K0[body]), 2), np.percentile(lg(K0[body]), 99)))
    m0.add_scalar_quantity("body mask", body.astype(float), cmap="greys")
    m1 = ps.register_surface_mesh("flowed body", Xs, F, smooth_shade=False)
    m1.add_scalar_quantity("|angle defect| (log10)", lg(K1), enabled=True, cmap="viridis",
                           vminmax=(np.percentile(lg(K1[body]), 2), np.percentile(lg(K1[body]), 99.5)))
    m1.add_vector_quantity("displacement from rest", X - V, vectortype="ambient", enabled=False)

    def pts(name, P, color, r=0.006, enabled=True):
        if len(P):
            pc = ps.register_point_cloud(name, P, color=color, radius=r, enabled=enabled)
            pc.set_radius(r, relative=False)

    red, blue, orange, cyan = (0.9, 0.1, 0.1), (0.1, 0.3, 0.95), (1.0, 0.55, 0.0), (0.0, 0.85, 0.85)
    for tag, off in (("rest", 0 * shift), ("flowed", shift)):
        Y = V + off if tag == "rest" else Xs
        pts(f"artist valence 3 ({tag})", Y[art > 0], red)
        pts(f"artist valence 5 ({tag})", Y[art < 0], blue)
    pts("rest-curvature peaks +", V[rest_peaks > 0], orange, 0.004, False)
    pts("rest-curvature peaks -", V[rest_peaks < 0], cyan, 0.004, False)
    pts("flowed cones +", Xs[flow_cones > 0], orange, 0.004)
    pts("flowed cones -", Xs[flow_cones < 0], cyan, 0.004)
    print(f"artist body singularities {nart}; flowed cones {int((flow_cones != 0).sum())}; "
          f"rest peaks {int((rest_peaks != 0).sum())}")
    ps.show()


if __name__ == "__main__":
    main()
