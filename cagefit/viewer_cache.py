"""(2026-12-12: --target lbs_mean --layout-dir layouts_final20k --budgets 20000 --cache-name lbs_mean_q20k for the
20k rerun.)
Precompute everything the interactive viewer needs for the body motion tests (2026-12-11).

For one held-out subject (default 50002) and each target (dFAUST, pure LBS), per method x budget:
  rest cage P (n,3), its 4 bones and fitted weights (leave-one-subject-out on the other four subjects, exactly as
  rig_test.py), and the cage-to-target distance of every subdivided point on every cached frame (float16, mm).
Per target, once: the cached frames' bone matrices A (T,24,3,4) and target vertices X (T,6890,3).
The viewer poses the cage itself (p_i(t) = sum_k w_ik A_{j_ik}(t) [p_i; 1]), so scrubbing is instant.

    .venv/bin/python viewer_cache.py --target lbs [--budgets 1000 2500] [--layouts ...] [--stride 3]
writes out/viewer_cache/<target>/{frames.npz, <layout>_q<B>.npz}
"""
import argparse
import time

import numpy as np

import dfaust_residual as DR
from common import DE, OUT, Base
from rig_test import Rig, Subject
from v0 import Fitter, load_layout

METHODS = ["artist", "artist_int_uniform", "artist_tc_H", "artist_int_H", "marcias", "static_curvature",
           "osc_knoppel_curv", "osc_kuramoto_curv", "osc_winfree_curv", "osc_knoppel_stretch",
           "osc_kuramoto_stretch", "osc_winfree_stretch", "instant_meshes", "quadriflow", "neurcross", "feq",
           "neurcross_10mm", "neurcross_12mm", "neurcross_15mm", "neurcross_20mm"]   # 20k: NeurCross per input mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["dfaust", "lbs", "lbs_mean"], required=True)
    ap.add_argument("--layout-dir", default="layouts", help="(2026-12-12) e.g. layouts_final20k")
    ap.add_argument("--cache-name", default=None, help="cache folder; default = target")
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    ap.add_argument("--layouts", nargs="+", default=METHODS)
    ap.add_argument("--subject", default="50002")
    ap.add_argument("--stride", type=int, default=3, help="frame stride over the evaluated (every=2) frames")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    D = OUT / "viewer_cache" / (a.cache_name or a.target)
    D.mkdir(parents=True, exist_ok=True)
    base, m = Base(), DR.SMPL()
    paths = sorted((OUT / "dfaust").glob("smplfit_*.npz"))
    subs = {p.stem.split("_")[1]: Subject(m, p, 2, a.target) for p in paths}
    S = subs[a.subject]
    fr = np.arange(0, len(S.X), a.stride)
    np.savez_compressed(D / "frames.npz", X=S.X[fr].astype(np.float32), A=S.A[fr].astype(np.float32), frames=fr,
                        subject=a.subject, F=base.F, body=base.body_v, rest=S.vs.astype(np.float32))
    print(f"{a.target}: subject {a.subject}, {len(fr)} cached frames of {len(S.X)}", flush=True)
    for B in a.budgets:
        for nm in a.layouts:
            out = D / f"{nm}_q{B}.npz"
            p = OUT / a.layout_dir / f"{nm}_q{B}.npz"
            if (out.exists() and not a.force) or not p.exists():
                continue
            lay = load_layout(p)
            if lay is None:
                continue
            t0 = time.time()
            fit = Fitter(base, lay)
            rig = Rig(fit, lay, m, base)
            rest = {k: fit.fit(s.vs[None])[0][0] for k, s in subs.items()}
            ne = {k: rig.normal_eq(rest[k], s) for k, s in subs.items() if k != a.subject}
            w = rig.solve(sum(v[0] for v in ne.values()), sum(v[1] for v in ne.values())).reshape(-1, 4)
            P = rest[a.subject]
            d = np.zeros((len(fr), fit.S.shape[0]), np.float16)
            Pw = w.ravel()
            for i, t in enumerate(fr):
                Xs = fit.S @ (rig.Q(P, S.A[t]) @ Pw).reshape(-1, 3)
                d[i] = 1e3 * DE.closest_on_tris(Xs, S.X[t], base.F, k=8)[2]
            sizes = np.array([len(q) for q in lay["polys"]])
            np.savez_compressed(out, P=P.astype(np.float32), bones=rig.bones.astype(np.int16), w=w.astype(np.float32),
                                faces=np.concatenate(lay["polys"]).astype(np.int32), sizes=sizes, d=d,
                                joint=fit.joint, body=fit.body, nfaces=lay["nfaces"])
            print(f"  {nm}_q{B}: {lay['nfaces']} faces, {time.time() - t0:.0f}s, "
                  f"mean {d[:, fit.joint].astype(float).mean():.2f} mm", flush=True)


if __name__ == "__main__":
    main()
