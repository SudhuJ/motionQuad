"""Why do joint-band RMS and the two-sided mean distance rank layouts differently? (2026-12-11)
For a few layouts on one held-out subject (pure LBS, fitted weights exactly as rig_test.py), splits the joint-band
surface distance into cage->target and target->cage means, and reports where target->cage distance is large
(body region of the uncovered target vertices).

    .venv/bin/python diag_distance_split.py --layouts artist osc_kuramoto_stretch instant_meshes --budget 1000
"""
import argparse
import json

import numpy as np

import dfaust_residual as DR
from common import DE, JOINT_BAND, OUT, Base
from rig_test import Rig, Subject
from v0 import Fitter, load_layout

ap = argparse.ArgumentParser()
ap.add_argument("--layouts", nargs="+")
ap.add_argument("--budget", type=int, default=1000)
ap.add_argument("--subject", default="50002")
ap.add_argument("--stride", type=int, default=4)
a = ap.parse_args()
base, m = Base(), DR.SMPL()
paths = sorted((OUT / "dfaust").glob("smplfit_*.npz"))
subs = {p.stem.split("_")[1]: Subject(m, p, 2, "lbs") for p in paths}
S = subs[a.subject]
jd = np.linalg.norm(base.V[:, None] - base.rig.J0[None, list(JOINT_BAND)], axis=2).min(1)
tb = np.where(base.body_v)[0]
tj = tb[jd[tb] < 0.10]
nearest = np.argmin(np.linalg.norm(base.V[tj][:, None] - base.rig.J0[None, list(JOINT_BAND)], axis=2), 1)
out = {}
for nm in a.layouts:
    lay = load_layout(OUT / "layouts" / f"{nm}_q{a.budget}.npz")
    fit = Fitter(base, lay)
    rig = Rig(fit, lay, m, base)
    rest = {k: fit.fit(s.vs[None])[0][0] for k, s in subs.items()}
    ne = {k: rig.normal_eq(rest[k], s) for k, s in subs.items() if k != a.subject}
    w = rig.solve(sum(v[0] for v in ne.values()), sum(v[1] for v in ne.values()))
    T2 = np.concatenate([fit.Q[:, [0, 1, 2]], fit.Q[:, [0, 2, 3]]])
    c2t, t2c, t2c_rest = [], [], []
    c2t_sq, p2p_sq, slide, wsum = 0.0, 0.0, [], 0.0
    T = rig.targets(S.X)
    wj = fit.w[fit.joint] / fit.w[fit.joint].sum()
    per_joint = np.zeros(len(JOINT_BAND))
    for t in range(0, len(S.X), a.stride):
        Xs = fit.S @ (rig.Q(rest[a.subject], S.A[t]) @ w).reshape(-1, 3)
        dd = DE.closest_on_tris(Xs, S.X[t], base.F, k=8)[2][fit.joint]
        c2t.append(dd.mean())
        Xb = S.X[t]
        F_, f_ = base.F, fit.f
        nrm = np.cross(Xb[F_[f_, 1]] - Xb[F_[f_, 0]], Xb[F_[f_, 2]] - Xb[F_[f_, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        e = Xs - T[t]
        pp = np.abs((e * nrm).sum(1))[fit.joint]
        tang = np.linalg.norm(e - (e * nrm).sum(1, keepdims=True) * nrm, axis=1)[fit.joint]
        c2t_sq += (dd ** 2) @ wj
        p2p_sq += (pp ** 2) @ wj
        slide.append(tang @ wj)
        wsum += 1
        d2 = DE.closest_on_tris(S.X[t][tj], Xs, T2, k=8)[2]
        t2c.append(d2.mean())
        per_joint += np.bincount(nearest, d2, len(JOINT_BAND)) / np.bincount(nearest, minlength=len(JOINT_BAND))
    Xr = fit.S @ rest[a.subject]
    t2c_rest = DE.closest_on_tris(subs[a.subject].vs[tj], Xr, T2, k=8)[2]
    nf = len(range(0, len(S.X), a.stride))
    out[nm] = {"faces": lay["nfaces"], "p2p_rms_mm": 1e3 * float(np.sqrt(p2p_sq / wsum)),
               "c2t_rms_mm": 1e3 * float(np.sqrt(c2t_sq / wsum)), "slide_mean_mm": 1e3 * float(np.mean(slide)), "c2t_mean_mm": 1e3 * float(np.mean(c2t)), "t2c_mean_mm": 1e3 * float(np.mean(t2c)),
               "t2c_rest_mean_mm": 1e3 * float(t2c_rest.mean()),
               "t2c_by_joint_mm": {int(j): round(1e3 * v / nf, 2) for j, v in zip(JOINT_BAND, per_joint)}}
    print(nm, json.dumps(out[nm]), flush=True)
json.dump(out, open(OUT / f"diag_distance_split_q{a.budget}.json", "w"), indent=1)
