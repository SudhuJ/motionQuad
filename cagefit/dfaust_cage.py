"""Cage fit on dFAUST vs on its best personalised-SMPL fit (same frames, same shape; difference = non-LBS deformation).

Layouts are stored on the SMPL base triangles, and dFAUST registrations share SMPL vertex indexing, so each dFAUST
frame is a target for the V0 Fitter directly. For each layout: joint-band / body RMS of the point-to-plane cage-fit
residual against (a) dFAUST frames X, (b) their SMPL fits Y.  'real-added' = (a) - (b).

    uv run dfaust_cage.py [--every 2] [--budgets 1000 2500] [--layouts name ...]
"""
import argparse
import json

import numpy as np

from common import OUT, Base
from v0 import Fitter, group_of, load_layout

DEFAULT = ["artist", "perturbed_r1_s0", "perturbed_r1_s1", "perturbed_r2_s0", "perturbed_r2_s1", "perturbed_r4_s0",
           "perturbed_r4_s1", "perturbed_r4_s2", "static_curvature", "marcias", "segment_random_s0", "segment_random_s1"]


def targets(every):
    X, Y, lab = [], [], []
    for p in sorted((OUT / "dfaust").glob("smplfit_*.npz")):
        d = np.load(p)
        for c in d["clips"]:
            X.append(d[f"X_{c}"][::every])
            Y.append(d[f"Y_{c}"][::every])
            lab += [str(c)] * len(X[-1])
    return np.concatenate(X).astype(float), np.concatenate(Y).astype(float), np.array(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    ap.add_argument("--layouts", nargs="+", default=DEFAULT)
    a = ap.parse_args()
    base = Base()
    X, Y, lab = targets(a.every)
    subj = np.array([l.split("_")[0] for l in lab])
    print(f"{len(X)} frames from {len(set(subj))} subjects")
    rows = []
    print(f"{'layout':28s} {'quads':>5s} {'dfaust':>7s} {'smplfit':>7s} {'added':>6s} {'add/sub sd':>10s}  joint RMS mm")
    for B in a.budgets:
        for nm in a.layouts:
            path = OUT / "layouts" / f"{nm}_q{B}.npz"
            if not path.exists():
                continue
            lay = load_layout(path)
            if lay is None or lay["nfaces"] < 0.7 * B:
                continue
            fit = Fitter(base, lay)
            res = {}
            for key, T in (("dfaust", X), ("smplfit", Y)):
                r = np.concatenate([fit.fit(T[i:i + 64])[1] for i in range(0, len(T), 64)])
                st = fit.stats(r)
                res[key] = {k: v for k, v in st.items()}
            jr = lambda k: np.sqrt((res[k]["joint_rms"] ** 2).mean())
            br = lambda k: np.sqrt((res[k]["body_rms"] ** 2).mean())
            added_sub = [np.sqrt((res["dfaust"]["joint_rms"][subj == s] ** 2).mean())
                         - np.sqrt((res["smplfit"]["joint_rms"][subj == s] ** 2).mean()) for s in sorted(set(subj))]
            row = {"layout": nm, "group": group_of(nm), "budget": B, "nfaces": lay["nfaces"],
                   "joint_dfaust": jr("dfaust"), "joint_smpl": jr("smplfit"), "body_dfaust": br("dfaust"),
                   "body_smpl": br("smplfit"), "added_per_subject": added_sub,
                   "joint_dfaust_frames": res["dfaust"]["joint_rms"].tolist(),
                   "joint_smpl_frames": res["smplfit"]["joint_rms"].tolist()}
            rows.append(row)
            print(f"{nm:28s} {lay['nfaces']:5d} {1e3 * row['joint_dfaust']:7.3f} {1e3 * row['joint_smpl']:7.3f} "
                  f"{1e3 * (row['joint_dfaust'] - row['joint_smpl']):6.3f} {1e3 * np.std(added_sub):10.3f}", flush=True)
    json.dump({"labels": lab.tolist(), "rows": rows}, open(OUT / "dfaust_cage.json", "w"))


if __name__ == "__main__":
    main()
