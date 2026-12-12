"""Test 2, overlay: do the SMPL artist singularities sit where the body deforms?

Singularities: the 467 irregular vertices of the SMPL quad template (index = 4 - valence), placed on SMPL-X through
our registration (datasets/artist_singularities/smpl.npz: SMPL-X face + barycentrics; median residual 0.8 mm).
Deformation: test 1's per-face summaries, made artifact-resistant (stretches clamped to [0.25, 4] as in Marcias et
al., 95th percentile over frames instead of max), averaged onto vertices and interpolated at each point.

Comparisons, per region and for the body without head/hands/feet:
  AUC vs chance         P(feature at a singularity > feature at a uniformly random surface point in the same region).
                        0.5 = no relation, 1 = every singularity beats every random point.
  AUC vs joint distance same, but each singularity is only compared with random points at the same distance to the
                        nearest joint (decile bins). This is the confound control: does deformation tell us anything
                        that "poles go near joints" does not?
  joint-distance AUC    how well closeness to a joint alone separates singularities from random points.
95% bootstrap intervals over singularities.

    uv run singularity_overlay.py                  # clip 03100/rom4, every 10th frame
    uv run singularity_overlay.py --clip all       # pool all PosePrior clips
    uv run singularity_overlay.py --no-view
Writes out/overlay_<clip>.json and out/overlay_<clip>.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from body_model import DATA, JOINTS, SMPLX, clips
from deformation_map import pose_set, robust_summaries

OUT = Path(__file__).resolve().parent / "out"
REGIONS = {
    "head": ["head", "jaw"], "neck": ["neck"], "torso": ["spine1", "spine2", "spine3", "left_collar", "right_collar"],
    "shoulder+upper arm": ["left_shoulder", "right_shoulder"], "forearm": ["left_elbow", "right_elbow"],
    "hands": ["left_wrist", "right_wrist", "left_hand", "right_hand"],
    "pelvis+thigh": ["pelvis", "left_hip", "right_hip"], "shin": ["left_knee", "right_knee"],
    "feet": ["left_ankle", "right_ankle", "left_foot", "right_foot"],
}
BODY = ["neck", "torso", "shoulder+upper arm", "forearm", "pelvis+thigh", "shin"]  # moves in PosePrior, no fingers
BODY_JOINTS = list(range(22))  # pelvis .. wrists


def face_region(model):
    j = model.weights[model.faces].sum(1).argmax(1)
    names = np.array([JOINTS[k] for k in j])
    reg = np.full(len(names), "eyes", dtype=object)
    for r, js in REGIONS.items():
        reg[np.isin(names, js)] = r
    return reg


def to_vertices(V, F, fval):
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    num, den = np.zeros(len(V)), np.zeros(len(V))
    for k in range(3):
        np.add.at(num, F[:, k], area * fval)
        np.add.at(den, F[:, k], area)
    return num / np.maximum(den, 1e-20), area


def sample(vval, F, face, bary):
    return (vval[F[face]] * bary).sum(1)


def random_points(F, area, ok, n, rng):
    p = np.where(ok, area, 0)
    face = rng.choice(len(F), n, p=p / p.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return face, np.stack([1 - u - v, u, v], 1)


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie), via ranks."""
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))[:len(pos)]
    return (r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def matched_auc(pos, pos_d, neg, neg_d, edges):
    """AUC with each positive compared only to negatives in the same joint-distance bin; bins weighted by #positives."""
    bp, bn = np.digitize(pos_d, edges), np.digitize(neg_d, edges)
    num = den = 0.0
    for b in np.unique(bp):
        P, N = pos[bp == b], neg[bn == b]
        if len(N) >= 20:
            num += len(P) * auc(P, N)
            den += len(P)
    return num / den if den else np.nan


def boot(fn, n_pos, rng, reps=500):
    vals = [fn(rng.integers(0, n_pos, n_pos)) for _ in range(reps)]
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="03100/rom4")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--artist", default="smpl")
    ap.add_argument("--no-view", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    paths = clips() if a.clip == "all" else [p for p in clips() if a.clip in f"{p.parent.name}/{p.stem}"]
    assert paths, f"no clip matches {a.clip!r}"
    model = SMPLX()
    F = model.faces
    s1, s2, V0, J = pose_set(model, paths, a.stride)
    S = robust_summaries(s1, s2)
    print(f"{len(paths)} clip(s), {len(s1)} frames")

    sg = np.load(DATA / "artist_singularities" / f"{a.artist}.npz")
    sface, sbary, sidx = sg["face"], sg["bary"], sg["index"]
    freg = face_region(model)
    ok = freg != "eyes"
    rface, rbary = random_points(F, to_vertices(V0, F, np.zeros(len(F)))[1], ok, 40000, rng)
    sreg, rreg = freg[sface], freg[rface]
    keep = sreg != "eyes"
    sface, sbary, sidx, sreg = sface[keep], sbary[keep], sidx[keep], sreg[keep]
    pts = lambda f, b: (V0[F[f]] * b[..., None]).sum(1)
    jd = lambda P: np.min(np.linalg.norm(P[:, None] - J[None, BODY_JOINTS], axis=2), 1)
    sd, rd = jd(pts(sface, sbary)), jd(pts(rface, rbary))

    feats = {}
    for k, fv in S.items():
        vv, _ = to_vertices(V0, F, fv)
        feats[k] = (sample(vv, F, sface, sbary), sample(vv, F, rface, rbary), vv)

    groups = {"BODY (moving, no head/hands/feet)": np.isin(sreg, BODY)} | {r: sreg == r for r in REGIONS}
    rgroups = {"BODY (moving, no head/hands/feet)": np.isin(rreg, BODY)} | {r: rreg == r for r in REGIONS}
    res = {"clips": [f"{p.parent.name}/{p.stem}" for p in paths], "frames": int(len(s1)), "groups": {}}
    hdr = f"{'region':34s} {'n':>4s}  {'feature':12s} {'AUC vs chance':>20s} {'AUC | joint dist':>20s}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for g, m in groups.items():
        rm = rgroups[g]
        if m.sum() < 5:
            continue
        edges = np.percentile(rd[rm], np.linspace(10, 90, 9))
        jauc = auc(-sd[m], -rd[rm])
        out = {"n": int(m.sum()), "n_plus": int((sidx[m] > 0).sum()), "n_minus": int((sidx[m] < 0).sum()),
               "joint_distance_auc": float(jauc),
               "median_joint_distance_cm": [float(100 * np.median(sd[m])), float(100 * np.median(rd[rm]))]}
        for k, (fs, fr, _) in feats.items():
            fs_m, fr_m, sd_m = fs[m], fr[rm], sd[m]
            A = auc(fs_m, fr_m)
            Am = matched_auc(fs_m, sd_m, fr_m, rd[rm], edges)
            ci = boot(lambda i: auc(fs_m[i], fr_m), len(fs_m), rng)
            cim = boot(lambda i: matched_auc(fs_m[i], sd_m[i], fr_m, rd[rm], edges), len(fs_m), rng)
            out[k] = {"auc": float(A), "auc_ci": ci.tolist(), "auc_matched": float(Am), "auc_matched_ci": cim.tolist(),
                      "median_at_singularities": float(np.median(fs_m)), "median_at_random": float(np.median(fr_m))}
            print(f"{g if k == 'stretch' else '':34s} {m.sum() if k == 'stretch' else '':>4} {k:12s} "
                  f"{A:5.2f} [{ci[0]:.2f},{ci[1]:.2f}]     {Am:5.2f} [{cim[0]:.2f},{cim[1]:.2f}]")
        print(f"{'':34s} {'':>4s} {'joint dist':12s} {jauc:5.2f}   (closeness alone; median "
              f"{out['median_joint_distance_cm'][0]:.1f} cm at singularities vs {out['median_joint_distance_cm'][1]:.1f} cm random)")
        res["groups"][g] = out

    # +1 (valence 3) vs -1 (valence 5) on the body
    m = np.isin(sreg, BODY)
    fs = feats["anisotropy"][0]
    print(f"\nbody anisotropy, median: valence-3 {np.median(fs[m & (sidx > 0)]):.3f}   valence>=5 "
          f"{np.median(fs[m & (sidx < 0)]):.3f}   random {np.median(feats['anisotropy'][1][np.isin(rreg, BODY)]):.3f}")

    tag = "all" if a.clip == "all" else res["clips"][0].replace("/", "_").replace("_stageii", "")
    OUT.mkdir(exist_ok=True)
    (OUT / f"overlay_{tag}.json").write_text(json.dumps(res, indent=1))
    plot(res, OUT / f"overlay_{tag}.png", tag)
    print(f"wrote out/overlay_{tag}.json, out/overlay_{tag}.png")
    if a.no_view:
        return

    import polyscope as ps
    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    mesh = ps.register_surface_mesh("rest pose", V0, F, smooth_shade=True)
    for i, (k, (_, _, vv)) in enumerate(feats.items()):
        mesh.add_scalar_quantity(k + " (p95, clamped)", vv, enabled=k == "anisotropy", cmap="viridis",
                                 vminmax=(0, float(np.percentile(vv, 99))))
    mesh.add_scalar_quantity("distance to nearest joint", jd(V0), cmap="blues")
    pc = ps.register_point_cloud(f"{a.artist} singularities", pts(sface, sbary), radius=0.0022)
    pc.add_color_quantity("valence 3 red, 5+ blue", np.where(sidx[:, None] > 0, [[.9, .15, .1]], [[.1, .3, .95]]),
                          enabled=True)
    ps.show()


def plot(res, path, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g for g in res["groups"]]
    feats = ["stretch", "compression", "anisotropy", "area change"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(groups) + 1.6), sharey=True)
    for ax, key, title in [(axes[0], "auc", "AUC vs chance"), (axes[1], "auc_matched", "AUC at matched joint distance")]:
        y = np.arange(len(groups))
        for i, f in enumerate(feats):
            v = [res["groups"][g][f][key] for g in groups]
            ci = np.array([res["groups"][g][f][key + "_ci"] for g in groups])
            yy = y + (i - 1.5) * 0.18
            ax.errorbar(v, yy, xerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], fmt="o", ms=4, capsize=2,
                        label=f)
        if key == "auc":
            ax.scatter([res["groups"][g]["joint_distance_auc"] for g in groups], y, marker="x", c="k", s=30,
                       label="joint distance alone", zorder=5)
        ax.axvline(0.5, c="gray", lw=1, ls="--")
        ax.set_yticks(y, [f"{g} (n={res['groups'][g]['n']})" for g in groups])
        ax.invert_yaxis()
        ax.set_xlim(0.2, 1.0)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"SMPL artist singularities vs deformation ({tag}, {res['frames']} frames)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
