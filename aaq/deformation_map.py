"""Test 1, deformation map: where does a PosePrior clip deform the body?

Pose SMPL-X through a clip (every `--stride`-th frame), compute per-triangle Jacobians from the rest pose (zero pose,
same shape) to each frame, take their SVD (principal stretches s1 >= s2, Marcias et al. 2013), and summarise over frames:

    max stretch       max_t log s1          (how much the surface is ever stretched)
    max compression   max_t -log s2         (how much it is ever squashed)
    max anisotropy    max_t log(s1/s2)      (shear: what a square quad turns into a rhombus/rectangle)
    max area change   max_t |log(s1 s2)|

The rest-pose body is coloured by these; a second, posed copy can be scrubbed through the sampled frames.

    uv run deformation_map.py                      # default clip 03100/rom4 (full range of motion)
    uv run deformation_map.py --clip 03099/lar1    # any 'subject/clip' substring; 'all' pools every clip
    uv run deformation_map.py --no-view            # numbers only
Writes out/deformation_<clip>.npz (per-face summaries) and prints which joints carry the most deformation.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from body_model import DATA, JOINTS, SMPLX, clips, load_clip

OUT = Path(__file__).resolve().parent / "out"


def rest_frames_inv(V0, F):
    """Inverse rest edge matrix in a per-face orthonormal 2D frame, (nF, 2, 2)."""
    e1, e2 = V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    y = np.cross(n, x)
    D0 = np.stack([np.stack([(e1 * x).sum(1), (e2 * x).sum(1)], 1),
                   np.stack([(e1 * y).sum(1), (e2 * y).sum(1)], 1)], 1)
    return np.linalg.inv(D0)


def principal_stretches(V0, V, F):
    """Rest V0 (nV, 3), posed V (B, nV, 3) -> s1 >= s2, each (B, nF): singular values of the 3x2 face Jacobian."""
    D0inv = rest_frames_inv(V0, F)
    D = np.stack([V[:, F[:, 1]] - V[:, F[:, 0]], V[:, F[:, 2]] - V[:, F[:, 0]]], -1)  # (B, nF, 3, 2)
    J = D @ D0inv
    lam = np.linalg.eigvalsh(np.swapaxes(J, -1, -2) @ J)
    s = np.sqrt(np.maximum(lam, 1e-20))
    return s[..., 1], s[..., 0]


def summaries(s1, s2):
    return {"max stretch": np.log(s1).max(0),
            "max compression": (-np.log(s2)).max(0),
            "max anisotropy": np.log(s1 / s2).max(0),
            "max area change": np.abs(np.log(s1 * s2)).max(0)}


def robust_summaries(s1, s2, clamp=(0.25, 4.0), q=95):
    """Skinning-artifact-resistant version: stretches clamped to [0.25, 4] as in Marcias et al., then the q-th
    percentile over frames instead of the max."""
    s1, s2 = np.clip(s1, *clamp), np.clip(s2, *clamp)
    return {"stretch": np.percentile(np.log(s1), q, axis=0),
            "compression": np.percentile(-np.log(s2), q, axis=0),
            "anisotropy": np.percentile(np.log(s1 / s2), q, axis=0),
            "area change": np.percentile(np.abs(np.log(s1 * s2)), q, axis=0)}


def pose_set(model, paths, stride):
    """Pose every clip; return per-frame stretches (frames pooled over clips) and the first clip's rest shape and
    joints. Stretches are relative to each subject's own rest shape, so pooling subjects is fine."""
    S1, S2, V0, J = [], [], None, None
    for p in paths:
        c = load_clip(p, stride)
        v0, j = model.shaped(c["betas"])
        s1, s2 = principal_stretches(v0, model.forward(c["betas"], c["poses"], c["trans"]), model.faces)
        S1.append(s1)
        S2.append(s2)
        if V0 is None:
            V0, J = v0, j
    return np.concatenate(S1), np.concatenate(S2), V0, J


def face_joint(model):
    """Dominant joint per face (largest summed skinning weight over its vertices), hands/eyes merged."""
    j = model.weights[model.faces].sum(1).argmax(1)
    return np.array([JOINTS[k] for k in j])


def report(model, V0, S, name):
    F = model.faces
    area = 0.5 * np.linalg.norm(np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]), axis=1)
    fj = face_joint(model)
    print(f"\n{name}")
    for key, v in S.items():
        p = np.percentile(v, [50, 90, 99])
        print(f"  {key:16s} median {p[0]:.3f}  p90 {p[1]:.3f}  p99 {p[2]:.3f}  max {v.max():.2f}   "
              f"(log units; 0.1 = 10.5%, 0.4 = 49%)")
    v = S["max stretch"]
    top = v >= np.percentile(v, 95)
    share = {}
    for jn in np.unique(fj):
        m = fj == jn
        share[jn] = (area[m & top].sum() / area[top].sum(), area[m].sum() / area.sum())
    print("  top 5% max-stretch faces (by area), grouped by dominant skinning joint:  share of top  vs  share of body")
    for jn, (a, b) in sorted(share.items(), key=lambda t: -t[1][0])[:10]:
        print(f"    {jn:15s} {100 * a:5.1f}%   vs {100 * b:5.1f}%   ({a / max(b, 1e-9):4.1f}x)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="03100/rom4", help="'subject/clip' substring, or 'all'")
    ap.add_argument("--stride", type=int, default=10, help="use every n-th frame (clips are 120 fps)")
    ap.add_argument("--no-view", action="store_true")
    a = ap.parse_args()

    paths = clips() if a.clip == "all" else [p for p in clips() if a.clip in f"{p.parent.name}/{p.stem}"]
    assert paths, f"no clip matches {a.clip!r}; available: {[f'{p.parent.name}/{p.stem}' for p in clips()]}"
    model = SMPLX()
    F = model.faces
    t = time.perf_counter()
    S1, S2, posed = [], [], []
    for p in paths:
        c = load_clip(p, a.stride)
        V0 = model.rest(c["betas"])
        # Root orientation and translation are rigid, so they don't change the stretches. Drop them so the posed copy
        # stays in the rest pose's frame (AMASS root orient is z-up world; the SMPL-X rest pose is y-up).
        poses = c["poses"].copy()
        poses[:, :3] = 0
        V = model.forward(c["betas"], poses)
        s1, s2 = principal_stretches(V0, V, F)
        S1.append(s1)
        S2.append(s2)
        posed.append((c["name"], V, V0, s1))
        print(f"{c['name']:14s} {len(V):4d} frames (of {c['frames'][-1] + 1}, stride {a.stride})")
    s1, s2 = np.concatenate(S1), np.concatenate(S2)
    print(f"posed + Jacobians in {time.perf_counter() - t:.1f}s, {len(s1)} frames total")
    # summaries are shown on the first clip's rest shape (shape only matters for display when pooling subjects)
    V0 = posed[0][2]
    S = summaries(s1, s2)
    tag = "all" if a.clip == "all" else posed[0][0].replace("/", "_")
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / f"deformation_{tag}.npz", rest=V0, faces=F, clips=[n for n, *_ in posed], stride=a.stride,
             **{k.replace(" ", "_"): v for k, v in S.items()})
    report(model, V0, S, f"{len(paths)} clip(s): {', '.join(n for n, *_ in posed)}")
    print(f"\nwrote {OUT / f'deformation_{tag}.npz'}")
    if a.no_view:
        return

    import polyscope as ps
    import polyscope.imgui as psim

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    rest = ps.register_surface_mesh("rest pose: summary over frames", V0, F, smooth_shade=True)
    for i, (k, v) in enumerate(S.items()):
        rest.add_scalar_quantity(k, v, defined_on="faces", enabled=i == 0, cmap="viridis",
                                 vminmax=(0, float(np.percentile(v, 99))))
    off = np.array([1.3, 0, 0])
    st = {"clip": 0, "frame": 0}
    name, V, _, s1c = posed[0]
    mesh = ps.register_surface_mesh("posed frame", V[0] - V[0].mean(0) + V0.mean(0) + off, F, smooth_shade=True)
    vmax = float(np.percentile(S["max stretch"], 99))

    # SMPL template singularities (SMPL-X face + barycentrics): red = valence 3 (+1/4), blue = valence 5+ (-1/4 or less)
    sg = np.load(DATA / "artist_singularities" / "smpl.npz")
    sface, sbary, sidx = sg["face"], sg["bary"], sg["index"]
    at = lambda X: (X[F[sface]] * sbary[..., None]).sum(1)
    groups = [("valence 3", sidx > 0, (0.9, 0.1, 0.1)), ("valence 5+", sidx < 0, (0.1, 0.3, 0.95))]
    rad = 0.004
    pcs = {}
    for g, m, col in groups:
        for where in ("rest", "posed"):
            pc = ps.register_point_cloud(f"{where}: {g}", at(V0)[m], color=col)
            pc.set_radius(rad, relative=False)
            pcs[where, g] = pc

    def show():
        _, V, _, s1c = posed[st["clip"]]
        f = st["frame"]
        Vf = V[f] - V[f].mean(0) + V0.mean(0) + off
        mesh.update_vertex_positions(Vf)
        for g, m, _ in groups:
            pcs["posed", g].update_point_positions(at(Vf)[m])
        mesh.add_scalar_quantity("log s1 this frame", np.log(s1c[f]), defined_on="faces", enabled=True,
                                 cmap="viridis", vminmax=(0, vmax))

    show()

    def ui():
        if len(posed) > 1 and psim.BeginCombo("clip", posed[st["clip"]][0]):
            for i, (n, *_) in enumerate(posed):
                if _selected(psim.Selectable(n, i == st["clip"])):
                    st["clip"], st["frame"] = i, 0
                    show()
            psim.EndCombo()
        ch, st["frame"] = psim.SliderInt("frame", st["frame"], v_min=0, v_max=len(posed[st["clip"]][1]) - 1)
        if ch:
            show()

    ps.set_user_callback(ui)
    ps.show()


def _selected(r):
    """imgui Selectable returns a bool in some polyscope versions and (clicked, state) in others."""
    return r[0] if isinstance(r, tuple) else bool(r)


if __name__ == "__main__":
    main()
