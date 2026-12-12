"""Test 2b: do singularities follow *changes* in deformation rather than its magnitude?

Same setup and AUC protocol as singularity_overlay.py (moving body only: no head/hands/feet), comparing
  magnitude            log stretch (p95, clamped), as before
  gradient             |grad log stretch|: edges of the hot zones, where differently-deforming regions meet
  metric curvature     K_target = K - lap(u), with u = -log stretch as a log quad size (smaller quads where the skin
                       stretches, as in Zhou et al.'s extremal metric). Gauss-Bonnet: a cross field on a surface with
                       target metric e^{2u} g needs total index (1/2pi) * integral of K_target, so singularities
                       should sit where |K_target| is large; valence-3 (+1) where it is positive, valence-5 (-1) where
                       negative.
  |lap u| alone        the deformation part of K_target without the rest-shape curvature K.
Field smoothing: u is diffused a little (heat step, --t) before differentiating, since raw p95 maps are noisy.

    uv run derivative_features.py [--clip 03100/rom4] [--t 1e-4]
"""
import argparse

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from body_model import DATA, SMPLX, clips
from deformation_map import pose_set, robust_summaries
from singularity_overlay import BODY, BODY_JOINTS, auc, boot, face_region, matched_auc, random_points, to_vertices


def cotan_laplacian(V, F):
    L = sp.lil_matrix((len(V), len(V)))
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
        a, b = V[i] - V[o], V[j] - V[o]
        cot = (a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-20)
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [0.5 * cot, 0.5 * cot, -0.5 * cot, -0.5 * cot]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(V), len(V)))
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    M = np.zeros(len(V))
    for k in range(3):
        np.add.at(M, F[:, k], area / 3)
    return L, M  # L is negative semi-definite; lap(u) ~ (L u) / M


def angle_defect(V, F):
    K = np.full(len(V), 2 * np.pi)
    for k in range(3):
        o, i, j = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        a, b = V[i] - V[o], V[j] - V[o]
        ang = np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1))
        np.subtract.at(K, o, ang)
    return K


def grad_norm(V, F, u):
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    n = np.cross(e1, e2)
    A2 = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / A2
    g = np.zeros((len(F), 3))
    for k in range(3):
        e = V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]]
        g += u[F[:, k]][:, None] * np.cross(n, e) / A2
    return np.linalg.norm(g, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="03100/rom4")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--t", type=float, default=1e-4, help="heat-diffusion time for smoothing u (m^2)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    paths = clips() if a.clip == "all" else [p for p in clips() if a.clip in f"{p.parent.name}/{p.stem}"]
    model = SMPLX()
    F = model.faces
    s1, s2, V0, J = pose_set(model, paths, a.stride)
    stretch_f = robust_summaries(s1, s2)["stretch"]
    stretch_v, area = to_vertices(V0, F, stretch_f)

    L, M = cotan_laplacian(V0, F)
    u = spla.spsolve((sp.diags(M) - a.t * L).tocsc(), M * (-stretch_v))  # heat-smoothed log quad size
    lap_u = (L @ u) / M
    K = angle_defect(V0, F) / M
    K_target = K - lap_u
    grad_v, _ = to_vertices(V0, F, grad_norm(V0, F, -u))

    sg = np.load(DATA / "artist_singularities" / "smpl.npz")
    freg = face_region(model)
    sface, sbary, sidx = sg["face"], sg["bary"], sg["index"]
    rface, rbary = random_points(F, area, freg != "eyes", 40000, rng)
    sm, rm = np.isin(freg[sface], BODY), np.isin(freg[rface], BODY)
    sface, sbary, sidx = sface[sm], sbary[sm], sidx[sm]
    rface, rbary = rface[rm], rbary[rm]
    at = lambda vv, f, b: (vv[F[f]] * b).sum(1)
    pts = lambda f, b: (V0[F[f]] * b[..., None]).sum(1)
    jd = lambda P: np.min(np.linalg.norm(P[:, None] - J[None, BODY_JOINTS], axis=2), 1)
    sd, rd = jd(pts(sface, sbary)), jd(pts(rface, rbary))
    edges = np.percentile(rd, np.linspace(10, 90, 9))

    feats = {"magnitude: log stretch": stretch_v, "gradient: |grad log size|": grad_v,
             "metric curvature: |K - lap u|": np.abs(K_target), "|lap u| (deformation only)": np.abs(lap_u),
             "rest curvature |K| (shape only)": np.abs(K)}
    print(f"{len(paths)} clip(s), {len(s1)} frames; moving body: {sm.sum()} singularities\n")
    print(f"{'feature':34s} {'AUC vs chance':>20s} {'AUC | joint dist':>20s}")
    for k, vv in feats.items():
        fs, fr = at(vv, sface, sbary), at(vv, rface, rbary)
        A, Am = auc(fs, fr), matched_auc(fs, sd, fr, rd, edges)
        ci = boot(lambda i: auc(fs[i], fr), len(fs), rng)
        cim = boot(lambda i: matched_auc(fs[i], sd[i], fr, rd, edges), len(fs), rng)
        print(f"{k:34s} {A:5.2f} [{ci[0]:.2f},{ci[1]:.2f}]     {Am:5.2f} [{cim[0]:.2f},{cim[1]:.2f}]")
    print(f"{'joint distance alone':34s} {auc(-sd, -rd):5.2f}")

    # sign test: does K_target's sign match the singularity's index?
    kt = at(K_target, sface, sbary)
    for name, vv in [("K - lap u", K_target), ("-lap u", -lap_u), ("K", K)]:
        x = at(vv, sface, sbary)
        print(f"sign agreement, {name:10s}: valence-3 positive {np.mean(x[sidx > 0] > 0):.2f}   "
              f"valence-5+ negative {np.mean(x[sidx < 0] < 0):.2f}   "
              f"(AUC +1 vs -1: {auc(x[sidx > 0], x[sidx < 0]):.2f})")


if __name__ == "__main__":
    main()
