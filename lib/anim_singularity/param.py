"""Continuous seamless parametrisation from a per-face 4-RoSy field (+ optional log-scale H).

This is the continuous part of MIQ-style quad meshing (no integer rounding): find per-face Jacobians
G_f (2x2, in the face frame) closest to the target frame T_f = exp(-H_f) [b0; b1], subject (softly, with
a large weight) to seamlessness: across every edge the two faces' Jacobians give the same edge vector up
to the 90-degree transition of the cross field,  G_f e = P_m G_g e.  A piecewise-constant gradient
field with tangentially continuous edges is the gradient of a continuous piecewise-linear map on the
cut-open surface, so G *is* a parametrisation; how far it has to deviate from T measures how integrable
the field (with that scale) really is.

    G, info = solve(mesh, u, H)        # info: residual, direction error, conformal/area distortion, flips
    uv = corner_uv(mesh, u, G)         # per-corner uv (F,3,2) for a checkerboard texture
"""
from collections import deque

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def branches(mesh, u):
    th = np.angle(u) / 4
    b0 = np.cos(th)[:, None] * mesh.x + np.sin(th)[:, None] * mesh.y
    b1 = np.cross(mesh.n, b0)
    return th, b0, b1


def matching(mesh, u, theta=None, match=None):
    """For each canonical edge f->g: m such that branch m of g corresponds to branch 0 of f.
    If the field's own matching is given (theta, match from fields.build), it is used and only translated
    to the wrapped angles angle(u)/4; otherwise the nearest branch is taken (ambiguous where the field
    turns ~45 degrees across an edge, and then dependent on a global rotation)."""
    if match is not None:
        canon = mesh.hv < mesh.hw
        f, g = mesh.hf[canon], mesh.hg[canon]
        wrap = np.rint((theta - np.angle(u) / 4) / (np.pi / 2)).astype(int)   # theta = wrapped + wrap*pi/2
        return f, g, (match - wrap[f] + wrap[g]) % 4
    th = np.angle(u) / 4
    canon = mesh.hv < mesh.hw
    f, g = mesh.hf[canon], mesh.hg[canon]
    b0f = np.cos(th[f])[:, None] * mesh.x[f] + np.sin(th[f])[:, None] * mesh.y[f]
    best, mm = np.full(len(f), -np.inf), np.zeros(len(f), int)
    for m in range(4):
        a = th[g] + m * np.pi / 2
        bg = np.cos(a)[:, None] * mesh.x[g] + np.sin(a)[:, None] * mesh.y[g]
        d = (b0f * bg).sum(1)
        upd = d > best
        best[upd], mm[upd] = d[upd], m
    return f, g, mm


def P(m):
    c, s = np.round(np.cos(m * np.pi / 2)), np.round(np.sin(m * np.pi / 2))
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)  # rows: [b_m; b_{m+1}] in (b0,b1)


def target(mesh, u, H):
    th = np.angle(u) / 4
    sc = np.ones(len(mesh.F)) if H is None else np.exp(-H[mesh.F].mean(1))
    T = np.stack([np.stack([np.cos(th), np.sin(th)], -1), np.stack([-np.sin(th), np.cos(th)], -1)], -2)
    T = T * sc[:, None, None]
    return T / np.sqrt(np.average((T ** 2).sum((1, 2)), weights=mesh.area) / 2)  # normalise mean scale to 1


def solve(mesh, u, H=None, lam=1e3, theta=None, match=None):
    nF = len(mesh.F)
    T = target(mesh, u, H)
    A = mesh.area
    f, g, m = matching(mesh, u, theta, match)
    canon = mesh.hv < mesh.hw
    e = mesh.V[mesh.hw[canon]] - mesh.V[mesh.hv[canon]]
    ef = np.stack([(e * mesh.x[f]).sum(1), (e * mesh.y[f]).sum(1)], 1)
    eg = np.stack([(e * mesh.x[g]).sum(1), (e * mesh.y[g]).sum(1)], 1)
    Pm = P(m)
    # unknown index: G[f, r, c] -> 4f + 2r + c
    rows, cols, vals, rhs_w = [], [], [], []
    # fit term (rows weighted by sqrt(area))
    sw = np.sqrt(A)
    r0 = 0
    for r in range(2):
        for c in range(2):
            idx = np.arange(nF)
            rows.append(r0 + idx); cols.append(4 * idx + 2 * r + c); vals.append(sw)
            rhs_w.append(sw * T[:, r, c]); r0 += nF
    # seam term:  G_f ef - Pm G_g eg = 0  (2 rows per edge), weight sqrt(lam / |e|)
    ww = np.sqrt(lam / np.linalg.norm(e, axis=1))
    nE = len(f)
    for r in range(2):
        idx = r0 + np.arange(nE)
        for c in range(2):
            rows.append(idx); cols.append(4 * f + 2 * r + c); vals.append(ww * ef[:, c])
        for k in range(2):          # (Pm G_g eg)_r = sum_k Pm[r,k] * sum_c G_g[k,c] eg[c]
            for c in range(2):
                rows.append(idx); cols.append(4 * g + 2 * k + c); vals.append(-ww * Pm[:, r, k] * eg[:, c])
        rhs_w.append(np.zeros(nE)); r0 += nE
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0, 4 * nF))
    b = np.concatenate(rhs_w)
    N = (M.T @ M).tocsc()
    x = spla.spsolve(N, M.T @ b)
    G = x.reshape(nF, 2, 2)
    return G, metrics(mesh, G, T, f, g, ef, eg, Pm)


def metrics(mesh, G, T, f, g, ef, eg, Pm):
    A = mesh.area
    w = A / A.sum()
    resid = float((w * ((G - T) ** 2).sum((1, 2))).sum() / (w * (T ** 2).sum((1, 2))).sum())
    seam = np.linalg.norm(np.einsum("nij,nj->ni", G[f], ef) - np.einsum("nij,njk,nk->ni", Pm, G[g], eg), axis=1)
    seam_rel = float(seam.mean() / np.linalg.norm(np.einsum("nij,nj->ni", G[f], ef), axis=1).mean())
    sv = np.linalg.svd(G, compute_uv=False)
    det = np.linalg.det(G)
    conf = sv[:, 0] / np.maximum(sv[:, 1], 1e-12)
    # direction error: angle between the u-isoline gradient and the field branch b0 (row 0 of T)
    a_g = np.arctan2(G[:, 0, 1], G[:, 0, 0])
    a_t = np.arctan2(T[:, 0, 1], T[:, 0, 0])
    dir_err = np.degrees(np.abs(np.angle(np.exp(1j * (a_g - a_t)))))
    size = 1 / np.sqrt(np.maximum(np.abs(det), 1e-12))     # local quad edge length
    lo, hi = np.quantile(size, [0.01, 0.99])
    return {"residual": resid, "seam_rel": seam_rel, "dir_err_deg": float((w * dir_err).sum()),
            "conformal": float((w * conf).sum()), "conformal_p95": float(np.quantile(conf, 0.95)),
            "flipped_frac": float(w[det <= 0].sum()), "size_ratio": float(hi / lo)}


def corner_uv(mesh, u, G, theta=None, match=None):
    """Integrate G over a dual spanning tree into per-corner uv (seamless up to the cross transitions)."""
    F, V = mesh.F, mesh.V
    nF = len(F)
    f_c, g_c, m_c = matching(mesh, u, theta, match)
    canon_idx = np.where(mesh.hv < mesh.hw)[0]
    # adjacency: face -> (neighbour, matching m from this face to neighbour, shared vertex)
    adj = [[] for _ in range(nF)]
    for h, f, g, m in zip(canon_idx, f_c, g_c, m_c):
        v = mesh.hv[h]
        adj[f].append((g, m, v)); adj[g].append((f, (-m) % 4, v))
    loc = np.stack([np.stack([((V[F[:, k]] - V[F[:, 0]]) * mesh.x).sum(1),
                              ((V[F[:, k]] - V[F[:, 0]]) * mesh.y).sum(1)], 1) for k in range(3)], 1)  # (F,3,2)
    uv = np.zeros((nF, 3, 2))
    done = np.zeros(nF, bool)
    uv[0] = np.einsum("ij,kj->ki", G[0], loc[0]); done[0] = True
    dq = deque([0])
    while dq:
        f = dq.popleft()
        for g, m, v in adj[f]:
            if done[g]:
                continue
            kf = int(np.where(F[f] == v)[0][0]); kg = int(np.where(F[g] == v)[0][0])
            # chart_f = P_m chart_g  ->  chart_g = P_m^T chart_f
            anchor = P(np.array(m)).T @ uv[f, kf]
            base = np.einsum("ij,kj->ki", G[g], loc[g])
            uv[g] = base - base[kg] + anchor
            done[g] = True
            dq.append(g)
    return uv
