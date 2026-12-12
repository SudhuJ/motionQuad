"""Quick test: do the cones of a developability flow (Stein, Grinspun, Crane, SIGGRAPH 2018) land on artist singularities?

Energy (covariance variant):  E = sum_v lambda_min( Sigma_v ),  Sigma_v = sum_{f ~ v} theta_f^v N_f N_f^T
(theta_f^v = interior angle of face f at v). E_v = 0 iff the normals around v lie on a great circle (flat or hinge).
Minimising E makes the surface piecewise developable: Gaussian curvature leaves the patches and concentrates on
seams and isolated cone vertices -- the same objects as quad singularities in the curvature picture
(-lap H = K - (pi/2) sum k delta).

On the rest SMPL body (base mesh of cagefit):
  1. flow (gradient descent + backtracking), report curvature concentration
  2. cones = local maxima of |angle defect| (1-ring), top N by |K| with N = number of artist body singularities;
     sign(K) > 0 <-> index +1 (valence 3), < 0 <-> -1 (valence 5)
  3. F1 vs artist singularities (geodesic radius, same sign), on the body; references: same picking on the
     UNFLOWED curvature, and random placement (chance)
  4. per-vertex energy at rest: AUC of E_v and |K_v| for separating artist singular vertices from the rest

    uv run developability.py [--iters 1500] [--check]
"""
import argparse
import json

import numpy as np

from common import A, OUT, Base


def _cross(a, b):
    return np.cross(a, b)


def energy_grad(V, F, need_grad=True):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = _cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    N = n / nn
    # corners: (vertex, opposite pair) for each of the 3 rotations
    P = [(a, b, c), (b, c, a), (c, a, b)]
    th = []
    for p, q, r in P:
        e1, e2 = q - p, r - p
        th.append(np.arctan2(np.linalg.norm(_cross(e1, e2), axis=1), (e1 * e2).sum(1)))
    th = np.stack(th, 1)                                                # (F, 3)
    NN = N[:, :, None] * N[:, None, :]
    S = np.zeros((len(V), 3, 3))
    for k in range(3):
        np.add.at(S, F[:, k], th[:, k, None, None] * NN)
    lam, U = np.linalg.eigh(S)
    Ev, u = lam[:, 0], U[:, :, 0]
    if not need_grad:
        return Ev, None
    G = np.zeros_like(V)
    idx = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    for k, (i, j, l) in enumerate(idx):                                # corner at F[:, i]; q = F[:, j], r = F[:, l]
        p, q, r = V[F[:, i]], V[F[:, j]], V[F[:, l]]
        w = u[F[:, i]]
        s = (w * N).sum(1, keepdims=True)
        # d theta (corner at p) wrt p, q, r
        e1, e2 = q - p, r - p
        gq = -_cross(N, e1) / (e1 * e1).sum(1, keepdims=True)
        gr = -_cross(e2, N) / (e2 * e2).sum(1, keepdims=True)
        gp = -(gq + gr)
        t1 = s ** 2
        # d (w . N) wrt the face's vertices a, b, c (cyclic formula with |n|)
        Pw = w - s * N
        ga = _cross(V[F[:, 1]] - V[F[:, 2]], Pw) / nn
        gb = _cross(V[F[:, 2]] - V[F[:, 0]], Pw) / nn
        gc = _cross(V[F[:, 0]] - V[F[:, 1]], Pw) / nn
        t2 = 2 * th[:, k, None] * s
        for vid, g in ((F[:, i], t1 * gp), (F[:, j], t1 * gq), (F[:, l], t1 * gr),
                       (F[:, 0], t2 * ga), (F[:, 1], t2 * gb), (F[:, 2], t2 * gc)):
            np.add.at(G, vid, g)
    return Ev, G


def angle_defect(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    K = np.full(len(V), 2 * np.pi)
    for p, q, r, k in ((a, b, c, 0), (b, c, a, 1), (c, a, b, 2)):
        e1, e2 = q - p, r - p
        np.subtract.at(K, F[:, k], np.arctan2(np.linalg.norm(np.cross(e1, e2), axis=1), (e1 * e2).sum(1)))
    return K


def grad_check(V, F, rng):
    X = V + 1e-3 * rng.normal(size=V.shape)
    E, G = energy_grad(X, F)
    D = rng.normal(size=V.shape)
    for h in (1e-5, 1e-6):
        fd = (energy_grad(X + h * D, F, False)[0].sum() - energy_grad(X - h * D, F, False)[0].sum()) / (2 * h)
        print(f"grad check h={h:g}: analytic {(G * D).sum():.6e}  fd {fd:.6e}")


def flow(V, F, iters, log=200):
    X = V.copy()
    E, G = energy_grad(X, F)
    step = 1e-4
    hist = [float(E.sum())]
    for it in range(iters):
        while True:
            Xn = X - step * G
            En, Gn = energy_grad(Xn, F)
            if En.sum() < E.sum() - 1e-4 * step * (G * G).sum():
                X, E, G, step = Xn, En, Gn, step * 1.5
                break
            step *= 0.5
            if step < 1e-14:
                return X, hist
        hist.append(float(E.sum()))
        if (it + 1) % log == 0:
            print(f"  iter {it + 1}: E {hist[-1]:.4f} ({hist[-1] / hist[0]:.3f} of start)", flush=True)
    return X, hist


def cones(K, nbr, mask, n):
    """local maxima of |K| over the 1-ring, inside mask; top n by |K| -> signed index array"""
    aK = np.abs(K)
    nmax = np.array([aK[list(ns)].max() if ns else 0 for ns in nbr])
    cand = np.where(mask & (aK > nmax))[0]
    pick = cand[np.argsort(-aK[cand])[:n]]
    out = np.zeros(len(K), int)
    out[pick] = np.sign(K[pick]).astype(int)
    return out


def auc(score, pos, mask):
    s, y = score[mask], pos[mask]
    r = np.argsort(np.argsort(s)) + 1
    npos = y.sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    base = Base()
    V, F = base.V, base.F
    if a.check:
        grad_check(V, F, rng)
        return
    nbr = [set() for _ in range(len(V))]
    for f in F:
        for i in range(3):
            nbr[f[i]].update((f[(i + 1) % 3], f[(i + 2) % 3]))
    art = A.load_artist(len(V))
    body = base.body_v
    nart = int((art[body] != 0).sum())
    geo = A.Geo(base.mesh)

    E0, _ = energy_grad(V, F, False)
    K0 = angle_defect(V, F)
    print(f"rest: E {E0.sum():.4f}; artist singularities on body {nart} "
          f"(+{int((art[body] > 0).sum())} / -{int((art[body] < 0).sum())})")
    report = {"auc_rest": {"E_v": auc(E0, art != 0, body), "absK": auc(np.abs(K0), art != 0, body)}}
    print(f"AUC (artist singular vs other body vertices): E_v {report['auc_rest']['E_v']:.3f}, "
          f"|K| {report['auc_rest']['absK']:.3f}")

    X, hist = flow(V, F, a.iters)
    K1 = angle_defect(X, F)
    np.savez_compressed(OUT / "developable_flow.npz", V=X, K=K1, hist=np.array(hist))

    def conc(K):
        s = np.sort(np.abs(K[body]))[::-1]
        return float(s[: len(s) // 20].sum() / s.sum())

    report["concentration_top5pct"] = {"rest": conc(K0), "flowed": conc(K1)}
    print(f"|K| share in top 5% of body vertices: rest {conc(K0):.2f} -> flowed {conc(K1):.2f}")
    report["match"] = {}
    print(f"{'set':18s} {'r':>4s} {'P':>5s} {'R':>5s} {'F1':>5s}   (chance P)")
    for nm, K in (("flowed cones", K1), ("rest-K peaks", K0)):
        pred = cones(K, nbr, body, nart)
        for r in (0.02, 0.03):
            m = A.prf(geo, pred, art, r, body)
            ch = A.chance_precision(geo, art, pred, r, body, rng, trials=10)
            report["match"][f"{nm}@{r}"] = {**m, "chance_P": ch}
            print(f"{nm:18s} {100 * r:3.0f}cm {m['P']:5.2f} {m['R']:5.2f} {m['F1']:5.2f}   ({ch:.2f})")
    json.dump(report, open(OUT / "developability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
