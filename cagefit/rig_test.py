"""Rigged-cage test: does the layout matter when its OWN vertices are skinned (production LBS), against real dFAUST?

Per layout:
  rest cage per subject   cage fitted (V0 Fitter) to that subject's personalised SMPL rest surface (zero pose)
  bones per frame         SMPL skinning matrices A_j(t) from the per-frame SMPL fits (dfaust_residual.py)
  skinned cage            p_i(t) = sum_k w_ik A_{j_ik}(t) [p_i; 1], k over the 4 most relevant bones of vertex i
  surface                 Catmull-Clark (2 levels) of the skinned cage; compared with dFAUST at the fixed correspondence
  weights                 (a) 'transfer': SMPL weights at the cage vertex's rest projection (top 4, renormalised)
                          (b) 'fitted': least squares over the weights of ALL cage vertices jointly (they are coupled by
                              subdivision) on 4 subjects, sum-to-one penalty, ridge toward (a); evaluated on the 5th
                              subject (leave-one-subject-out). Gives each layout the best rig it can have.
Metric: joint-band / body RMS of the point-to-plane residual (as V0), held-out frames.
Quad shape of the skinned cage itself (fitted weights, held-out subject; added 2026-12-10), over the cage quads whose
rest centroid lies in the joint band (body, < 10 cm from a band joint):
  angle_rest / angle_posed   mean |corner angle - 90 deg| at the subject's rest cage / over all frames
  sj_posed                   mean over frames and quads of the minimum corner scaled Jacobian
  fold_posed                 fraction of joint quads with a non-positive corner Jacobian, mean over frames

Surface metrics (--surface): see surface_metrics.

Target lbs_mean (2026-12-11, primary for the 20k rerun): pure LBS of ONE body, the SMPL (male) mean shape, driven by each
dFAUST subject's fitted poses. No soft tissue, no pose correctives. Leave-one-subject-out then holds out a motion set.

    uv run rig_test.py [--budgets 1000 2500] [--layouts ...] [--every 2] [--surface] [--dist-every 4]
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import dfaust_residual as DR
from common import DE, JOINT_BAND, OUT, Base
from dfaust_cage import DEFAULT
from v0 import Fitter, group_of, load_layout

K = 4


def bone_mats(m, vs, J, x):
    """SMPL skinning matrices (24, 3, 4) for params x (75,), rest = vs/J (zero pose), incl. translation"""
    R = np.stack([DR._rod(a) for a in x[:72].reshape(24, 3)])
    G = np.tile(np.eye(4), (24, 1, 1))
    G[:, :3, :3] = R
    rel = J.copy()
    rel[1:] -= J[m.par[1:]]
    G[:, :3, 3] = rel
    for j in range(1, 24):
        G[j] = G[m.par[j]] @ G[j]
    A = G[:, :3, :].copy()
    A[:, :, 3] -= np.einsum("jik,jk->ji", G[:, :3, :3], J)
    A[:, :, 3] += x[72:]
    return A


class Subject:
    def __init__(self, m, path, every, target="dfaust"):
        d = np.load(path)
        key = "X" if target == "dfaust" else "Y"
        if target == "lbs_mean":                                    # one body for all: SMPL mean shape (betas = 0, no
            self.vs, self.J = m.shaped(np.zeros(10))               # offsets); the subject contributes only its motion
        else:
            self.vs, self.J = m.shaped(d["betas"], d["D"])
        self.X, self.A = [], []
        for c in d["clips"]:
            P = d[f"P_{c}"][::every]
            if target in ("lbs", "lbs_mean"):                       # SMPL fit without pose correctives: pure LBS
                self.X.append(np.concatenate([m.forward(self.vs, self.J, P[i:i + 32], pd_zero=True)
                                              for i in range(0, len(P), 32)]))
            else:
                self.X.append(d[f"{key}_{c}"][::every].astype(float))
            self.A += [bone_mats(m, self.vs, self.J, x) for x in P]
        self.X = np.concatenate(self.X)
        self.A = np.array(self.A)                                    # (T, 24, 3, 4)


class Rig:
    def __init__(self, fit, lay, m, base):
        self.fit = fit
        n = len(lay["V"])
        self.n = n
        S3 = sp.kron(fit.S, sp.identity(3), format="csr")             # (3m, 3n), index 3i+c
        self.S3 = S3
        M = (fit.S.T @ fit.S).tocoo()                                 # S3^T S3 = (S^T S) kron I3
        self.MI, self.MJ, self.Mv = M.row, M.col, M.data
        # target points: sparse barycentric map body vertices -> subdivided points (T_t = B X_t), and S^T B
        F, f, b = fit.base.F, fit.f, fit.b
        self.B = sp.csr_matrix((b.ravel(), (np.arange(len(f)).repeat(3), F[f].ravel())), shape=(len(f), len(fit.base.V)))
        self.StB = (fit.S.T @ self.B).tocsr()
        # candidate bones + transfer weights from the SMPL weights at the rest projection on the base mesh
        f, b, _ = DE.closest_on_tris(lay["V"], base.V, base.F)
        W = (m.W[base.F[f]] * b[..., None]).sum(1)
        self.bones = np.argsort(-W, axis=1)[:, :K]
        w0 = np.take_along_axis(W, self.bones, 1)
        self.w0 = (w0 / w0.sum(1, keepdims=True)).ravel()             # index 4i+k

    def Q(self, P, A):
        """P (n,3) rest cage, A (24,3,4) -> sparse (3n, 4n): p(t) = Q w"""
        Ph = np.c_[P, np.ones(self.n)]
        q = np.einsum("nkij,nj->nki", A[self.bones], Ph)            # (n, K, 3)
        rows = (3 * np.arange(self.n)[:, None, None] + np.arange(3)[None, None, :]).repeat(K, 1)
        cols = np.broadcast_to((K * np.arange(self.n)[:, None] + np.arange(K))[..., None], rows.shape)
        return sp.csr_matrix((q.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * self.n, K * self.n))

    def targets(self, X):
        """all frames at once: (T, m, 3). Only for normal_eq_ref; at 20k quads this is several GB per subject."""
        F, f, b = self.fit.base.F, self.fit.f, self.fit.b
        return (X[:, F[f]] * b[None, :, :, None]).sum(2)

    def qvec(self, P, A):
        """(n, K, 3): q_ik = A_{bone ik} [p_i; 1], the columns of Q"""
        return np.einsum("nkij,nj->nki", A[self.bones], np.c_[P, np.ones(self.n)])

    def normal_eq(self, P, sub, chunk_elems=2e7):
        """H = sum_t Q_t^T S3^T S3 Q_t and g = sum_t Q_t^T S3^T T_t, assembled per vertex pair (2026-12-11).
        Since S3 = S kron I3:  H[(i,k),(j,l)] = (S^T S)_ij * sum_t q_ik(t) . q_jl(t)  ->  one K x K block per
        nonzero of S^T S, accumulated over frames. Same equations as the earlier per-frame sparse product
        (normal_eq_ref), without materialising all frames' targets (6.4 GB per subject at 20k quads)."""
        nT = len(sub.X)
        q = np.empty((self.n, K, nT, 3))
        g = np.zeros((self.n, K))
        for t in range(nT):
            q[:, :, t] = self.qvec(P, sub.A[t])
            g += np.einsum("nkc,nc->nk", q[:, :, t], self.StB @ sub.X[t])
        g = g.ravel()
        q = q.reshape(self.n, K, -1)                                   # (n, K, 3T), a view
        G = np.empty((len(self.MI), K, K))
        chunk = max(1, int(chunk_elems // q[0].size))                  # bounds the gathered temporaries (~160 MB)
        for s in range(0, len(self.MI), chunk):
            e = slice(s, s + chunk)
            G[e] = np.matmul(q[self.MI[e]], q[self.MJ[e]].transpose(0, 2, 1))
        G *= self.Mv[:, None, None]
        kk = np.arange(K)
        rows = (K * self.MI[:, None, None] + kk[None, :, None]).repeat(K, 2)
        cols = (K * self.MJ[:, None, None] + kk[None, None, :]).repeat(K, 1)
        H = sp.csr_matrix((G.ravel(), (rows.ravel(), cols.ravel())), shape=(K * self.n, K * self.n))
        return H, g

    def normal_eq_ref(self, P, sub):
        """the original per-frame sparse assembly; kept only to verify normal_eq"""
        StS = (self.S3.T @ self.S3).tocsr()
        T = self.targets(sub.X)
        H = sp.csr_matrix((K * self.n, K * self.n))
        g = np.zeros(K * self.n)
        for t in range(len(sub.X)):
            Q = self.Q(P, sub.A[t])
            H = H + Q.T @ StS @ Q
            g += Q.T @ (self.S3.T @ T[t].ravel())
        return H, g

    def solve(self, H, g, lam=1e-3, gam=1e2):
        s = H.diagonal().mean()
        C = sp.kron(sp.identity(self.n), np.ones((1, K)), format="csr")   # sum_k w_ik
        M = H + lam * s * sp.identity(K * self.n) + gam * s * (C.T @ C)
        rhs = g + lam * s * self.w0 + gam * s * (C.T @ np.ones(self.n))
        return spla.spsolve(M.tocsc(), rhs)

    def residual(self, P, sub, w):
        F, f = self.fit.base.F, self.fit.f
        out = []
        for t in range(len(sub.X)):
            Xs = (self.S3 @ (self.Q(P, sub.A[t]) @ w)).reshape(-1, 3)
            Xb = sub.X[t]
            Tt = self.B @ Xb
            a, bb, c = Xb[F[f, 0]], Xb[F[f, 1]], Xb[F[f, 2]]
            nrm = np.cross(bb - a, c - a)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)
            out.append(np.abs(((Xs - Tt) * nrm).sum(1)))
        return np.array(out)


def joint_quads(lay, base):
    """indices (into lay['polys']) and vertex lists of the joint-band quads of a layout"""
    quads = [(i, p) for i, p in enumerate(lay["polys"]) if len(p) == 4]
    Qi = np.array([p for _, p in quads])
    c = lay["V"][Qi].mean(1)
    f, b, _ = DE.closest_on_tris(c, base.V, base.F)
    body = base.body_v[base.F[f, b.argmax(1)]]
    jd = np.linalg.norm(c[:, None] - base.rig.J0[None, list(JOINT_BAND)], axis=2).min(1)
    return Qi[body & (jd < 0.10)]


def quad_motion(rig, P, sub, w, Qj):
    """quad-shape statistics of the skinned cage over a subject's frames (see module docstring)"""
    def stats(X):
        ang, sj = DE.quad_frame_metrics(X, Qj)
        return np.abs(ang - 90).mean((1, 2)), sj.mean(1), (sj <= 0).mean(1)
    a0, _, f0 = stats(P[None])
    X = np.stack([(rig.Q(P, A) @ w).reshape(-1, 3) for A in sub.A])
    a, sj, f = stats(X)
    return {"angle_rest": float(a0[0]), "angle_posed": float(a.mean()), "sj_posed": float(sj.mean()),
            "fold_rest": float(f0[0]), "fold_posed": float(f.mean()), "nquads_joint": int(len(Qj))}


def surface_metrics(fit, rig, P, sub, w, Qj, base, dist_every=4):
    """Correspondence-free metrics of the skinned, subdivided cage on every dist_every-th held-out frame (added
    2026-12-10).
      surface distance  d1: subdivided cage points -> target triangle mesh; d2: target body vertices -> subdivided
                        cage surface (catches holes, which the residual cannot see). Per region (joint band, body):
                        hausdorff = max over both directions, p95 of their union, mean = average of the two means.
      stretch           per joint-band cage quad, the in-plane Jacobian rest -> posed from the two mid-edge vectors;
                        singular values s1 >= s2: anisotropy s1/s2 and area change s1*s2 (|log| averaged)."""
    T2 = np.concatenate([fit.Q[:, [0, 1, 2]], fit.Q[:, [0, 2, 3]]])
    F = base.F
    jd = np.linalg.norm(base.V[:, None] - base.rig.J0[None, list(JOINT_BAND)], axis=2).min(1)
    tb = np.where(base.body_v)[0]
    tj = base.body_v[tb] & (jd[tb] < 0.10)
    acc = {r: {"max": [], "p95": [], "mean": [], "max_c2t": [], "max_t2c": []} for r in ("joint", "body")}
    for t in range(0, len(sub.X), dist_every):
        Xs = (fit.S @ (rig.Q(P, sub.A[t]) @ w).reshape(-1, 3))
        d1 = DE.closest_on_tris(Xs, sub.X[t], F, k=8)[2]
        d2 = DE.closest_on_tris(sub.X[t][tb], Xs, T2, k=8)[2]
        for r, m1, m2 in (("joint", fit.joint, tj), ("body", fit.body, np.ones(len(tb), bool))):
            a, b = d1[m1], d2[m2]
            acc[r]["max"].append(max(a.max(), b.max()))
            acc[r]["p95"].append(np.percentile(np.r_[a, b], 95))
            acc[r]["mean"].append(0.5 * (a.mean() + b.mean()))
            acc[r]["max_c2t"].append(a.max())
            acc[r]["max_t2c"].append(b.max())
    out = {f"{r}_{k}": float(np.mean(v)) for r, d in acc.items() for k, v in d.items()}
    out.update({f"{r}_max_worst": float(np.max(acc[r]["max"])) for r in acc})

    def mid(X):
        Y = X[..., Qj, :]
        return (0.5 * (Y[..., 1, :] + Y[..., 2, :] - Y[..., 0, :] - Y[..., 3, :]),
                0.5 * (Y[..., 2, :] + Y[..., 3, :] - Y[..., 0, :] - Y[..., 1, :]))
    u0, v0 = mid(P)
    e1 = u0 / np.linalg.norm(u0, axis=1, keepdims=True)
    nrm = np.cross(u0, v0)
    e2 = np.cross(nrm / np.linalg.norm(nrm, axis=1, keepdims=True), e1)
    R = np.stack([np.stack([(u0 * e1).sum(1), (v0 * e1).sum(1)], 1),
                  np.stack([(u0 * e2).sum(1), (v0 * e2).sum(1)], 1)], 1)          # (nq, 2, 2) rest coords
    Ri = np.linalg.inv(R)
    an, ar = [], []
    for t in range(0, len(sub.X), dist_every):
        u, v = mid((rig.Q(P, sub.A[t]) @ w).reshape(-1, 3))
        J = np.stack([u, v], 2) @ Ri                                                # (nq, 3, 2)
        s = np.linalg.svd(J, compute_uv=False)
        an.append(np.log(s[:, 0] / np.maximum(s[:, 1], 1e-12)))
        ar.append(np.abs(np.log(np.maximum(s[:, 0] * s[:, 1], 1e-12))))
    an, ar = np.array(an), np.array(ar)
    out.update(stretch_aniso=float(np.exp(an.mean())), stretch_aniso_p95=float(np.exp(np.percentile(an, 95))),
               stretch_area=float(np.exp(ar.mean())), hole_frac=float(fit.hole_frac))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    ap.add_argument("--layouts", nargs="+", default=DEFAULT)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--target", choices=["dfaust", "smplfit", "lbs", "lbs_mean"], default="dfaust")
    ap.add_argument("--surface", action="store_true", help="also compute surface distances and quad stretch")
    ap.add_argument("--dist-every", type=int, default=4, help="frame stride for the surface metrics")
    ap.add_argument("--tag", default="", help="suffix for the output JSON (completion runs must not overwrite)")
    ap.add_argument("--layout-dir", default="layouts", help="folder under out/ to read layouts from (layouts_fine: 20k)")
    a = ap.parse_args()
    base = Base()
    m = DR.SMPL()
    paths = sorted((OUT / "dfaust").glob("smplfit_*.npz"))
    subs = {p.stem.split("_")[1]: Subject(m, p, a.every, a.target) for p in paths}
    print("frames per subject:", {k: len(s.X) for k, s in subs.items()}, flush=True)
    rows = []
    print(f"{'layout':24s} {'quads':>5s} {'transfer':>8s} {'fitted':>7s} {'fit sd':>6s}   joint RMS mm, held-out subject")
    for B in a.budgets:
        for nm in a.layouts:
            path = OUT / a.layout_dir / f"{nm}_q{B}.npz"
            if not path.exists():
                print(f"{nm:24s} missing {path.name}", flush=True)
                continue
            lay = load_layout(path)
            if lay is None or lay["nfaces"] < 0.7 * B:
                continue
            fit = Fitter(base, lay)
            rig = Rig(fit, lay, m, base)
            rest = {k: fit.fit(s.vs[None])[0][0] for k, s in subs.items()}       # rest cage per subject
            ne = {k: rig.normal_eq(rest[k], s) for k, s in subs.items()}
            res = {"transfer": [], "fitted": []}
            Qj = joint_quads(lay, base)
            qmot, surf = [], []
            for k, s in subs.items():
                H = sum(ne[o][0] for o in subs if o != k)
                g = sum(ne[o][1] for o in subs if o != k)
                w = rig.solve(H, g)
                for key, ww in (("transfer", rig.w0), ("fitted", w)):
                    st = fit.stats(rig.residual(rest[k], s, ww))
                    res[key].append(float(np.sqrt((st["joint_rms"] ** 2).mean())))
                qmot.append(quad_motion(rig, rest[k], s, w, Qj))
                if a.surface:
                    surf.append(surface_metrics(fit, rig, rest[k], s, w, Qj, base, a.dist_every))
            row = {"layout": nm, "group": group_of(nm), "budget": B, "nfaces": lay["nfaces"],
                   "subjects": list(subs), "joint_transfer": res["transfer"], "joint_fitted": res["fitted"],
                   "quad_motion": qmot, "surface": surf}
            rows.append(row)
            qm = {k: np.mean([q[k] for q in qmot]) for k in qmot[0]}
            print(f"{nm:24s} {lay['nfaces']:5d} {1e3 * np.mean(res['transfer']):8.3f} {1e3 * np.mean(res['fitted']):7.3f} "
                  f"{1e3 * np.std(res['fitted']):6.3f}   angle {qm['angle_rest']:5.2f} -> {qm['angle_posed']:5.2f}  "
                  f"SJ {qm['sj_posed']:.3f}  folds {100 * qm['fold_rest']:.2f}% -> {100 * qm['fold_posed']:.2f}%"
                  + (f"  joint H {1e3 * np.mean([x['joint_max'] for x in surf]):.1f} mean "
                     f"{1e3 * np.mean([x['joint_mean'] for x in surf]):.2f} mm  stretch "
                     f"{np.mean([x['stretch_aniso'] for x in surf]):.3f}" if surf else ""), flush=True)
            json.dump(rows, open(OUT / f"rig_test_{a.target}{a.tag}.json", "w"))


if __name__ == "__main__":
    main()
