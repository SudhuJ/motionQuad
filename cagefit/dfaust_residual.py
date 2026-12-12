"""How much of dFAUST is NOT explained by a rig?  (gate before running the cage fit on dFAUST)

Per subject, fit the SMPL male model to the dFAUST registrations (same vertex indexing):
  1. betas + per-frame pose/translation (Levenberg-Marquardt, batched finite differences, warm-started along each clip)
  2. a personalised template offset D (per-vertex, canonical space; the unposed mean residual), so that static shape
     mismatch is not counted, then refit poses.
What remains = dFAUST - best (personalised SMPL) rig = soft tissue, bulging, sliding: deformation LBS cannot make.

Reported per subject: area-weighted RMS / p95 / max of |residual| on the body and in the joint bands (same bands as V0),
plus the same for the static offset D, for scale. Fits are saved for the cage-fit control (dFAUST vs its rig fit).

    uv run dfaust_residual.py [--stride 8] [--subjects 50002 ...]
"""
import argparse
import io
import json
import pickle
import time
import zipfile
from multiprocessing import Pool

import h5py
import numpy as np

from common import JOINT_BAND, OUT, PATHS, Base

H5 = PATHS.DFAUST / "registrations_m.hdf5"
ODIR = OUT / "dfaust"


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {"state": st})


class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if m.startswith("chumpy"):
            return _Stub
        if m.startswith(("numpy", "scipy", "copy_reg", "copyreg", "__builtin__", "builtins", "_codecs")):
            return super().find_class(m, n)
        raise pickle.UnpicklingError(f"blocked {m}.{n}")


class SMPL:
    def __init__(self):
        z = zipfile.ZipFile(PATHS.SMPL_ZIP)
        d = _U(io.BytesIO(z.read("smpl/models/basicmodel_m_lbs_10_207_0_v1.0.0.pkl")), encoding="latin1").load()
        self.vt = np.asarray(d["v_template"], float)
        sd = d["shapedirs"]
        self.sd = np.asarray(sd.__dict__["x"] if isinstance(sd, _Stub) else sd, float)[:, :, :10]
        self.pd = np.asarray(d["posedirs"], float).reshape(-1, 207)          # (3n, 207)
        self.Jr = d["J_regressor"].tocsr()
        self.W = np.asarray(d["weights"], float)
        self.par = np.asarray(d["kintree_table"])[0].astype(int)
        self.F = np.asarray(d["f"], np.int64)
        self.n = len(self.vt)

    def shaped(self, betas, D=0):
        v = self.vt + self.sd @ betas + D
        return v, self.Jr @ v

    def forward(self, vs, J, x, idx=None, pd_zero=False):
        """vs (n,3), J (24,3) from the full shaped mesh, x (B, 75) = [axis-angle 72, trans 3] -> (B, n, 3);
        idx: evaluate only these vertices (LBS is per-vertex, so a subset is exact for them)"""
        B = len(x)
        pd, W = self.pd, self.W
        if idx is not None:
            vs, pd, W = vs[idx], self.pd.reshape(self.n, 3, 207)[idx].reshape(-1, 207), W[idx]
        n = len(vs)
        aa = x[:, :72].reshape(B, 24, 3)
        th = np.linalg.norm(aa, axis=2, keepdims=True)
        k = aa / np.maximum(th, 1e-12)
        K = np.zeros((B, 24, 3, 3))
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
        K = K - K.transpose(0, 1, 3, 2)
        s, c = np.sin(th)[..., None], np.cos(th)[..., None]
        R = np.eye(3) + s * K + (1 - c) * K @ K
        feat = (R[:, 1:] - np.eye(3)).reshape(B, 207)
        vp = np.broadcast_to(vs[None], (B, n, 3)) if pd_zero else vs[None] + (feat @ pd.T).reshape(B, n, 3)
        G = np.zeros((B, 24, 4, 4))
        G[..., 3, 3] = 1
        G[..., :3, :3] = R
        rel = J.copy()
        rel[1:] -= J[self.par[1:]]
        G[..., :3, 3] = rel
        for j in range(1, 24):
            G[:, j] = G[:, self.par[j]] @ G[:, j]
        A = G.copy()
        A[..., :3, 3] -= np.einsum("bjik,jk->bji", G[..., :3, :3], J)
        T = (W @ A[..., :3, :].reshape(B, 24, 12).transpose(1, 0, 2).reshape(24, -1)).reshape(n, B, 3, 4)
        T = T.transpose(1, 0, 2, 3)
        return T[..., 0] * vp[..., 0:1] + T[..., 1] * vp[..., 1:2] + T[..., 2] * vp[..., 2:3] + T[..., 3] + x[:, None, 72:]

    def transforms(self, vs, J, x):
        """per-vertex blended affine (n,3,4) and pose-corrective offset (n,3) for a single x"""
        aa = x[:72].reshape(24, 3)
        R = np.stack([_rod(a) for a in aa])
        feat = (R[1:] - np.eye(3)).ravel()
        G = np.tile(np.eye(4), (24, 1, 1))
        G[:, :3, :3] = R
        rel = J.copy()
        rel[1:] -= J[self.par[1:]]
        G[:, :3, 3] = rel
        for j in range(1, 24):
            G[j] = G[self.par[j]] @ G[j]
        A = G.copy()
        A[:, :3, 3] -= np.einsum("jik,jk->ji", G[:, :3, :3], J)
        return np.einsum("vj,jik->vik", self.W, A[:, :3, :]), (self.pd @ feat).reshape(self.n, 3)


def _rod(a):
    t = np.linalg.norm(a)
    if t < 1e-12:
        return np.eye(3)
    k = a / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def lm(fun, x0, iters=12, eps=1e-5):
    """fun(X (B,p)) -> residuals (B, m); Levenberg-Marquardt with batched forward differences."""
    x = x0.copy()
    lam = 1e-3
    r = fun(x[None])[0]
    e = r @ r
    for _ in range(iters):
        Xp = x[None] + eps * np.eye(len(x))
        Jm = ((fun(Xp) - r[None]) / eps).T
        H, g = Jm.T @ Jm, Jm.T @ r
        while True:
            dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            rn = fun((x + dx)[None])[0]
            en = rn @ rn
            if en < e:
                x, r, lam = x + dx, rn, lam * 0.3
                break
            lam *= 10
            if lam > 1e8:
                return x, r
        if e - en < 1e-7 * e:
            e = en
            break
        e = en
    return x, r


def kabsch(P, Q):
    """rigid R, t minimising |R P + t - Q|"""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, mq - R @ mp


def fit_clip(m, vs, J, X, x0=None, idx=None, fallback=False):
    """X (T, n, 3) frames of one clip -> params (T, 75), fitted (T, n, 3)"""
    out, fits = [], []
    x = x0
    for t in range(len(X)):
        if x is None:
            R, tr = kabsch(vs, X[t])
            x = np.zeros(75)
            w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
            x[:3] = w / max(np.linalg.norm(w), 1e-12) * ang
            x[72:] = X[t].mean(0) - (_rod(x[:3]) @ (vs - J[0]).T).T.mean(0) - J[0]
        f = lambda P, t=t: (m.forward(vs, J, P, idx) - X[t][idx][None]).reshape(len(P), -1)
        x, r = lm(f, x, iters=25 if t == 0 else 10)
        if fallback and np.sqrt((r ** 2).sum() / len(idx)) > 0.012:            # stuck (large pose change): longer run, then restart
            best = lm(f, x, iters=40)
            for init in (out[-2] if len(out) > 1 else None, np.r_[x[:3], np.zeros(69), x[72:]]):
                if init is not None:
                    c = lm(f, init, iters=40)
                    if c[1] @ c[1] < best[1] @ best[1]:
                        best = c
            x = best[0]
        out.append(x.copy())
        fits.append(m.forward(vs, J, x[None])[0])
    return np.array(out), np.array(fits)


def subject_job(args):
    subj, stride = args
    m = SMPL()
    h5 = h5py.File(H5, "r")
    clips = sorted(k for k in h5.keys() if k.startswith(subj + "_"))
    X = {c: np.moveaxis(h5[c][:], 2, 0)[::stride].astype(float) for c in clips}
    # 1) betas from the middle frame of each clip (alternate pose fit / betas fit)
    pool = [(c, len(X[c]) // 2) for c in clips]                  # middle frame of every clip
    idx = np.sort(np.random.default_rng(0).choice(m.n, 700, replace=False))   # solver vertices
    betas = np.zeros(10)
    xs = {}
    for _ in range(3):
        vs, J = m.shaped(betas)
        for c, i in pool:
            xs[(c, i)], _ = fit_clip(m, vs, J, X[c][i:i + 1], xs.get((c, i)), idx)
            xs[(c, i)] = xs[(c, i)][0]

        def fb(Bt):
            res = []
            for b in Bt:
                v2, J2 = m.shaped(b)
                res.append(np.concatenate([(m.forward(v2, J2, xs[k][None], idx)[0] - X[k[0]][k[1]][idx]).ravel() for k in pool]))
            return np.array(res)

        betas, _ = lm(fb, betas, iters=6)
    # 2) personalised offset D = mean unposed residual over the pool frames (2 rounds, pool poses refitted), then one
    #    pose pass along every clip
    D = np.zeros((m.n, 3))
    for _ in range(2):
        vs, J = m.shaped(betas, D)
        acc = np.zeros((m.n, 3))
        for k in pool:
            xs[k] = fit_clip(m, vs, J, X[k[0]][k[1]:k[1] + 1], xs[k], idx)[0][0]
            T, pc = m.transforms(vs, J, xs[k])
            unposed = np.einsum("vik,vk->vi", np.linalg.inv(T[:, :, :3]), X[k[0]][k[1]] - T[:, :, 3] - xs[k][72:])
            acc += unposed - (vs + pc)
        D = D + acc / len(pool)
    vs, J = m.shaped(betas, D)
    print(f"[{subj}] shape + offset done, |D| rms {1e3*np.sqrt((D**2).sum(1).mean()):.1f} mm", flush=True)
    P, Y = {}, {}
    t0 = time.time()
    for i, c in enumerate(clips):
        P[c], Y[c] = fit_clip(m, vs, J, X[c], idx=idx, fallback=True)
        rms = 1e3 * np.sqrt(((X[c] - Y[c]) ** 2).sum(2).mean(1))
        print(f"[{subj}] clip {i + 1}/{len(clips)} {c}: {len(X[c])} fr, rms med {np.median(rms):.1f} max {rms.max():.1f} mm, "
              f"{time.time() - t0:.0f}s elapsed", flush=True)
    np.savez_compressed(ODIR / f"smplfit_{subj}.npz", betas=betas, D=D, clips=np.array(clips),
                        **{f"X_{c}": X[c].astype(np.float32) for c in clips},
                        **{f"Y_{c}": Y[c].astype(np.float32) for c in clips},
                        **{f"P_{c}": P[c] for c in clips})
    return subj


def vertex_masks(base):
    J0 = base.rig.J0
    jd = np.linalg.norm(base.V[:, None] - J0[None, list(JOINT_BAND)], axis=2).min(1)
    va = np.zeros(len(base.V))
    for k in range(3):
        np.add.at(va, base.F[:, k], base.mesh.area / 3)
    return base.body_v, base.body_v & (jd < 0.10), va


def wstats(r, w):
    """r (T, n) magnitudes, w (n,) weights -> rms over all, p95 and max of per-frame values"""
    w = w / w.sum()
    rms_t = np.sqrt((r ** 2) @ w)
    return {"rms": float(np.sqrt((rms_t ** 2).mean())), "rms_p95_frame": float(np.percentile(rms_t, 95)),
            "p95": float(np.percentile(r, 95)), "max": float(r.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--subjects", nargs="+", default=["50002", "50007", "50009", "50026", "50027"])
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    ODIR.mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        with Pool(min(5, len(a.subjects))) as p:
            for s in p.imap_unordered(subject_job, [(s, a.stride) for s in a.subjects]):
                print("fitted", s, flush=True)
    base = Base()
    body, joint, va = vertex_masks(base)
    report = {}
    print(f"{'subject':8s} {'region':6s} {'resid rms':>9s} {'p95 frame':>9s} {'p95':>6s} {'max':>6s} {'|D| rms':>7s}  (mm)")
    allr = {"body": [], "joint": []}
    for s in a.subjects:
        d = np.load(ODIR / f"smplfit_{s}.npz")
        clips = list(d["clips"])
        R = np.concatenate([np.linalg.norm(d[f"X_{c}"] - d[f"Y_{c}"], axis=2) for c in clips])
        Dm = np.linalg.norm(d["D"], axis=1)
        report[s] = {"frames": len(R)}
        for nm, msk in (("body", body), ("joint", joint)):
            st = wstats(R[:, msk], va[msk])
            st["D_rms"] = float(np.sqrt((Dm[msk] ** 2) @ (va[msk] / va[msk].sum())))
            report[s][nm] = st
            allr[nm].append((R[:, msk], va[msk]))
            print(f"{s:8s} {nm:6s} {1e3 * st['rms']:9.2f} {1e3 * st['rms_p95_frame']:9.2f} {1e3 * st['p95']:6.2f} "
                  f"{1e3 * st['max']:6.1f} {1e3 * st['D_rms']:7.2f}")
        # per clip, joint band
        report[s]["clips"] = {}
        off = 0
        for c in clips:
            n = len(d[f"X_{c}"])
            r = R[off:off + n, joint]
            report[s]["clips"][c] = float(np.sqrt(((r ** 2) @ (va[joint] / va[joint].sum())).mean()))
            off += n
    for nm in ("body", "joint"):
        R = np.concatenate([r for r, _ in allr[nm]])
        st = wstats(R, allr[nm][0][1])
        report[f"all_{nm}"] = st
        print(f"{'ALL':8s} {nm:6s} {1e3 * st['rms']:9.2f} {1e3 * st['rms_p95_frame']:9.2f} {1e3 * st['p95']:6.2f} "
              f"{1e3 * st['max']:6.1f}")
    json.dump(report, open(OUT / "dfaust_residual.json", "w"), indent=1)


if __name__ == "__main__":
    main()
