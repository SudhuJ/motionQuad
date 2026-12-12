"""Sanity checks E1-E3: do quad meshes built from different singularity sets deform differently under PosePrior?

Setup
  base surface  closed SMPL triangle mesh (male template + official faces, as in retopo/anim_singularity), moved by
                the SMPL-X rig (mean shape, root rotation/translation removed): each SMPL vertex is embedded in its
                registered SMPL-X face (barycentric point + offset in the face's frame), so frame "rest" is exactly
                the template.
  motion        features from subjects 03099 + 03100, evaluation on the held-out subject 03101 (all clips).
  quad meshes   every generated mesh uses the same pipeline: singularity set -> field -> MIQ integer-grid map
                -> QEx, at the artist mesh's quad count (6888). Quad vertices ride on the posed triangle mesh by
                barycentric transfer (Marcias et al.). Artist meshes are posed the same way.

Singularity sets
  artist (oracle)        SMPL's 467 irregular vertices, TC field (smoothest), and E1: + soft alignment to stretch
  Marcias 2013           singularities of the stretch-aligned smooth field, field aligned to stretch
  static curvature       singularities of the curvature-aligned smooth field, aligned to curvature (static MIQ-like)
  cones: curvature       E3, greedy cone placement (Ben-Chen et al. 2008 style) on -lap H = K - (pi/2) sum k delta
  cones: g_max           E3, same with K replaced by the curvature of the conformal part of Zhou et al.'s extremal
                         metric, K + L u, u = 1/4 log(l1 l2) of g_max (shape + deformation)
  E2: the artist meshes themselves (SMPL, Blender realistic, Blender stylized; the Blender ones are denser).

Metrics per evaluation frame, on the moving body (no head / hands / feet)
  angle dev     mean |corner angle - 90 deg| (Marcias)
  bad corners   % corners outside [60, 120] deg
  min SJ        mean over quads of the minimum corner scaled Jacobian
  Hausdorff     two-sided on the body, % of bounding-box diagonal, posed quad mesh vs posed triangle mesh
  folds         % of body quads with a negative scaled Jacobian, per frame (median and p95 over frames)

    uv run deform_eval.py [--stride 20] [--cones 100 250 467] [--view]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

LIB = Path(__file__).resolve().parents[1] / "lib"
RETOPO = LIB / "anim_singularity"          # vendored retopo code
sys.path[:0] = [str(RETOPO), str(LIB)]
import paths as PATHS  # noqa: E402
import analyze as A  # noqa: E402
import fields as FL  # noqa: E402
import quadmesh as QM  # noqa: E402

from body_model import SMPLX, clips, load_clip  # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "eval"
FEAT_SUBJ, EVAL_SUBJ = ("03099", "03100"), ("03101",)
EXCLUDE = {15, 22, 23, 24, 20, 21, 7, 8, 10, 11} | set(range(25, 55))  # head, jaw, eyes, hands, feet
QEX_DIR = OUT / "quads"
VIEW_CACHE = OUT / "view_cache.npz"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def face_frames(X, F):
    a, b, c = X[..., F[:, 0], :], X[..., F[:, 1], :], X[..., F[:, 2], :]
    x = unit(b - a)
    n = unit(np.cross(b - a, c - a))
    return a, b, c, x, np.cross(n, x), n


# ----------------------------------------------------------------------------- rig + embedding
class Rig:
    """SMPL-X (betas 0) skinning any point set attached at (SMPL-X face, barycentrics): each point gets the
    barycentric blend of that face's skinning weights and pose correctives and is skinned from its own rest position
    (standard skinning transfer). Reproduces the rest pose exactly and is smooth across the surface."""

    def __init__(self):
        self.m = SMPLX()
        self.FX = self.m.faces
        self.X0, self.J0 = self.m.shaped(np.zeros(16))
        self.wx = self.m.weights

    def attach(self, face, bary, P0):
        import copy
        Fx = self.FX[face]
        sub = copy.copy(self.m)
        sub.weights = (self.m.weights[Fx] * bary[..., None]).sum(1)
        pd = self.m.posedirs.reshape(len(self.m.posedirs), -1, 3)
        sub.posedirs = (pd[:, Fx] * bary[None, ..., None]).sum(2).reshape(len(pd), -1)
        P0, J0 = np.asarray(P0, np.float64), self.J0
        sub.shaped = lambda betas: (P0, J0)
        return sub

    def pose(self, poses, att, chunk=64):
        """poses (T, 165) -> attached points (T, n, 3), float32."""
        return np.concatenate([att.forward(np.zeros(16), poses[s:s + chunk]).astype(np.float32)
                               for s in range(0, len(poses), chunk)])

    def frames(self, subjects, stride):
        out = []
        for p in clips():
            if p.parent.name not in subjects:
                continue
            c = load_clip(p, stride)
            poses = c["poses"].copy()
            poses[:, :3] = 0
            out.append(poses)
        return np.concatenate(out)


# ----------------------------------------------------------------------------- geometry helpers
def closest_on_tris(P, V, F, k=12):
    """Closest point of each P on triangle mesh (V, F): (face, barycentrics, distance). Candidates = k nearest
    face centroids (exact for reasonably uniform meshes)."""
    C = V[F].mean(1)
    _, cand = cKDTree(C).query(P, k=k)
    best_d = np.full(len(P), np.inf)
    best_f = np.zeros(len(P), int)
    best_b = np.zeros((len(P), 3))
    for j in range(k):
        f = cand[:, j]
        b, q = _closest_point_triangle(P, V[F[f, 0]], V[F[f, 1]], V[F[f, 2]])
        d = np.linalg.norm(P - q, axis=1)
        m = d < best_d
        best_d[m], best_f[m], best_b[m] = d[m], f[m], b[m]
    return best_f, best_b, best_d


def _closest_point_triangle(p, a, b, c):
    """Vectorised Ericson closest point; returns barycentrics and the point."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb / den, vc / den
    bary = np.stack([1 - v - w, v, w], 1)
    # regions (order matters: later assignments win, so go from interior to vertices)
    def setb(m, bb):
        bary[m] = bb[m] if bb.ndim == 2 else bb
    sd = lambda x, y: np.where(np.abs(x - y) < 1e-30, 1e-30, x - y)
    m = (vb <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)          # edge bc
    t = (d4 - d3) / sd(d4 - d3 + d5 - d6, 0)
    setb(m, np.stack([0 * t, 1 - t, t], 1))
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                         # edge ac
    t = d2 / sd(d2, d6)
    setb(m, np.stack([1 - t, 0 * t, t], 1))
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                         # edge ab
    t = d1 / sd(d1, d3)
    setb(m, np.stack([1 - t, t, 0 * t], 1))
    setb((d6 >= 0) & (d5 <= d6), np.array([0.0, 0, 1]))           # vertex c
    setb((d3 >= 0) & (d4 <= d3), np.array([0.0, 1, 0]))           # vertex b
    setb((d1 <= 0) & (d2 <= 0), np.array([1.0, 0, 0]))            # vertex a
    q = bary[:, 0, None] * a + bary[:, 1, None] * b + bary[:, 2, None] * c
    return bary, q


def quad_tris(Q, V):
    d02 = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1)
    d13 = np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1)
    s = d02 <= d13
    t1 = np.where(s[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]])
    t2 = np.where(s[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])
    return np.concatenate([t1, t2])


def quad_frame_metrics(X, Q):
    """X (T, n, 3), Q (nq, 4) -> per frame and quad: corner angles (T, nq, 4) and min scaled Jacobian (T, nq)."""
    P0 = X[:, Q]
    P1, P3 = np.roll(P0, -1, 2), np.roll(P0, 1, 2)
    a, b = P1 - P0, P3 - P0
    cr = np.cross(a, b)
    nq = unit(cr.sum(2, keepdims=True))
    la, lb = np.linalg.norm(a, axis=3), np.linalg.norm(b, axis=3)
    cosang = (a * b).sum(3) / np.maximum(la * lb, 1e-20)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    sj = (cr * nq).sum(3) / np.maximum(la * lb, 1e-20)
    return ang, sj.min(2)


def hausdorff(Xq, Tq, bq, Xr, Fr, br):
    """Two-sided distance restricted to the body: samples on the body part of each surface (bq / br: body masks of
    the triangles) against the *whole* other surface, so cropping boundaries add no artificial distance.
    Returns (max, mean)."""
    def samples(X, T):
        a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        return np.concatenate([a, b, c, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2,
                               (4 * a + b + c) / 6, (a + 4 * b + c) / 6, (a + b + 4 * c) / 6])
    d1 = closest_on_tris(samples(Xq, Tq[bq]), Xr, Fr, k=8)[2]
    d2 = closest_on_tris(samples(Xr, Fr[br]), Xq, Tq, k=8)[2]
    return max(d1.max(), d2.max()), 0.5 * (d1.mean() + d2.mean())


# ----------------------------------------------------------------------------- deformation features on SMPL tri
def deformation_features(mesh, frames, chunk=64):
    accs, l1, l2, gavg = [], None, None, 0
    for s in range(0, len(frames), chunk):
        fr = frames[s:s + chunk].astype(np.float64)
        accs.append(A.stretch_accumulate(mesh, fr))
        J = mesh.local2d(fr) @ mesh.P0inv[None]
        gavg = gavg + np.einsum("tfji,tfjk->fik", J, J)
    q, sw = A.finish(A.merge(accs))
    # Zhou et al.: extremal metric along the eigenvectors of g_avg, max over frames of |J e|^2 (clamped like Marcias)
    _, E = np.linalg.eigh(gavg)
    lam = np.zeros((len(mesh.F), 2))
    for s in range(0, len(frames), chunk):
        J = mesh.local2d(frames[s:s + chunk].astype(np.float64)) @ mesh.P0inv[None]
        Je = np.einsum("tfij,fjk->tfik", J, E)
        lam = np.maximum(lam, (Je ** 2).sum(2).max(0))
    lam = np.clip(lam, A.SMIN ** 2, A.SMAX ** 2)
    u_face = 0.25 * np.log(lam[:, 0] * lam[:, 1])
    return q, sw, u_face


def to_vertex(mesh, f):
    v, w = np.zeros(len(mesh.V)), np.zeros(len(mesh.V))
    for k in range(3):
        np.add.at(v, mesh.F[:, k], f * mesh.area)
        np.add.at(w, mesh.F[:, k], mesh.area)
    return v / w


# ----------------------------------------------------------------------------- greedy cone placement (E3)
def greedy_cones(mesh, fb, N, u=None, rings=2, log=print):
    """Ben-Chen-style greedy: solve -lap H = K + L u - (pi/2) sum k delta, put +1 at max H or -1 at min H, repeat.
    Indices are +-1 quarter turns; N even, final sum = 4 chi."""
    nV = len(mesh.V)
    L = (fb.C @ sp.diags(fb.w_raw) @ fb.C.T).tocsr()
    M = np.zeros(nV)
    for k in range(3):
        np.add.at(M, mesh.F[:, k], mesh.area / 3)
    rhs0 = mesh.K + (L @ u if u is not None else 0)
    target = 4 * mesh.chi
    p_t, m_t = (N + target) // 2, (N - target) // 2
    adj = (L != 0).astype(float)
    n = np.zeros(nV, int)
    blocked = np.zeros(nV, bool)
    for _ in range(N):
        r = rhs0 - np.pi / 2 * n
        r = r - M * r.sum() / M.sum()
        H = fb.lu_fem.solve(r)
        H -= np.average(H, weights=M)
        p, m = (n > 0).sum(), (n < 0).sum()
        Hp = np.where(blocked, -np.inf, H)
        Hm = np.where(blocked, np.inf, H)
        ip, im = int(np.argmax(Hp)), int(np.argmin(Hm))
        if m >= m_t or (p < p_t and H[ip] >= -H[im]):
            v, k = ip, 1
        else:
            v, k = im, -1
        n[v] = k
        ring = np.zeros(nV)
        ring[v] = 1
        for _ in range(rings):
            ring = ring + adj @ ring
        blocked |= ring > 0
    assert n.sum() == target, n.sum()
    return n


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=20, help="frame stride for the deformation features")
    ap.add_argument("--eval-stride", type=int, default=40, help="frame stride for the held-out evaluation")
    ap.add_argument("--quads", type=int, default=6888)
    ap.add_argument("--cones", type=int, nargs="+", default=[100, 250, 466])
    ap.add_argument("--hd-every", type=int, default=10, help="Hausdorff on every n-th evaluation frame")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--view-only", action="store_true", help="open the viewer from the cache of the last run")
    ap.add_argument("--view-every", type=int, default=5, help="keep every n-th evaluation frame for the viewer cache")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    QM.QDIR = QEX_DIR
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)
    if a.view_only:
        view(*load_view_cache())
        return

    # --- base mesh and rig
    reg = np.load(PATHS.CONSENSUS / "reg_smpl.npz", allow_pickle=True)
    F = np.load(PATHS.SMPL_FACES)["F"].astype(np.int64)
    rig = Rig()
    V = smpl_rest(rig, reg)
    mesh = A.Mesh(V, F)
    fb = FL.FieldBuilder(mesh)
    att_smpl = rig.attach(reg["face"], reg["bary"], V)
    region_v = rig.wx[rig.FX[reg["face"]]].sum(1).argmax(1)      # dominant SMPL-X joint per SMPL vertex
    body_v = ~np.isin(region_v, list(EXCLUDE))

    cache = OUT / f"features_lbs_stride{a.stride}.npz"
    if cache.exists():
        c = np.load(cache)
        q, sw, u_face = c["q"], c["sw"], c["u_face"]
        log(f"deformation features from {cache.name}")
    else:
        X = rig.frames(FEAT_SUBJ, a.stride)
        feat_frames = rig.pose(X, att_smpl)
        del X
        log(f"feature frames: {len(feat_frames)} (subjects {FEAT_SUBJ})")
        q, sw, u_face = deformation_features(mesh, feat_frames)
        del feat_frames
        np.savez(cache, q=q, sw=sw, u_face=u_face)
    u = to_vertex(mesh, u_face)
    log(f"g_max conformal log-scale u: body p5/p50/p95 {np.percentile(u[body_v], [5, 50, 95]).round(3)}")
    Peval = rig.frames(EVAL_SUBJ, a.eval_stride)
    Xeval = np.concatenate([rig.m.forward(np.zeros(16), Peval[s:s + 64]).astype(np.float32)
                            for s in range(0, len(Peval), 64)])
    eval_frames = rig.pose(Peval, att_smpl)
    log(f"evaluation frames: {len(eval_frames)} (held-out subject {EVAL_SUBJ})")

    # --- singularity sets
    sets = {}
    art = A.load_artist(len(V))
    sets["artist (oracle), TC"] = (art, "tc")
    sets["artist (oracle), TC + stretch align"] = (art, "stretch")
    sets["Marcias 2013 (stretch field)"] = (mesh.singularities(mesh.solve_field(q, sw, 0.5)), "stretch")
    qc, sc = mesh.curvature_field()
    sets["static curvature field"] = (mesh.singularities(mesh.solve_field(qc, sc, 0.5)), "curv")
    for N in a.cones:
        sets[f"cones: curvature only, N={N}"] = (greedy_cones(mesh, fb, N), "tc")
        sets[f"cones: g_max, N={N}"] = (greedy_cones(mesh, fb, N, u=u), "tc")
    for k, (n, _) in sets.items():
        log(f"set {k:40s} {int((n != 0).sum()):4d} singularities ({int((n > 0).sum())} +, {int((n < 0).sum())} -), "
            f"body {int(((n != 0) & body_v).sum())}")

    # --- quad meshes
    meshes = {}
    smplQ = np.array([[int(t.split('/')[0]) - 1 for t in l.split()[1:]] for l in
                      open(A.DATA / "smpl_quad/smpl_template_m_quad.obj") if l.startswith("f ")])
    meshes["E2 artist: SMPL"] = {"Q": smplQ, "frames": eval_frames, "rest": V, "ref": "smpl"}
    for name, tag in [("E2 artist: Blender realistic", "blender_realistic"),
                      ("E2 artist: Blender stylized", "blender_stylized")]:
        r = np.load(PATHS.CONSENSUS / f"reg_{tag}.npz", allow_pickle=True)
        Q = np.array([f for f in r["F"] if len(f) == 4], dtype=np.int64)
        att = rig.attach(r["face"], r["bary"], _bary_point(rig, r))
        Xr = rig.pose(Peval, att)
        meshes[name] = {"Q": Q, "frames": Xr, "rest": _bary_point(rig, r), "ref": "smplx",
                        "region": rig.wx[rig.FX[r["face"]]].sum(1).argmax(1)}
    for name, (n, mode) in sets.items():
        target = {"stretch": (q, sw), "curv": (qc, sc)}.get(mode)
        if mode == "tc":
            fld = fb.build(n, "tc", rotate_to=(q, sw))
        else:
            fld = fb.build(n, "aligned", q=target[0], s=target[1], alpha=0.5)
        qm, tq = None, None
        for tq in [a.quads, int(a.quads * 1.15), int(a.quads * 0.87), int(a.quads * 1.3)]:
            try:
                qm = QM.extract(mesh, fld["theta"], fld["match"], n, fb.order, fb.parent, None, tq,
                                name.replace(" ", "_").replace(",", "").replace(":", "").replace("(", "")
                                .replace(")", "").replace("=", ""), log=lambda *s: None)
                break
            except Exception as e:
                log(f"  {name}: QEx failed at {tq} quads ({str(e)[-80:]})")
        if qm is None:
            continue
        Vq = qm["V"]
        Q = np.array([p for p in qm["P"] if len(p) == 4], dtype=np.int64)
        f, b, d = closest_on_tris(Vq, V, F)
        Xq = (eval_frames[:, F[f]] * b[None, :, :, None].astype(np.float32)).sum(2)
        meshes[name] = {"Q": Q, "frames": Xq, "rest": Vq, "ref": "smpl", "attach_err": float(d.max()),
                        "region": region_v[F[f, b.argmax(1)]], "nsing": int((n != 0).sum()),
                        "nsing_body": int(((n != 0) & body_v).sum()), "target_quads": tq}
        log(f"quads {name:40s} {len(Q)} quads (+{len(qm['P']) - len(Q)} other), {qm['metrics']['irregular']} "
            f"irregular, attach err {d.max():.1e}")
    meshes["E2 artist: SMPL"].update(region=region_v, nsing=int((art != 0).sum()),
                                     nsing_body=int(((art != 0) & body_v).sum()))

    # --- metrics
    Xref = {"smpl": (eval_frames, F, ~np.isin(region_v[F], list(EXCLUDE)).any(1))}
    jx = rig.wx.argmax(1)
    FXb = rig.FX[~np.isin(jx[rig.FX], [23, 24]).any(1)]                          # SMPL-X without eyeballs
    Xref["smplx"] = (Xeval, FXb, ~np.isin(jx[FXb], list(EXCLUDE)).any(1))
    diag = np.linalg.norm(np.ptp(V, 0))
    hd_idx = np.arange(0, len(eval_frames), a.hd_every)
    res = {}
    for name, mm in meshes.items():
        Q, Xm = mm["Q"], mm["frames"]
        qreg = mm["region"][Q].T
        body_q = ~np.isin(qreg, list(EXCLUDE)).any(0)
        ang_r, sj_r = quad_frame_metrics(mm["rest"][None], Q[body_q])
        dev, bad, msj = [], [], []
        worst_change = np.zeros(body_q.sum())
        fold = []
        for s0 in range(0, len(Xm), 128):          # chunks of frames keep memory bounded
            ang, sj = quad_frame_metrics(Xm[s0:s0 + 128].astype(np.float64), Q[body_q])
            dev.append(np.abs(ang - 90).mean((1, 2)))
            bad.append(((ang < 60) | (ang > 120)).mean((1, 2)))
            msj.append(sj.mean(1))
            # per-quad worst-frame change of the corner angles relative to the rest pose
            worst_change = np.maximum(worst_change, np.abs(ang - ang_r).max(2).max(0))
            fold.append((sj < 0).mean(1))
        dev, bad, msj, fold = (np.concatenate(x) for x in (dev, bad, msj, fold))
        Xr, Fr, br = Xref[mm["ref"]]
        T = quad_tris(Q, mm["rest"])
        bT = np.concatenate([body_q, body_q])
        HD = np.array([hausdorff(Xm[t].astype(np.float64), T, bT, Xr[t].astype(np.float64), Fr, br) for t in hd_idx])
        # Hausdorff only near the body quads: crop the reference to faces near them would be fairer; we report the
        # one-sided quad->surface mean too
        res[name] = {
            "quads (body)": int(body_q.sum()), "singularities": mm.get("nsing"), "singularities body": mm.get("nsing_body"),
            "angle dev rest": float(np.abs(ang_r - 90).mean()),
            "angle dev mean": float(dev.mean()), "angle dev p95 frame": float(np.percentile(dev, 95)),
            "angle dev worst frame": float(dev.max()),
            "bad corners % mean": float(100 * bad.mean()), "bad corners % worst frame": float(100 * bad.max()),
            "min SJ mean": float(msj.mean()), "min SJ worst frame": float(msj.min()),
            "folded quads % median frame": float(100 * np.median(fold)),
            "folded quads % p95 frame": float(100 * np.percentile(fold, 95)),
            "corner change p95 (deg)": float(np.percentile(worst_change, 95)),
            "Hausdorff mean %diag": float(100 * HD[:, 1].mean() / diag),
            "Hausdorff max %diag (worst frame)": float(100 * HD[:, 0].max() / diag),
            "mean edge (mm)": float(1000 * np.linalg.norm(mm["rest"][Q[body_q]] - mm["rest"][np.roll(Q[body_q], -1, 1)],
                                                          axis=2).mean()),
        }
        r = res[name]
        log(f"{name:42s} sing {str(r['singularities']):>4s}/{str(r['singularities body']):>4s}  "
            f"angle dev rest {r['angle dev rest']:5.2f} mean {r['angle dev mean']:5.2f} p95 {r['angle dev p95 frame']:5.2f}  "
            f"bad% {r['bad corners % mean']:5.2f}  minSJ {r['min SJ mean']:.3f}  fold% med {r['folded quads % median frame']:.2f} p95 {r['folded quads % p95 frame']:.2f}  "
            f"chg95 {r['corner change p95 (deg)']:5.1f}  HD mean {r['Hausdorff mean %diag']:.3f} max {r['Hausdorff max %diag (worst frame)']:.2f}  "
            f"edge {r['mean edge (mm)']:.1f}mm")
    json.dump({"setup": {"feature subjects": FEAT_SUBJ, "eval subjects": EVAL_SUBJ, "stride": a.stride, "eval stride": a.eval_stride,
                         "eval frames": len(eval_frames), "hausdorff frames": len(hd_idx)}, "results": res},
              open(OUT / "deform_eval.json", "w"), indent=1)
    np.savez(OUT / "sets.npz", u=u, q=q, sw=sw, **{k: v[0] for k, v in sets.items()})
    log(f"wrote {OUT / 'deform_eval.json'}")
    save_view_cache(meshes, res, V, F, eval_frames[::a.view_every], u, sets, a.view_every)
    log(f"wrote {VIEW_CACHE} (open it with --view-only)")
    if a.view:
        view(*load_view_cache())


def smpl_rest(rig, reg):
    """SMPL male template moved into the SMPL-X frame by the similarity that best maps it onto its registered points
    (the registration fitted scale/rotation/translation; without this the embedding offsets carry a ~15 cm shift that
    posing turns into fake stretch). Residual offsets are the real body-shape difference (median ~2 cm)."""
    V = reg["V"].astype(np.float64)
    C = _bary_point(rig, reg)
    A0, B0 = V - V.mean(0), C - C.mean(0)
    U, S, Wt = np.linalg.svd(A0.T @ B0)
    D_ = np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))])
    R = (U @ D_ @ Wt).T
    s = (S * np.diag(D_)).sum() / (A0 ** 2).sum()
    return s * A0 @ R.T + C.mean(0)


def _bary_point(rig, r):
    Fx = rig.FX[r["face"]]
    return (rig.X0[Fx] * r["bary"][..., None]).sum(1)


def save_view_cache(meshes, res, V, F, eval_frames, u, sets, every):
    """Quad meshes with a subsample of their posed frames (float16 offsets would be smaller; float32 is simple)."""
    names = list(meshes)
    d = {"names": np.array(names), "V": V, "F": F, "u": u, "every": every, "res": json.dumps(res),
         "set_names": np.array(list(sets)), "frames_ref": eval_frames}
    for i, k in enumerate(names):
        d[f"Q{i}"] = meshes[k]["Q"]
        d[f"rest{i}"] = meshes[k]["rest"]
        d[f"X{i}"] = meshes[k]["frames"][::every].astype(np.float32)
    for i, k in enumerate(sets):
        d[f"S{i}"] = sets[k][0]
    np.savez(VIEW_CACHE, **d)


def load_view_cache():
    d = np.load(VIEW_CACHE)
    names = [str(n) for n in d["names"]]
    meshes = {k: {"Q": d[f"Q{i}"], "rest": d[f"rest{i}"], "frames": d[f"X{i}"]} for i, k in enumerate(names)}
    sets = {str(k): (d[f"S{i}"], None) for i, k in enumerate(d["set_names"])}
    return meshes, json.loads(str(d["res"])), d["V"], d["F"], d["frames_ref"], d["u"], sets


def view(meshes, res, V, F, eval_frames, u, sets):
    import polyscope as ps
    import polyscope.imgui as psim
    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    names = list(meshes)
    st = {"i": 0, "t": 0}
    base = ps.register_surface_mesh("SMPL (rest) + g_max log-scale u", V + [0, 0, -1.0], F, enabled=False)
    base.add_scalar_quantity("u (g_max conformal log scale)", u, cmap="coolwarm", enabled=True)

    def show():
        mm = meshes[names[st["i"]]]
        Xt = mm["frames"][st["t"]]
        Q = mm["Q"]
        ang, sj = quad_frame_metrics(Xt[None].astype(np.float64), Q)
        qm = ps.register_surface_mesh("quad mesh (posed)", Xt, Q, edge_width=1.0)
        qm.add_scalar_quantity("max |corner angle - 90| (deg)", np.abs(ang[0] - 90).max(1), defined_on="faces",
                               cmap="reds", vminmax=(0, 45), enabled=True)
        qm.add_scalar_quantity("min scaled Jacobian", sj[0], defined_on="faces", cmap="viridis", vminmax=(0, 1))
        qr = ps.register_surface_mesh("quad mesh (rest)", mm["rest"] + [1.3, 0, 0], Q, edge_width=1.0)
        qr.set_color((0.85, 0.85, 0.85))
        key = names[st["i"]]
        for nm in [k for k in ps_names if ps.has_point_cloud(k)]:
            ps.remove_point_cloud(nm)
        ps_names.clear()
        if key in sets_by_mesh:
            n = sets_by_mesh[key]
            for lab, m, col in (("valence 3", n > 0, (0.9, 0.1, 0.1)), ("valence 5", n < 0, (0.1, 0.3, 0.95))):
                pc = ps.register_point_cloud(f"rest: {lab}", V[m] + [1.3, 0, 0], color=col)
                pc.set_radius(0.004, relative=False)
                ps_names.append(f"rest: {lab}")

    ps_names = []
    sets_by_mesh = {k: v[0] for k, v in sets.items()}
    sets_by_mesh["E2 artist: SMPL"] = sets["artist (oracle), TC"][0]
    show()

    def ui():
        if psim.BeginCombo("quad mesh", names[st["i"]]):
            for i, nm in enumerate(names):
                if _selected(psim.Selectable(nm, i == st["i"])):
                    st["i"] = i
                    show()
            psim.EndCombo()
        ch, st["t"] = psim.SliderInt("frame (held-out subject)", st["t"], v_min=0, v_max=len(eval_frames) - 1)
        if ch:
            show()
        r = res[names[st["i"]]]
        for k in ("singularities", "angle dev mean", "bad corners % mean", "min SJ mean", "Hausdorff mean %diag"):
            psim.TextUnformatted(f"{k}: {r[k]}")

    ps.set_user_callback(ui)
    ps.show()


def _selected(r):
    """imgui Selectable returns a bool in some polyscope versions and (clicked, state) in others."""
    return r[0] if isinstance(r, tuple) else bool(r)


if __name__ == "__main__":
    main()
