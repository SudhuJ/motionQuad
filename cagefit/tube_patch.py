"""Controlled-patch experiment: does motion choose where forced poles go on an elbow-like tube?

CLAIMS TESTED
  C1 existence     fixed budget/pole set: pole placement changes skinned+subdivided deformation error beyond noise
  C2 specificity   layout selected on flexion beats layout selected on twist on held-out flexion, and vice versa
  C3 beyond static the motion-selected layout beats layouts selected by static criteria on its own regime
  C4 attribution   share of between-candidate variance due to pole POSITION vs local connectivity PATTERN

GEOMETRY (10 random instances, metres)
  tube along z, s in [0, L]; cross-section (r(s) cos t, e r(s) sin t); r tapers r1 -> r2 (smoothstep)
  r1 ~ U(4.5, 5.5) cm, r2 ~ U(3.4, 4.2) cm, L ~ U(26, 34) cm, joint sj = L (0.5 + U(-.075, .075)), e ~ U(0.8, 1)
  open tube: boundary loops have n edges at s = 0 (upper arm) and n - 4 at s = L (forearm): poles are FORCED
  (annulus, chi = 0 -> balanced valence 3 / 5), only their placement is free

LAYOUTS (built in the (s, t) domain; boundary loops fixed; interior relaxed by Laplacian smoothing on the cylinder)
  budgets: (n, rows) = (10, 14), (12, 20), (16, 28)  -> ~110 / ~210 / ~400 quads
  two reduction units (each: 3 edges -> 1 edge), three local patterns of the same unit:
     A  : 4 quads, interior valence-3 pair, valence-5 pair on the upper loop (standard 3-to-1)
     C  : 3 quads, one interior valence-3, valence-3 on the lower loop, valence-5 on both loops
     Cm : mirror of C
  factors: axial position of the units {-9,-6,-3,0,3,6,9} cm from the joint; orientation {inner/outer of the bend,
  sides (neutral axis)}; stagger {both units same row, second unit 2 rows distal}; pattern {A, C, Cm} -> 84 / budget
  NOTE: unit position also moves where the n vs n-4 column density sits, so the quad count varies with axial position
  (reported). C2 (reversal) is immune to this: both regimes see the same candidates.

RIG (shared, layout-independent; 4 bones)
  upper arm (identity); forearm twist bones fa0/fa1/fa2 = Flex(alpha) o Twist(phi * {0, .5, 1}) about the tube axis
  weights at material s: h = smoothstep across the joint (width w in {4, 7, 10} cm); forearm split by hat functions
  of u = (s - sj)/(L - sj) at nodes {0, .5, 1}. Flex = rotation about x through the joint centre.

REFERENCE DEFORMATIONS (material map (s, t) -> R^3)
  ideal (primary): forearm cross-sections twisted linearly in u by phi; centreline bent by a quadratic-Bezier fillet
    of length b = 2.5 r(sj) through the joint centre, cross-sections kept perpendicular to its tangent; outside the
    fillet exactly Flex(alpha). Not LBS -> the cage cannot copy the rig.
  dense-LBS (secondary): the same rig applied to the continuous surface -> only cage-sampling error.
  poses: flexion alpha in 0..120 deg (25), twist phi in -90..90 deg (25), combined 4 x 4 (test only)
  splits: interleaved (even train / odd test) and extrapolation (train alpha <= 90 / |phi| <= 60, test beyond)

CAGE AND METRIC
  rest cage: weighted least squares so the 2-level Catmull-Clark surface matches the rest tube at its own material
  samples (material coords of subdivided points = subdivision of the layout's (s, t) cylinder embedding)
  PROTOCOL CHANGE after G0 (2026-12-01): for R1 the primary reference is dense-LBS (cage-sampling error). Against the
  ideal reference the rig's own gap (~5.6 mm, identical for every layout) swamps everything (see G0a).
  error: area-weighted RMS of |surface point - reference position of the SAME material point| (whole patch, primary);
  also fillet zone, forearm zone, p95, max, normal deviation (deg), min scaled Jacobian of the posed cage
  rest admission (fixed in advance): rest RMS <= 2 x median of the geometry/budget, min rest scaled Jacobian > 0.1

RIG CONDITIONS
  R1 shared weights (primary)   analytic weights sampled at cage vertices' material s
  R2 fitted weights             per layout, least squares on the regime's training poses (sum-to-one penalty, ridge
                                to R1); width 7 cm, ideal reference only
  R3 fitted positions           per pose, no rig: representational capacity

DECISION RULES (fixed before running)
  noise floor  per candidate: sd over geometry instances of error / median-candidate error of that instance; averaged
  C1  (median - best) of instance-mean normalised error > 3 x noise floor, in >= 1 regime/budget
  C2  per instance: L_flex = argmin train flex, L_twist = argmin train twist; reversal if both diagonal margins
      >= 5% and > 2 noise sd; passes if it holds in >= 8/10 instances for >= 2 of 3 widths
  C3  L_regime beats every static pick (min rest RMS, min log-scale spread of cage quads [H-spread proxy: there is no
      field stage here], max rest scaled Jacobian, naive: joint row / sides / A / no stagger) by the same margins
  C4  position (offset x orientation x stagger) vs pattern variance share; > 50% position keeps the singularity framing
GATES
  G0  (a) adding loops in the fillet must lower flexion error; (b) circular tube + pure twist: rotating the layout must
      not change the error (symmetry/bug check); (c) noise floor
  G1  pilot: 1 geometry, budget (12, 20), 10 candidates (pattern A, same row), R1, width 7 cm

    uv run tube_patch.py g0 | pilot | full [--workers 6]
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from common import OUT
from subdiv import catmull_clark

D = OUT / "tube_patch"
DEG = np.pi / 180
OFFSETS = [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09]
ORIENT = {"inner_outer": (-90 * DEG, 90 * DEG), "sides": (0.0, 180 * DEG)}   # flexion moves the forearm to -y
PATTERNS = ["A", "C", "Cm"]
BUDGETS = [(10, 14), (12, 20), (16, 28)]
WIDTHS = [0.04, 0.07, 0.10]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------------------------------------------------------------- geometry, rig, references
class Tube:
    def __init__(self, r1, r2, L, sj, e):
        self.r1, self.r2, self.L, self.sj, self.e = r1, r2, L, sj, e
        self.b = 2.5 * self.r(sj)
        self.J = np.array([0, 0, sj])

    @staticmethod
    def random(rng):
        L = rng.uniform(0.26, 0.34)
        return Tube(rng.uniform(0.045, 0.055), rng.uniform(0.034, 0.042), L, L * (0.5 + rng.uniform(-0.075, 0.075)),
                    rng.uniform(0.8, 1.0))

    def r(self, s):
        return self.r1 + (self.r2 - self.r1) * smooth(np.asarray(s) / self.L)

    def offset(self, s, t):
        r = self.r(s)
        return np.stack([r * np.cos(t), self.e * r * np.sin(t), np.zeros_like(s)], -1)

    def rest(self, s, t):
        return self.offset(s, t) + np.stack([0 * s, 0 * s, s], -1)

    def u(self, s):
        return np.clip((s - self.sj) / (self.L - self.sj), 0, 1)

    def weights(self, s, w):
        h = smooth((s - self.sj + w / 2) / w)
        u = self.u(s)
        g0, g2 = np.clip(1 - 2 * u, 0, 1), np.clip(2 * u - 1, 0, 1)
        g1 = 1 - g0 - g2
        return np.stack([1 - h, h * g0, h * g1, h * g2], -1)

    def bones(self, a, phi):
        """(4, 3, 4) affine bone transforms"""
        out = np.zeros((4, 3, 4))
        out[0, :, :3] = np.eye(3)
        for k, nu in enumerate((0.0, 0.5, 1.0)):
            R = Rx(a) @ Rz(phi * nu)
            out[k + 1, :, :3] = R
            out[k + 1, :, 3] = self.J - Rx(a) @ self.J
        return out

    def ideal(self, s, t, a, phi):
        o = self.offset(s, t)
        ang = phi * self.u(s)
        c, sn = np.cos(ang), np.sin(ang)
        o = np.stack([c * o[:, 0] - sn * o[:, 1], sn * o[:, 0] + c * o[:, 1], o[:, 2]], -1)
        s0, s1 = self.sj - self.b / 2, self.sj + self.b / 2
        P0, P1 = np.array([0, 0, s0]), self.J
        P2 = self.J + Rx(a) @ np.array([0, 0, self.b / 2])
        X = np.zeros((len(s), 3))
        lo, hi = s <= s0, s >= s1
        mid = ~lo & ~hi
        X[lo] = o[lo] + np.stack([0 * s[lo], 0 * s[lo], s[lo]], -1)
        X[hi] = (np.stack([0 * s[hi], 0 * s[hi], s[hi]], -1) - self.J + o[hi]) @ Rx(a).T + self.J
        tt = (s[mid] - s0) / self.b
        c_ = ((1 - tt) ** 2)[:, None] * P0 + (2 * (1 - tt) * tt)[:, None] * P1 + (tt ** 2)[:, None] * P2
        d = 2 * (1 - tt)[:, None] * (P1 - P0) + 2 * tt[:, None] * (P2 - P1)
        beta = np.arctan2(-d[:, 1], d[:, 2])
        cb, sb = np.cos(beta), np.sin(beta)
        om = o[mid]
        X[mid] = c_ + np.stack([om[:, 0], cb * om[:, 1] - sb * om[:, 2], sb * om[:, 1] + cb * om[:, 2]], -1)
        return X

    def dense_lbs(self, s, t, a, phi, w):
        X0 = self.rest(s, t)
        A = self.bones(a, phi)
        W = self.weights(s, w)
        Y = np.einsum("bij,nj->nbi", A[:, :, :3], X0) + A[:, :, 3][None]
        return (W[..., None] * Y).sum(1)


def poses():
    fa = np.linspace(0, 120, 25) * DEG
    tw = np.linspace(-90, 90, 25) * DEG
    P = {"flex": [(a, 0.0) for a in fa], "twist": [(0.0, p) for p in tw],
         "comb": [(a * DEG, p * DEG) for a in (30, 60, 90, 120) for p in (-60, -30, 30, 60)]}
    idx = np.arange(25)
    split = {"flex": {"train": idx % 2 == 0, "test": idx % 2 == 1, "xtrain": fa <= 90 * DEG + 1e-9,
                      "xtest": fa > 90 * DEG + 1e-9},
             "twist": {"train": idx % 2 == 0, "test": idx % 2 == 1, "xtrain": np.abs(tw) <= 60 * DEG + 1e-9,
                       "xtest": np.abs(tw) > 60 * DEG + 1e-9}}
    return P, split


# ---------------------------------------------------------------- layouts
def build_layout(n, rows, tube, units, theta0=0.0, extra_loops=None):
    """units: list of (row, target angle, pattern). Returns dict(S, faces, st (nv,2), nquads, irregular)."""
    L = tube.L
    if extra_loops is None:
        svals = np.linspace(0, L, rows + 1)
    else:
        svals = np.sort(np.concatenate([np.linspace(0, L, rows + 1), extra_loops]))
    st = [(0.0, theta0 + 2 * np.pi * k / n) for k in range(n)]
    loop = list(range(n))
    faces = []
    by_row = {}
    for r_, ang, pat in units:
        by_row.setdefault(r_, []).append((ang, pat))
    for i in range(len(svals) - 1):
        m = len(loop)
        th = np.array([st[v][1] for v in loop])
        starts = {}
        expand = {}                                                              # 'E': 1 edge -> 3 edges
        for ang, pat in by_row.get(i, []):
            ec = np.angle(np.exp(1j * th) + np.exp(1j * np.roll(th, -1)))      # edge centre angles
            j = int(np.argmin(np.abs(np.angle(np.exp(1j * (ec - ang))))))       # centre edge of the unit
            if pat == "E":
                expand[j] = pat
            else:
                starts[(j - 1) % m] = pat
        skip = set()
        for j in starts:
            skip |= {(j + 1) % m, (j + 2) % m}
        if len(skip) != 2 * len(starts):
            raise ValueError("overlapping units")
        s0, s1 = svals[i], svals[i + 1]
        top = {}
        for k in range(m):
            if k not in skip:
                top[k] = len(st)
                st.append((s1, st[loop[k]][1]))
        extra = {}
        covered = set()
        for j in expand:
            if j in skip or (j + 1) % m in skip or any(j in (x, (x + 1) % m, (x + 2) % m) for x in starts):
                raise ValueError("overlapping units")
            covered.add(j)
            v0, v1 = loop[j], loop[(j + 1) % m]
            tv = np.unwrap([st[v0][1], st[v1][1]])
            sm = 0.5 * (s0 + s1)
            x1, x2, p, q = len(st), len(st) + 1, len(st) + 2, len(st) + 3
            st += [(s1, tv[0] + (tv[1] - tv[0]) / 3), (s1, tv[0] + 2 * (tv[1] - tv[0]) / 3),
                   (sm, tv[0] + (tv[1] - tv[0]) / 3), (sm, tv[0] + 2 * (tv[1] - tv[0]) / 3)]
            u0, u3 = top[j], top[(j + 1) % m]
            faces += [[v0, p, x1, u0], [p, q, x2, x1], [q, v1, u3, x2], [v0, v1, q, p]]
            extra[j] = [x1, x2]
        for j, pat in starts.items():
            covered |= {j, (j + 1) % m, (j + 2) % m}
            v = [loop[(j + q) % m] for q in range(4)]
            u0, u1 = top[j], top[(j + 3) % m]
            tv = [st[x][1] for x in v]
            tv = np.unwrap(tv)
            sm = 0.5 * (s0 + s1)
            if pat == "A":
                p, q = len(st), len(st) + 1
                st += [(sm, tv[1]), (sm, tv[2])]
                faces += [[v[0], v[1], p, u0], [v[1], v[2], q, p], [v[2], v[3], u1, q], [p, q, u1, u0]]
            elif pat == "C":
                c = len(st)
                st.append((sm, tv[2]))
                faces += [[v[0], v[1], c, u0], [v[1], v[2], v[3], c], [c, v[3], u1, u0]]
            elif pat == "Cm":
                c = len(st)
                st.append((sm, tv[1]))
                faces += [[v[0], v[1], v[2], c], [v[2], v[3], u1, c], [v[0], c, u1, u0]]
        for j in range(m):
            if j in covered:
                continue
            faces.append([loop[j], loop[(j + 1) % m], top[(j + 1) % m], top[j]])
        loop = [x for k in range(m) if k not in skip for x in [top[k]] + extra.get(k, [])]
    st = np.array(st)
    nv = len(st)
    # relax interior vertices on the cylinder (boundary loops fixed)
    fixed = (st[:, 0] <= 1e-12) | (st[:, 0] >= L - 1e-12)
    nb = [set() for _ in range(nv)]
    for f in faces:
        for a in range(len(f)):
            nb[f[a]].update((f[a - 1], f[(a + 1) % len(f)]))
    rows_, cols_ = [], []
    for i, s_ in enumerate(nb):
        rows_ += [i] * len(s_)
        cols_ += list(s_)
    Adj = sp.csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(nv, nv))
    Avg = sp.diags(1 / np.asarray(Adj.sum(1)).ravel()) @ Adj
    rbar = tube.r(tube.sj)
    E = np.c_[rbar * np.cos(st[:, 1]), rbar * np.sin(st[:, 1]), st[:, 0]]
    for _ in range(300):
        En = Avg @ E
        E[~fixed] = En[~fixed]
        ang = np.arctan2(E[:, 1], E[:, 0])
        E[:, 0], E[:, 1] = rbar * np.cos(ang), rbar * np.sin(ang)
    st = np.c_[E[:, 2], np.arctan2(E[:, 1], E[:, 0])]
    val = np.asarray(Adj.sum(1)).ravel()
    S, F2 = catmull_clark(nv, faces, levels=2)
    Es = S @ E
    s_s, t_s = Es[:, 2], np.arctan2(Es[:, 1], Es[:, 0])
    # area weights of subdivided samples (in the cylinder embedding)
    Ep = np.c_[rbar * np.cos(t_s), rbar * np.sin(t_s), s_s]
    q = Ep[F2]
    ar = 0.5 * (np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0]), axis=1)
                + np.linalg.norm(np.cross(q[:, 3] - q[:, 2], q[:, 1] - q[:, 2]), axis=1))
    aw = np.bincount(F2.ravel(), np.repeat(ar / 4, 4), minlength=S.shape[0])
    interior = ~fixed
    irr = int(((val != 4) & interior).sum() + ((val != 3) & fixed).sum())
    return {"S": S, "F2": F2, "faces": faces, "st": st, "nquads": len(faces), "s": s_s, "t": t_s,
            "aw": aw / aw.sum(), "irregular": irr, "valence": val, "fixed": fixed}


def candidates(n, rows, tube):
    out = []
    dz = tube.L / rows
    for off in OFFSETS:
        r0 = int(np.clip(np.floor((tube.sj + off) / dz), 1, rows - 4))
        for on, (a1, a2) in ORIENT.items():
            for stg in (0, 2):
                for pat in PATTERNS:
                    units = [(r0, a1, pat), (r0 + stg, a2, pat)]
                    out.append({"offset": off, "orient": on, "stagger": stg, "pattern": pat, "units": units,
                                "theta0": a1 - np.pi / n})
    return out


# ---------------------------------------------------------------- per-layout evaluation
def cage_quality(P, faces):
    worst = 1.0
    for f in faces:
        Q = P[f]
        nrm = np.cross(Q[2] - Q[0], Q[3] - Q[1])
        nrm /= np.linalg.norm(nrm) + 1e-30
        for k in range(4):
            e1, e2 = Q[(k + 1) % 4] - Q[k], Q[k - 1] - Q[k]
            worst = min(worst, np.dot(np.cross(e1, e2), nrm) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-30))
    return worst


def log_scale_spread(P, faces):
    ar = np.array([0.5 * np.linalg.norm(np.cross(P[f[2]] - P[f[0]], P[f[3]] - P[f[1]])) for f in faces])
    return float(np.std(0.5 * np.log(ar)))


def normals(X, F2, nsamp):
    q = X[F2]
    fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    N = np.zeros((nsamp, 3))
    for k in range(4):
        np.add.at(N, F2[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-30)


class Evaluator:
    def __init__(self, tube, lay, P):
        self.tube, self.lay = tube, lay
        S, aw = lay["S"], lay["aw"]
        self.S = S
        Aw = sp.diags(aw)
        self.StA = (S.T @ Aw).tocsr()
        M = (self.StA @ S).toarray()
        M += 1e-9 * np.trace(M) / len(M) * np.eye(len(M))
        self.cho = sla.cho_factor(M)
        self.cs, self.ct = lay["st"][:, 0], lay["st"][:, 1]
        s, t = lay["s"], lay["t"]
        self.X0 = tube.rest(s, t)
        self.P0 = sla.cho_solve(self.cho, self.StA @ self.X0)
        self.rest_rms = float(np.sqrt((aw * ((S @ self.P0 - self.X0) ** 2).sum(1)).sum()))
        self.rest_sj = cage_quality(self.P0, lay["faces"])
        self.spread = log_scale_spread(self.P0, lay["faces"])
        self.zone = {"all": np.ones(len(s), bool), "fillet": np.abs(s - tube.sj) < tube.b / 2, "forearm": s > tube.sj}
        self.P = P
        self.refs = {}

    def ref(self, kind, regime, w=None):
        key = (kind, regime, w)
        if key not in self.refs:
            s, t = self.lay["s"], self.lay["t"]
            if kind == "ideal":
                self.refs[key] = np.array([self.tube.ideal(s, t, a, p) for a, p in self.P[regime]])
            else:
                self.refs[key] = np.array([self.tube.dense_lbs(s, t, a, p, w) for a, p in self.P[regime]])
        return self.refs[key]

    def cage_lbs(self, regime, W):
        out = []
        for a, p in self.P[regime]:
            A = self.tube.bones(a, p)
            Y = np.einsum("bij,nj->nbi", A[:, :, :3], self.P0) + A[:, :, 3][None]
            out.append((W[..., None] * Y).sum(1))
        return np.array(out)

    def errors(self, Pc, X, full=False):
        """Pc (T, nv, 3) cage, X (T, ns, 3) reference -> dict of per-pose metrics"""
        aw = self.lay["aw"]
        T = len(Pc)
        Y = (self.S @ Pc.transpose(1, 0, 2).reshape(len(self.P0), -1)).reshape(-1, T, 3).transpose(1, 0, 2)
        d2 = ((Y - X) ** 2).sum(2)
        res = {}
        for z, m in self.zone.items():
            res[z] = np.sqrt((d2[:, m] * aw[m]).sum(1) / aw[m].sum())
        if full:
            d = np.sqrt(d2)
            res["p95"] = np.array([np.percentile(x, 95) for x in d])
            res["max"] = d.max(1)
            nd = []
            for k in range(T):
                Ny, Nx = normals(Y[k], self.lay["F2"], len(aw)), normals(X[k], self.lay["F2"], len(aw))
                nd.append(np.sqrt((aw * np.arccos(np.clip((Ny * Nx).sum(1), -1, 1)) ** 2).sum()) / DEG)
            res["normal_deg"] = np.array(nd)
            res["min_sj"] = np.array([cage_quality(Pc[k], self.lay["faces"]) for k in range(T)])
        return res

    def r1(self, regime, w, kind="ideal", full=False):
        W = self.tube.weights(self.cs, w)
        return self.errors(self.cage_lbs(regime, W), self.ref(kind, regime, w), full)

    def r3(self, regime, kind="ideal", w=None):
        X = self.ref(kind, regime, w)
        T = len(X)
        rhs = np.stack([self.StA @ X[k] for k in range(T)], 1).reshape(len(self.P0), -1)
        Pc = sla.cho_solve(self.cho, rhs).reshape(len(self.P0), T, 3).transpose(1, 0, 2)
        return self.errors(Pc, X)

    def r2_fit(self, regime, mask, w, lam=1e-3, gam=1e2):
        n = len(self.P0)
        W0 = self.tube.weights(self.cs, w)
        X = self.ref("ideal", regime)
        StAS = self.StA @ self.S                                         # (n, n), same for x, y, z
        StAS = StAS.toarray()
        H = np.zeros((4 * n, 4 * n))
        g = np.zeros(4 * n)
        Ph = np.c_[self.P0, np.ones(n)]
        for k in np.where(mask)[0]:
            a, p = self.P[regime][k]
            A = self.tube.bones(a, p)
            Mv = np.einsum("bij,nj->nib", A, Ph)                        # (n, 3, 4): column b = A_b p_i
            rhs = self.StA @ X[k]                                        # (n, 3)
            for c in range(3):
                Bc = Mv[:, c, :]                                         # (n, 4)
                # residual_c = S diag-block(Bc) w ; H += blk(Bc)^T StAS blk(Bc)
                H += (np.einsum("ia,ij,jb->iajb", Bc, StAS, Bc)).reshape(4 * n, 4 * n)
                g += (Bc * rhs[:, c:c + 1]).ravel()
        s = np.mean(np.diag(H))
        C = np.kron(np.eye(n), np.ones((1, 4)))
        Mx = H + lam * s * np.eye(4 * n) + gam * s * C.T @ C
        r = g + lam * s * W0.ravel() + gam * s * C.T @ np.ones(n)
        return np.linalg.solve(Mx, r).reshape(n, 4)

    def r2(self, regime, W):
        return self.errors(self.cage_lbs(regime, W), self.ref("ideal", regime))


# ---------------------------------------------------------------- jobs
def eval_candidate(tube, n, rows, cand, P, split, conds):
    lay = build_layout(n, rows, tube, cand["units"], theta0=cand["theta0"])
    ev = Evaluator(tube, lay, P)
    row = {k: cand[k] for k in ("offset", "orient", "stagger", "pattern")}
    row.update(nquads=lay["nquads"], irregular=lay["irregular"], rest_rms=ev.rest_rms, rest_sj=ev.rest_sj,
               spread=ev.spread, err={})
    for reg in ("flex", "twist", "comb"):
        if "R1" in conds:
            for w in WIDTHS:
                e = ev.r1(reg, w, full=(w == 0.07))
                row["err"][f"R1|ideal|{w}|{reg}"] = {k: v.tolist() for k, v in e.items()}
                e = ev.r1(reg, w, kind="lbs")
                row["err"][f"R1|lbs|{w}|{reg}"] = {k: v.tolist() for k, v in e.items()}
        if "R3" in conds:
            row["err"][f"R3|ideal|-|{reg}"] = {k: v.tolist() for k, v in ev.r3(reg).items()}
    if "R2" in conds:
        for fit_reg in ("flex", "twist"):
            for sk in ("train", "xtrain"):
                W = ev.r2_fit(fit_reg, split[fit_reg][sk], 0.07)
                for reg in ("flex", "twist"):
                    row["err"][f"R2[{fit_reg},{sk}]|ideal|0.07|{reg}"] = {k: v.tolist() for k, v in ev.r2(reg, W).items()}
    return row


def geometry_job(args):
    gi, tube_params, budgets, cand_filter, conds = args
    tube = Tube(*tube_params)
    P, split = poses()
    out = []
    for n, rows in budgets:
        cands = candidates(n, rows, tube)
        if cand_filter is not None:
            cands = [c for c in cands if cand_filter(c)]
        for c in cands:
            try:
                r = eval_candidate(tube, n, rows, c, P, split, conds)
            except ValueError as ex:
                r = {k: c[k] for k in ("offset", "orient", "stagger", "pattern")}
                r["failed"] = str(ex)
            r.update(geom=gi, n=n, rows=rows)
            out.append(r)
        print(f"  geometry {gi} budget {n}/{rows}: {len(cands)} candidates done", flush=True)
    return out


def tubes(k=10, seed=0):
    rng = np.random.default_rng(seed)
    return [Tube.random(rng) for _ in range(k)]


def tparams(t):
    return (t.r1, t.r2, t.L, t.sj, t.e)


# ---------------------------------------------------------------- G0
def g0():
    P, split = poses()
    print("G0a  extra loops in the fillet must lower flexion error (R1, w = 7 cm, vs dense LBS), regular tube n = 12, no poles")
    print(f"{'geom':>4s} {'layout':28s} {'quads':>5s} {'flex mm':>8s} {'twist mm':>8s}")
    ok = 0
    for gi, tube in enumerate(tubes(3)):
        res = {}
        for nm, rows, extra in (("uniform 20 rows", 20, None), ("uniform 24 rows", 24, None),
                                ("20 rows + 4 loops in fillet", 20,
                                 tube.sj + tube.b * np.array([-0.3, -0.1, 0.1, 0.3]))):
            lay = build_layout(12, rows, tube, [], extra_loops=extra)
            ev = Evaluator(tube, lay, P)
            f = rms(ev.r1("flex", 0.07, kind="lbs")["all"])
            t = rms(ev.r1("twist", 0.07, kind="lbs")["all"])
            fi = rms(ev.r1("flex", 0.07)["all"])
            res[nm] = (f, t)
            print(f"{gi:4d} {nm:28s} {lay['nquads']:5d} {1e3 * f:8.3f} {1e3 * t:8.3f}   (vs ideal: flex {1e3 * fi:.3f})")
        ok += res["20 rows + 4 loops in fillet"][0] < res["uniform 20 rows"][0]
        ok2 = res["20 rows + 4 loops in fillet"][0] < res["uniform 24 rows"][0]
        print(f"     fillet loops beat uniform at the same quad count: {ok2}")
    print(f"G0a: fillet loops lower flexion sampling error (vs dense LBS) in {ok}/3 geometries\n")

    print("G0b  circular tube, pure twist: rotating the layout must not change the error")
    tube = Tube(0.05, 0.04, 0.30, 0.15, 1.0)
    for pat in ("A", "C"):
        errs = []
        for th0 in (0.0, 7 * DEG, 13 * DEG, 29 * DEG):
            units = [(9, th0 - 90 * DEG, pat), (9, th0 + 90 * DEG, pat)]
            lay = build_layout(12, 20, tube, units, theta0=th0 - 90 * DEG - np.pi / 12)
            ev = Evaluator(tube, lay, P)
            errs.append(np.sqrt((np.array(ev.r1("twist", 0.07)["all"]) ** 2).mean()))
        errs = np.array(errs)
        print(f"  pattern {pat}: twist RMS by rotation {np.round(1e3 * errs, 6)} mm; rel. spread "
              f"{(errs.max() - errs.min()) / errs.mean():.2e}")
    print()


# ---------------------------------------------------------------- analysis
def rms(x):
    return float(np.sqrt((np.asarray(x) ** 2).mean()))


def sel_err(row, key, mask):
    return rms(np.asarray(row["err"][key]["all"])[mask])


def analyse(rows, out_lines):
    P, split = poses()
    pr = lambda s="": (print(s), out_lines.append(s))
    ok = [r for r in rows if "failed" not in r]
    pr(f"candidates evaluated: {len(ok)}; construction failures: {len(rows) - len(ok)}")
    geoms = sorted({r["geom"] for r in ok})
    verdict = {}
    for n, nr in BUDGETS:
        B = [r for r in ok if r["n"] == n]
        if not B:
            continue
        # rest admission
        adm = []
        for g in geoms:
            G = [r for r in B if r["geom"] == g]
            med = np.median([r["rest_rms"] for r in G])
            adm += [r for r in G if r["rest_rms"] <= 2 * med and r["rest_sj"] > 0.1]
        rej = len(B) - len(adm)
        q = sorted({r["nquads"] for r in B})
        pr(f"\n=== budget n={n}->{n - 4}, {nr} rows: quads {q[0]}..{q[-1]}; rest-admission rejects {rej}/{len(B)} "
           f"(rest RMS median {1e3 * np.median([r['rest_rms'] for r in B]):.3f} mm)")
        cid = lambda r: (r["offset"], r["orient"], r["stagger"], r["pattern"])
        ids = sorted({cid(r) for r in adm})
        conds = [f"R1|lbs|{w}" for w in WIDTHS] + [f"R1|ideal|{w}" for w in WIDTHS] + ["R3|ideal|-"]
        has_r2 = any(k.startswith("R2") for k in adm[0]["err"])
        if has_r2:
            conds += ["R2|ideal|0.07"]
        for cond in conds:
            for sk_train, sk_test in (("train", "test"), ("xtrain", "xtest")):
                if cond.startswith("R3") and sk_train == "xtrain":
                    continue
                # error table E[g][cid][regime] on train/test
                E = {}
                for r in adm:
                    for reg in ("flex", "twist"):
                        for part, sk in (("tr", sk_train), ("te", sk_test)):
                            if cond.startswith("R2"):
                                key = f"R2[{reg},{sk_train}]|ideal|0.07|{reg}" if part == "tr" else None
                            else:
                                key = f"{cond}|{reg}"
                            if part == "tr":
                                E[(r["geom"], cid(r), reg, part)] = sel_err(r, key, split[reg][sk])
                            else:
                                if cond.startswith("R2"):                # weights refitted on the TESTED regime
                                    for fr in ("flex", "twist"):
                                        E[(r["geom"], cid(r), reg, "te", fr)] = sel_err(
                                            r, f"R2[{reg},{sk_train}]|ideal|0.07|{reg}", split[reg][sk])
                                else:
                                    E[(r["geom"], cid(r), reg, "te")] = sel_err(r, key, split[reg][sk])
                te = (lambda g, c, reg, fr: E.get((g, c, reg, "te", fr))) if cond.startswith("R2") else \
                    (lambda g, c, reg, fr: E.get((g, c, reg, "te")))
                gs = [g for g in geoms if all((g, c, "flex", "tr") in E for c in ids)]
                if not gs:
                    continue
                res = {}
                # noise floor + C1 on test errors (selection-free), normalised per geometry by median candidate
                for reg in ("flex", "twist"):
                    Z = np.array([[te(g, c, reg, reg) for c in ids] for g in gs])
                    Zn = Z / np.median(Z, 1, keepdims=True)
                    noise = float(np.mean(np.std(Zn, 0)))
                    m = Zn.mean(0)
                    spread = float(np.median(m) - m.min())
                    best = ids[int(np.argmin(m))]
                    worst = ids[int(np.argmax(m))]
                    # C4 variance decomposition on instance-mean normalised errors
                    pos = {}
                    pat = {}
                    for c, v in zip(ids, m):
                        pos.setdefault(c[:3], []).append(v)
                        pat.setdefault(c[3], []).append(v)
                    tot = np.var(m) * len(m)
                    ss_pos = sum(len(v) * (np.mean(v) - m.mean()) ** 2 for v in pos.values())
                    ss_pat = sum(len(v) * (np.mean(v) - m.mean()) ** 2 for v in pat.values())
                    res[reg] = dict(noise=noise, spread=spread, best=best, worst=worst, maxratio=float(m.max()),
                                    pos_share=float(ss_pos / tot), pat_share=float(ss_pat / tot),
                                    abs_med=float(np.median(Z)))
                # C2 + C3 per geometry
                rev = 0
                c3 = {"flex": 0, "twist": 0}
                diag = []
                same = 0
                for g in gs:
                    Lf = min(ids, key=lambda c: E[(g, c, "flex", "tr")])
                    Lt = min(ids, key=lambda c: E[(g, c, "twist", "tr")])
                    same += Lf == Lt
                    ff, tf = te(g, Lf, "flex", "flex"), te(g, Lt, "flex", "twist")
                    tt, ft = te(g, Lt, "twist", "twist"), te(g, Lf, "twist", "flex")
                    mf, mt = (tf - ff) / tf, (ft - tt) / ft
                    diag.append((mf, mt))
                    thr = lambda reg: max(0.05, 2 * res[reg]["noise"])
                    rev += (mf >= thr("flex")) and (mt >= thr("twist"))
                    # C3: static picks (selection-free; use regime's own test)
                    G = {cid(r): r for r in adm if r["geom"] == g}
                    statics = [min(ids, key=lambda c: G[c]["rest_rms"]), min(ids, key=lambda c: G[c]["spread"]),
                               max(ids, key=lambda c: G[c]["rest_sj"])]
                    naive = [c for c in ids if c[0] == 0.0 and c[1] == "sides" and c[2] == 0 and c[3] == "A"]
                    statics += naive
                    for reg, Lr in (("flex", Lf), ("twist", Lt)):
                        mine = te(g, Lr, reg, reg)
                        beats = all((te(g, s_, reg, reg) - mine) / te(g, s_, reg, reg) >= thr(reg)
                                    for s_ in statics if s_ != Lr) and Lr not in statics
                        c3[reg] += beats
                diag = np.array(diag)
                tag = f"{cond:16s} {sk_train:6s}"
                verdict[(n, cond, sk_train)] = dict(res=res, reversal=rev, ngeom=len(gs), same=same, c3=c3,
                                                    margin_med=np.median(diag, 0).tolist())
                for reg in ("flex", "twist"):
                    r_ = res[reg]
                    pr(f"{tag} {reg:5s}: median err {1e3 * r_['abs_med']:7.3f} mm | C1 spread {r_['spread']:.3f} "
                       f"(worst x{r_['maxratio']:.2f}) vs noise {r_['noise']:.3f} -> "
                       f"{'PASS' if r_['spread'] > 3 * r_['noise'] else 'fail'} | C4 position {r_['pos_share']:.2f} "
                       f"pattern {r_['pat_share']:.2f} | best {r_['best']}")
                pr(f"{tag} C2 reversal in {rev}/{len(gs)} geometries (same winner in {same}); median margins "
                   f"flex {100 * np.median(diag[:, 0]):+.1f}% twist {100 * np.median(diag[:, 1]):+.1f}% | "
                   f"C3 beats all static picks: flex {c3['flex']}/{len(gs)}, twist {c3['twist']}/{len(gs)}")
    return verdict


def analyse_added(rows, out_lines):
    """Motion-added error = RMS over poses minus the layout's rest error (absolute mm; noise = sd over geometries of a
    candidate's deviation from the geometry median). Also: correlation of total error with quad count."""
    P, split = poses()
    pr = lambda s="": (print(s), out_lines.append(s))
    ok = [r for r in rows if "failed" not in r]
    geoms = sorted({r["geom"] for r in ok})
    cid = lambda r: (r["offset"], r["orient"], r["stagger"], r["pattern"])
    pr("\n######## motion-added error (posed RMS - rest RMS), mm ########")
    for n, nr in BUDGETS:
        B = [r for r in ok if r["n"] == n]
        if not B:
            continue
        adm = []
        for g in geoms:
            G = [r for r in B if r["geom"] == g]
            med = np.median([r["rest_rms"] for r in G])
            adm += [r for r in G if r["rest_rms"] <= 2 * med and r["rest_sj"] > 0.1]
        ids = sorted({cid(r) for r in adm})
        gs = [g for g in geoms if len([r for r in adm if r["geom"] == g]) == len(ids)]
        G = {(r["geom"], cid(r)): r for r in adm}
        pr(f"\n=== budget n={n}->{n - 4}, {nr} rows ({len(gs)} geometries with all {len(ids)} candidates admitted)")
        nq = np.array([[G[(g, c)]["nquads"] for c in ids] for g in gs])
        rest = np.array([[G[(g, c)]["rest_rms"] for c in ids] for g in gs])
        conds = [("R1|lbs|0.07", lambda reg, fr: f"R1|lbs|0.07|{reg}"),
                 ("R1|ideal|0.07", lambda reg, fr: f"R1|ideal|0.07|{reg}")]
        if any(k.startswith("R2") for k in adm[0]["err"]):
            conds.append(("R2|ideal|0.07", lambda reg, fr: f"R2[{reg},train]|ideal|0.07|{reg}"))
        for name, key in conds:
            M = {}
            for reg in ("flex", "twist"):
                for fr in ("flex", "twist"):
                    for part in ("train", "test"):
                        M[(reg, fr, part)] = np.array([[rms(np.asarray(G[(g, c)]["err"][key(reg, fr)]["all"])
                                                            [split[reg][part]]) for c in ids] for g in gs]) - rest
            for reg in ("flex", "twist"):
                A = M[(reg, reg, "test")]
                dev = A - np.median(A, 1, keepdims=True)
                noise = float(np.mean(np.std(dev, 0)))
                m = dev.mean(0)
                tot = M[(reg, reg, "test")] + rest
                cq = np.corrcoef(tot.ravel(), nq.ravel())[0, 1]
                cr = np.corrcoef(A.ravel(), rest.ravel())[0, 1]
                pr(f"{name:14s} {reg:5s}: added median {1e3 * np.median(A):6.3f} mm (rest {1e3 * np.median(rest):.3f}); "
                   f"spread median-best {1e3 * (np.median(m) - m.min()):.3f} mm, noise {1e3 * noise:.3f} mm -> "
                   f"{'PASS' if np.median(m) - m.min() > 3 * noise else 'fail'}; best {ids[int(np.argmin(m))]}, "
                   f"worst {ids[int(np.argmax(m))]}; corr(total, quads) {cq:+.2f}, corr(added, rest) {cr:+.2f}")
            rev = same = 0
            mg = []
            for gi, g in enumerate(gs):
                Lf = int(np.argmin(M[("flex", "flex", "train")][gi]))
                Lt = int(np.argmin(M[("twist", "twist", "train")][gi]))
                same += Lf == Lt
                ff, tf = M[("flex", "flex", "test")][gi, Lf], M[("flex", "twist", "test")][gi, Lt]
                tt, ft = M[("twist", "twist", "test")][gi, Lt], M[("twist", "flex", "test")][gi, Lf]
                mg.append((tf - ff, ft - tt))
                nf = np.mean(np.std(M[("flex", "flex", "test")] - np.median(M[("flex", "flex", "test")], 1,
                                                                                keepdims=True), 0))
                nt = np.mean(np.std(M[("twist", "twist", "test")] - np.median(M[("twist", "twist", "test")], 1,
                                                                                   keepdims=True), 0))
                rev += (tf - ff > 2 * nf) and (ft - tt > 2 * nt)
            mg = np.array(mg)
            pr(f"{name:14s} C2 (added): reversal in {rev}/{len(gs)} geometries (same winner {same}); median margins "
               f"flex {1e3 * np.median(mg[:, 0]):+.3f} mm, twist {1e3 * np.median(mg[:, 1]):+.3f} mm")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["g0", "pilot", "full", "analyse"])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    if a.stage == "g0":
        g0()
        return
    if a.stage == "pilot":
        t0 = time.time()
        tube = tubes(1)[0]
        P, split = poses()
        print(f"pilot geometry: r1 {tube.r1 * 100:.2f} r2 {tube.r2 * 100:.2f} L {tube.L * 100:.1f} sj {tube.sj * 100:.1f} cm, "
              f"e {tube.e:.2f}, fillet {tube.b * 100:.1f} cm")
        cs = [c for c in candidates(12, 20, tube) if c["pattern"] == "A" and c["stagger"] == 0
              and c["offset"] in (-0.06, -0.03, 0.0, 0.03, 0.06)]
        print(f"{'offset cm':>9s} {'orient':12s} {'quads':>5s} {'irr':>3s} {'rest mm':>7s} {'restSJ':>6s} "
              f"{'flex tr':>7s} {'flex te':>7s} {'twist tr':>8s} {'twist te':>8s}  (R1, w 7 cm, vs dense LBS, mm)")
        for c in cs:
            lay = build_layout(12, 20, tube, c["units"], theta0=c["theta0"])
            ev = Evaluator(tube, lay, P)
            e = {reg: np.array(ev.r1(reg, 0.07, kind="lbs")["all"]) for reg in ("flex", "twist")}
            v = [1e3 * rms(e[reg][split[reg][k]]) for reg in ("flex", "twist") for k in ("train", "test")]
            print(f"{100 * c['offset']:9.0f} {c['orient']:12s} {lay['nquads']:5d} {lay['irregular']:3d} "
                  f"{1e3 * ev.rest_rms:7.3f} {ev.rest_sj:6.2f} " + " ".join(f"{x:7.3f}" for x in v))
        print(f"pilot time {time.time() - t0:.1f} s")
        return
    if a.stage == "full":
        t0 = time.time()
        jobs = [(gi, tparams(t), [bd], None, ("R1", "R2", "R3")) for bd in BUDGETS[::-1]
                for gi, t in enumerate(tubes(10))]                       # largest budget first, for load balance
        with Pool(a.workers) as pool:
            rows = sum(pool.map(geometry_job, jobs, chunksize=1), [])
        json.dump(rows, open(D / "results.json", "w"))
        print(f"full run {time.time() - t0:.0f} s, {len(rows)} rows", flush=True)
    rows = json.load(open(D / "results.json"))
    lines = []
    analyse(rows, lines)
    analyse_added(rows, lines)
    (D / "analysis.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
