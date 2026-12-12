"""Feasibility experiment: are animation-derived cross-field singularities stable across motions,
and do they resemble the artist SMPL layout?

Pipeline (per dFAUST sequence of one subject, plus all sequences pooled):
  1. Marcias et al. 2013 local analysis: per-triangle deformation gradient vs. a reference frame,
     SVD -> principal stretch directions + stretch factor (singular values clamped to [0.25, 4]),
     stretch-weighted average of directions modulo pi/2.
  2. Smooth 4-RoSy field. Instead of Marcias' greedy MIQ we solve the convex power-field version of
     the same energy:  (1-a) sum_edges |u_g - r_fg u_f|^2 + a sum_f s_f |u_f - q_f|^2,  u = e^{4i theta}.
  3. Singularities at vertices from the field's rotation around each one-ring + angle defect.
  4. Metrics: stability across sequences, agreement with artist SMPL irregular vertices,
     curvature-aligned static baseline, chance level, symmetry.

Usage:  python analyze.py [--subject 50002] [--alphas 0.3 0.5]
Outputs go to out/ (results_<subject>.npz, summary_<subject>.json, printed table).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT.parent))
import paths as _paths  # noqa: E402
DATA = _paths.DATA                                         # was ROOT.parent / "data" (smpl_quad/ lives here)
OUT = _paths.REPO / "out" / "anim_singularity"             # was ROOT / "out"
SMIN, SMAX = 0.25, 4.0           # Marcias' clamp on singular values
RADII = [0.02, 0.03, 0.05]       # matching radii (metres, geodesic)
R_MAIN = 0.03

# SMPL joint ids -> coarse regions (argmax skinning weight)
HEAD, HANDS, FEET = {15}, {20, 21, 22, 23}, {7, 8, 10, 11}


# ----------------------------------------------------------------------------- geometry
def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Mesh:
    def __init__(self, V, F):
        self.V, self.F = V, F
        nV, nF = len(V), len(F)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        self.n = unit(np.cross(b - a, c - a))
        self.x = unit(b - a)
        self.y = np.cross(self.n, self.x)
        self.area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

        # half-edges v->w owned by face f, twin lookup
        hv = F.ravel()
        hw = np.roll(F, -1, axis=1).ravel()
        hf = np.repeat(np.arange(nF), 3)
        key = hv.astype(np.int64) * nV + hw
        tkey = hw.astype(np.int64) * nV + hv
        order = np.argsort(key)
        pos = np.searchsorted(key[order], tkey)
        pos = np.clip(pos, 0, len(key) - 1)
        ok = key[order][pos] == tkey
        if not ok.all():
            raise ValueError(f"{(~ok).sum()} boundary/non-manifold half-edges; closed mesh expected")
        twin = order[pos]
        self.hv, self.hw, self.hf, self.hg, self.twin = hv, hw, hf, hf[twin], twin

        # edge angle in each face frame -> transport f->g in power-field space
        e = V[hw] - V[hv]
        a_f = np.arctan2((e * self.y[hf]).sum(1), (e * self.x[hf]).sum(1))
        a_g = np.arctan2((e * self.y[self.hg]).sum(1), (e * self.x[self.hg]).sum(1))
        self.r_fg = np.exp(4j * (a_g - a_f))  # maps u_f into g's frame

        # angle defect
        ang = np.zeros(nV)
        for k in range(3):
            p, q, s = V[F[:, k]], V[F[:, (k + 1) % 3]], V[F[:, (k + 2) % 3]]
            cosv = (unit(q - p) * unit(s - p)).sum(1)
            np.add.at(ang, F[:, k], np.arccos(np.clip(cosv, -1, 1)))
        self.K = 2 * np.pi - ang
        self.chi = nV - len(hv) // 2 + nF

        # reference 2x2 edge matrices for deformation gradients
        self.P0inv = np.linalg.inv(self.local2d(V))

        # vertex normals (area weighted) for curvature
        vn = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn, F[:, k], self.n * self.area[:, None])
        self.vn = unit(vn)

    def local2d(self, X):
        """2x2 matrix [e1 e2] of triangle edges (b-a, c-a) of positions X (nV,3) or (T,nV,3) in each
        triangle's *own* intrinsic frame (x along b-a)."""
        F = self.F
        a, b, c = X[..., F[:, 0], :], X[..., F[:, 1], :], X[..., F[:, 2], :]
        e1, e2 = b - a, c - a
        x = unit(e1)
        nrm = unit(np.cross(e1, e2))
        y = np.cross(nrm, x)
        M = np.stack([np.stack([(e1 * x).sum(-1), (e2 * x).sum(-1)], -1),
                      np.stack([(e1 * y).sum(-1), (e2 * y).sum(-1)], -1)], -2)
        return M

    # ---------------------------------------------------------------- fields
    def solve_field(self, q, s, alpha):
        """Minimise (1-a) sum_e |u_g - r u_f|^2 + a sum_f s_f |u_f - q_f|^2 over complex u (power field)."""
        nF = len(self.F)
        m = self.hv < self.hw  # each interior edge once
        f, g, r = self.hf[m], self.hg[m], self.r_fg[m]
        rows = np.concatenate([f, g, g, f])
        cols = np.concatenate([f, g, f, g])
        vals = np.concatenate([np.ones(len(f)), np.ones(len(f)), -r, -np.conj(r)])
        L = sp.csc_matrix((vals, (rows, cols)), shape=(nF, nF))
        A = (1 - alpha) * L + alpha * sp.diags(s)
        b = alpha * s * q
        u = spla.spsolve(A.tocsc(), b)
        return u

    def singularities(self, u):
        """Integer index per vertex in quarter turns (+1 <-> valence 3, -1 <-> valence 5)."""
        # crossing edge v->w counter-clockwise around v goes from twin face g into f
        r_gf = np.conj(self.r_fg)
        d = np.angle(u[self.hf] / (r_gf * u[self.hg]))
        tot = np.zeros(len(self.V))
        np.add.at(tot, self.hv, d)
        idx = (tot + 4 * self.K) / (2 * np.pi)
        n = np.rint(idx)
        err = np.abs(idx - n).max()
        if err > 1e-6:
            raise RuntimeError(f"non-integer indices (max err {err}); orientation convention bug")
        return n.astype(int)

    def curvature_field(self):
        """Per-face shape operator from vertex-normal differences (Rusinkiewicz-style)."""
        F, V, vn = self.F, self.V, self.vn
        rows_A, rhs = [], []
        A = np.zeros((len(F), 3, 3))
        bvec = np.zeros((len(F), 3))
        for k in range(3):
            i, j = F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            e = V[j] - V[i]
            dn = vn[j] - vn[i]
            ex, ey = (e * self.x).sum(1), (e * self.y).sum(1)
            nx, ny = (dn * self.x).sum(1), (dn * self.y).sum(1)
            # p ex + q ey = nx ; q ex + r ey = ny   (unknowns p,q,r)
            for row, rh in ((np.stack([ex, ey, 0 * ex], 1), nx), (np.stack([0 * ex, ex, ey], 1), ny)):
                A += row[:, :, None] * row[:, None, :]
                bvec += row * rh[:, None]
        pqr = np.linalg.solve(A + 1e-12 * np.eye(3), bvec[..., None])[..., 0]
        S = np.stack([np.stack([pqr[:, 0], pqr[:, 1]], -1), np.stack([pqr[:, 1], pqr[:, 2]], -1)], -2)
        w, vecs = np.linalg.eigh(S)
        phi = np.arctan2(vecs[:, 1, 1], vecs[:, 0, 1])
        aniso = np.abs(w[:, 1] - w[:, 0])
        return np.exp(4j * phi), aniso


# ----------------------------------------------------------------------------- stretch analysis
def stretch_accumulate(mesh, frames):
    """Accumulators for Marcias' weighted mod-pi/2 average: sum s*e^{4i phi}, sum s, sum s^2."""
    P = mesh.local2d(frames)                      # (T,F,2,2)
    J = P @ mesh.P0inv[None]                      # deformation gradient in reference triangle frame
    _, S, Vh = np.linalg.svd(J)
    S = np.clip(S, SMIN, SMAX)
    s = S[..., 0] / S[..., 1] - 1.0               # stretch factor (s1 >= s2)
    phi = np.arctan2(Vh[..., 0, 1], Vh[..., 0, 0])
    return {"c": (s * np.exp(4j * phi)).sum(0), "w": s.sum(0), "w2": (s * s).sum(0), "T": len(frames)}


def finish(acc):
    q = acc["c"] / np.maximum(np.abs(acc["c"]), 1e-12)
    s = acc["w2"] / np.maximum(acc["w"], 1e-12)     # Marcias' self-weighted average stretch
    return q, s


def merge(accs):
    return {k: sum(a[k] for a in accs) for k in ("c", "w", "w2", "T")}


# ----------------------------------------------------------------------------- matching
class Geo:
    """Multi-source distances along mesh edges (Dijkstra). Slightly over-estimates true geodesics
    (~5-10%) but is exact at small radii, unlike the heat method, whose smoothing error is
    several centimetres here -- larger than the matching radius."""

    def __init__(self, mesh):
        e = np.stack([mesh.hv, mesh.hw], 1)
        w = np.linalg.norm(mesh.V[e[:, 0]] - mesh.V[e[:, 1]], axis=1)
        n = len(mesh.V)
        self.G = sp.csr_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n))
        self.cache = {}

    def dist_to(self, verts):
        verts = tuple(sorted(int(v) for v in verts))
        if not verts:
            return None
        if verts not in self.cache:
            self.cache[verts] = csgraph.dijkstra(self.G, directed=False, indices=list(verts),
                                                 min_only=True, limit=0.1)
        return self.cache[verts]

    def matched(self, idxA, idxB, r, mask=None):
        """For each singular vertex of A (in mask): is there a same-sign singularity of B within r?"""
        out = {}
        for sgn in (1, -1):
            a = np.where(np.sign(idxA) == sgn)[0]
            if mask is not None:
                a = a[mask[a]]
            d = self.dist_to(np.where(np.sign(idxB) == sgn)[0])
            out[sgn] = (a, np.zeros(len(a), bool) if d is None else d[a] <= r)
        verts = np.concatenate([out[1][0], out[-1][0]])
        hit = np.concatenate([out[1][1], out[-1][1]])
        return verts, hit


def prf(geo, pred, gt, r, mask=None):
    _, hp = geo.matched(pred, gt, r, mask)
    _, hr = geo.matched(gt, pred, r, mask)
    P = hp.mean() if len(hp) else np.nan
    R = hr.mean() if len(hr) else np.nan
    F1 = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return dict(P=float(P), R=float(R), F1=float(F1), n_pred=int(len(hp)), n_gt=int(len(hr)))


def chance_precision(geo, gt, pred, r, mask, rng, trials=20):
    """Precision of random singularities with the same sign counts, placed uniformly (by vertex) in mask."""
    cand = np.where(mask)[0]
    vals = []
    for _ in range(trials):
        rnd = np.zeros_like(pred)
        npos, nneg = int(((pred > 0) & mask).sum()), int(((pred < 0) & mask).sum())
        pick = rng.choice(cand, npos + nneg, replace=False)
        rnd[pick[:npos]], rnd[pick[npos:]] = 1, -1
        vals.append(prf(geo, rnd, gt, r, mask)["P"])
    return float(np.nanmean(vals))


# ----------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------- symmetry
def read_template():
    return np.array([[float(t) for t in l.split()[1:4]]
                     for l in open(DATA / "smpl_quad" / "smpl_template_m_quad.obj") if l.startswith("v ")])


class Mirror:
    """Left/right symmetry of SMPL, built on the (near-symmetric) template T-pose by reflecting x -> -x.
    vmap: vertex -> mirrored vertex (nearest neighbour); fmap: face -> mirrored face (nearest centroid).
    Directions are transferred through the template's face frames; a face's own frame (x along its first
    edge) is assumed to carry the same angles on the posed reference mesh, which holds up to small shear."""

    def __init__(self, F):
        Vt = read_template()
        R = np.array([-1.0, 1.0, 1.0])
        self.vdist, self.vmap = cKDTree(Vt).query(Vt * R)
        C = Vt[F].mean(1)
        self.fdist, self.fmap = cKDTree(C).query(C * R)
        a, b, c = (Vt[F[:, k]] for k in range(3))
        n = unit(np.cross(b - a, c - a))
        self.x = unit(b - a)
        self.y = np.cross(n, self.x)
        self.R = R

    def acc(self, acc):
        src = self.fmap
        psi = np.angle(acc["c"][src]) / 4
        d = (np.cos(psi)[:, None] * self.x[src] + np.sin(psi)[:, None] * self.y[src]) * self.R
        psi_new = np.arctan2((d * self.y).sum(1), (d * self.x).sum(1))
        return {"c": np.abs(acc["c"][src]) * np.exp(4j * psi_new), "w": acc["w"][src],
                "w2": acc["w2"][src], "T": acc["T"]}

    def indices(self, n):
        out = np.zeros_like(n)
        out[self.vmap] = n
        return out


def load_regions(nV, F, s_pool):
    W = np.load(OUT / "smpl_weights.npy")
    part = W.argmax(1)
    head, hands, feet = (np.isin(part, list(S)) for S in (HEAD, HANDS, FEET))
    body = ~(head | hands | feet)
    sv = np.zeros(nV); cnt = np.zeros(nV)
    for k in range(3):
        np.add.at(sv, F[:, k], s_pool); np.add.at(cnt, F[:, k], 1)
    sv /= cnt
    lo, hi = np.quantile(sv[body], [0.33, 0.67])
    regions = {"body": body, "body_deforming": body & (sv >= hi), "body_rigid": body & (sv <= lo), "head": head}
    return regions, part, sv


def load_artist(nV):
    art = np.zeros(nV, int)
    csv = np.genfromtxt(DATA / "smpl_quad" / "irregular_vertices.csv", delimiter=",", names=True)
    art[csv["vid"].astype(int)] = 4 - csv["valence"].astype(int)
    return art


def load_subject(h5, subject, ref="punching"):
    F = h5["faces"][:].astype(np.int64)
    seqs = sorted(k for k in h5.keys() if k.startswith(subject + "_"))
    names = [k[len(subject) + 1:] for k in seqs]
    V0 = h5[f"{subject}_{ref}"][:, :, 0].astype(np.float64)
    return F, seqs, names, V0


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="50002")
    ap.add_argument("--ref", default="punching", help="sequence whose frame 0 is the reference pose")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--chance-trials", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    import h5py
    h5 = h5py.File(_paths.DFAUST / "registrations_m.hdf5", "r")
    F, seqs, names, V0 = load_subject(h5, args.subject, args.ref)
    mesh = Mesh(V0, F)
    mir = Mirror(F)
    print(f"[{args.subject}] mesh: {len(V0)} V, {len(F)} F, chi={mesh.chi}, sequences={len(seqs)}; "
          f"mirror: vertex err mean {mir.vdist.mean() * 1e3:.1f}mm, face involution "
          f"{np.mean(mir.fmap[mir.fmap] == np.arange(len(F))):.2f}")

    accs = []
    for k in seqs:
        X = np.moveaxis(h5[k][:], 2, 0).astype(np.float64)
        accs.append(stretch_accumulate(mesh, X))
    accs_m = [mir.acc(a) for a in accs]
    variants = {"plain": accs, "mirror": accs + accs_m}   # mirror = every animation + its mirror image

    art = load_artist(len(V0))
    q_pool, s_pool = finish(merge(accs))
    regions, part, sv = load_regions(len(V0), F, s_pool)
    q_curv, aniso = mesh.curvature_field()
    s_curv = aniso * (s_pool.mean() / aniso.mean())

    geo = Geo(mesh)
    store = dict(V0=V0, F=F, art=art, part=part, sv=sv, s_pool=s_pool, q_pool=q_pool, q_curv=q_curv,
                 s_curv=s_curv, regions=np.stack(list(regions.values())), region_names=np.array(list(regions)),
                 names=np.array(names), alphas=np.array(args.alphas), mirror=mir.vmap, fmirror=mir.fmap)
    for nm, acc in zip(names, accs):
        store[f"s_seq_{nm}"] = finish(acc)[1]
    results = {"subject": args.subject, "names": names, "alphas": args.alphas,
               "mirror_vertex_err_mm": float(mir.vdist.mean() * 1e3), "runs": {}}

    def symmetry(n):
        return prf(geo, n, mir.indices(n), R_MAIN, regions["body"])["P"]

    results["artist_symmetry"] = symmetry(art)
    fm = lambda d: f"{d['P']:.2f}/{d['R']:.2f}/{d['F1']:.2f}"
    for alpha in args.alphas:
        u_curv = mesh.solve_field(q_curv, s_curv, alpha)
        curv = mesh.singularities(u_curv)
        tag = f"a{alpha:g}"
        store[f"u_{tag}_curv"], store[f"sing_{tag}_curv"] = u_curv, curv
        for var, aset in variants.items():
            key = f"{tag}_{var}"
            sets = [mesh.singularities(mesh.solve_field(*finish(a), alpha)) for a in aset]
            q, s = finish(merge(aset))
            u_pool = mesh.solve_field(q, s, alpha)
            pool = mesh.singularities(u_pool)
            assert pool.sum() == 4 * mesh.chi
            stab = np.zeros(len(V0))
            for n in sets:
                verts, hit = geo.matched(pool, n, R_MAIN)
                stab[verts] += hit
            stab /= len(sets)
            store[f"u_{key}"], store[f"sing_{key}"], store[f"stab_{key}"] = u_pool, pool, stab
            store[f"q_{var}"], store[f"s_{var}"] = q, s
            for nm, n in zip(names, sets[:len(names)]):
                store[f"sing_{tag}_seq_{nm}"] = n
            res = {"counts": [int((pool > 0).sum()), int((pool < 0).sum())], "symmetry": symmetry(pool),
                   "regions": {}}
            for rn, m in regions.items():
                sel = np.where((pool != 0) & m)[0]
                row = {"n": int(len(sel)), "stability": float(stab[sel].mean()) if len(sel) else None}
                for r in (0.03, 0.05):
                    row[f"r{r}"] = {"pooled": prf(geo, pool, art, r, m),
                                    "chance_P": chance_precision(geo, art, pool, r, m, rng, args.chance_trials)}
                    if var == "plain":
                        row[f"r{r}"]["curvature"] = prf(geo, curv, art, r, m)
                        row[f"r{r}"]["chance_P_curv"] = chance_precision(geo, art, curv, r, m, rng, args.chance_trials)
                        row[f"r{r}"]["per_seq_mean_F1"] = float(np.mean([prf(geo, n, art, r, m)["F1"] for n in sets]))
                # stability-filtered
                for th in (0.5, 0.75):
                    p = pool * (stab >= th)
                    row[f"stab>={th}"] = {**prf(geo, p, art, R_MAIN, m),
                                          "chance_P": chance_precision(geo, art, p, R_MAIN, m, rng, args.chance_trials)}
                res["regions"][rn] = row
            if var == "plain":
                res["curv_symmetry"] = symmetry(curv)
            results["runs"][key] = res
            b, bd = res["regions"]["body"], res["regions"]["body_deforming"]
            print(f"  a={alpha:<4g} {var:6s} sing {res['counts']}  sym {res['symmetry']:.2f} | body P/R/F1 "
                  f"{fm(b['r0.03']['pooled'])} (chance {b['r0.03']['chance_P']:.2f}) stab {b['stability']:.2f} | "
                  f"deforming {fm(bd['r0.03']['pooled'])} (chance {bd['r0.03']['chance_P']:.2f}) stab "
                  f"{bd['stability']:.2f} | body stab>=.5: n={b['stab>=0.5']['n_pred']} P={b['stab>=0.5']['P']:.2f}"
                  f" (chance {b['stab>=0.5']['chance_P']:.2f})")
    print(f"  artist symmetry {results['artist_symmetry']:.2f}")
    np.savez_compressed(OUT / f"results_{args.subject}.npz", **store)
    json.dump(results, open(OUT / f"summary_{args.subject}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
