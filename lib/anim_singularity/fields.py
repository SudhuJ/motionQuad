"""Cross fields from a prescribed singularity set, plus the singularity sets we compare.

Field construction methods (input: integer index per vertex, +1 <-> valence 3, -1 <-> valence 5):

  tc            Trivial connections [Crane et al. 2010]: the minimal-norm adjustment w of the Levi-Civita
                connection giving every vertex its prescribed holonomy; the field is parallel w.r.t. it.
                Smoothest field with exactly these singularities. Combinatorial (unit) edge weights.
  tc_cotan      Same with cotan (Hodge-star) weights. Then w = *dH with  L_cot H = 2*pi*n - 4K, i.e. the
                connection is the co-differential of a scalar log-scale H: this is the isotropic
                "integrable up to scale" field of Jezdimirovic/Chemin/Remacle (their H-equation with
                point sources at the singularities). exp(H/4) is the implied relative quad size.
  remacle       Faithful discretisation of Jezdimirovic, Chemin & Remacle (arXiv 2210.02563), Sec. 3.4-3.5:
                P1 finite elements for  Delta H = -K + 2*pi*(k/4)*delta  (unclipped cotan stiffness matrix,
                angle-defect curvature), then  grad(theta) = n x grad(H)  relative to Levi-Civita, integrated
                along each dual path  centroid(f) -> edge midpoint -> centroid(g)  (the paper uses
                Crouzeix-Raviart elements, i.e. unknowns at edge midpoints; we keep one angle per face).
                The resulting connection is exactly flat, so the field has the prescribed singularities.
                L = exp(H) is the conformal scale (quad edge length).
  aligned       MIQ energy with *fixed* period jumps taken from tc: start from tc and add a
                scalar rotation psi per face that trades smoothness for alignment to target directions
                (stretch). Fixed jumps => singularities stay exactly the prescribed set (unlike the soft
                complex solve used in the first selection prototype).

Free baselines (no prescribed set): the soft complex fields from analyze.py (stretch-aligned, curvature).

Singularity sets: artist (GT), pooled+mirror (raw), stable+symmetric (filtered by cross-sequence
stability, made exactly left/right symmetric, Poincare-Hopf restored), curvature-free-field set,
and pooled (no mirror).
"""
from collections import deque

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import analyze as A

QUADS = A.DATA / "smpl_quad" / "smpl_template_m_quad.obj"


class FieldBuilder:
    def __init__(self, mesh):
        self.mesh = m = mesh
        canon = m.hv < m.hw
        nV, nF = len(m.V), len(m.F)
        self.canon = np.where(canon)[0]
        eid = np.full(len(m.hv), -1)
        eid[canon] = np.arange(canon.sum())
        eid[~canon] = eid[m.twin[~canon]]
        self.eid = eid
        sign = np.where(canon, -1.0, 1.0)
        self.nE = canon.sum()
        self.C = sp.csr_matrix((sign, (m.hv, eid)), shape=(nV, self.nE))
        self.f, self.g = m.hf[canon], m.hg[canon]
        self.r = m.r_fg[canon]
        self.da = np.angle(self.r) / 4                  # LC transport angle f->g (mod pi/2)
        e_c = m.V[m.hw[canon]] - m.V[m.hv[canon]]
        a_f = np.arctan2((e_c * m.y[self.f]).sum(1), (e_c * m.x[self.f]).sum(1))
        a_g = np.arctan2((e_c * m.y[self.g]).sum(1), (e_c * m.x[self.g]).sum(1))
        self.full_da = a_g - a_f                        # LC transport angle of a vector (mod 2pi)

        # cotan weight per edge: (cot a + cot b)/2 of the angles opposite the edge in f and g
        V, F = m.V, m.F
        cot_h = np.zeros(len(m.hv))
        for k in range(3):  # half-edge index = 3*face + k is edge F[k]->F[k+1], opposite vertex F[k+2]
            o, p, q = V[F[:, (k + 2) % 3]], V[F[:, k]], V[F[:, (k + 1) % 3]]
            a, b = p - o, q - o
            cot_h[np.arange(len(F)) * 3 + k] = (a * b).sum(1) / np.linalg.norm(np.cross(a, b), axis=1)
        w = np.zeros(self.nE)
        np.add.at(w, eid, 0.5 * cot_h)
        # clip: SMPL has many obtuse triangles (6% negative cotans), which concentrate rotation on a
        # few edges; a faithful version would use an intrinsic Delaunay triangulation.
        self.w_cot = np.clip(w, 0.05, 3.0)
        self.w_raw = w
        Lraw = (self.C @ sp.diags(w) @ self.C.T).tocsc()   # P1 FEM stiffness (PSD even with negative cotans)
        self.lu_fem = spla.splu((Lraw + 1e-10 * sp.eye(nV)).tocsc())
        self.cent = V[F].mean(1)
        hv_c, hw_c = m.hv[canon], m.hw[canon]
        self.mid = (V[hv_c] + V[hw_c]) / 2
        self.lap = {}
        for name, wt in (("tc", np.ones(self.nE)), ("tc_cotan", self.w_cot)):
            L = (self.C @ sp.diags(wt) @ self.C.T).tocsc()
            self.lap[name] = (spla.splu((L + 1e-10 * sp.eye(nV)).tocsc()), wt)
        # dual graph BFS order (faces), used to integrate angles of a flat connection
        adj = [[] for _ in range(nF)]
        for e, (a_, b_) in enumerate(zip(self.f, self.g)):
            adj[a_].append((b_, e, 1.0)); adj[b_].append((a_, e, -1.0))
        self.order, seen = [], np.zeros(nF, bool)
        dq = deque([0]); seen[0] = True
        self.parent = np.full((nF, 3), -1.0)
        while dq:
            x = dq.popleft(); self.order.append(x)
            for y, e, s in adj[x]:
                if not seen[y]:
                    seen[y] = True; self.parent[y] = (x, e, s); dq.append(y)
        D = sp.csr_matrix((np.concatenate([-np.ones(self.nE), np.ones(self.nE)]),
                           (np.tile(np.arange(self.nE), 2), np.concatenate([self.f, self.g]))), shape=(self.nE, nF))
        self.D = D
        self.DtD = (D.T @ D).tocsc()

    # ------------------------------------------------------------------ TC
    def connection(self, n, kind="tc_cotan"):
        lu, wt = self.lap[kind]
        b = 2 * np.pi * n - 4 * self.mesh.K
        H = lu.solve(b)
        H -= np.average(H, weights=None)
        omega = wt * (self.C.T @ H)
        return omega, H

    def remacle_connection(self, n):
        """Returns (rotation per dual edge in angle units, H) for the paper's formulation."""
        m, V, F = self.mesh, self.mesh.V, self.mesh.F
        H = self.lu_fem.solve(m.K - np.pi / 2 * n)          # -Lap H = K - (pi/2) k   (integrated form)
        H -= H.mean()
        a, b, c = (V[F[:, k]] for k in range(3))
        Hi, Hj, Hk = (H[F[:, k]] for k in range(3))
        nrm = m.n
        grad = (Hi[:, None] * np.cross(nrm, c - b) + Hj[:, None] * np.cross(nrm, a - c)
                + Hk[:, None] * np.cross(nrm, b - a)) / (2 * m.area)[:, None]
        G = np.cross(nrm, grad)
        f, g = self.f, self.g
        om = (G[f] * (self.mid - self.cent[f])).sum(1) + (G[g] * (self.cent[g] - self.mid)).sum(1)
        return om, H

    def integrate(self, omega):
        """Angles theta (per face, own frame) parallel w.r.t. LC + omega; also fixed period jumps."""
        rho = self.da + omega / 4
        th = np.zeros(len(self.mesh.F))
        for x in self.order[1:]:
            p, e, s = self.parent[x]
            th[x] = th[int(p)] + s * rho[int(e)]
        res = th[self.g] - th[self.f] - rho
        jumps = np.rint(res / (np.pi / 2))
        resid = np.abs(res - jumps * np.pi / 2).max()
        if resid > 1e-6:
            raise RuntimeError(f"connection not flat (residual {resid:.2e}); invalid singularity set?")
        return th, jumps

    def build(self, n, method, q=None, s=None, alpha=0.5, iters=6, rotate_to=None):
        """Returns dict(u=power field, H=log scale or None, info)."""
        if n.sum() != 4 * self.mesh.chi:
            raise ValueError(f"index sum {n.sum()} != {4 * self.mesh.chi} (Poincare-Hopf)")
        if method == "remacle":
            om, H = self.remacle_connection(n)
            omega = 4 * om                                  # integrate() expects power-field units
        else:
            kind = "tc_cotan" if method == "tc_cotan" else "tc"
            omega, H = self.connection(n, kind)
            H = -H / 4 if method == "tc_cotan" else H         # same convention as remacle: L = exp(H)
        th, jumps = self.integrate(omega)
        if method == "aligned":
            tbar = np.angle(q) / 4
            c = (self.da + jumps * np.pi / 2) - (th[self.g] - th[self.f])  # LC smoothness offset, = -omega/4
            psi = np.zeros_like(th)
            Amat = ((1 - alpha) * self.DtD + alpha * sp.diags(s) + 1e-9 * sp.eye(len(th))).tocsc()
            lu = spla.splu(Amat)
            for _ in range(iters):
                cur = th + psi
                k = np.rint((cur - tbar) / (np.pi / 2))
                t = tbar + k * np.pi / 2 - th
                # E = (1-a)|D psi - c|^2 + a sum s (psi - t)^2
                psi = lu.solve((1 - alpha) * (self.D.T @ c) + alpha * s * t)
            th = th + psi
        if method != "aligned" and rotate_to is not None:
            # TC fixes the field only up to one global rotation (genus 0): fit it to the target directions
            tq, ts = rotate_to
            th = th - np.angle(np.sum(ts * np.exp(4j * th) * np.conj(tq))) / 4
        # the field's own branch matching across each edge (topology), as used by param.py:
        # branch 0 of f, transported to g, corresponds to branch `match` of g (not necessarily the nearest one)
        k = np.rint((self.full_da - self.da) / (np.pi / 2))
        match = ((k - jumps) % 4).astype(int)
        return {"u": np.exp(4j * th), "theta": th, "H": H if method in ("tc_cotan", "remacle") else None,
                "jumps": jumps, "omega": omega, "match": match}


# ----------------------------------------------------------------------------- metrics
def angle_err_deg(u1, u2):
    return np.degrees(np.abs(np.angle(u1 * np.conj(u2))) / 4)


def field_metrics(mesh, u, n_prescribed, u_art, q, s, face_body):
    real = mesh.singularities(u)
    canon = mesh.hv < mesh.hw
    f, g, r = mesh.hf[canon], mesh.hg[canon], mesh.r_fg[canon]
    jump = np.degrees(np.abs(np.angle(u[g] * np.conj(r * u[f]))) / 4)
    err_art = angle_err_deg(u, u_art)
    err_st = angle_err_deg(u, q)
    return {
        "mismatch": int((real != n_prescribed).sum()) if n_prescribed is not None else None,
        "n_sing": [int((real > 0).sum()), int((real < 0).sum())],
        "smooth_deg": float(jump.mean()),
        "err_artist_deg_all": float(err_art.mean()),
        "err_artist_deg_body": float(err_art[face_body].mean()),
        "err_stretch_deg_w": float((s * err_st).sum() / s.sum()),
    }


# ----------------------------------------------------------------------------- artist field
def artist_field(mesh):
    """4-RoSy field of the artist quad mesh, per triangle (each SMPL triangle lies in one recovered quad)."""
    Q = np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:]] for l in open(QUADS) if l.startswith("f ")])
    tri2quad = {}
    for qi, quad in enumerate(Q):
        for drop in range(4):
            tri2quad[frozenset(np.delete(quad, drop).tolist())] = qi
    V, F = mesh.V, mesh.F
    qid = np.array([tri2quad.get(frozenset(f.tolist()), -1) for f in F])
    if (qid < 0).any():
        raise RuntimeError(f"{(qid < 0).sum()} triangles not covered by a quad")
    a, b, c, d = (V[Q[qid, k]] for k in range(4))
    e1, e2 = (b - a) + (c - d), (d - a) + (c - b)
    a1 = np.arctan2((e1 * mesh.y).sum(1), (e1 * mesh.x).sum(1))
    a2 = np.arctan2((e2 * mesh.y).sum(1), (e2 * mesh.x).sum(1))
    u = np.exp(4j * a1) + np.exp(4j * a2)  # e2 is ~90deg from e1: same 4-RoSy
    return u / np.abs(u)


# ----------------------------------------------------------------------------- singularity sets
def balance(n, removable_order, target):
    """Drop singularities (in the given priority order) until sum == target."""
    n = n.copy()
    for v in removable_order:
        diff = n.sum() - target
        if diff == 0:
            break
        if np.sign(n[v]) == np.sign(diff) and abs(n[v]) <= abs(diff):
            n[v] = 0
    return n


def stable_symmetric(pool, stab, body, mirror, xt, chi, th=0.5, eps=0.01):
    """Keep stable body singularities (and everything outside the body), make the set exactly mirror
    symmetric by keeping the half (left or right) with more total stability and reflecting it, keep
    on-plane ones, then restore the Poincare-Hopf sum by dropping the least stable singularities
    (in symmetric pairs where possible)."""
    n = pool * ((stab >= th) | ~body)
    best = None
    for side in (-1, 1):
        half = (np.sign(xt) == side) & (np.abs(xt) > eps)
        plane = np.abs(xt) <= eps
        m = np.zeros_like(n)
        m[plane] = n[plane]
        src = np.where(half & (n != 0))[0]
        m[src] = n[src]
        m[mirror[src]] = n[src]
        score = stab[src].sum()
        if best is None or score > best[0]:
            best = (score, m)
    m = best[1]
    # restore sum: remove symmetric pairs (both members) or on-plane singularities, least stable first
    target = 4 * chi
    order = np.argsort(stab + (~body) * 10)  # never touch non-body first
    for v in order:
        diff = m.sum() - target
        if diff == 0:
            break
        if m[v] == 0 or np.sign(m[v]) != np.sign(diff):
            continue
        partner = mirror[v]
        if partner != v and m[partner] == m[v] and abs(diff) >= 2 * abs(m[v]):
            m[v] = m[partner] = 0
        elif abs(xt[v]) <= eps and abs(diff) >= abs(m[v]):
            m[v] = 0
    if m.sum() != target:  # fall back to any single removal
        m = balance(m, order, target)
    return m


def singularity_sets(d, sel_npz=None, alpha="a0.5"):
    body = dict(zip(d["region_names"], d["regions"]))["body"]
    xt = A.read_template()[:, 0]
    chi = 2
    sets = {
        "artist (GT)": d["art"],
        "pooled + mirror": d[f"sing_{alpha}_mirror"],
        "stable + symmetric": stable_symmetric(d[f"sing_{alpha}_mirror"], d[f"stab_{alpha}_mirror"], body,
                                               d["mirror"], xt, chi),
        "pooled (no mirror)": d[f"sing_{alpha}_plain"],
        "curvature field set": d[f"sing_{alpha}_curv"],
    }
    if sel_npz is not None:
        S = sel_npz["energy_sets"]
        sets["selection (energy, step 19)"] = S[min(19, len(S) - 1)].astype(int)
    return sets


def load_selected(subject):
    """Pruned sets from prune.py, as {name: indices} plus {name: file tag}."""
    sets, tags = {}, {}
    for p in sorted(A.OUT.glob(f"selected_{subject}*.npz")):
        suffix = p.stem[len(f"selected_{subject}"):]
        z = np.load(p)
        for k in z.files:
            name = k + (f" [{suffix.strip('_')}]" if suffix else "")
            sets[name] = z[k].astype(int)
            tags[name] = "sel" + suffix + "_" + k.split("=")[1].replace(".", "p")
    return sets, tags
