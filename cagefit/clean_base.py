"""Clean the SMPL base triangulation for stage 2 (2026-12-12).

Why: the official SMPL template has sliver triangles at the crotch (shape quality 0.02, edges down to 0.9 mm) and on
the feet (0.05-0.09), next to very sharp vertices (angle defect 65 deg at the crotch, ~210 deg at the toe tips). At
1k-2.5k quads one quad covered these patches; at 20k (9 mm edges) MIQ resolves them, folds, and QEx leaves holes
(5 of 15 layouts at 20k, all at these sites). Body-wide 1st-percentile quality is 0.52, so the problem is local.

What the bad triangles are: at the crotch, needles and caps (angles up to 176 deg, 0.9-3.5 mm edges between 17 mm
neighbours) along the left/right midline seam; on the feet, 0.6-1 mm edges next to the toe-tip vertices.
Caps cannot be fixed by moving vertices, so: rounds of (a) Delaunay edge flips inside the region, only across nearly
flat edges (dihedral < FLIP_DIHEDRAL_DEG, so the surface is unchanged), then (b) tangential relaxation of the region's
vertices, each step capped and re-projected onto the ORIGINAL surface, steps that flip a triangle undone.
Region = vertices of triangles with quality < Q_BAD plus RINGS rings. Vertices with |angle defect| > FREEZE_DEG (toe
tips) never move. Vertex count and order are unchanged, so every singularity set (vertex indices) applies as is;
faces change by the flips (same count), so per-face inputs are evaluated on the original faces (common.Base).

Use: layout building reads the cleaned positions when DQ_CLEAN_BASE=1 (common.Base); projection of finished layouts
and every evaluation use the original surface (Base.V_orig / no env var).

    .venv/bin/python clean_base.py            -> out/base_clean.npz, report printed
"""
import numpy as np
import scipy.sparse as sp

from common import DE, OUT

Q_BAD = 0.30
FREEZE_DEG = 150.0
FLIP_DIHEDRAL_DEG = 25.0
ROUNDS = 6
RINGS = 2
ITERS = 40
CAP = 0.5            # max displacement from the original position, in units of the vertex's mean edge length
STEP = 0.5


def quality(V, F):
    e = np.linalg.norm(V[F] - V[np.roll(F, 1, 1)], axis=2)
    A = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return 4 * np.sqrt(3) * A / (e ** 2).sum(1), e


def angle_defect_deg(V, F):
    ang = np.zeros(len(V))
    for i in range(3):
        a, b, c = V[F[:, i]], V[F[:, (i + 1) % 3]], V[F[:, (i + 2) % 3]]
        u, v = b - a, c - a
        cs = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        np.add.at(ang, F[:, i], np.arccos(np.clip(cs, -1, 1)))
    return np.degrees(np.abs(2 * np.pi - ang))


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def flip_edges(V, F, region):
    """Delaunay flips across nearly flat edges whose 4 vertices are all in region. Returns new F, number of flips."""
    F = F.copy()
    nflip = 0
    for _ in range(20):
        E = {}
        for t, f in enumerate(F):
            for k in range(3):
                E.setdefault((min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3])), []).append(t)
        done = False
        for (a, b), ts in E.items():
            if len(ts) != 2 or not (region[a] and region[b]):
                continue
            t1, t2 = ts
            c = [v for v in F[t1] if v not in (a, b)][0]
            d = [v for v in F[t2] if v not in (a, b)][0]
            if not (region[c] and region[d]) or (min(c, d), max(c, d)) in E:
                continue
            n1 = np.cross(V[F[t1][1]] - V[F[t1][0]], V[F[t1][2]] - V[F[t1][0]])
            n2 = np.cross(V[F[t2][1]] - V[F[t2][0]], V[F[t2][2]] - V[F[t2][0]])
            cosd = n1 @ n2 / (np.linalg.norm(n1) * np.linalg.norm(n2))
            if cosd < np.cos(np.radians(FLIP_DIHEDRAL_DEG)):
                continue
            ang = lambda p, q, r: np.arccos(np.clip((q - p) @ (r - p) / (np.linalg.norm(q - p) * np.linalg.norm(r - p)), -1, 1))
            if ang(V[c], V[a], V[b]) + ang(V[d], V[a], V[b]) <= np.pi + 1e-9:   # already locally Delaunay
                continue
            new = [np.array([a, d, c]), np.array([b, c, d])]
            for i, nt in enumerate(new):                                   # keep the orientation of the surface
                nn = np.cross(V[nt[1]] - V[nt[0]], V[nt[2]] - V[nt[0]])
                if nn @ (n1 + n2) < 0:
                    new[i] = nt[[0, 2, 1]]
            q_old = quality(V, F[[t1, t2]])[0].min()
            q_new = quality(V, np.array(new))[0].min()
            if q_new <= q_old:
                continue
            F[t1], F[t2] = new
            nflip += 1
            done = True
            break                                                          # edge map is stale; rebuild
        if not done:
            break
    return F, nflip


def relax(V0, V, F, idx, mel, n0):
    Ecur = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(V)
    Adj = sp.coo_matrix((np.ones(len(Ecur)), (Ecur[:, 0], Ecur[:, 1])), shape=(n, n)).tocsr()
    Adj = ((Adj + Adj.T) > 0).astype(float)
    deg = np.asarray(Adj.sum(1)).ravel()
    for _ in range(ITERS):
        prev = V.copy()
        c = (Adj @ V) / deg[:, None]
        d = c[idx] - V[idx]
        nrm = vertex_normals(V, F)[idx]
        d -= (d * nrm).sum(1, keepdims=True) * nrm                     # tangential only
        V[idx] += STEP * d
        off = V[idx] - V0[idx]                                          # stay local
        r = np.linalg.norm(off, axis=1) / (CAP * mel[idx])
        V[idx] = V0[idx] + off / np.maximum(r, 1)[:, None]
        f, b, _ = DE.closest_on_tris(V[idx], V0, F0_GLOBAL)            # back onto the original surface
        V[idx] = (V0[F0_GLOBAL[f]] * b[..., None]).sum(1)
        for _k in range(10):                                            # undo moves that flip a triangle
            nt = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            fl = (nt * n0).sum(1) <= 0
            if not fl.any():
                break
            vv = np.unique(F[fl])
            V[vv] = prev[vv]
    return V


F0_GLOBAL = None


def clean(V0, F0):
    global F0_GLOBAL
    F0_GLOBAL = F0
    n = len(V0)
    E = np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]])
    Adj = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    Adj = ((Adj + Adj.T) > 0).astype(float)
    q0, _ = quality(V0, F0)
    region = np.zeros(n, bool)
    region[F0[q0 < Q_BAD].ravel()] = True
    for _ in range(RINGS):
        region |= (Adj @ region.astype(float)) > 0
    frozen = angle_defect_deg(V0, F0) > FREEZE_DEG
    move = region & ~frozen
    el = np.linalg.norm(V0[E[:, 0]] - V0[E[:, 1]], axis=1)
    mel = np.bincount(E[:, 0], el, n) / np.maximum(np.bincount(E[:, 0], None, n), 1)
    V, F, flips = V0.copy(), F0.copy(), 0
    for _ in range(ROUNDS):
        F, k = flip_edges(V, F, region)
        flips += k
        n_ref = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        V = relax(V0, V, F, np.where(move)[0], mel, n_ref)
    return V, F, move, frozen, q0, flips


def main():
    from common import Base
    base = Base()
    V0, F = base.V, base.F
    V, F1, move, frozen, q0, flips = clean(V0, F)
    q1, e1 = quality(V, F1)
    _, e0 = quality(V0, F)
    bad = q0 < Q_BAD
    print(f"edge flips {flips}, vertices free to move {move.sum()} (frozen sharp vertices {frozen.sum()}), triangles below {Q_BAD}: "
          f"{bad.sum()} -> {(q1 < Q_BAD).sum()}")
    print(f"min quality {q0.min():.3f} -> {q1.min():.3f}; on the formerly bad triangles: median {np.median(q0[bad]):.3f} "
          f"-> {np.median(q1[bad]):.3f}; body p1 {np.percentile(q0, 1):.3f} -> {np.percentile(q1, 1):.3f}")
    print(f"min edge {1e3 * e0.min():.2f} -> {1e3 * e1.min():.2f} mm; max vertex displacement "
          f"{1e3 * np.linalg.norm(V - V0, axis=1).max():.2f} mm (along the surface)")
    d = DE.closest_on_tris(V, V0, F)[2]
    print(f"cleaned vertices' distance to the original surface: max {1e6 * d.max():.2f} um")
    for nm, c in [("crotch", (0, -.515, -.01)), ("foot L", (.14, -1.29, .09)), ("foot R", (-.15, -1.29, .10))]:
        m0 = np.linalg.norm(V0[F].mean(1) - c, axis=1) < 0.03
        m1 = np.linalg.norm(V[F1].mean(1) - c, axis=1) < 0.03
        print(f"  {nm:7s} min quality {q0[m0].min():.3f} -> {q1[m1].min():.3f}")
    # orientation: every cleaned triangle's normal agrees with the original surface normal at its centroid
    f, _, _ = DE.closest_on_tris(V[F1].mean(1), V0, F)
    n1 = np.cross(V[F1[:, 1]] - V[F1[:, 0]], V[F1[:, 2]] - V[F1[:, 0]])
    n0 = np.cross(V0[F[f, 1]] - V0[F[f, 0]], V0[F[f, 2]] - V0[F[f, 0]])
    print(f"triangles facing against the original surface: {int(((n1 * n0).sum(1) <= 0).sum())}; "
          f"faces changed by flips: {int((np.sort(F1, 1) != np.sort(F, 1)).any(1).sum())}")
    E1 = np.sort(np.concatenate([F1[:, [0, 1]], F1[:, [1, 2]], F1[:, [2, 0]]]), 1)
    _, cnt = np.unique(E1, axis=0, return_counts=True)
    print(f"closed manifold check: edges used other than twice: {int((cnt != 2).sum())}, "
          f"euler {len(V) - len(cnt) + len(F1)}")
    np.savez(OUT / "base_clean.npz", V=V, F=F1, moved=move, frozen=frozen, q_before=q0, q_after=q1)


if __name__ == "__main__":
    main()
