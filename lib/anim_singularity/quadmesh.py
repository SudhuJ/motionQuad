"""Integer-grid map (MIQ-style quantisation) + QEx quad extraction for a cross field with fixed singularities.

Pipeline (Bommes et al. 2009 / 2013 style, simplified):
  1. cut graph: co-tree of a dual spanning tree, pruned to a tree connecting the singularities
  2. re-label cross branches so the field has no branch jumps across uncut edges
  3. unknowns: uv per vertex *copy* (corner fans between cut edges) + a translation t_e per cut edge;
     energy  sum_f A_f |grad uv - T_f / h|^2  with T_f the (optionally H-scaled) cross frame,
     constraints across cut edges  uv_g = R_e uv_f + t_e  (R_e = rotation by k*90 deg)
  4. greedy batched rounding: singular vertices to integer positions, translations to integers
  5. write OBJ with per-corner uv, run libQEx's cmdline_tool, read the quad mesh back

    qm = extract(mesh, theta, match, sing, H=None, target_quads=7000, name="...")
"""
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import param as PM

# libQEx cmdline tool rebuilt against the system OpenMesh (the repo's libQEx/build links a removed OpenMesh-3.0)
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import QEX_BIN as BIN  # noqa: E402  (was: bin/ next to this file)
QEX = BIN / "cmdline_tool"
QDIR = Path(__file__).resolve().parents[2] / "out" / "qex_scratch"   # scratch for QEx in/out files


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        p = self.p
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def rot(k):
    k = np.asarray(k) % 4
    c = np.array([1, 0, -1, 0])[k]
    s = np.array([0, 1, 0, -1])[k]
    return c, s


def cut_and_relabel(mesh, theta, match, sing, order, parent):
    """Returns cut mask (canonical edges), relabelled theta and matching (0 on all uncut edges)."""
    canon = np.where(mesh.hv < mesh.hw)[0]
    f, g = mesh.hf[canon], mesh.hg[canon]
    nE, nF, nV = len(canon), len(mesh.F), len(mesh.V)
    tree = np.zeros(nE, bool)
    for x in order[1:]:
        tree[int(parent[x][1])] = True
    cut = ~tree
    # prune cut-graph leaves that are not singular
    ev = np.stack([mesh.hv[canon], mesh.hw[canon]], 1)
    deg = np.bincount(ev[cut].ravel(), minlength=nV)
    inc = [[] for _ in range(nV)]
    for e in np.where(cut)[0]:
        inc[ev[e, 0]].append(e); inc[ev[e, 1]].append(e)
    stack = [v for v in range(nV) if deg[v] == 1 and sing[v] == 0]
    while stack:
        v = stack.pop()
        if deg[v] != 1 or sing[v] != 0:
            continue
        for e in inc[v]:
            if cut[e]:
                cut[e] = False
                for w in ev[e]:
                    deg[w] -= 1
                    if deg[w] == 1 and sing[w] == 0:
                        stack.append(w)
                break
    # relabel: offset o_f so that matching is 0 across tree edges (=> across all uncut edges)
    o = np.zeros(nF, int)
    for x in order[1:]:
        p, e, s = parent[x]
        p, e = int(p), int(e)
        m_pf = match[e] if s > 0 else -match[e]      # matching from p to x
        o[x] = (o[p] + m_pf) % 4
    # new branch b of f = old branch b + o_f  ->  maps to old g branch b + o_f + m = new g branch b + o_f + m - o_g
    m2 = (match + o[f] - o[g]) % 4
    th2 = theta + o * np.pi / 2
    bad = (m2 != 0) & ~cut
    if bad.any():
        raise RuntimeError(f"{bad.sum()} uncut edges with branch jumps after relabelling")
    return cut, th2, m2


def build_system(mesh, th, m2, cut, Hs, h, sing):
    F, V = mesh.F, mesh.V
    nF = len(F)
    canon = np.where(mesh.hv < mesh.hw)[0]
    f, g = mesh.hf[canon], mesh.hg[canon]
    # corner ids: 3*face + k
    uf = UF(3 * nF)
    pos_in = lambda face, v: 3 * face + int(np.where(F[face] == v)[0][0])
    for ei in np.where(~cut)[0]:
        h_ = canon[ei]
        v, w = mesh.hv[h_], mesh.hw[h_]
        uf.union(pos_in(f[ei], v), pos_in(g[ei], v))
        uf.union(pos_in(f[ei], w), pos_in(g[ei], w))
    roots = np.array([uf.find(c) for c in range(3 * nF)])
    _, copy = np.unique(roots, return_inverse=True)
    nC = copy.max() + 1
    copy = copy.reshape(nF, 3)
    copy_vertex = np.zeros(nC, int)
    copy_vertex[copy.ravel()] = F.ravel()

    # energy: per face, gradient from corners. local 2D coords of corners in face frame
    loc = np.stack([np.stack([((V[F[:, k]] - V[F[:, 0]]) * mesh.x).sum(1),
                              ((V[F[:, k]] - V[F[:, 0]]) * mesh.y).sum(1)], 1) for k in range(3)], 1)
    Einv = np.linalg.inv(np.stack([loc[:, 1] - loc[:, 0], loc[:, 2] - loc[:, 0]], 2))  # (F,2,2): [e1 e2]^-1
    # grad(uv_c)[r] = sum over corners coefficient * uv[copy, r];  G_f = [d1 d2] Einv, d_i = uv_i - uv_0
    # target frame from the *relabelled* angles directly (angle(u)/4 would re-wrap them and undo the relabelling)
    sc = np.ones(nF) if Hs is None else np.exp(-Hs[F].mean(1))
    T = np.stack([np.stack([np.cos(th), np.sin(th)], -1), np.stack([-np.sin(th), np.cos(th)], -1)], -2)
    T = T * sc[:, None, None]
    T = T / np.sqrt(np.average((T ** 2).sum((1, 2)), weights=mesh.area) / 2) / h
    sw = np.sqrt(mesh.area)
    nU = 2 * nC
    rows, cols, vals, rhs = [], [], [], []
    r0 = 0
    for r in range(2):            # uv component
        for c in range(2):        # gradient component
            # G[r,c] = (uv1-uv0)[r] Einv[0,c] + (uv2-uv0)[r] Einv[1,c]
            co1, co2 = Einv[:, 0, c], Einv[:, 1, c]
            ridx = r0 + np.arange(nF)
            rows += [ridx, ridx, ridx]
            cols += [2 * copy[:, 1] + r, 2 * copy[:, 2] + r, 2 * copy[:, 0] + r]
            vals += [sw * co1, sw * co2, -sw * (co1 + co2)]
            rhs.append(sw * T[:, r, c]); r0 += nF
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0, nU))
    b = np.concatenate(rhs)

    # cut constraints, per arc of the cut graph (maximal chains through non-singular degree-2 vertices,
    # along which the transition is the same):  uv(copy_g(v)) - R uv(copy_f(v)) - t_arc = 0
    ce = np.where(cut)[0]
    ev = np.stack([mesh.hv[canon[ce]], mesh.hw[canon[ce]]], 1)
    deg = np.bincount(ev.ravel(), minlength=len(V))
    uf_e = UF(len(ce))
    inc = {}
    for i, (v, w) in enumerate(ev):
        inc.setdefault(v, []).append(i); inc.setdefault(w, []).append(i)
    for v, es in inc.items():
        if deg[v] == 2 and sing[v] == 0:
            uf_e.union(es[0], es[1])
    arc_root = np.array([uf_e.find(i) for i in range(len(ce))])
    _, arc = np.unique(arc_root, return_inverse=True)
    nA = arc.max() + 1 if len(ce) else 0
    nT = 2 * nA
    arc_nodes = [set() for _ in range(nA)]
    for i, (v, w) in enumerate(ev):
        for x in (v, w):
            if deg[x] != 2 or sing[x] != 0:
                arc_nodes[arc[i]].add(int(x))
    # copies on the f / g side of each cut edge at each endpoint
    side = {}
    for i, ei in enumerate(ce):
        for v in ev[i]:
            side[(i, v)] = (copy[f[ei], np.where(F[f[ei]] == v)[0][0]], copy[g[ei], np.where(F[g[ei]] == v)[0][0]])
    # orient every cut edge consistently along its arc: sgn = +1 keeps (f side -> g side), -1 swaps them
    sgn = np.zeros(len(ce), int)
    for k in range(nA):
        es = list(np.where(arc == k)[0])
        sgn[es[0]] = 1
        stack = [es[0]]
        while stack:
            i = stack.pop()
            for v in ev[i]:
                if deg[v] == 2 and sing[v] == 0:
                    for j in inc[v]:
                        if j != i and sgn[j] == 0:
                            ai, bi = side[(i, v)] if sgn[i] > 0 else side[(i, v)][::-1]
                            aj, bj = side[(j, v)]
                            sgn[j] = 1 if (aj == ai and bj == bi) else -1
                            if sgn[j] < 0:
                                assert aj == bi and bj == ai
                            stack.append(j)
    cs, sn = rot(m2[ce])
    seen = set()
    crow, ccol, cval = [], [], []
    row = 0
    for i, ei in enumerate(ce):
        # uv_g = P^T uv_f with P^T = [c -s; s c]; reversed edges use uv_f = P uv_g
        Rm = np.array([[cs[i], -sn[i]], [sn[i], cs[i]]])
        if sgn[i] < 0:
            Rm = Rm.T
        for v in ev[i]:
            a, bb = side[(i, v)] if sgn[i] > 0 else side[(i, v)][::-1]
            key = (arc[i], a, bb)
            if key in seen:
                continue
            seen.add(key)
            for r in range(2):
                crow += [row, row, row, row]
                ccol += [2 * bb + r, 2 * a, 2 * a + 1, nU + 2 * arc[i] + r]
                cval += [1.0, -Rm[r, 0], -Rm[r, 1], -1.0]
                row += 1
    C = sp.csr_matrix((cval, (crow, ccol)), shape=(row, nU + nT))
    return A, b, C, copy, copy_vertex, nU, nT, arc_nodes



def solve_kkt(A, b, C, d, nU, nT, fixed_idx, fixed_val, reg=1e-9, eps=1e-10):
    n = nU + nT
    Q = sp.block_diag([A.T @ A + reg * sp.eye(nU), 1e-12 * sp.eye(nT)]).tocsr()
    q = np.concatenate([A.T @ b, np.zeros(nT)])
    if len(fixed_idx):
        Fm = sp.csr_matrix((np.ones(len(fixed_idx)), (np.arange(len(fixed_idx)), fixed_idx)), shape=(len(fixed_idx), n))
        Cf = sp.vstack([C, Fm]).tocsr()
        df = np.concatenate([d, fixed_val])
    else:
        Cf, df = C, d
    K = sp.bmat([[Q, Cf.T], [Cf, -eps * sp.eye(Cf.shape[0])]]).tocsc()
    x = spla.spsolve(K, np.concatenate([q, df]))
    return x[:n]


def quantise(mesh, theta, match, sing, order, parent, H=None, target_quads=7000, log=print):
    """Rounding that respects the dependencies between integers.

    The cut is a tree whose nodes are singular vertices and branch points, joined by arcs (chains of cut
    edges with one transition each). Every vertex copy ("wedge") at a node gets an integer position.
    Two nodes joined by an arc must not be rounded in the same batch: the arc's translation would be
    fixed independently from both ends. So the tree is rooted and processed by height, leaves first:
    nodes of equal height are never adjacent, and when a node is rounded, its already-processed children
    have fixed their arcs' translations to integers, so its wedges stay consistent and the remaining
    (parent) translation absorbs the closure around the node. One linear solve per tree level."""
    cut, th2, m2 = cut_and_relabel(mesh, theta, match, sing, order, parent)
    h = np.sqrt(mesh.area.sum() / target_quads)
    A, b, C, copy, copy_vertex, nU, nT, arc_nodes = build_system(mesh, th2, m2, cut, H, h, sing)
    d = np.zeros(C.shape[0])
    # cut tree over nodes
    nbr = {}
    for nodes in arc_nodes:
        nodes = list(nodes)
        if len(nodes) == 2:
            a, b2 = nodes
            nbr.setdefault(a, set()).add(b2); nbr.setdefault(b2, set()).add(a)
        elif len(nodes) == 1:
            nbr.setdefault(nodes[0], set())
    nodes = list(nbr)
    root = max(nodes, key=lambda v: len(nbr[v]))
    par, order_n = {root: None}, [root]
    for v in order_n:
        for w in nbr[v]:
            if w not in par:
                par[w] = v; order_n.append(w)
    height = {}
    for v in reversed(order_n):
        ch = [w for w in nbr[v] if par.get(w) == v]
        height[v] = 0 if not ch else 1 + max(height[w] for w in ch)
    copies_of = {}
    for c, v in enumerate(copy_vertex):
        if v in height:
            copies_of.setdefault(v, []).append(c)
    fixed_idx, fixed_val = np.zeros(0, int), np.zeros(0)
    x = solve_kkt(A, b, C, d, nU, nT, fixed_idx, fixed_val)
    levels = sorted(set(height.values()))
    for lev in levels:
        cs = [c for v in nodes if height[v] == lev for c in copies_of.get(v, [])]
        pick = np.setdiff1d(np.array([[2 * c, 2 * c + 1] for c in cs]).ravel(), fixed_idx)
        if len(pick) == 0:
            continue
        fixed_idx = np.concatenate([fixed_idx, pick]); fixed_val = np.concatenate([fixed_val, np.rint(x[pick])])
        x = solve_kkt(A, b, C, d, nU, nT, fixed_idx, fixed_val)
    viol = np.abs(C @ x).max()
    t = x[nU:]
    nonint = int((np.abs(t - np.rint(t)) > 1e-4).sum())
    log(f"    quantised: {len(nodes)} cut-tree nodes ({int((sing[nodes] != 0).sum())} singular), height "
        f"{max(levels)}, cut edges {cut.sum()}, constraint viol {viol:.1e}, non-integer translations {nonint}")
    uv = x[:nU].reshape(-1, 2)
    return uv[copy], cut, h          # (F,3,2) per-corner integer-grid map


def write_obj(path, V, F, cuv):
    with open(path, "w") as fh:
        for v in V:
            fh.write(f"v {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}\n")
        for t in cuv.reshape(-1, 2):
            fh.write(f"vt {t[0]:.12f} {t[1]:.12f}\n")
        for i, f in enumerate(F):
            fh.write(f"f {f[0] + 1}/{3 * i + 1} {f[1] + 1}/{3 * i + 2} {f[2] + 1}/{3 * i + 3}\n")


def write_vval(path, sing):
    with open(path, "w") as fh:
        fh.write('{"file_format":"VVAL","version":1}\n')
        fh.write(f"{len(sing)}\n")
        fh.write(" ".join(str(int(4 - k)) for k in sing) + "\n")


def read_poly_obj(path):
    V, P = [], []
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            V.append([float(x) for x in t[1:4]])
        elif t[0] == "f":
            P.append([int(x.split("/")[0]) - 1 for x in t[1:]])
    return np.array(V), P


def quad_metrics(V, P):
    nq = sum(len(p) == 4 for p in P)
    Q = np.array([p for p in P if len(p) == 4])
    out = {"faces": len(P), "quads": nq, "non_quads": len(P) - nq}
    if nq == 0:
        return out
    E = np.unique(np.sort(np.concatenate([np.stack([np.array(p), np.roll(p, -1)], 1) for p in P]), 1), axis=0)
    val = np.bincount(E.ravel(), minlength=len(V))
    used = val > 0
    out["vertices"] = int(used.sum())
    out["irregular"] = int(((val != 4) & used).sum())
    out["valence_hist"] = {int(k): int(c) for k, c in zip(*np.unique(val[used], return_counts=True))}
    P0, P1, P3 = V[Q], V[np.roll(Q, -1, 1)], V[np.roll(Q, 1, 1)]
    a, bb = P1 - P0, P3 - P0
    cosang = (a * bb).sum(2) / (np.linalg.norm(a, axis=2) * np.linalg.norm(bb, axis=2) + 1e-15)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    out["angle_dev_mean"] = float(np.abs(ang - 90).mean())
    out["corners_outside_60_120"] = float(((ang < 60) | (ang > 120)).mean())
    # scaled Jacobian per corner = sin(angle) for unit edges; report the min per quad
    sj = np.sqrt(np.maximum(0, 1 - cosang ** 2))
    out["scaled_jacobian_min_mean"] = float(sj.min(1).mean())
    L = np.linalg.norm(P1 - P0, axis=2)
    out["edge_len_ratio_p99_p1"] = float(np.quantile(L, 0.99) / np.quantile(L, 0.01))
    return out


def extract(mesh, theta, match, sing, order, parent, H=None, target_quads=7000, name="quad", log=print):
    QDIR.mkdir(parents=True, exist_ok=True)
    cuv, cut, h = quantise(mesh, theta, match, sing, order, parent, H, target_quads, log=log)
    tri = QDIR / f"{name}_igm.obj"
    vv = QDIR / f"{name}.vval"
    out = QDIR / f"{name}_quad.obj"
    write_obj(tri, mesh.V, mesh.F, cuv)
    write_vval(vv, sing)
    env = {"LD_LIBRARY_PATH": str(BIN)}
    res = subprocess.run([str(QEX), str(tri), str(out), str(vv)], capture_output=True, text=True, timeout=180, env=env)
    if res.returncode != 0 or not out.exists():
        raise RuntimeError(f"QEx failed: {res.stdout[-500:]} {res.stderr[-500:]}")
    Vq, Pq = read_poly_obj(out)
    return {"V": Vq, "P": Pq, "cuv": cuv, "cut": cut, "metrics": quad_metrics(Vq, Pq), "path": str(out)}
