"""Geometry preprocessing for the Winfree cross-field test (numpy only).

Conventions
-----------
Every vertex i has an intrinsic frame given by angle-scaled polar coordinates
of its one-ring (Knoppel et al. 2013): half-edge (i, j) has angle phi_ij,
the ring starts at ref[i] with angle 0. Cross fields are stored as
psi = 4 * theta in that frame. kappa_ij transports angles from i to j.

For ambient-space work (curvature, ground truth, rendering) we also use the
projected frame e1 = ref edge projected to the tangent plane, e2 = n x e1, and
map between the two by piecewise-linear interpolation over the one-ring.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import trimesh
from scipy.spatial import cKDTree

TAU = 2 * np.pi


def wrap(x):
    return (x + np.pi) % TAU - np.pi


def load(path):
    m = trimesh.load(path, process=False, force="mesh")
    return np.asarray(m.vertices, float), np.asarray(m.faces), m.euler_number


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True), fn


def build_connection(V, F):
    """Edges, transport kappa, per-vertex ordered rings and their scaled angles."""
    nv = len(V)
    nxt, corner = {}, {}
    for a, b, c in F:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            u, w = V[j] - V[i], V[k] - V[i]
            cos = u @ w / (np.linalg.norm(u) * np.linalg.norm(w))
            nxt[(i, j)] = k
            corner[(i, j)] = np.arccos(np.clip(cos, -1.0, 1.0))

    start = {}
    for i, j in nxt:
        start.setdefault(i, j)

    phi, rings, ring_phi = {}, [], []
    angle_sum = np.zeros(nv)
    ref = np.zeros(nv, dtype=int)
    for i in range(nv):
        j0 = start[i]
        ref[i] = j0
        ring, acc, j = [], [], j0
        a = 0.0
        while True:
            ring.append(j)
            acc.append(a)
            a += corner[(i, j)]
            j = nxt[(i, j)]
            if j == j0:
                break
        angle_sum[i] = a
        scaled = np.array(acc) * TAU / a
        for j, s in zip(ring, scaled):
            phi[(i, j)] = s
        rings.append(np.array(ring))
        ring_phi.append(scaled)

    edges = np.array(sorted({(min(i, j), max(i, j)) for i, j in phi}))
    kappa = np.array([phi[(j, i)] + np.pi - phi[(i, j)] for i, j in edges])
    face_kappa = np.array([[phi[(q, p)] + np.pi - phi[(p, q)] for p, q in ((a, b), (b, c), (c, a))]
                           for a, b, c in F])
    return dict(edges=edges, kappa=kappa, face_kappa=face_kappa, ref=ref, rings=rings,
                ring_phi=ring_phi, angle_sum=angle_sum)


def projected_frames(V, ref, n):
    e1 = V[ref] - V
    e1 -= (e1 * n).sum(1, keepdims=True) * n
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(n, e1)


class FrameMap:
    """Piecewise-linear map between projected (Euclidean) and scaled ring angles."""

    def __init__(self, V, conn, e1, e2):
        self.beta, self.phi = [], []
        for i, (ring, ph) in enumerate(zip(conn["rings"], conn["ring_phi"])):
            d = V[ring] - V[i]
            b = np.unwrap(np.arctan2(d @ e2[i], d @ e1[i]))
            b = np.maximum.accumulate(b - b[0])
            self.beta.append(np.r_[b, TAU])
            self.phi.append(np.r_[ph, TAU])

    def to_scaled(self, ang):
        return np.array([np.interp(a % TAU, b, p) for a, b, p in zip(ang, self.beta, self.phi)])

    def to_euclid(self, ang):
        return np.array([np.interp(a % TAU, p, b) for a, b, p in zip(ang, self.beta, self.phi)])


def principal_curvature(V, F, conn, n, e1, e2, smooth_iters=3):
    """Per-vertex shape operator from one-ring normal curvatures, smoothed in ambient space.

    Returns k1, k2 (|k1| >= |k2|) and the Euclidean angle of the k1 direction in (e1, e2).
    """
    nv = len(V)
    T = np.zeros((nv, 3, 3))
    for i, ring in enumerate(conn["rings"]):
        d = V[ring] - V[i]
        kn = 2 * (d @ n[i]) / (d * d).sum(1)
        t = d - np.outer(d @ n[i], n[i])
        x, y = t @ e1[i], t @ e2[i]
        r = np.hypot(x, y)
        x, y = x / r, y / r
        A = np.c_[x * x, 2 * x * y, y * y]
        a, b, c = np.linalg.lstsq(A, kn, rcond=None)[0]
        B = np.c_[e1[i], e2[i]]
        T[i] = B @ np.array([[a, b], [b, c]]) @ B.T

    edges = conn["edges"]
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]],
                                                  np.r_[edges[:, 1], edges[:, 0]])), (nv, nv)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(smooth_iters):
        T = 0.5 * T + 0.5 * (A @ T.reshape(nv, 9)).reshape(nv, 3, 3) / deg[:, None, None]

    k1 = np.zeros(nv)
    k2 = np.zeros(nv)
    ang = np.zeros(nv)
    for i in range(nv):
        B = np.c_[e1[i], e2[i]]
        M = B.T @ T[i] @ B
        w, U = np.linalg.eigh(0.5 * (M + M.T))
        o = np.argsort(-np.abs(w))
        k1[i], k2[i] = w[o]
        ang[i] = np.arctan2(U[1, o[0]], U[0, o[0]])
    return k1, k2, ang


def connection_laplacian(conn, nv):
    i, j = conn["edges"].T
    r = np.exp(4j * conn["kappa"])
    deg = np.bincount(i, minlength=nv) + np.bincount(j, minlength=nv)
    return sp.coo_matrix(
        (np.concatenate([deg, -r, -np.conj(r)]),
         (np.concatenate([np.arange(nv), j, i]), np.concatenate([np.arange(nv), i, j]))),
        shape=(nv, nv)).tocsc().astype(complex)


def knoppel_smoothest(conn, nv):
    _, vecs = sla.eigsh(connection_laplacian(conn, nv), k=1, sigma=-1e-6, which="LM")
    return np.angle(vecs[:, 0])


def knoppel_aligned(conn, nv, a, mu):
    """argmin_z  z* L z + mu * sum |z_i - a_i|^2   (a_i = r_i e^{i psi_ref}), then normalize."""
    L = connection_laplacian(conn, nv) + mu * sp.identity(nv, format="csc")
    z = sla.spsolve(L, mu * a)
    return np.angle(z)


def singularities(psi, F, face_kappa):
    """Index per face in units of 1/4 turn."""
    k = face_kappa
    d = sum(wrap(psi[F[:, (e + 1) % 3]] - psi[F[:, e]] - 4 * k[:, e]) for e in range(3)) / 4
    hol = wrap(k.sum(1))
    return np.rint((d + hol) / TAU * 4).astype(int)


def edge_energy(psi, conn):
    i, j = conn["edges"].T
    return np.sum(1 - np.cos(psi[j] - psi[i] - 4 * conn["kappa"]))


def features(V, F, conn, n, k1, k2, fn):
    """Frame-independent per-vertex scalars, multi-scale by graph diffusion."""
    nv = len(V)
    diag = np.linalg.norm(V.max(0) - V.min(0))
    slog = lambda x: np.sign(x) * np.log1p(np.abs(x) * diag / 10)
    aniso = (np.abs(k1) - np.abs(k2)) / (np.abs(k1) + np.abs(k2) + 1e-12)
    area = np.zeros(nv)
    for k in range(3):
        np.add.at(area, F[:, k], np.linalg.norm(fn, axis=1) / 6)
    gauss = (TAU - conn["angle_sum"]) / area * (diag / 10) ** 2
    # dihedral feature strength: max angle between vertex normal and incident face normals
    fnu = fn / np.linalg.norm(fn, axis=1, keepdims=True)
    feat = np.zeros(nv)
    for k in range(3):
        np.maximum.at(feat, F[:, k], 1 - (fnu * n[F[:, k]]).sum(1))
    base = np.c_[slog(k1), slog(k2), aniso, slog(0.5 * (k1 + k2)), np.tanh(gauss), feat * 5]
    edges = conn["edges"]
    A = sp.coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]],
                                                  np.r_[edges[:, 1], edges[:, 0]])), (nv, nv)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    out, cur = [base], base
    for steps in (4, 16):
        for _ in range(steps):
            cur = 0.5 * cur + 0.5 * (A @ cur) / deg[:, None]
        out.append(cur)
    return np.concatenate(out, 1).astype(np.float32), aniso


def read_quads(path):
    V, Q = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            Q.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.array(V), np.array(Q)


def quad_cross_field(V, n, e1, e2, fmap, QV, Q, samples=6):
    """Ground-truth psi at each triangle vertex from the nearest quad of a quad mesh.

    Returns psi (scaled frame), confidence in [0, 1], and the quad mesh's irregular
    vertices (position, index in quarter turns) for singularity-placement metrics.
    """
    s = (np.arange(samples) + 0.5) / samples
    uu, vv = np.meshgrid(s, s)
    uu, vv = uu.ravel(), vv.ravel()
    q0, q1, q2, q3 = (QV[Q[:, k]] for k in range(4))
    P = ((1 - uu)[None, :, None] * (1 - vv)[None, :, None] * q0[:, None]
         + uu[None, :, None] * (1 - vv)[None, :, None] * q1[:, None]
         + uu[None, :, None] * vv[None, :, None] * q2[:, None]
         + (1 - uu)[None, :, None] * vv[None, :, None] * q3[:, None])
    owner = np.repeat(np.arange(len(Q)), samples * samples)
    _, nearest = cKDTree(P.reshape(-1, 3)).query(V)
    q = owner[nearest]

    du = 0.5 * ((q1 - q0) + (q2 - q3))[q]
    dv = 0.5 * ((q3 - q0) + (q2 - q1))[q]
    qn = np.cross(du, dv)
    qn /= np.linalg.norm(qn, axis=1, keepdims=True) + 1e-12
    bu = np.arctan2((du * e2).sum(1), (du * e1).sum(1))
    bv = np.arctan2((dv * e2).sum(1), (dv * e1).sum(1))
    z = 0.5 * (np.exp(4j * bu) + np.exp(4j * (bv - np.pi / 2)))
    beta = np.angle(z) / 4
    psi = 4 * fmap.to_scaled(beta)
    conf = np.abs(z) * np.abs((qn * n).sum(1))

    nq = len(QV)
    val = np.bincount(Q.ravel(), minlength=nq)
    he = {}
    for f in Q:
        for k in range(4):
            a, b = f[k], f[(k + 1) % 4]
            he[(a, b)] = True
    boundary = np.zeros(nq, bool)
    for a, b in he:
        if (b, a) not in he:
            boundary[a] = boundary[b] = True
    irr = (val != 4) & ~boundary & (val > 0)
    return psi, conf, QV[irr], 4 - val[irr]
