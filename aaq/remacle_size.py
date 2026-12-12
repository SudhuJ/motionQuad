"""Test 2c: is the quad size forced by the artist singularities the size that deformation asks for?

Jezdimirovic, Chemin & Remacle (arXiv 2210.02563, Sec. 3): for a prescribed singularity set {k_i} (quarter turns),
    -Lap H = K - (pi/2) sum_i k_i delta_i          (P1 FEM, cotan stiffness, angle-defect curvature K)
    grad theta = n x grad H   (relative to Levi-Civita)
gives a cross field with exactly those singularities that is integrable up to scale; L = exp(H) is the implied quad
edge length. By linearity H = H_K + H_s: H_K from the rest shape's curvature, H_s from the singularities.

Here, on SMPL topology (artist singularities are exact vertices), with PosePrior deformation carried over from SMPL-X
through our registration:
  checks   field vs artist quad-edge directions (should be ~7.5 deg on the body, as on dFAUST before);
           realised singularity indices vs prescribed;  H vs the artist's actual quad size.
  test     Spearman correlation on the moving body between the deformation-derived log size u_def = -log stretch
           (p95 over frames, clamped; smaller quads where skin stretches) and H, H_s, H_K.
  null     the same singularities relocated at random within their body region (indices kept), 100 draws:
           does the artist placement match deformation better than an arbitrary placement with the same budget?

    uv run remacle_size.py [--clip 03100/rom4 | all] [--stride 10] [--no-view]
Writes out/remacle_<clip>.json and out/remacle_<clip>.png.
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import spearmanr

from body_model import DATA, SMPLX, clips, load_clip
from deformation_map import principal_stretches
from singularity_overlay import BODY, REGIONS, face_region, to_vertices

OUT = Path(__file__).resolve().parent / "out"
QUAD_OBJ = DATA / "smpl_quad" / "smpl_template_quad.obj"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import paths as PATHS  # noqa: E402
REG_SRC = PATHS.CONSENSUS / "reg_smpl.npz"
REG = DATA / "smpl_quad" / "smpl_on_smplx.npz"


# ----------------------------------------------------------------------------------------------- data
def smpl_on_smplx():
    """SMPL vertex -> (SMPL-X face, barycentrics), cached pickle-free from our registration file."""
    if not REG.exists():
        d = np.load(REG_SRC, allow_pickle=True)  # our own file (ragged face list inside)
        np.savez(REG, face=d["face"].astype(np.int64), bary=d["bary"])
    d = np.load(REG)
    return d["face"], d["bary"]


def read_quads():
    Q = np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:]] for l in open(QUAD_OBJ) if l.startswith("f ")])
    return Q


def triangulate(Q, V):
    """Each quad -> 2 triangles along its shorter diagonal; returns triangles and the quad each came from."""
    d02 = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1)
    d13 = np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1)
    a = d02 <= d13
    T1 = np.where(a[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]])
    T2 = np.where(a[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])
    return np.concatenate([T1, T2]), np.concatenate([np.arange(len(Q))] * 2)


# ----------------------------------------------------------------------------------------------- mesh ops
class Mesh:
    def __init__(self, V, F):
        self.V, self.F = V, F
        nV = len(V)
        e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        nn = np.cross(e1, e2)
        self.area = 0.5 * np.linalg.norm(nn, axis=1)
        self.n = nn / (2 * self.area[:, None])
        self.x = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        self.y = np.cross(self.n, self.x)
        self.cent = V[F].mean(1)
        # undirected edges: f holds i->j with i<j, g holds j->i
        he = {}
        for t in range(len(F)):
            for k in range(3):
                he[(F[t, k], F[t, (k + 1) % 3])] = t
        E = np.array(sorted({(min(a, b), max(a, b)) for a, b in he}))
        assert all((a, b) in he and (b, a) in he for a, b in E), "mesh not closed / inconsistently oriented"
        self.E = E
        self.f = np.array([he[(a, b)] for a, b in E])
        self.g = np.array([he[(b, a)] for a, b in E])
        self.chi = nV - len(E) + len(F)
        # cotan stiffness (P1 FEM, unclipped) and lumped mass
        cot = np.zeros(len(E))
        eidx = {tuple(e): i for i, e in enumerate(E)}
        for k in range(3):
            o, i, j = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            a, b = V[i] - V[o], V[j] - V[o]
            c = (a * b).sum(1) / np.linalg.norm(np.cross(a, b), axis=1)
            for t in range(len(F)):
                cot[eidx[(min(i[t], j[t]), max(i[t], j[t]))]] += 0.5 * c[t]
        nE = len(E)
        C = sp.csr_matrix((np.r_[np.ones(nE), -np.ones(nE)],
                           (np.r_[E[:, 0], E[:, 1]], np.r_[np.arange(nE), np.arange(nE)])), shape=(nV, nE))
        self.L = (C @ sp.diags(cot) @ C.T).tocsc()  # = -Lap (integrated), PSD
        self.lu = spla.splu((self.L + 1e-10 * sp.eye(nV)).tocsc())
        self.M = np.zeros(nV)
        for k in range(3):
            np.add.at(self.M, F[:, k], self.area / 3)
        self.K = np.full(nV, 2 * np.pi)
        for k in range(3):
            o, i, j = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            a, b = V[i] - V[o], V[j] - V[o]
            ang = np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1))
            np.subtract.at(self.K, o, ang)
        # Levi-Civita transport angle f -> g across each edge (vector angles in per-face frames)
        e = V[E[:, 1]] - V[E[:, 0]]
        af = np.arctan2((e * self.y[self.f]).sum(1), (e * self.x[self.f]).sum(1))
        ag = np.arctan2((e * self.y[self.g]).sum(1), (e * self.x[self.g]).sum(1))
        self.da = ag - af
        self.mid = (V[E[:, 0]] + V[E[:, 1]]) / 2
        # spanning tree of the dual graph (faces)
        adj = [[] for _ in range(len(F))]
        for ei, (a_, b_) in enumerate(zip(self.f, self.g)):
            adj[a_].append((b_, ei, 1.0))
            adj[b_].append((a_, ei, -1.0))
        self.order, self.parent, seen = [0], np.full((len(F), 3), -1.0), np.zeros(len(F), bool)
        seen[0] = True
        dq = deque([0])
        while dq:
            u = dq.popleft()
            for w, ei, s in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    self.parent[w] = (u, ei, s)
                    self.order.append(w)
                    dq.append(w)

    def solve(self, rhs):
        assert abs(rhs.sum()) < 1e-6 * np.abs(rhs).sum(), "right-hand side must integrate to zero"
        h = self.lu.solve(rhs)
        return h - np.average(h, weights=self.M)

    def grad(self, h):
        F, V = self.F, self.V
        g = np.zeros((len(F), 3))
        for k in range(3):
            e = V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]]
            g += h[F[:, k]][:, None] * np.cross(self.n, e)
        return g / (2 * self.area[:, None])


# ----------------------------------------------------------------------------------------------- Remacle field
def remacle(mesh, k):
    """H (log quad size) and per-face cross angle theta for singularity indices k (quarter turns, per vertex)."""
    H = mesh.solve(mesh.K - np.pi / 2 * k)
    G = np.cross(mesh.n, mesh.grad(H))
    f, g = mesh.f, mesh.g
    om = (G[f] * (mesh.mid - mesh.cent[f])).sum(1) + (G[g] * (mesh.cent[g] - mesh.mid)).sum(1)
    rho = mesh.da + om
    th = np.zeros(len(mesh.F))
    for x in mesh.order[1:]:
        p, ei, s = mesh.parent[x]
        th[x] = th[int(p)] + s * rho[int(ei)]
    res = th[g] - th[f] - rho
    resid = np.abs(res - np.rint(res / (np.pi / 2)) * np.pi / 2).max()
    return H, th, resid


def realised_indices(mesh, th):
    """Cross-field index (quarter turns) at every vertex, from the field itself."""
    d = th[mesh.g] - th[mesh.f] - mesh.da
    d = (d + np.pi / 4) % (np.pi / 2) - np.pi / 4
    acc = np.zeros(len(mesh.V))
    np.add.at(acc, mesh.E[:, 1], d)
    np.subtract.at(acc, mesh.E[:, 0], d)
    for sgn in (1, -1):
        k = np.rint(4 * (mesh.K + sgn * acc) / (2 * np.pi)).astype(int)
        if k.sum() == 4 * mesh.chi:
            return k
    return np.rint(4 * (mesh.K + acc) / (2 * np.pi)).astype(int)


def artist_cross_angle(mesh, Q, quad_of_tri):
    d = mesh.V[Q[quad_of_tri, 1]] - mesh.V[Q[quad_of_tri, 0]]
    return np.arctan2((d * mesh.y).sum(1), (d * mesh.x).sum(1))


def cross_err_deg(th, phi, w):
    rot = np.angle(np.sum(w * np.exp(4j * (phi - th)))) / 4
    e = (4 * (th + rot - phi) + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(np.abs(e) / 4), rot


def artist_log_size(V, Q, M):
    s, c = np.zeros(len(V)), np.zeros(len(V))
    for k in range(4):
        a, b = Q[:, k], Q[:, (k + 1) % 4]
        L = np.log(np.linalg.norm(V[a] - V[b], axis=1))
        np.add.at(s, a, L); np.add.at(s, b, L); np.add.at(c, a, 1); np.add.at(c, b, 1)
    return s / c


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="03100/rom4")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--no-view", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    paths = clips() if a.clip == "all" else [p for p in clips() if a.clip in f"{p.parent.name}/{p.stem}"]
    model = SMPLX()
    FX = model.faces
    rface, rbary = smpl_on_smplx()
    Q = read_quads()
    # geometry: the SMPL template itself (the artist mesh), triangulated
    V = np.array([[float(t) for t in l.split()[1:4]] for l in open(QUAD_OBJ) if l.startswith("v ")])
    F, quad_of_tri = triangulate(Q, V)
    mesh = Mesh(V, F)

    # deformation: computed on SMPL-X (pooled over clips, each relative to its own rest), carried to SMPL
    # vertices through the registration (SMPL vertex -> SMPL-X face + barycentrics)
    LS = []  # clamped log max-stretch per frame and face, float32 (only this summary is needed here)
    for p in paths:
        c = load_clip(p, a.stride)
        v0 = model.rest(c["betas"])
        VP = model.forward(c["betas"], c["poses"], c["trans"])
        for s in range(0, len(VP), 64):
            s1, _ = principal_stretches(v0, VP[s:s + 64], FX)
            LS.append(np.log(np.clip(s1, 0.25, 4.0)).astype(np.float32))
        V0X = v0
    LS = np.concatenate(LS)
    nframes = len(LS)
    stretch_x = to_vertices(V0X, FX, np.percentile(LS, 95, axis=0).astype(np.float64))[0]
    del LS
    stretch_v = (stretch_x[FX[rface]] * rbary).sum(1)
    print(f"SMPL: {len(V)} V, {len(F)} tris (from {len(Q)} quads), chi={mesh.chi}, "
          f"min tri area {mesh.area.min() * 1e6:.2f} mm^2;  {nframes} frames from {len(paths)} clip(s)")

    val = np.zeros(len(V), int)
    for k in range(4):
        np.add.at(val, Q[:, k], 1)
    k_art = 4 - val
    print(f"artist singularities: {np.count_nonzero(k_art)}  (index sum {k_art.sum()} = 4 chi = {4 * mesh.chi})")

    u_def = -stretch_v
    log_art = artist_log_size(V, Q, mesh.M)

    # regions: SMPL vertex -> its SMPL-X host face's region
    vreg = face_region(model)[rface]
    body = np.isin(vreg, BODY)
    face_body = body[F].all(1)

    H, th, resid = remacle(mesh, k_art)
    H_K = mesh.solve(mesh.K - mesh.K.sum() * mesh.M / mesh.M.sum())
    H_s = H - H_K
    k_real = realised_indices(mesh, th)
    phi = artist_cross_angle(mesh, Q, quad_of_tri)
    err, rot = cross_err_deg(th, phi, mesh.area * face_body)
    th = th + rot
    print(f"connection flatness residual {resid:.1e} rad;  realised index != prescribed at "
          f"{int((k_real != k_art).sum())} vertices (of {np.count_nonzero(k_art)} singular)")
    print(f"field vs artist quad directions, body: median {np.median(err[face_body]):.1f} deg, "
          f"mean {np.average(err[face_body], weights=mesh.area[face_body]):.1f} deg")

    sp_ = lambda x, y, m=body: spearmanr(x[m], y[m])[0]
    rows = {
        "H vs artist log size (sanity)": sp_(H, log_art),
        "artist log size vs u_def": sp_(log_art, u_def),
        "H (full) vs u_def": sp_(H, u_def),
        "H_s (singularity part) vs u_def": sp_(H_s, u_def),
        "H_K (curvature part) vs u_def": sp_(H_K, u_def),
    }
    # null: relocate each artist singularity uniformly (area-weighted) within its region, keep indices
    sing = np.nonzero(k_art)[0]
    null = []
    regions = np.unique(vreg)
    pools = {r: np.nonzero(vreg == r)[0] for r in regions}
    for _ in range(a.draws):
        kr = np.zeros(len(V), int)
        for r in regions:
            sv = sing[vreg[sing] == r]
            if len(sv) == 0:
                continue
            pool = pools[r]
            pick = rng.choice(pool, len(sv), replace=False, p=mesh.M[pool] / mesh.M[pool].sum())
            kr[pick] = k_art[sv]
        Hr = mesh.solve(mesh.K - np.pi / 2 * kr)
        null.append((sp_(Hr - H_K, u_def), sp_(Hr, log_art), sp_(Hr, u_def)))
    null = np.array(null)
    pct_def = 100 * np.mean(null[:, 0] < rows["H_s (singularity part) vs u_def"])
    pct_art = 100 * np.mean(null[:, 1] < rows["H vs artist log size (sanity)"])
    pct_full = 100 * np.mean(null[:, 2] < rows["H (full) vs u_def"])
    rows["H_s vs H_K (do singularities cancel curvature?)"] = sp_(H_s, H_K)

    print(f"\nSpearman correlation on the moving body ({body.sum()} vertices):")
    for k, v in rows.items():
        print(f"  {k:36s} {v:+.3f}")
    print(f"  random relocation (same per-region indices, {a.draws} draws):")
    print(f"    H_s vs u_def        {null[:, 0].mean():+.3f} +- {null[:, 0].std():.3f}   artist beats {pct_def:.0f}% of draws")
    print(f"    H vs artist size    {null[:, 1].mean():+.3f} +- {null[:, 1].std():.3f}   artist beats {pct_art:.0f}% of draws")
    print(f"    H (full) vs u_def   {null[:, 2].mean():+.3f} +- {null[:, 2].std():.3f}   artist beats {pct_full:.0f}% of draws")
    per_region = {}
    for r in BODY:
        m = vreg == r
        if m.sum() > 50:
            per_region[r] = {"n_vertices": int(m.sum()), "n_singularities": int(np.count_nonzero(k_art[m])),
                             "H_s_vs_u_def": float(sp_(H_s, u_def, m)), "H_vs_artist_size": float(sp_(H, log_art, m)),
                             "artist_size_vs_u_def": float(sp_(log_art, u_def, m))}
    print("  per region:  H_s~u_def   H~artist size   artist size~u_def   (#singularities)")
    for r, d in per_region.items():
        print(f"    {r:20s} {d['H_s_vs_u_def']:+.2f}        {d['H_vs_artist_size']:+.2f}            "
              f"{d['artist_size_vs_u_def']:+.2f}          ({d['n_singularities']})")

    tag = "all" if a.clip == "all" else paths[0].parent.name + "_" + paths[0].stem.replace("_stageii", "")
    OUT.mkdir(exist_ok=True)
    res = {"clips": [f"{p.parent.name}/{p.stem}" for p in paths], "frames": int(nframes),
           "flatness_residual": float(resid), "index_mismatch": int((k_real != k_art).sum()),
           "field_err_body_median_deg": float(np.median(err[face_body])), "spearman_body": rows,
           "null_H_s_vs_u_def": [float(null[:, 0].mean()), float(null[:, 0].std()), pct_def],
           "null_H_vs_artist_size": [float(null[:, 1].mean()), float(null[:, 1].std()), pct_art],
           "null_H_vs_u_def": [float(null[:, 2].mean()), float(null[:, 2].std()), pct_full],
           "per_region": per_region}
    (OUT / f"remacle_{tag}.json").write_text(json.dumps(res, indent=1))
    plot(H, H_s, u_def, log_art, body, null, rows, OUT / f"remacle_{tag}.png", tag)
    print(f"\nwrote out/remacle_{tag}.json, out/remacle_{tag}.png")
    if a.no_view:
        return
    view(mesh, Q, k_art, k_real, H, H_K, H_s, u_def, log_art, th, phi, body)


def plot(H, H_s, u_def, log_art, body, null, rows, path, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    rk = lambda x: rankdata(x[body]) / body.sum()
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
    ax[0].hexbin(rk(log_art), rk(H), gridsize=35, cmap="viridis", mincnt=1)
    ax[0].set(xlabel="artist quad size (rank)", ylabel="H, size implied by artist singularities (rank)",
              title=f"H vs artist size: rho = {rows['H vs artist log size (sanity)']:+.3f}")
    ax[1].hexbin(rk(u_def), rk(log_art), gridsize=35, cmap="viridis", mincnt=1)
    ax[1].set(xlabel="deformation log size u_def (rank)", ylabel="artist quad size (rank)",
              title=f"artist size vs deformation: rho = {rows['artist log size vs u_def']:+.3f}")
    ax[2].hexbin(rk(u_def), rk(H), gridsize=35, cmap="viridis", mincnt=1)
    ax[2].set(xlabel="deformation log size u_def (rank)", ylabel="H (rank)",
              title=f"H vs deformation: rho = {rows['H (full) vs u_def']:+.3f}")
    for j, key, lab in [(1, "H vs artist log size (sanity)", "H vs artist size"), (2, "H (full) vs u_def", "H vs u_def")]:
        ax[3].hist(null[:, j], bins=25, alpha=0.5, color=f"C{j - 1}", label=f"random relocation: {lab}")
        ax[3].axvline(rows[key], c=f"C{j - 1}", lw=2, label=f"artist placement: {lab}")
    ax[3].set(xlabel="Spearman rho on the moving body", title="artist placement vs random relocation\n"
              "(same indices per region)")
    ax[3].legend(fontsize=7)
    fig.suptitle(f"Remacle implied size vs deformation, SMPL artist singularities ({tag})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def view(mesh, Q, k_art, k_real, H, H_K, H_s, u_def, log_art, th, phi, body):
    import polyscope as ps
    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    V, F = mesh.V, mesh.F
    m = ps.register_surface_mesh("SMPL rest (triangulated)", V, F, smooth_shade=True)
    z = lambda x: (x - np.median(x[body])) / (np.percentile(x[body], 95) - np.percentile(x[body], 5))
    m.add_scalar_quantity("H  implied log size (z)", z(H), enabled=True, cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("H_s  singularity part (z)", z(H_s), cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("H_K  curvature part (z)", z(H_K), cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("u_def  deformation log size (z)", z(u_def), cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("artist log quad size (z)", z(log_art), cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("H_s - u_def  (z-scored difference)", z(H_s) - z(u_def), cmap="coolwarm", vminmax=(-1, 1))
    m.add_scalar_quantity("moving body", body.astype(float), cmap="greys")
    vec = lambda t: np.stack([np.cos(t), np.sin(t)], 1)
    m.add_tangent_vector_quantity("Remacle cross field", vec(th), mesh.x, mesh.y, n_sym=4, defined_on="faces",
                                  enabled=True, length=0.006, radius=0.0006, color=(0.1, 0.1, 0.1))
    m.add_tangent_vector_quantity("artist quad directions", vec(phi), mesh.x, mesh.y, n_sym=4, defined_on="faces",
                                  length=0.006, radius=0.0006, color=(0.85, 0.5, 0.0))
    qm = ps.register_surface_mesh("artist quad mesh", V, Q, enabled=False, edge_width=1.0, color=(0.9, 0.9, 0.9))
    qm.set_edge_color((0.2, 0.2, 0.2))
    s = np.nonzero(k_art)[0]
    pc = ps.register_point_cloud("artist singularities", V[s], radius=0.0022)
    pc.add_color_quantity("valence 3 red / 5+ blue", np.where(k_art[s, None] > 0, [[.9, .15, .1]], [[.1, .3, .95]]),
                          enabled=True)
    bad = np.nonzero(k_real != k_art)[0]
    if len(bad):
        ps.register_point_cloud("index mismatches (realised != prescribed)", V[bad], radius=0.003,
                                color=(1.0, 0.85, 0.0), enabled=False)
    ps.show()


if __name__ == "__main__":
    main()
