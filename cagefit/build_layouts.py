"""V0 layouts: singularity sets -> fixed stage 2 (TC field, uniform size, MIQ/QEx) at several quad budgets.

Every generated layout uses the same recipe; only the singularity set changes:
  artist             SMPL artist irregular vertices (467)
  perturbed r{1,2,4} each artist singularity moved by a random walk of r vertex rings (index kept), 3 seeds
  random             same +/- counts per body group (head, torso, arms, hands, legs, feet), placed uniformly by area
                     within the group, 3 seeds. Breaks QEx (adjacent singularities); kept only for the record.
  spaced_random      as random, with a minimum spacing (also invalid, not built)
  segment_random     the random baseline used: each artist singularity moved, index kept, to a random spaced vertex of
                     its own skinning segment (55 segments), preserving per-segment index balance (see diag_igm.py)
  static curvature   singularities of the smooth curvature-aligned field (shape only)
  Marcias            singularities of the smooth stretch-aligned field (Marcias et al. 2013; motion features from
                     ../aaq deform_eval cache, subjects 03099 + 03100)
At each budget every set is simplified the same way first: opposite-sign pairs closer than one target quad edge
are cancelled (dipoles below the mesh resolution; the index sum stays 4 chi).
Native artist meshes (SMPL, Blender realistic, Blender stylized) are added as-is, projected onto the base surface.

    uv run build_layouts.py [--budgets 1000 2500 7000] [--seeds 3]
Writes out/layouts/<name>.npz (rest vertices V, polygons as flat `faces` + `sizes`) and skips layouts that already exist.
"""
import argparse
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from common import OUT, PATHS, A, Base, DE, FL, QM, read_smpl_artist_quads

LAY = OUT / os.environ.get("DQ_LAYOUT_DIR", "layouts")      # layouts_fine for the 20k rerun (2026-12-11)


def vertex_area(mesh):
    M = np.zeros(len(mesh.V))
    for k in range(3):
        np.add.at(M, mesh.F[:, k], mesh.area / 3)
    return M


def neighbours(F, nV):
    nb = [set() for _ in range(nV)]
    for k in range(3):
        for a, b in ((F[:, k], F[:, (k + 1) % 3]),):
            for x, y in zip(a, b):
                nb[x].add(y)
                nb[y].add(x)
    return [np.array(sorted(s)) for s in nb]


def cancel_dipoles(n, V, radius):
    """Greedily cancel the closest opposite-sign pairs closer than `radius` (Euclidean, rest pose)."""
    n = n.copy()
    while True:
        p, m = np.where(n > 0)[0], np.where(n < 0)[0]
        if len(p) == 0 or len(m) == 0:
            return n
        d, j = cKDTree(V[m]).query(V[p])
        i = int(np.argmin(d))
        if d[i] >= radius:
            return n
        n[p[i]] -= 1
        n[m[j[i]]] += 1


_GRAPH = {}


def _edge_graph(V, F):
    key = (id(V), len(V), len(F))
    if key not in _GRAPH:
        import scipy.sparse as sp
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        G = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(len(V), len(V))).tocsr()
        _GRAPH[key] = G.maximum(G.T)
    return _GRAPH[key]


def spread_same_sign(n, V, F, hmin, max_move=2.0):
    """(2026-12-12) Minimum spacing between same-sign singularities, applied after cancel_dipoles in stage 2.
    At 20k quads (h = 9.4 mm) the fingertip / toe holes all sat at 4-8 same-sign singularities packed within one quad
    width (pairwise 4-13 mm): no integer-grid map can place them, MIQ folds, QEx leaves a hole. Greedy: take the
    closest same-sign pair (< hmin, Euclidean); move the member with more singular neighbours within hmin to the free
    vertex within geodesic distance max_move * hmin (edge graph, so it cannot jump between fingers) that maximises its
    distance to every other singularity; skip the pair if no candidate improves it. Indices are moved, never changed,
    so the index sum (Poincare-Hopf) is preserved. Returns (n, number of moves)."""
    from scipy.sparse.csgraph import dijkstra
    n = n.copy()
    G = _edge_graph(V, F)
    stuck, moves = set(), 0
    for _ in range(10 * int((n != 0).sum())):
        S = np.where(n != 0)[0]
        tree = cKDTree(V[S])
        best = None
        for a, b in tree.query_pairs(hmin):
            va, vb = S[a], S[b]
            if np.sign(n[va]) != np.sign(n[vb]) or (va, vb) in stuck:
                continue
            d = np.linalg.norm(V[va] - V[vb])
            if best is None or d < best[0]:
                best = (d, va, vb)
        if best is None:
            return n, moves
        d0, va, vb = best
        crowd = lambda v: len(tree.query_ball_point(V[v], hmin))
        v = va if crowd(va) >= crowd(vb) else vb
        dist = dijkstra(G, indices=v, limit=max_move * hmin)
        cand = np.where(np.isfinite(dist) & (n == 0))[0]
        others = S[S != v]
        if len(cand) == 0:
            stuck.add((va, vb))
            continue
        sc = cKDTree(V[others]).query(V[cand])[0]
        k = int(np.argmax(sc))
        if sc[k] <= d0 + 1e-9:
            stuck.add((va, vb))
            continue
        n[cand[k]] = n[v]
        n[v] = 0
        moves += 1
    return n, moves


def stage2_set(base, n0, h):
    """singularity set as QEx receives it: map to the stage-2 mesh, cancel dipoles closer than h, and (DQ_SPREAD=1)
    spread same-sign singularities closer than h"""
    n = cancel_dipoles(base.to_stage2(n0), base.V2, h)
    if os.environ.get("DQ_SPREAD", "") not in ("", "0"):
        n, k = spread_same_sign(n, base.V2, base.F2, h)
        print(f"    spread: {k} same-sign singularities moved", flush=True)
    return n


def perturb(n, nb, rings, rng):
    out = np.zeros_like(n)
    for v in np.where(n != 0)[0]:
        for _ in range(100):
            w = v
            for _ in range(rings):
                w = rng.choice(nb[w])
            if out[w] == 0:
                break
        out[w] += n[v]
    return out


def random_set(n, group_v, area, rng):
    out = np.zeros_like(n)
    for g in np.unique(group_v):
        idx = np.where(group_v == g)[0]
        k = n[idx]
        plus, minus = int(k[k > 0].sum()), int(-k[k < 0].sum())
        pick = rng.choice(idx, size=plus + minus, replace=False, p=area[idx] / area[idx].sum())
        out[pick[:plus]] = 1
        out[pick[plus:]] = -1
    assert out.sum() == n.sum()
    return out


def spaced_random_set(n, group_v, area, V, rng, frac=0.5):
    """Like random_set, but no two singularities closer than `frac` x the artist set's median nearest-neighbour
    distance within that body group (artist singularities are never adjacent; unspaced random sets break QEx)."""
    out = np.zeros_like(n)
    for g in np.unique(group_v):
        idx = np.where(group_v == g)[0]
        k = n[idx]
        sv = idx[k != 0]
        if len(sv) == 0:
            continue
        dmin = frac * (np.median(cKDTree(V[sv]).query(V[sv], k=2)[0][:, 1]) if len(sv) > 1 else 0.05)
        want = [1] * int(k[k > 0].sum()) + [-1] * int(-k[k < 0].sum())
        rng.shuffle(want)
        chosen = []
        for sign in want:
            for _ in range(2000):
                v = rng.choice(idx, p=area[idx] / area[idx].sum())
                if out[v] == 0 and (not chosen or np.min(np.linalg.norm(V[chosen] - V[v], axis=1)) >= dmin):
                    break
            out[v] += sign
            chosen.append(v)
    assert out.sum() == n.sum()
    return out


BODY_GROUPS = (1, 2, 4)  # torso, arms, legs in common.GROUPS order (head 0, hands 3, feet 5 stay artist)


def body_random_set(n, group_v, area, V, rng, frac=0.5):
    """Artist singularities kept on head, hands and feet; body ones (torso, arms, legs) re-placed at random with
    spacing, same +/- counts per group. The V0 metric is measured on the body only."""
    keep = ~np.isin(group_v, BODY_GROUPS)
    out = np.where(keep, n, 0)
    body_only = np.where(keep, 0, n)
    gv = np.where(keep, -1, group_v)
    r = spaced_random_set(body_only, gv, area, V, rng, frac)
    return out + r


def segment_random_set(n, seg_v, area, V, rng, frac=0.5):
    """Each artist singularity moved, with its exact index, to a random vertex of the same skinning segment (dominant
    SMPL-X joint: left forearm, right thigh, each finger bone, ...), area-weighted, at least `frac` x the segment's
    artist nearest-neighbour spacing from the others. Keeps per-segment index balance, which tube-shaped segments need
    for an integrable field (see diag_igm.py: coarser randomisation gives H ranges of 13-65 and folded maps)."""
    out = np.zeros_like(n)
    for g in np.unique(seg_v):
        idx = np.where(seg_v == g)[0]
        sv = idx[n[idx] != 0]
        if len(sv) == 0:
            continue
        dmin = frac * (np.median(cKDTree(V[sv]).query(V[sv], k=2)[0][:, 1]) if len(sv) > 1 else 0.0)
        chosen = []
        for v0 in rng.permutation(sv):
            for _ in range(5000):
                v = rng.choice(idx, p=area[idx] / area[idx].sum())
                if out[v] == 0 and (not chosen or np.min(np.linalg.norm(V[chosen] - V[v], axis=1)) >= dmin):
                    break
            out[v] = n[v0]
            chosen.append(v)
    assert out.sum() == n.sum()
    return out


def singularity_sets(base, seeds):
    mesh = base.mesh_orig                     # sets are defined on the SMPL vertices; see Base.to_stage2
    art = A.load_artist(len(base.V))
    rng = np.random.default_rng(0)
    nb = neighbours(base.F, len(base.V))
    area = vertex_area(mesh)
    sets = {"artist": art}
    for r in (1, 2, 4):
        for s in range(seeds):
            sets[f"perturbed_r{r}_s{s}"] = perturb(art, nb, r, rng)
    # random / spaced_random / body_random (coarse-group randomisation) are physically invalid controls: they break
    # per-segment Gauss-Bonnet balance on the limbs (H ranges 13-65, folded maps). Kept as functions, not built.
    rng4 = np.random.default_rng(3)
    for s in range(seeds):
        sets[f"segment_random_s{s}"] = segment_random_set(art, base.joint_v, area, base.V, rng4)
    qc, sc = mesh.curvature_field()
    sets["static_curvature"] = mesh.singularities(mesh.solve_field(qc, sc, 0.5))
    feat = AAQ_FEATURES
    if feat.exists():
        f = np.load(feat)
        sets["marcias"] = mesh.singularities(mesh.solve_field(f["q"], f["sw"], 0.5))
    else:
        print(f"no {feat}; skipping the Marcias set (run ../aaq/deform_eval.py once)")
    for k, n in sets.items():
        assert n.sum() == 4 * mesh.chi, (k, n.sum())
    return sets, (qc, sc) if not base.remesh else base.mesh.curvature_field()


AAQ_FEATURES = DE.OUT / "features_lbs_stride20.npz"


def _integrate(self, omega, tol=1e-4):
    """FieldBuilder.integrate with a looser flatness tolerance (1e-6 there): accumulated round-off along long BFS
    paths reached 2e-6 for a valid set. Integer jumps are still exact (residual << pi/4)."""
    rho = self.da + omega / 4
    th = np.zeros(len(self.mesh.F))
    for x in self.order[1:]:
        p, e, s = self.parent[x]
        th[x] = th[int(p)] + s * rho[int(e)]
    res = th[self.g] - th[self.f] - rho
    jumps = np.rint(res / (np.pi / 2))
    resid = np.abs(res - jumps * np.pi / 2).max()
    if resid > tol:
        raise RuntimeError(f"connection not flat (residual {resid:.2e}); invalid singularity set?")
    return th, jumps


FL.FieldBuilder.integrate = _integrate


def extract(base, n, rot, tq, name):
    fb = base.fb
    try:
        fld = fb.build(n, "tc", rotate_to=rot)
    except Exception as e:
        print(f"    field failed for {name}: {e}", flush=True)
        return None, None
    for t in (tq, int(tq * 1.15), int(tq * 0.87)):
        try:
            qm = QM.extract(base.mesh, fld["theta"], fld["match"], n, fb.order, fb.parent, None, t, name,
                            log=lambda *s: None)
            return qm, t
        except Exception as e:
            print(f"    QEx failed for {name} at {t} quads: {str(e)[-90:]}", flush=True)
    return None, None


def matched_extract(base, n, rot, B, name, tol, tries=3):
    """Extract, then rescale the requested quad count by B / obtained until the output is within tol of B (a badly
    placed set distorts the integer-grid map, so QEx returns far fewer, larger quads than requested)."""
    best, tq = None, B
    for _ in range(tries):
        qm, t = extract(base, n, rot, tq, name)
        if qm is None:
            break
        got = qm["metrics"]["quads"] + qm["metrics"]["non_quads"]
        if best is None or abs(got / B - 1) < abs(best[2] / B - 1):
            best = (qm, t, got)
        if abs(got / B - 1) <= tol:
            break
        tq = int(t * B / max(got, 1))
    if best is None or os.environ.get("DQ_GATE_RETRY", "") in ("", "0"):
        return (best[0], best[1]) if best else (None, None)
    # (2026-12-12) validity is part of extraction, identically for every method: if the mesh is not one closed sphere,
    # re-extract at requests t * (1 +- 0.03 k) and keep the first closed result within tol of B. Holes at 20k come
    # from MIQ's integer rounding near crowded singularities and flip with small input changes.
    from fine_pilot import topology
    closed = lambda qm: (lambda t: t["pieces"] == 1 and t["boundary_edges"] == 0 and t["nonmanifold_edges"] == 0
                         and t["euler"] == 2)(topology(qm["V"], [list(p) for p in qm["P"]]))
    qm0, t0 = best[0], best[1]
    if closed(qm0):
        return qm0, t0
    for f in (1.03, 0.97, 1.06, 0.94, 1.09, 0.91):
        qm, t = extract(base, n, rot, int(t0 * f), name)
        if qm is None:
            continue
        got = qm["metrics"]["quads"] + qm["metrics"]["non_quads"]
        ok = abs(got / B - 1) <= tol and closed(qm)
        print(f"    gate retry request {int(t0 * f)}: {got} faces, {'closed' if ok else 'not closed / off budget'}",
              flush=True)
        if ok:
            return qm, t
    return qm0, t0


def project_rest(base, P):
    f, b, d = DE.closest_on_tris(P, base.V, base.F)
    return (base.V[base.F[f]] * b[..., None]).sum(1), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500, 7000])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.10, help="accepted relative deviation from the quad budget")
    a = ap.parse_args()
    LAY.mkdir(parents=True, exist_ok=True)
    QM.QDIR = OUT / "qex"
    t0 = time.time()
    base = Base()
    sets, rot = singularity_sets(base, a.seeds)
    np.savez(OUT / "singularity_sets.npz", **sets)

    # native artist meshes
    natives = {"native_artist_smpl": (base.V, [list(q) for q in read_smpl_artist_quads()])}
    for tag in ("blender_realistic", "blender_stylized"):
        r = np.load(PATHS.CONSENSUS / f"reg_{tag}.npz", allow_pickle=True)
        canon = (base.rig.X0[base.rig.FX[r["face"]]] * r["bary"][..., None]).sum(1)
        P, d = project_rest(base, canon)
        natives[f"native_artist_{tag}"] = (P, [list(f) for f in r["F"]])
    for name, (P, polys) in natives.items():
        path = LAY / f"{name}.npz"
        if not path.exists():
            np.savez(path, V=P, faces=np.concatenate(polys).astype(np.int64), sizes=[len(p) for p in polys], budget=0,
                     group=name, nsing=-1)
        print(f"{name}: {len(polys)} faces", flush=True)

    for B in a.budgets:
        h = np.sqrt(base.mesh.area.sum() / B)
        for name, n0 in sets.items():
            path = LAY / f"{name}_q{B}.npz"
            if path.exists():
                d = np.load(path)
                if bool(d["failed"]) or abs(len(d["sizes"]) / B - 1) <= a.tol:
                    continue
                print(f"    re-extracting {path.stem}: {len(d['sizes'])} quads for budget {B}", flush=True)
            n = stage2_set(base, n0, h)
            qm, t = matched_extract(base, n, rot, B, f"{name}_q{B}", a.tol)
            if qm is None:
                np.savez(path, failed=True, budget=B, group=name)
                continue
            Q = [p for p in qm["P"]]
            P, d = project_rest(base, qm["V"])
            np.savez(path, V=P, faces=np.concatenate(Q).astype(np.int64), sizes=[len(p) for p in Q], budget=B, group=name,
                     nsing=int((n != 0).sum()), nsing_input=int((n0 != 0).sum()), target_quads=t, failed=False)
            m = qm["metrics"]
            print(f"[{time.time() - t0:5.0f}s] q{B} {name:22s} sing {int((n0 != 0).sum())}->{int((n != 0).sum())} "
                  f"quads {m['quads']} (+{m['non_quads']}) irregular {m['irregular']}", flush=True)


if __name__ == "__main__":
    main()
