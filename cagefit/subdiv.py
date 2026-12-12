"""Catmull-Clark subdivision as a sparse linear operator (output is all quads). Boundary and non-manifold edges use
the crease/boundary rules (edge midpoint; boundary vertex (6P + b1 + b2)/8), so QEx output with small holes works.

    S, faces2 = catmull_clark(n_vertices, faces, levels=2)   # subdivided points = S @ P
"""
import numpy as np
import scipy.sparse as sp


def _level(nV, faces):
    nF = len(faces)
    rows, cols, vals = [], [], []
    for f, poly in enumerate(faces):
        k = len(poly)
        rows += [f] * k
        cols += list(poly)
        vals += [1.0 / k] * k
    A_face = sp.csr_matrix((vals, (rows, cols)), shape=(nF, nV))

    # undirected edges and their (two) faces
    he = [(poly[i], poly[(i + 1) % len(poly)], f) for f, poly in enumerate(faces) for i in range(len(poly))]
    key = {}
    ef = []
    for a, b, f in he:
        e = (a, b) if a < b else (b, a)
        if e not in key:
            key[e] = len(key)
            ef.append([])
        ef[key[e]].append(f)
    nE = len(key)
    E = np.array(list(key.keys()))
    inner = np.array([len(x) == 2 for x in ef])          # boundary (1 face) and non-manifold (>2) edges: crease rule
    E_mid = sp.csr_matrix((np.full(2 * nE, 0.5), (np.repeat(np.arange(nE), 2), E.ravel())), shape=(nE, nV))
    ie = np.where(inner)[0]
    EF = np.array([ef[i] for i in ie]).reshape(-1, 2)
    E_fac = sp.csr_matrix((np.full(2 * len(ie), 0.5), (np.repeat(ie, 2), EF.ravel())), shape=(nE, nF))
    A_edge = sp.diags(np.where(inner, 0.5, 1.0)) @ E_mid + 0.5 * (E_fac @ A_face)

    # vertex points: (F + 2R + (n-3)P) / n, n = valence
    VE = sp.csr_matrix((np.ones(2 * nE), (E.ravel(), np.repeat(np.arange(nE), 2))), shape=(nV, nE))
    VF = sp.csr_matrix((np.ones(sum(len(p) for p in faces)),
                        (np.concatenate([np.asarray(p) for p in faces]),
                         np.repeat(np.arange(nF), [len(p) for p in faces]))), shape=(nV, nF))
    n = np.asarray(VE.sum(1)).ravel()
    nf = np.asarray(VF.sum(1)).ravel()
    Favg = sp.diags(1 / nf) @ VF @ A_face
    Ravg = sp.diags(1 / n) @ VE @ E_mid
    A_vert = sp.diags(1 / n) @ (Favg + 2 * Ravg) + sp.diags((n - 3) / n)
    # boundary vertices: (6 P + b1 + b2) / 8 along the two boundary edges; other crease configurations stay fixed
    be = E[~inner]
    if len(be):
        nb = np.bincount(be.ravel(), minlength=nV)
        bv = nb > 0
        two = nb == 2
        rows_b = np.concatenate([be[:, 0], be[:, 1]])
        cols_b = np.concatenate([be[:, 1], be[:, 0]])
        keep = two[rows_b]
        Bnb = sp.csr_matrix((np.full(keep.sum(), 1 / 8), (rows_b[keep], cols_b[keep])), shape=(nV, nV))
        Bself = sp.diags(np.where(two, 6 / 8, 1.0) * bv)
        A_vert = sp.diags((~bv).astype(float)) @ A_vert + Bself + Bnb

    S = sp.vstack([A_vert, A_edge, A_face]).tocsr()
    new = []
    for f, poly in enumerate(faces):
        k = len(poly)
        for i in range(k):
            a, b, c = poly[(i - 1) % k], poly[i], poly[(i + 1) % k]
            e_in = key[(a, b) if a < b else (b, a)]
            e_out = key[(b, c) if b < c else (c, b)]
            new.append([b, nV + e_out, nV + nE + f, nV + e_in])
    return S, np.array(new, dtype=np.int64)


def catmull_clark(nV, faces, levels=2):
    S = sp.identity(nV, format="csr")
    F = [list(p) for p in faces]
    n = nV
    for _ in range(levels):
        Sl, Fq = _level(n, F)
        S = (Sl @ S).tocsr()
        F = Fq.tolist()
        n = Sl.shape[0]
    return S, np.asarray(F, dtype=np.int64)
