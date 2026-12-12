"""Per-shape, self-supervised cross fields (NeurCross-style setup: no dataset, no ground truth).

All three solvers minimise the same objective on one mesh:
    L(psi) = sum_e (1 - cos(psi_j - psi_i - 4 kappa_ij))  +  mu * sum_i aniso_i (1 - cos(psi_i - psi_ref_i))
  knoppel : convex relaxation of L (one sparse solve; Knoppel et al. 2013 with curvature alignment)
  flow    : plain oscillator gradient flow on L from the Knoppel field (option A, no network)
  winfree : per-shape Winfree network, parameters optimised so its dynamics settle at low L (option B)

Each field goes through NeurCross's extractor (libigl MIQ + libQEx) at FEQ's face budget, on the
same normalised (and, above 25k faces, QSlim-decimated) input that NeurCross uses.

usage: python fit.py <mesh> [<mesh> ...] [--mu 0.05] [--hidden 8] ...
writes fit_runs/<mesh>/ and benchmark/results/{knoppel_aligned,osc_flow,winfree}/<mesh>.obj
"""
import argparse
import csv
import json
import os
import subprocess
import time

import igl
import numpy as np
import torch
import trimesh

import geometry as G
from model import Mesh, WinfreeCrossField

import sys  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

# only the standalone winfree benchmark (main) uses these; viewer/cagefit use flow() alone
ROOT = os.environ.get("WINFREE_ROOT", str(paths.TOOLS / "winfree_benchmark"))
EXTRACT = str(paths.NEURCROSS_EXTRACT)
RESULTS = f"{ROOT}/benchmark/results"
HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACT_TIMEOUT = 300


def neurcross_input(m, out_dir):
    """Same normalisation + decimation as benchmark/tools/neurcross_prep.py, written to out_dir."""
    V, F = igl.read_triangle_mesh(f"{ROOT}/feq_data/{m}.obj")
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    lo, hi = V.min(0), V.max(0)
    center, scale = 0.5 * (lo + hi), float((hi - lo).max())
    Vn = (V - center) / scale
    decimated = False
    if len(F) > 25000:
        Vd, Fd, _, _ = igl.qslim(np.asfortranarray(Vn), np.asfortranarray(F.astype(np.int32)), 20000)
        md = trimesh.Trimesh(np.asarray(Vd, dtype=np.float64), np.asarray(Fd, dtype=np.int64), process=True)
        md.remove_unreferenced_vertices()
        Vn, F = np.asarray(md.vertices), np.asarray(md.faces)
        decimated = True
    path = os.path.join(out_dir, f"{m}_norm.obj")
    igl.write_triangle_mesh(path, Vn, F)
    json.dump({"center": center.tolist(), "scale": scale, "decimated": decimated},
              open(os.path.join(out_dir, "transform.json"), "w"))
    return path, center, scale


def geometry(path, mu):
    V, F, chi = G.load(path)
    conn = G.build_connection(V, F)
    n, fn = G.vertex_normals(V, F)
    e1, e2 = G.projected_frames(V, conn["ref"], n)
    fmap = G.FrameMap(V, conn, e1, e2)
    k1, k2, ang = G.principal_curvature(V, F, conn, n, e1, e2)
    feats, aniso = G.features(V, F, conn, n, k1, k2, fn)
    psi_ref = 4 * fmap.to_scaled(ang)
    psi_k = G.knoppel_aligned(conn, len(V), aniso * np.exp(1j * psi_ref), mu)
    return dict(V=V, F=F, chi=chi, n=n, fn=fn, e1=e1, e2=e2, fmap=fmap, feats=feats, aniso=aniso,
                psi_ref=psi_ref, psi_knoppel=psi_k, **conn)


def objective(psi, M, mu):
    D = psi[M.j] - psi[M.i] - M.kappa4
    smooth = (1 - torch.cos(D)).sum()
    align = (M.aniso * (1 - torch.cos(psi - M.psi_ref))).sum()
    return smooth + mu * align, smooth, align


def flow(M, psi, mu, gamma=0.05, max_steps=20000, tol=1e-4):
    """Option A: gradient flow on L (Kuramoto + transport + curvature pinning)."""
    for t in range(max_steps):
        D = psi[M.j] - psi[M.i] - M.kappa4
        s = torch.sin(D)
        v = torch.zeros_like(psi).index_add(0, M.i, s).index_add(0, M.j, -s)
        v = v - mu * M.aniso * torch.sin(psi - M.psi_ref)
        psi = psi + gamma * v
        if t % 100 == 0 and v.abs().max() < tol:
            break
    return psi, t + 1


def fit_winfree(M, psi0, mu, args):
    """Option B: optimise one network for this shape so its dynamics settle at low L."""
    torch.manual_seed(0)
    net = WinfreeCrossField(M.feats.shape[1], hidden=args.hidden, layers=args.layers, steps=args.steps,
                            harmonics=args.harmonics).double()
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    best, best_L, curve = None, np.inf, []
    for it in range(args.iters):
        psi = net(M, psi0)
        L, _, _ = objective(psi, M, mu)
        opt.zero_grad()
        (L / len(M.i)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        curve.append(L.item())
        if L.item() < best_L:
            best_L, best = L.item(), {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)

    # voting over perturbed starts, judged by the shape's own objective
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        cands = []
        for k in range(args.votes):
            start = psi0 if k == 0 else psi0 + args.sigma * torch.randn(psi0.shape, generator=g, dtype=psi0.dtype)
            psi = net(M, start)
            cands.append((objective(psi, M, mu)[0].item(), k, psi))
    Lv, kbest, psi = min(cands, key=lambda c: c[0])
    return psi, dict(params=nparam, curve=curve, vote_L=[c[0] for c in cands], vote_pick=kbest)


def face_crossfield(d, psi):
    """Per-vertex psi -> per-face (alpha, beta) unit vectors, NeurCross's file format."""
    V, F = d["V"], d["F"]
    th = d["fmap"].to_euclid(psi / 4)
    dv = np.cos(th)[:, None] * d["e1"] + np.sin(th)[:, None] * d["e2"]
    nf = d["fn"] / np.linalg.norm(d["fn"], axis=1, keepdims=True)
    u = V[F[:, 1]] - V[F[:, 0]]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(nf, u)
    z = np.zeros(len(F), complex)
    for k in range(3):
        c = dv[F[:, k]]
        z += np.exp(4j * np.arctan2((c * w).sum(1), (c * u).sum(1)))
    a = np.angle(z) / 4
    alpha = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
    return np.c_[alpha, np.cross(nf, alpha)]


def extract(d, psi, mesh_path, out_obj, target, center, scale, log):
    cf = out_obj.replace(".obj", "_crossfield.txt")
    np.savetxt(cf, face_crossfield(d, psi))
    tmp = out_obj.replace(".obj", "_norm.obj")
    t0 = time.time()
    try:
        r = subprocess.run([EXTRACT, mesh_path, cf, tmp, str(target)], capture_output=True, text=True,
                           timeout=EXTRACT_TIMEOUT)
    except subprocess.TimeoutExpired:
        return dict(ok=False, extract_seconds=time.time() - t0, tail=f"timeout after {EXTRACT_TIMEOUT}s")
    dt = time.time() - t0
    open(log, "w").write(r.stdout + r.stderr)
    if r.returncode != 0 or not os.path.exists(tmp):
        return dict(ok=False, extract_seconds=dt, tail=(r.stdout + r.stderr)[-300:])
    lines = open(tmp).read().splitlines()
    nf = nonquad = 0
    with open(out_obj, "w") as fo:
        for line in lines:
            if line.startswith("v "):
                p = np.array([float(x) for x in line.split()[1:4]]) * scale + center
                fo.write("v %.12g %.12g %.12g\n" % tuple(p))
            elif line.startswith("f "):
                idx = [x.split("/")[0] for x in line.split()[1:]]
                nf += 1
                nonquad += len(idx) != 4
                fo.write("f " + " ".join(idx) + "\n")
    return dict(ok=True, extract_seconds=dt, faces=nf, nonquad=nonquad)


def write_timing(method, m, train_s, extract_s, faces, note):
    os.makedirs(f"{RESULTS}/{method}", exist_ok=True)
    path = f"{RESULTS}/{method}/timings.csv"
    rows = []
    if os.path.exists(path):
        rows = [r for r in csv.DictReader(open(path)) if r["model"] != m]
    rows.append(dict(model=m, train_seconds=f"{train_s:.3f}", extract_seconds=f"{extract_s:.3f}",
                     faces=faces, notes=note))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "train_seconds", "extract_seconds", "faces", "notes"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meshes", nargs="+")
    ap.add_argument("--mu", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=8)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--harmonics", type=int, default=2)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--votes", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    for m in args.meshes:
        out = os.path.join(HERE, "fit_runs", m)
        os.makedirs(out, exist_ok=True)
        rec = dict(mesh=m, args=vars(args))

        t0 = time.time()
        mesh_path, center, scale = neurcross_input(m, out)
        d = geometry(mesh_path, args.mu)
        t_geo = time.time() - t0
        M = Mesh(d, "cpu", torch.float64)
        rec.update(V=len(d["V"]), F=len(d["F"]), chi=int(d["chi"]), geometry_seconds=t_geo)

        fields, times = {}, {}
        fields["knoppel_aligned"] = torch.as_tensor(d["psi_knoppel"])
        times["knoppel_aligned"] = 0.0  # included in geometry_seconds (one sparse solve)

        t0 = time.time()
        fields["osc_flow"], nsteps = flow(M, fields["knoppel_aligned"].clone(), args.mu)
        times["osc_flow"] = time.time() - t0
        rec["osc_flow_steps"] = nsteps

        t0 = time.time()
        fields["winfree"], info = fit_winfree(M, fields["knoppel_aligned"], args.mu, args)
        times["winfree"] = time.time() - t0
        rec["winfree"] = info

        target = sum(1 for l in open(f"{ROOT}/GEL/feq_res/one-pass/{m}-ps-out.obj") if l.startswith("f"))
        rec["methods"] = {}
        for k, psi in fields.items():
            with torch.no_grad():
                L, sm, al = (x.item() for x in objective(psi, M, args.mu))
            p = psi.numpy()
            s = G.singularities(p, d["F"], d["face_kappa"])
            r = dict(L=L, smooth=sm, align=al, n_pos=int((s > 0).sum()), n_neg=int((s < 0).sum()),
                     index_sum=float(s.sum() / 4), solve_seconds=times[k])
            np.save(os.path.join(out, f"psi_{k}.npy"), p)
            if not args.no_extract:
                os.makedirs(f"{RESULTS}/{k}", exist_ok=True)
                e = extract(d, p, mesh_path, f"{RESULTS}/{k}/{m}.obj", target, center, scale,
                            os.path.join(out, f"extract_{k}.log"))
                r["extract"] = e
                if e["ok"]:
                    note = f"mu={args.mu}; geometry {t_geo:.1f}s incl."
                    if k == "winfree":
                        note += f"; {info['params']} params"
                    write_timing(k, m, t_geo + times[k], e["extract_seconds"], e["faces"], note)
            rec["methods"][k] = r
            print(f"{m:10s} {k:16s} L={L:10.2f} smooth={sm:9.2f} align={al:8.2f} sing +{r['n_pos']}/-{r['n_neg']} "
                  f"solve={times[k]:6.1f}s" + (f"  quads={r['extract'].get('faces')} ok={r['extract']['ok']}"
                                                if "extract" in r else ""), flush=True)
        print(f"{m:10s} V={rec['V']} geometry={t_geo:.1f}s winfree params={info['params']} "
              f"flow steps={nsteps}", flush=True)
        json.dump(rec, open(os.path.join(out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
