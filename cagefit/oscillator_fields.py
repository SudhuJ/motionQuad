"""Oscillator cross fields (Knoppel / Kuramoto flow / Winfree) on the SMPL body, static vs motion reference (2026-12-10).

Runs in the NeurCross conda env (torch) and reuses ../lib/winfree (the earlier winfree_test code, paths only changed): the same objective
    L(psi) = sum_e (1 - cos(psi_j - psi_i - 4 kappa_ij)) + mu * sum_i a_i (1 - cos(psi_i - psi_ref_i))
and the same three solvers (convex Knoppel relaxation; Kuramoto gradient flow from it; per-shape Winfree network).
Only the reference (a_i, psi_ref_i) changes:
  curv     principal-curvature direction, strength = curvature anisotropy (the benchmark setting)
  stretch  principal-stretch direction over the motion, strength = stretch coherence: per vertex
           z_i = sum_{f ni i} w_f exp(4i * angle of the face's stretch direction in vertex i's scaled frame),
           w_f = (Marcias stretch weight) x (face area), from the same PosePrior LBS features as the AAQ layout;
           psi_ref = arg z, a = |z| / (incident area), divided by its 95th percentile and clipped to [0, 1].
           Summing the alignment term over frames reduces exactly to this single resultant reference, so aggregating
           the motion first loses nothing; frames that disagree lower a.
  The motion Winfree network also receives (a, log mean stretch weight) as extra input features.
Writes out/oscillator/fields.npz: per field the per-vertex 3D cross direction, plus a JSON summary.

    ~/miniconda3/envs/neurcross/bin/python oscillator_fields.py [--mu 0.05]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WT = Path(__file__).resolve().parents[1] / "lib" / "winfree"
sys.path.insert(0, str(WT))
import fit as FIT          # noqa: E402
import geometry as G       # noqa: E402
from model import Mesh     # noqa: E402

OUT = Path(__file__).resolve().parent / "out" / "oscillator"


def body_geometry(V, F, mu):
    lo, hi = V.min(0), V.max(0)
    V = (V - 0.5 * (lo + hi)) / float((hi - lo).max())           # the benchmark normalisation (angles unchanged)
    conn = G.build_connection(V, F)
    n, fn = G.vertex_normals(V, F)
    e1, e2 = G.projected_frames(V, conn["ref"], n)
    fmap = G.FrameMap(V, conn, e1, e2)
    k1, k2, ang = G.principal_curvature(V, F, conn, n, e1, e2)
    feats, aniso = G.features(V, F, conn, n, k1, k2, fn)
    chi = len(V) - len(conn["edges"]) + len(F)
    return dict(V=V, F=F, chi=chi, n=n, fn=fn, e1=e1, e2=e2, fmap=fmap, feats=feats, aniso=aniso,
                psi_ref=4 * fmap.to_scaled(ang), **conn)


def stretch_reference(d, ref):
    V, F, e1, e2, fmap = d["V"], d["F"], d["e1"], d["e2"], d["fmap"]
    nv = len(V)
    z = np.zeros(nv, complex)
    inc_area = np.zeros(nv)
    wsum = np.zeros(nv)
    for k in range(3):
        i = F[:, k]
        dv = ref["dirs"]
        a = np.arctan2((dv * e2[i]).sum(1), (dv * e1[i]).sum(1))
        sc = np.array([np.interp(x % (2 * np.pi), fmap.beta[v], fmap.phi[v]) for x, v in zip(a, i)])
        np.add.at(z, i, ref["w"] * np.exp(4j * sc))
        np.add.at(inc_area, i, ref["area"])
        np.add.at(wsum, i, ref["w"])
    a = np.abs(z) / inc_area
    a = np.clip(a / np.percentile(a, 95), 0, 1)
    extra = np.c_[a, np.log(wsum / inc_area + 1e-6)].astype(np.float32)
    return np.angle(z), a, extra


def directions(d, psi):
    th = d["fmap"].to_euclid(psi / 4)
    return np.cos(th)[:, None] * d["e1"] + np.sin(th)[:, None] * d["e2"]


def main():
    ap = argparse.ArgumentParser()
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
    ap.add_argument("--refs", nargs="+", default=["curv", "stretch"])
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ref = np.load(OUT / "stretch_ref.npz")
    t0 = time.time()
    d = body_geometry(ref["V"], ref["F"].astype(np.int64), args.mu)
    print(f"geometry: V={len(d['V'])} F={len(d['F'])} chi={d['chi']} ({time.time() - t0:.0f}s)", flush=True)
    out, summary = {}, {"args": vars(args)}
    for rname in args.refs:
        dd = dict(d)
        if rname == "stretch":
            dd["psi_ref"], dd["aniso"], extra = stretch_reference(d, ref)
            dd["feats"] = np.concatenate([d["feats"], extra], 1)
            print(f"stretch reference: strength median {np.median(dd['aniso']):.3f}, "
                  f"share > 0.5: {(dd['aniso'] > 0.5).mean():.2f}", flush=True)
        else:
            print(f"curvature reference: strength median {np.median(dd['aniso']):.3f}", flush=True)
        M = Mesh(dd, "cpu", torch.float64)
        fields, times = {}, {}
        t = time.time()
        fields["knoppel"] = torch.as_tensor(G.knoppel_aligned(dd, len(dd["V"]), dd["aniso"] * np.exp(1j * dd["psi_ref"]),
                                                              args.mu))
        times["knoppel"] = time.time() - t
        t = time.time()
        fields["kuramoto"], nsteps = FIT.flow(M, fields["knoppel"].clone(), args.mu)
        times["kuramoto"] = time.time() - t
        t = time.time()
        fields["winfree"], info = FIT.fit_winfree(M, fields["knoppel"], args.mu, args)
        times["winfree"] = time.time() - t
        for k, psi in fields.items():
            with torch.no_grad():
                L, sm, al = (x.item() for x in FIT.objective(psi, M, args.mu))
            p = psi.numpy()
            s = G.singularities(p, dd["F"], dd["face_kappa"])
            name = f"{k}_{rname}"
            out[name] = directions(dd, p)
            summary[name] = dict(L=L, smooth=sm, align=al, n_pos=int((s > 0).sum()), n_neg=int((s < 0).sum()),
                                 index_sum=float(s.sum() / 4), seconds=times[k],
                                 **({"flow_steps": nsteps} if k == "kuramoto" else {}),
                                 **({"params": info["params"]} if k == "winfree" else {}))
            print(f"{name:18s} L={L:9.2f} smooth={sm:9.2f} align={al:8.2f} sing +{summary[name]['n_pos']}/"
                  f"-{summary[name]['n_neg']} (sum {summary[name]['index_sum']:.1f}) {times[k]:6.1f}s", flush=True)
        np.savez(OUT / "fields.npz", **out)
        json.dump(summary, open(OUT / "fields_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
