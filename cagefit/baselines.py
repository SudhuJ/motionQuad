"""External remeshers and stage-2 variants on the SMPL body, imported as layouts for the motion tests (2026-12-10).

Every method remeshes the same closed SMPL triangle surface that all cage tests use (common.Base, metres), at the quad
budgets of the other layouts (1000, 2500; accepted within +-10 %, by rescaling the requested count up to four times).
Outputs are projected onto that surface and written as out/layouts/<name>_q<B>.npz, so rig_test.py treats them exactly
like the singularity-set layouts.

  quadriflow      QuadriFlow (standalone build, -seed 0), requested faces = B
  instant_meshes  Instant Meshes (-d, extrinsic 4-RoSy/4-PoSy, pure quad); requested B/4 (pure-quad mode subdivides once)
  neurcross       NeurCross per-shape cross field (5000 iterations, the benchmark settings), then our MIQ + QEx extractor
  feq             Face Extrusion Quads: local-separator skeleton -> pruned + smoothed -> skeleton_to_feq -> fit, then
                  Catmull-Clark levels with refitting; the face count is set by the skeleton, not requestable: the level
                  closest to each budget is used (reported, and handled by the quad-count adjustment)
  artist_tc_H     artist singularities, TC directions, quad size exp(H)            (the stage-2 variants of report 4.4;
  artist_int_uniform   artist singularities, integrable (Jezdimirovic) directions, uniform size     artist + TC + uniform
  artist_int_H    artist singularities, integrable directions, size exp(H)          is the existing 'artist' layout)

    .venv/bin/python baselines.py export
    .venv/bin/python baselines.py quadriflow|instant_meshes|feq|stage2 [--budgets 1000 2500]
    .venv/bin/python baselines.py neurcross_train            (GPU, ~20 min)
    .venv/bin/python baselines.py neurcross [--budgets ...]  (extraction from the trained field)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from build_layouts import LAY, cancel_dipoles, project_rest, stage2_set
from common import OUT, PATHS, A, Base, FL, QM

BD = OUT / "baselines"
QF, IM, NC = PATHS.QUADRIFLOW, PATHS.INSTANT_MESHES, PATHS.NEURCROSS
NCPY, NCX, GEL = PATHS.NEURCROSS_PY, PATHS.NEURCROSS_EXTRACT, PATHS.GEL
NC_NAME, NC_ITERS = "smpl_body", 5000
BODY = BD / ("body_remesh.obj" if os.environ.get("DQ_REMESH", "") not in ("", "0") else "body.obj")


def read_obj(path):
    V, P = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            P.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.array(V), P


def write_obj(path, V, F):
    with open(path, "w") as fo:
        for p in V:
            fo.write("v %.10g %.10g %.10g\n" % tuple(p))
        for f in F:
            fo.write("f " + " ".join(str(i + 1) for i in f) + "\n")


def save_layout(base, name, B, V, P, extra=None):
    used = np.unique(np.concatenate(P))
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    V, P = V[used], [list(remap[p]) for p in P]
    Pp, d = project_rest(base, V)
    # (2026-12-10) relaxing vertices > 5 mm off the body before projection was tested on QuadriFlow q1000 and
    # changed nothing material (joint RMS 8.44 snapped vs 8.58 relaxed, every 8th frame); plain projection is kept
    nfar = int((d > 0.005).sum())
    val = np.bincount(np.concatenate(P), minlength=len(V))
    info = {"faces": len(P), "non_quads": int(sum(len(p) != 4 for p in P)), "irregular": int((val != 4).sum()),
            "proj_max_mm": float(1e3 * d.max()), "proj_mean_mm": float(1e3 * d.mean()), "far_vertices_5mm": nfar}
    info.update(extra or {})
    np.savez(LAY / f"{name}_q{B}.npz", V=Pp, faces=np.concatenate(P).astype(np.int64), sizes=[len(p) for p in P],
             budget=B, group=name, nsing=info["irregular"], failed=False, info=json.dumps(info))
    print(f"  saved {name}_q{B}: {info}", flush=True)
    return info


def matched(run, B, start, tol=0.10, tries=7):
    """run(requested, out_path) -> writes an OBJ; rescale the request until the face count is within tol of B,
    bisecting between the closest requests below and above once the budget is bracketed (QuadriFlow's count jumps)"""
    best, req = None, start
    matched._f = 0                                       # failure count, for the alternating retry schedule
    lo, hi = None, None                                  # (request, faces) with faces < B / > B
    for i in range(tries):
        out = BD / f"tmp_{os.getpid()}_{i}.obj"
        t0 = time.time()
        ok = run(req, out)
        dt = time.time() - t0
        if not ok or not out.exists():
            print(f"    request {req}: failed", flush=True)
            fails = getattr(matched, "_f", 0) + 1
            matched._f = fails
            req = int(start * [0.9, 1.12, 0.8, 1.25, 0.7, 1.4, 0.6][min(fails - 1, 6)])
            continue
        V, P = read_obj(out)
        got = len(P)
        print(f"    request {req}: {got} faces ({dt:.0f}s)", flush=True)
        if best is None or abs(got / B - 1) < abs(best[2] / B - 1):
            best = (V, P, got, req, dt)
        if abs(got / B - 1) <= tol:
            break
        if got < B and (lo is None or req > lo[0]):
            lo = (req, got)
        if got > B and (hi is None or req < hi[0]):
            hi = (req, got)
        nxt = (lo[0] + hi[0]) // 2 if lo and hi else max(int(req * B / max(got, 1)), 4)
        if nxt == req:
            break
        req = nxt
    for f in BD.glob(f"tmp_{os.getpid()}_*.obj"):
        f.unlink()
    return best


def sh(cmd, timeout=1800, cwd=None, env=None):
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    except subprocess.TimeoutExpired:
        print(f"    timed out after {timeout}s", flush=True)
        return False
    if r.returncode != 0:
        print(f"    rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}", flush=True)
    return r.returncode == 0


def cmd_export(a, base):
    BD.mkdir(parents=True, exist_ok=True)
    write_obj(BODY, base.V2, base.F2)
    print(f"{BODY}: V={len(base.V2)} F={len(base.F2)} chi={len(base.V2) - len(base.F2) // 2}")


def cmd_external(a, base, method):
    for B in a.budgets:
        print(f"{method} q{B}", flush=True)
        if method == "quadriflow":
            run = lambda req, out: sh([QF, "-i", BODY, "-o", out, "-f", req, "-seed", "0"], timeout=900)
            start = B
        else:
            run = lambda req, out: sh([IM, "-d", "-f", req, "-o", out, BODY], timeout=900)
            start = B // 4
        best = matched(run, B, start)
        if best is None:
            print(f"  {method} q{B}: no output", flush=True)
            continue
        V, P, got, req, dt = best
        save_layout(base, method, B, V, P, {"requested": req, "seconds": dt})


def nc_paths():
    d = NC / "data" / NC_NAME
    return d / "input", d / "output"


def cmd_neurcross_train(a, base):
    inp, outd = nc_paths()
    inp.mkdir(parents=True, exist_ok=True)
    V, F = base.V, base.F
    lo, hi = V.min(0), V.max(0)
    c, s = 0.5 * (lo + hi), float((hi - lo).max())
    Vn = (V - c) / s
    with open(inp / f"{NC_NAME}.ply", "w") as fo:                       # ASCII PLY, same V/F order as the OBJ
        fo.write(f"ply\nformat ascii 1.0\nelement vertex {len(Vn)}\nproperty float x\nproperty float y\n"
                 f"property float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for p in Vn:
            fo.write("%.9g %.9g %.9g\n" % tuple(p))
        for f in F:
            fo.write("3 %d %d %d\n" % tuple(f))
    write_obj(inp / f"{NC_NAME}_norm.obj", Vn, F)
    json.dump({"center": c.tolist(), "scale": s}, open(inp / f"{NC_NAME}_transform.json", "w"))
    t0 = time.time()
    ok = sh([NCPY, "train_quad_mesh.py", "--data_path", inp / f"{NC_NAME}.ply", "--logdir", f"{outd}/",
             "--n_samples", NC_ITERS, "--n_points", 5000, "--grid_res", 128, "--decoder_hidden_dim", 64,
             "--decoder_n_hidden_layers", 4], timeout=4 * 3600, cwd=NC / "quad_mesh")
    json.dump({"train_seconds": time.time() - t0, "ok": ok}, open(BD / "neurcross_train.json", "w"))
    print(f"neurcross training {'done' if ok else 'FAILED'} in {time.time() - t0:.0f}s", flush=True)


def cmd_neurcross(a, base):
    inp, outd = nc_paths()
    saved = sorted((outd / NC_NAME / "save_crossField").glob(f"{NC_NAME}_iter_*.txt"),
                   key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not saved:
        sys.exit("no cross field; run neurcross_train first")
    cf = saved[-1]                       # latest checkpoint (training was stopped at 4000 of 5000 on 2026-12-10)
    print(f"cross field: {cf.name}", flush=True)
    T = json.load(open(inp / f"{NC_NAME}_transform.json"))
    mesh_in = inp / f"{NC_NAME}_norm.obj"
    nc_in = os.environ.get("NC_INPUT")      # (2026-12-12) coarser remesh as NeurCross's input (native MIQ stalls at 7 mm)
    if base.remesh or nc_in:
        V2, F2 = (base.V2, base.F2) if not nc_in else (lambda z: (z["V"], z["F"]))(np.load(nc_in))
        tag = "_remesh" if not nc_in else "_" + Path(nc_in).stem
        # (2026-12-12) stage-2 input is the isotropic remesh: carry the learned per-face field over (nearest SMPL face
        # by centroid, both directions projected into the remeshed face plane and renormalised)
        from scipy.spatial import cKDTree
        c, sc = np.array(T["center"]), T["scale"]
        Vn = (V2 - c) / sc
        mesh_in = inp / f"{NC_NAME}{tag}_norm.obj"
        write_obj(mesh_in, Vn, F2)
        Vo = (base.V - c) / sc
        D = np.loadtxt(cf)
        j = cKDTree(Vo[base.F].mean(1)).query(Vn[F2].mean(1))[1]
        n = np.cross(Vn[F2[:, 1]] - Vn[F2[:, 0]], Vn[F2[:, 2]] - Vn[F2[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        out = []
        for k in (0, 3):
            d = D[j, k:k + 3]
            d = d - (d * n).sum(1, keepdims=True) * n
            out.append(d / np.linalg.norm(d, axis=1, keepdims=True))
        cf = inp / f"{NC_NAME}{tag}_crossfield.txt"
        np.savetxt(cf, np.concatenate(out, 1))
        print(f"field carried to {mesh_in.name}: {len(F2)} faces", flush=True)
    env = {**os.environ, "LD_LIBRARY_PATH": str(Path(NCX).parent)}           # server build ships its libs there
    for B in a.budgets:
        print(f"neurcross q{B}", flush=True)
        run = lambda req, out: sh([NCX, mesh_in, cf, out, req], timeout=int(os.environ.get("NC_TIMEOUT", 1200)), env=env)
        par = os.environ.get("NC_PARALLEL")                  # (2026-12-12) e.g. "1.0,1.1,1.17,1.25": all requests at once
        if par:
            from concurrent.futures import ThreadPoolExecutor
            reqs = [int(B * float(f)) for f in par.split(",")]
            outs = [BD / f"tmp_nc_{os.getpid()}_{r}.obj" for r in reqs]
            t0 = time.time()
            with ThreadPoolExecutor(len(reqs)) as ex:
                oks = list(ex.map(lambda ro: run(*ro), zip(reqs, outs)))
            dt = time.time() - t0
            best = None
            for r, o, ok in zip(reqs, outs, oks):
                if ok and o.exists():
                    V, P = read_obj(o)
                    closed = True
                    if os.environ.get("DQ_GATE_RETRY", "") not in ("", "0"):   # same closed-sphere rule as QEx layouts
                        from fine_pilot import topology
                        tp = topology(V, [list(q) for q in P])
                        closed = (tp["pieces"] == 1 and tp["boundary_edges"] == 0 and tp["nonmanifold_edges"] == 0
                                  and tp["euler"] == 2 and abs(len(P) / B - 1) <= 0.10)
                    print(f"    request {r}: {len(P)} faces{'' if closed else ' (not closed / off budget)'}", flush=True)
                    if not closed:
                        continue
                    if best is None or abs(len(P) / B - 1) < abs(best[2] / B - 1):
                        best = (V, P, len(P), r, dt)
                else:
                    print(f"    request {r}: failed", flush=True)
        else:
            best = matched(run, B, B, tries=int(os.environ.get("NC_TRIES", 4)))
        if best is None:
            continue
        V, P, got, req, dt = best
        save_layout(base, "neurcross", B, V * T["scale"] + np.array(T["center"]), P, {"requested": req, "seconds": dt})


FEQ_SCRIPT = r'''
import sys
from pygel3d import hmesh, graph
src, out = sys.argv[1], sys.argv[2]
ref = hmesh.load(src)
g = graph.from_mesh(ref)
s = graph.LS_skeleton(g)
graph.prune(s)
graph.smooth(s, alpha=0.5)
m = hmesh.Manifold(hmesh.skeleton_to_feq(s, node_radii=0.0, symmetrize=True))
hmesh.fit_mesh_to_ref(m, ref)
hmesh.save(out + "_L0.obj", m)
for i in range(1, 3):
    hmesh.cc_subdivide(m)
    hmesh.fit_mesh_to_ref(m, ref, dist_wt=0.5 / (i + 1))
    hmesh.save(out + f"_L{i}.obj", m)
'''


def cmd_feq(a, base):
    script = BD / "feq_run.py"
    script.write_text(FEQ_SCRIPT)
    env = dict(os.environ, PYTHONPATH=str(GEL))
    t0 = time.time()
    ok = sh([sys.executable, script, BODY, BD / "feq"], timeout=3600, env=env)
    dt = time.time() - t0
    levels = sorted(BD.glob("feq_L*.obj"))
    counts = {p.stem: len(read_obj(p)[1]) for p in levels}
    print(f"feq ({'ok' if ok else 'failed'}, {dt:.0f}s): {counts}", flush=True)
    for B in a.budgets:
        if not counts:
            break
        name = min(counts, key=lambda k: abs(np.log(counts[k] / B)))
        if abs(np.log(counts[name] / B)) > np.log(1.5):
            print(f"  feq: no level within 1.5x of {B} ({counts}); skipped", flush=True)
            continue
        V, P = read_obj(BD / f"{name}.obj")
        save_layout(base, "feq", B, V, P, {"level": name, "seconds": dt})


def cmd_stage2(a, base):
    QM.QDIR = OUT / "qex"
    fb = base.fb
    art = A.load_artist(len(base.V))
    rot = base.mesh.curvature_field()
    for B in a.budgets:
        h = np.sqrt(base.mesh.area.sum() / B)
        n = stage2_set(base, art, h)
        H = fb.build(n, "remacle", rotate_to=rot)["H"]
        for name, meth, sized in (("artist_tc_H", "tc", True), ("artist_int_uniform", "remacle", False),
                                  ("artist_int_H", "remacle", True)):
            print(f"{name} q{B}", flush=True)
            fld = fb.build(n, meth, rotate_to=rot)
            Hs = H if sized else None
            if a.only and name not in a.only:
                continue
            best, tq, fails = None, B, iter([0.93, 1.07, 0.87, 1.13, 0.8])
            for _ in range(6):
                try:
                    t0 = time.time()
                    qm = QM.extract(base.mesh, fld["theta"], fld["match"], n, fb.order, fb.parent, Hs, tq,
                                    f"{name}_q{B}", log=lambda *s: None)
                except Exception as e:
                    print(f"    request {tq}: QEx failed {str(e)[-60:]}", flush=True)
                    nxt = next(fails, None)
                    if nxt is None:
                        break
                    tq = int(B * nxt)
                    continue
                got = qm["metrics"]["quads"] + qm["metrics"]["non_quads"]
                print(f"    request {tq}: {got} faces ({time.time() - t0:.0f}s)", flush=True)
                if best is None or abs(got / B - 1) < abs(best[1] / B - 1):
                    best = (qm, got, tq)
                if abs(got / B - 1) <= 0.10:
                    break
                tq = int(tq * B / max(got, 1))
            if best is None:
                np.savez(LAY / f"{name}_q{B}.npz", failed=True, budget=B, group=name)
                continue
            qm = best[0]
            Hb = H[np.isfinite(H)] if Hs is not None else None
            save_layout(base, name, B, qm["V"], [list(p) for p in qm["P"]],
                        {"requested": best[2], "size_ratio_p99_p1": float(qm["metrics"].get("edge_len_ratio_p99_p1", -1)),
                         "H_range": float(np.ptp(Hb)) if Hb is not None else 0.0})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "quadriflow", "instant_meshes", "neurcross_train", "neurcross", "feq",
                                    "stage2"])
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    ap.add_argument("--only", nargs="+", default=None, help="stage2: only these variants")
    a = ap.parse_args()
    BD.mkdir(parents=True, exist_ok=True)
    base = Base()
    if a.cmd == "export":
        cmd_export(a, base)
    elif a.cmd in ("quadriflow", "instant_meshes"):
        cmd_external(a, base, a.cmd)
    elif a.cmd == "neurcross_train":
        cmd_neurcross_train(a, base)
    elif a.cmd == "neurcross":
        cmd_neurcross(a, base)
    elif a.cmd == "feq":
        cmd_feq(a, base)
    else:
        cmd_stage2(a, base)


if __name__ == "__main__":
    main()
