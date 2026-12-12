"""Build the self-contained viewer bundle cagefit/viewer_data/ (2026-12-12), so that viewer.py runs from a plain clone.

The viewer reads ONLY this folder. It is built from the pipeline outputs (out/layouts*, out/viewer_cache/*,
out/oscillator, out/tube_patch2, the artist registrations, the report's summary.json) and committed. Re-run it after
changing any of them.

Compression (everything the viewer shows is kept; only the per-frame distance colouring is approximated):
  layouts     vertex positions float32, faces int32, per method and budget
  motion      rest cage, bones, fitted weights (as in the cache); target frames as int16 millimetres;
              per-frame cage->target distance stored at subdivision level 1 (1k, 2.5k) or at the cage vertices (20k)
              as uint8 on a square-root scale up to 64 mm (resolution 0.03 mm at 0.2 mm, 0.06 mm at 1 mm); the viewer
              interpolates it to the displayed level-2 surface with the Catmull-Clark operator
  series      the per-frame metrics of the time plot and the frame table, computed here at full precision
  fields      per-vertex cross directions, singularity indices, AAQ stretch weight
  tube        the offset curves of the full tube_patch2 run (mean motion-added error per configuration)

    .venv/bin/python build_viewer_bundle.py [--only layouts motion fields artists tube metrics]
"""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import DE, OUT, PATHS, Base
from subdiv import catmull_clark
from v0 import load_layout

HERE = Path(__file__).resolve().parent
DST = HERE / "viewer_data"
CACHE = OUT / "viewer_cache"
DMAX = 64.0                                          # mm, top of the uint8 distance scale
BUDGETS = {1000: "layouts", 2500: "layouts", 20000: "layouts_final20k"}
CACHES = {("dfaust", 1000): "dfaust", ("dfaust", 2500): "dfaust", ("lbs", 1000): "lbs", ("lbs", 2500): "lbs",
          ("lbs_mean", 20000): "lbs_mean_q20k"}
BEND_JOINTS = (1, 2, 4, 5, 16, 17, 18, 19)


def encode_d(d_mm):
    return np.rint(255 * np.sqrt(np.clip(d_mm, 0, DMAX) / DMAX)).astype(np.uint8)


def flat(polys):
    return np.concatenate([np.asarray(p, np.int32) for p in polys]), np.array([len(p) for p in polys], np.int32)


def layouts():
    for B, sub in BUDGETS.items():
        out = {}
        for p in sorted((OUT / sub).glob(f"*_q{B}.npz")):
            nm = p.name[: -len(f"_q{B}.npz")]
            lay = load_layout(p)
            if lay is None:
                continue
            f, s = flat(lay["polys"])
            out[f"{nm}__V"], out[f"{nm}__faces"], out[f"{nm}__sizes"] = lay["V"].astype(np.float32), f, s
        np.savez_compressed(DST / f"layouts_q{B}.npz", **out)
        print(f"layouts q{B}: {len(out) // 3} methods")


def series(d, fr, polys, S):
    """per-frame metrics, exactly as the viewer computed them from the full cache (see viewer.TIME_METRICS)"""
    dj = d["d"][:, d["joint"]].astype(np.float32)
    out = {"jrms": np.sqrt((dj ** 2).mean(1)), "jmean": dj.mean(1), "jp95": np.percentile(dj, 95, axis=1),
           "bmax": d["d"][:, d["body"]].astype(np.float32).max(1)}
    share = (S.T @ d["joint"].astype(float)) / np.maximum(S.T @ np.ones(S.shape[0]), 1e-12)
    quads = np.array([p for p in polys if len(p) == 4])
    Qj = quads[share[quads].mean(1) > 0.5]
    P = d["P"].astype(float)
    Ph = np.c_[P, np.ones(len(P))]
    ang, sj = [], []
    for A in fr["A"]:
        X = (d["w"][..., None] * np.einsum("nkij,nj->nki", A[d["bones"]], Ph)).sum(1)
        a, j = DE.quad_frame_metrics(X[None], Qj)
        ang.append(np.abs(a[0] - 90).mean())
        sj.append(j[0])
    sj = np.array(sj)
    out.update(qang=np.array(ang), qsj=sj.mean(1), qfold=100 * (sj <= 0).mean(1), nq=np.array(len(Qj)))
    return {f"s_{k}": np.asarray(v, np.float32) for k, v in out.items()}


def motion():
    for (target, B), name in CACHES.items():
        src = CACHE / name
        if not (src / "frames.npz").exists():
            print(f"motion {name}: no cache, skipped")
            continue
        dst = DST / "motion" / name
        dst.mkdir(parents=True, exist_ok=True)
        fr = dict(np.load(src / "frames.npz"))
        if not (dst / "frames.npz").exists():
            np.savez_compressed(dst / "frames.npz", A=fr["A"].astype(np.float32),
                                Xmm=np.rint(fr["X"] * 1000).astype(np.int16), F=fr["F"].astype(np.int32),
                                subject=fr["subject"], frames=fr["frames"])
        level = 0 if B >= 20000 else 1
        for p in sorted(src.glob(f"*_q{B}.npz")):
            d = dict(np.load(p))
            polys = np.split(d["faces"], np.cumsum(d["sizes"])[:-1])
            S, _ = catmull_clark(len(d["P"]), [list(q) for q in polys], 2)
            n_keep = len(d["P"]) if level == 0 else catmull_clark(len(d["P"]), [list(q) for q in polys], 1)[0].shape[0]
            dmm = d["d"][:, :n_keep].astype(np.float32)            # vertex points come first at every level
            np.savez_compressed(dst / p.name, P=d["P"].astype(np.float32), bones=d["bones"].astype(np.int16),
                                w=d["w"].astype(np.float32), faces=d["faces"].astype(np.int32),
                                sizes=d["sizes"].astype(np.int32), dq=encode_d(dmm), level=np.array(level),
                                n2=np.array(d["d"].shape[1]), joint=np.packbits(d["joint"]),
                                body=np.packbits(d["body"]), **series(d, fr, polys, S.tocsr()))
        print(f"motion {name} q{B}: {len(list(dst.glob(f'*_q{B}.npz')))} methods")


def fields():
    from oscillator_layouts import face_field
    base = Base()
    f = np.load(OUT / "oscillator" / "fields.npz")
    V, F, m = base.V, base.F, base.mesh
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = {"n": n.astype(np.float32), "sw": np.load(DE.OUT / "features_lbs_stride20.npz")["sw"].astype(np.float32)}
    for k in f.files:
        D = f[k] - (f[k] * n).sum(1, keepdims=True) * n
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        out[f"{k}__dir"] = D.astype(np.float32)
        out[f"{k}__sing"] = m.singularities(face_field(m, D)).astype(np.int8)
    np.savez_compressed(DST / "fields.npz", **out)
    np.savez_compressed(DST / "base.npz", V=V.astype(np.float32), F=F.astype(np.int32))
    print(f"fields: {len(f.files)}; base: {len(V)} vertices")


def artists():
    out = {}
    for key in ("smpl", "blender_realistic", "blender_stylized"):
        p = PATHS.CONSENSUS / f"reg_{key}.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        f, s = flat([list(map(int, q)) for q in d["F"]])
        out[f"{key}__V"], out[f"{key}__faces"], out[f"{key}__sizes"] = d["canon"].astype(np.float32), f, s
    np.savez_compressed(DST / "artists.npz", **out)
    print(f"artists: {len(out) // 3}")


def tube():
    """mean over geometries and free factors of the motion-added error (mm, odd poses), as viewer.tube_curve did"""
    res = json.load(open(OUT / "tube_patch2" / "results.json"))
    idx = np.arange(25) % 2 == 1
    acc = defaultdict(list)
    for r in res:
        for key, e in r.get("err", {}).items():
            if not key.startswith("R1|"):
                continue
            e = np.asarray(e)
            acc[f"{r['family']}|{r['n']}|{key}|{round(r['offset'], 6)}"].append(
                1e3 * (np.sqrt((e[idx] ** 2).mean()) - r["rest_rms"]))
    json.dump({k: float(np.mean(v)) for k, v in acc.items()}, open(DST / "tube_curves.json", "w"))
    print(f"tube: {len(acc)} curve points")


def metrics():
    for p in (PATHS.REPORT / "tables" / "summary.json",):
        if p.exists():
            shutil.copy(p, DST / "metrics_summary.json")
            print(f"metrics: from {p}")
            return


def main():
    steps = {"layouts": layouts, "motion": motion, "fields": fields, "artists": artists, "tube": tube,
             "metrics": metrics}
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=list(steps), default=list(steps))
    a = ap.parse_args()
    DST.mkdir(exist_ok=True)
    for s in a.only:
        steps[s]()
    total = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"viewer_data: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
