"""V0: does the fitted-subdivision-cage error depend on the quad layout?

For every layout (out/layouts/*.npz from build_layouts.py) and every frame:
  target   the posed SMPL surface (PosePrior through the SMPL-X rig, root rotation removed)
  cage     the layout's quad mesh, Catmull-Clark subdivided twice: points = S @ P (S fixed, sparse)
  corresp. each subdivided rest point is projected once onto the rest base mesh (face + barycentrics); in frame t its
           target is the same barycentric point on the posed base mesh
  fit      P_t = argmin |S P - T_t|^2, then 2 point-to-plane refinements (targets moved to the tangent plane, so the
           surface may slide); one pre-factored sparse solve per frame batch
  error    point-to-plane residual |n . (S P_t - T_t)| per subdivided point, area-weighted, on the body (no head,
           hands, feet) and in a joint band (within 10 cm of shoulders, elbows, hips, knees at rest)
Reported per frame: area-weighted mean, RMS, p95, max; the rest pose separately; "motion-added" = frame - rest.
Frames where the skinned base collapses (more than 1% of the body area in triangles below 1/4 of their rest area,
cf. Marcias' clamp; PosePrior is joint-limit motion, so some collapse is present in most frames) are flagged as
"extreme" and reported separately.

    uv run v0.py fit        [--stride 160] [--shard i --shards n]      # fits every layout not yet fitted -> out/fits/<layout>.npz
    uv run v0.py analyse                       # tables, paired bootstrap, rank stability -> out/v0.json, out/v0.png
    uv run v0.py view <layout> [--stride 40]   # polyscope: fitted cage on the moving body, coloured by error
"""
import argparse
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from common import JOINT_BAND, OUT, Base, DE, clips, load_clip
from subdiv import catmull_clark

LAY, FITS = OUT / "layouts", OUT / "fits"


def load_layout(path):
    d = np.load(path)
    if "failed" in d and bool(d["failed"]):
        return None
    sizes = d["sizes"]
    flat = d["faces"]
    polys = np.split(flat, np.cumsum(sizes)[:-1])
    used = np.unique(flat)                               # QEx can leave unreferenced vertices: compact them
    remap = np.full(len(d["V"]), -1)
    remap[used] = np.arange(len(used))
    return {"V": d["V"][used], "polys": [list(remap[p]) for p in polys], "budget": int(d["budget"]), "group": str(d["group"]),
            "nsing": int(d["nsing"]), "nfaces": len(sizes)}


def frames(base, stride):
    P, subj, clip = [], [], []
    for p in clips():
        c = load_clip(p, stride)
        q = c["poses"].copy()
        q[:, :3] = 0
        P.append(q)
        subj += [p.parent.name] * len(q)
        clip += [c["name"].split("/")[1]] * len(q)
    P = np.concatenate(P)
    return np.concatenate([np.zeros((1, P.shape[1])), P]), np.array(["rest"] + subj), np.array(["rest"] + clip)


def tri_area(X, F):
    return 0.5 * np.linalg.norm(np.cross(X[..., F[:, 1], :] - X[..., F[:, 0], :],
                                         X[..., F[:, 2], :] - X[..., F[:, 0], :]), axis=-1)


class Fitter:
    def __init__(self, base, lay, levels=2, mu=1e-6):
        self.base = base
        S, Q = catmull_clark(len(lay["V"]), lay["polys"], levels)
        self.S, self.Q = S, Q
        X0 = S @ lay["V"]
        f, b, d = DE.closest_on_tris(X0, base.V, base.F)
        self.f, self.b, self.proj = f, b, d
        # area weight per subdivided point (lumped quad areas at rest)
        qa = 0.5 * (np.linalg.norm(np.cross(X0[Q[:, 1]] - X0[Q[:, 0]], X0[Q[:, 3]] - X0[Q[:, 0]]), axis=1)
                    + np.linalg.norm(np.cross(X0[Q[:, 3]] - X0[Q[:, 2]], X0[Q[:, 1]] - X0[Q[:, 2]]), axis=1))
        w = np.zeros(len(X0))
        for k in range(4):
            np.add.at(w, Q[:, k], qa / 4)
        self.w = w
        vnear = base.F[f, b.argmax(1)]
        self.body = base.body_v[vnear]
        J0 = base.rig.J0
        jd = np.linalg.norm(X0[:, None] - J0[None, list(JOINT_BAND)], axis=2).min(1)
        self.joint = self.body & (jd < 0.10)
        self.group = base.group_v[vnear]
        # coverage: body area of the base not within 1 cm of the subdivided rest surface (QEx holes are not penalised
        # by the residual, which only lives on the cage)
        T2 = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
        bv = np.where(base.body_v)[0]
        dv = DE.closest_on_tris(base.V[bv], X0, T2, k=8)[2]
        va = np.zeros(len(base.V))
        for k in range(3):
            np.add.at(va, base.F[:, k], base.mesh.area / 3)
        self.hole_frac = float(va[bv][dv > 0.01].sum() / va[bv].sum())
        StS = (S.T @ S).tocsc()
        self.lu = spla.splu((StS + mu * StS.diagonal().mean() * sp.identity(S.shape[1])).tocsc())

    def fit(self, Xb, iters=2):
        """Xb: posed base vertices (B, nV, 3) -> fitted cage (B, n, 3), point-to-plane residuals (B, m)."""
        F, f, b = self.base.F, self.f, self.b
        Bn = len(Xb)
        T = (Xb[:, F[f]] * b[None, :, :, None]).sum(2)
        a, bb, c = Xb[:, F[f, 0]], Xb[:, F[f, 1]], Xb[:, F[f, 2]]
        n = np.cross(bb - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-20)
        m = T.shape[1]
        solve = lambda R: self.lu.solve(np.ascontiguousarray(
            (self.S.T @ R.transpose(1, 0, 2).reshape(m, -1)))).reshape(-1, Bn, 3).transpose(1, 0, 2)
        P = solve(T)
        for _ in range(iters):
            X = np.stack([self.S @ P[i] for i in range(Bn)])
            Tp = X + n * ((T - X) * n).sum(2, keepdims=True)
            P = solve(Tp)
        X = np.stack([self.S @ P[i] for i in range(Bn)])
        return P, np.abs(((X - T) * n).sum(2))

    def stats(self, r):
        out = {}
        for key, m in (("body", self.body), ("joint", self.joint)):
            w = self.w[m] / self.w[m].sum()
            rr = r[:, m]
            out[f"{key}_mean"] = rr @ w
            out[f"{key}_rms"] = np.sqrt((rr ** 2) @ w)
            out[f"{key}_p95"] = np.percentile(rr, 95, axis=1)
            out[f"{key}_max"] = rr.max(1)
        return out


def cmd_fit(a):
    FITS.mkdir(parents=True, exist_ok=True)
    base = Base()
    poses, subj, clip = frames(base, a.stride)
    Xb = base.pose(poses)
    body_f = base.body_v[base.F].all(1)
    A0 = tri_area(base.V, base.F[body_f])
    collapsed = ((tri_area(Xb, base.F[body_f]) / A0[None] < 0.25) * A0[None]).sum(1) / A0.sum()
    extreme = collapsed > 0.01                         # >1% of the body area below 1/4 of its rest area
    print(f"{len(poses) - 1} frames (+ rest), {extreme.sum()} extreme (skinning collapse)", flush=True)
    t0 = time.time()
    paths = sorted(LAY.glob("*.npz"), key=lambda p: -p.stat().st_size)   # big layouts first, for balanced shards
    for path in paths[a.shard::a.shards]:
        out = FITS / path.name
        if out.exists():
            continue
        lay = load_layout(path)
        if lay is None:
            continue
        if lay["budget"] > 0 and lay["nfaces"] < 0.7 * lay["budget"]:
            print(f"skip {path.stem}: broken QEx output ({lay['nfaces']} faces for a {lay['budget']}-quad budget)")
            continue
        ft = Fitter(base, lay)
        acc = {}
        for s in range(0, len(Xb), 64):
            _, r = ft.fit(Xb[s:s + 64].astype(np.float64))
            for k, v in ft.stats(r).items():
                acc.setdefault(k, []).append(v)
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        np.savez(out, subject=subj, clip=clip, extreme=extreme, budget=lay["budget"], group=lay["group"],
                 nsing=lay["nsing"], nfaces=lay["nfaces"], proj_max=ft.proj.max(), hole_frac=ft.hole_frac, **acc)
        print(f"[{time.time() - t0:5.0f}s] {path.stem:32s} faces {lay['nfaces']:6d}  rest joint RMS "
              f"{1000 * acc['joint_rms'][0]:.2f} mm   frames joint RMS {1000 * acc['joint_rms'][1:].mean():.2f} mm  "
              f"body RMS {1000 * acc['body_rms'][1:].mean():.2f} mm  uncovered body {100 * ft.hole_frac:.2f}%", flush=True)


def group_of(name):
    for g in ("perturbed_r1", "perturbed_r2", "perturbed_r4", "segment_random"):
        if name.startswith(g):
            return g
    return name.rsplit("_q", 1)[0] if "_q" in name and name.rsplit("_q", 1)[1].isdigit() else name


def cmd_analyse(a):
    rng = np.random.default_rng(0)
    rows = {}
    for p in sorted(FITS.glob("*.npz")):
        d = np.load(p)
        rows[p.stem] = {k: d[k] for k in d.files}
    budgets = sorted({int(r["budget"]) for r in rows.values()})
    key = a.metric
    report = {"metric": key, "budgets": {}}
    order = ["artist", "perturbed_r1", "perturbed_r2", "perturbed_r4", "segment_random", "static_curvature",
             "marcias"]
    for B in budgets:
        lay = {k: r for k, r in rows.items() if int(r["budget"]) == B}
        if not lay:
            continue
        any_r = next(iter(lay.values()))
        ok = (~any_r["extreme"]) & (any_r["subject"] != "rest")
        ext = any_r["extreme"] & (any_r["subject"] != "rest")
        per = {}
        for name, r in lay.items():
            v = r[key]
            per[name] = {"rest": float(v[0]), "frames": v[ok], "added": v[ok] - v[0], "extreme": v[ext],
                         "nsing": int(r["nsing"]), "nfaces": int(r["nfaces"]), "subject": r["subject"][ok],
                     "hole": float(r["hole_frac"]) if "hole_frac" in r else float("nan"),
                         "clip": r["clip"][ok]}
        groups = {}
        for name, p in per.items():
            groups.setdefault(group_of(name), []).append(name)
        print(f"\n=== budget {B or 'native'}  ({ok.sum()} frames, {ext.sum()} extreme excluded)  metric {key} (mm) ===")
        print(f"{'group':20s} {'n':>2s} {'sing':>5s} {'faces':>6s} {'rest':>7s} {'frames':>7s} {'added':>7s} "
              f"{'seed sd':>7s} {'extreme':>7s}   paired diff vs artist [95% CI]")
        res = {}
        ref = per.get("artist")
        for g in [x for x in order if x in groups] + sorted(set(groups) - set(order)):
            names = groups[g]
            fr = np.mean([per[n]["frames"] for n in names], 0)
            ad = np.mean([per[n]["added"] for n in names], 0)
            sd = float(np.std([per[n]["frames"].mean() for n in names])) if len(names) > 1 else 0.0
            line = (f"{g:20s} {len(names):2d} {np.mean([per[n]['nsing'] for n in names]):5.0f} "
                    f"{np.mean([per[n]['nfaces'] for n in names]):6.0f} {1000 * np.mean([per[n]['rest'] for n in names]):7.3f} "
                    f"{1000 * fr.mean():7.3f} {1000 * ad.mean():7.3f} {1000 * sd:7.3f} "
                    f"{1000 * np.mean([per[n]['extreme'].mean() for n in names]) if ext.any() else float('nan'):7.3f} "
                    f"hole {100 * np.mean([per[n]['hole'] for n in names]):4.1f}%")
            entry = {"layouts": names, "rest": float(np.mean([per[n]["rest"] for n in names])),
                     "frames": float(fr.mean()), "added": float(ad.mean()), "seed_sd": sd}
            if ref is not None and g != "artist":
                diff = fr - ref["frames"]
                bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                line += f"   {1000 * diff.mean():+7.3f} [{1000 * lo:+.3f}, {1000 * hi:+.3f}]"
                entry["diff_vs_artist"] = [float(diff.mean()), float(lo), float(hi)]
            print(line)
            res[g] = entry
        # rank stability across subjects and clip families
        def ranking(mask_fn):
            out = {}
            for g in res:
                out[g] = np.mean([per[n]["frames"][mask_fn(per[n])].mean() for n in groups[g]])
            return out
        from scipy.stats import kendalltau
        subs = sorted(set(any_r["subject"][ok]))
        fam = lambda c: "".join(ch for ch in c if ch.isalpha())[:3]
        fams = sorted({fam(c) for c in any_r["clip"][ok]})
        rk = {f"subject {s}": ranking(lambda p, s=s: p["subject"] == s) for s in subs}
        rk.update({f"clips {f}*": ranking(lambda p, f=f: np.array([fam(c) == f for c in p["clip"]])) for f in fams})
        gs = list(res)
        taus = []
        names_rk = list(rk)
        for i in range(len(names_rk)):
            for j in range(i + 1, len(names_rk)):
                taus.append(kendalltau([rk[names_rk[i]][g] for g in gs], [rk[names_rk[j]][g] for g in gs])[0])
        if taus:
            print(f"rank stability (Kendall tau between {len(names_rk)} subject/clip-family rankings of {len(gs)} "
                  f"groups): median {np.median(taus):.2f}, min {np.min(taus):.2f}")
        report["budgets"][str(B)] = {"groups": res, "kendall_tau_median": float(np.median(taus)) if taus else None,
                                     "kendall_tau_min": float(np.min(taus)) if taus else None,
                                     "frames": int(ok.sum()), "extreme_frames": int(ext.sum())}
    report["count_adjusted"] = count_adjusted(rows, key)
    report["h_spread"] = h_spread_table(rows)
    json.dump(report, open(OUT / f"v0_{key}.json", "w"), indent=1)
    plot(report, key)
    print(f"\nwrote {OUT / f'v0_{key}.json'} and {OUT / f'v0_{key}.png'}")


def h_spread_table(rows):
    """Integrability of each layout's singularity set (Jezdimirovic H: -lap H = K - (pi/2) sum k delta), on the body:
    std and p1-p99 range. Large spread = uniform-size meshing is impossible without folds."""
    import build_layouts as BL
    sets = np.load(OUT / "singularity_sets.npz")
    base = Base()
    out = {}
    print("\n=== H spread (integrability) per layout group, body ===")
    by_group = {}
    for k, r in rows.items():
        B = int(r["budget"])
        stem = k.rsplit("_q", 1)[0] if B > 0 else ("artist" if k == "native_artist_smpl" else None)
        if stem is None or stem not in sets.files:
            continue
        n = sets[stem] if B == 0 else BL.cancel_dipoles(sets[stem], base.V, np.sqrt(base.mesh.area.sum() / B))
        _, H = base.fb.remacle_connection(n)
        Hb = H[base.body_v]
        out[k] = [float(Hb.std()), float(np.subtract(*np.percentile(Hb, [99, 1])))]
        by_group.setdefault((B, group_of(k)), []).append(out[k] + [float(r["hole_frac"]) if "hole_frac" in r else np.nan])
    for (B, g), v in sorted(by_group.items()):
        v = np.array(v)
        print(f"  q{B or 'native':>6} {g:20s} H sd {v[:, 0].mean():5.2f}  H range {v[:, 1].mean():5.2f}  "
              f"uncovered body {100 * np.nanmean(v[:, 2]):5.2f}%")
    return out


def count_adjusted(rows, key):
    """QEx misses the target quad count (e.g. 835-1071 at '1000'), and error falls with resolution. Fit
    log(error) = c_budget + beta * log(n_faces) over all generated layouts (shared slope, one intercept per budget) and
    report each group's mean residual as a percentage: how much worse (+) or better (-) than expected at its own
    quad count. Done separately for rest error and motion-added error."""
    out = {}
    gen = {k: r for k, r in rows.items() if int(r["budget"]) > 0}
    if len(gen) < 4:
        return out
    print("\n=== quad-count-adjusted comparison (residual of log error vs log quads, shared slope) ===")
    for field in ("frames", "rest", "added"):
        names, y, x, b = [], [], [], []
        for k, r in gen.items():
            v = r[key]
            ok = (~r["extreme"]) & (r["subject"] != "rest")
            val = {"frames": v[ok].mean(), "rest": v[0], "added": max(v[ok].mean() - v[0], 1e-9)}[field]
            names.append(k), y.append(np.log(val)), x.append(np.log(int(r["nfaces"]))), b.append(int(r["budget"]))
        y, x, b = np.array(y), np.array(x), np.array(b)
        B = sorted(set(b))
        X = np.column_stack([x] + [(b == bb).astype(float) for bb in B])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        print(f"[{field}] slope d log(err) / d log(quads) = {coef[0]:.2f}")
        tab = {}
        for bb in B:
            g = {}
            for k, rr, bk in zip(names, res, b):
                if bk == bb:
                    g.setdefault(group_of(k), []).append(rr)
            line = "  ".join(f"{gg} {100 * (np.exp(np.mean(v)) - 1):+5.1f}%" + (f"(sd {100 * np.std(v):.1f})" if len(v) > 1 else "")
                             for gg, v in sorted(g.items()))
            print(f"  q{bb}: {line}")
            tab[str(bb)] = {gg: [float(100 * (np.exp(np.mean(v)) - 1)), float(100 * np.std(v)), len(v)]
                            for gg, v in g.items()}
        out[field] = {"slope": float(coef[0]), "groups": tab}
    return out


def plot(report, key):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    bud = [b for b in report["budgets"] if b != "0"]
    for ax, field, title in ((axs[0], "frames", "error over frames"), (axs[1], "added", "motion-added error")):
        gs = sorted({g for b in bud for g in report["budgets"][b]["groups"] if not g.startswith("native")})
        for g in gs:
            xs = [int(b) for b in bud if g in report["budgets"][b]["groups"]]
            ys = [1000 * report["budgets"][str(b)]["groups"][g][field] for b in xs]
            ax.plot(xs, ys, "o-", label=g)
        if "0" in report["budgets"]:
            for g, e in report["budgets"]["0"]["groups"].items():
                ax.axhline(1000 * e[field], ls=":", lw=1, color="k")
                ax.text(ax.get_xlim()[1] if ax.get_xlim()[1] > 1 else 7000, 1000 * e[field], g.replace("native_artist_", ""),
                        fontsize=7, va="bottom", ha="right")
        ax.set_xscale("log")
        ax.set_xlabel("target quads")
        ax.set_ylabel(f"{key} (mm)")
        ax.set_title(title)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"v0_{key}.png", dpi=130)


def cmd_view(a):
    import polyscope as ps
    import polyscope.imgui as psim
    base = Base()
    lay = load_layout(LAY / f"{a.layout}.npz")
    ft = Fitter(base, lay)
    poses, subj, clip = frames(base, a.stride)
    Xb = base.pose(poses)
    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("shadow_only")
    st = {"t": 0}
    vmax = 0.01

    def show():
        P, r = ft.fit(Xb[st["t"]:st["t"] + 1].astype(np.float64))
        sm = ps.register_surface_mesh("subdivided cage (fitted)", ft.S @ P[0], ft.Q)
        sm.add_scalar_quantity("point-to-plane error (m)", r[0], cmap="reds", vminmax=(0, vmax), enabled=True)
        cage = ps.register_surface_mesh("cage", P[0], [list(p) for p in lay["polys"]], enabled=False)
        cage.set_edge_width(1.0)
        tgt = ps.register_surface_mesh("target (posed SMPL)", Xb[st["t"]] + [1.2, 0, 0], base.F, enabled=True)
        tgt.set_color((0.8, 0.8, 0.8))

    show()

    def ui():
        nonlocal vmax
        ch, st["t"] = psim.SliderInt("frame", st["t"], v_min=0, v_max=len(Xb) - 1)
        psim.TextUnformatted(f"{subj[st['t']]} / {clip[st['t']]}")
        ch2, vmax = psim.SliderFloat("colour max (m)", vmax, v_min=0.001, v_max=0.05)
        if ch or ch2:
            show()

    ps.set_user_callback(ui)
    ps.show()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--stride", type=int, default=160)
    f.add_argument("--shard", type=int, default=0, help="run several processes: --shard i --shards n")
    f.add_argument("--shards", type=int, default=1)
    an = sub.add_parser("analyse")
    an.add_argument("--metric", default="joint_rms", help="joint_rms, joint_mean, body_rms, body_p95, ...")
    v = sub.add_parser("view")
    v.add_argument("layout")
    v.add_argument("--stride", type=int, default=40)
    a = ap.parse_args()
    {"fit": cmd_fit, "analyse": cmd_analyse, "view": cmd_view}[a.cmd](a)


if __name__ == "__main__":
    main()
