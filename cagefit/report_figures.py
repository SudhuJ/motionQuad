"""Comparison figures for the semester report (2026-12-10).

  gallery   every method's layout at rest (front + arm close-up), irregular vertices marked (red valence 3,
            blue valence >= 5); composed into ../report/figures/gallery_q<B>.png
  errmap    the skinned, subdivided cage of each method at one strongly bent frame of a held-out subject (fitted
            weights, leave-one-subject-out exactly as rig_test.py), coloured by distance to the target surface;
            composed into ../report/figures/errmap_<target>_q<B>.png. Also writes the per-method numbers it shows.

    .venv/bin/python report_figures.py gallery --budget 1000
    .venv/bin/python report_figures.py errmap --budget 1000 --target lbs
  (2026-12-12, 20k round)
  closeup   gallery_q20000.png: shoulder / upper-arm close-up of the 20k layouts (out/layouts_final20k)
  errcache  errmap_lbs_mean_q20000.png: the error map drawn from the viewer cache (viewer_cache/lbs_mean_q20k: the same
            leave-one-motion-set-out fitted weights), at the most bent cached frame of held-out motion set 50002
    .venv/bin/python report_figures.py closeup
    .venv/bin/python report_figures.py errcache
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polyscope as ps  # noqa: E402

import dfaust_residual as DR  # noqa: E402
from common import DE, OUT, PATHS, Base  # noqa: E402
from rig_test import Rig, Subject  # noqa: E402
from v0 import Fitter, load_layout  # noqa: E402

FIG = PATHS.REPORT / "figures"
TMP = OUT / "report_fig_tmp"
NAMES = {"artist": "Artist sing. + TC", "marcias": "AAQ (Marcias)", "static_curvature": "Static curvature",
         "instant_meshes": "Instant Meshes", "quadriflow": "QuadriFlow", "neurcross": "NeurCross", "feq": "FEQ",
         "artist_int_uniform": "Artist + integrable", "artist_tc_H": "Artist + TC + H",
         "osc_kuramoto_curv": "Kuramoto (curv.)", "osc_kuramoto_stretch": "Kuramoto (stretch)",
         "osc_winfree_curv": "Winfree (curv.)", "osc_winfree_stretch": "Winfree (stretch)",
         "osc_knoppel_curv": "Knöppel (curv.)", "osc_knoppel_stretch": "Knöppel (stretch)",
         "neurcross_12mm": "NeurCross (12 mm in)", "neurcross_20mm": "NeurCross (20 mm in)",
         "artist_int_H": "Artist + integrable + H"}
FINAL20 = ["artist", "marcias", "osc_winfree_stretch", "osc_knoppel_stretch", "osc_knoppel_curv", "static_curvature",
           "neurcross_12mm"]
GALLERY = ["artist", "marcias", "static_curvature", "instant_meshes", "quadriflow", "osc_kuramoto_curv",
           "osc_kuramoto_stretch", "osc_winfree_stretch", "neurcross", "feq"]
ERRMAP = ["artist", "marcias", "instant_meshes", "quadriflow", "osc_kuramoto_curv", "osc_kuramoto_stretch"]


def find_layout(nm, B):
    """the layout of a method at budget B; NeurCross and FEQ exist only near 2.5k"""
    for b in (B, 2500):
        p = OUT / "layouts" / f"{nm}_q{b}.npz"
        if p.exists():
            lay = load_layout(p)
            if lay is not None:
                return lay, b
    return None, None


def irregular(V, polys):
    nv = len(V)
    val = np.zeros(nv, int)
    E = {}
    for p in polys:
        for a, b in zip(p, p[1:] + p[:1]):
            e = (min(a, b), max(a, b))
            E[e] = E.get(e, 0) + 1
    for (a, b) in E:
        val[a] += 1
        val[b] += 1
    bnd = np.zeros(nv, bool)
    for (a, b), c in E.items():
        if c == 1:
            bnd[[a, b]] = True
    return np.where(~bnd & (val == 3))[0], np.where(~bnd & (val >= 5))[0], E


def ps_init():
    ps.set_allow_headless_backends(True)
    ps.init()
    ps.set_ground_plane_mode("none")
    ps.set_window_size(1400, 1400)
    ps.set_SSAA_factor(2)
    ps.set_background_color((1, 1, 1))


def shoot(path, cam, target):
    ps.look_at(cam, target)
    ps.screenshot(str(path), transparent_bg=False)


def views(V):
    lo, hi = V.min(0), V.max(0)
    c = 0.5 * (lo + hi)
    h = hi[1] - lo[1]
    return {"front": (c + np.array([0, 0, 1.55 * h]), c)}


def compose(rows, cols, panels, labels, out, title=None, cbar=None):
    fig, ax = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.9 * rows))
    ax = np.atleast_2d(ax)
    for k, a in enumerate(ax.ravel()):
        a.axis("off")
        if k < len(panels):
            im = plt.imread(panels[k])
            nz = np.where((im[..., :3] < 0.99).any(2))
            if len(nz[0]):
                im = im[max(nz[0].min() - 10, 0):nz[0].max() + 10, max(nz[1].min() - 10, 0):nz[1].max() + 10]
            a.imshow(im)
            a.set_title(labels[k], fontsize=8)
    if cbar is not None:
        lo, hi, lab = cbar
        sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(lo, hi))
        cb = fig.colorbar(sm, ax=ax.ravel().tolist(), fraction=0.025, pad=0.01)
        cb.set_label(lab, fontsize=8)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def cmd_gallery(a):
    TMP.mkdir(parents=True, exist_ok=True)
    ps_init()
    panels, labels, info = [], [], {}
    cam, tgt = views(Base().V)["front"]                 # one camera for all layouts (they lie on the same body)
    for nm in GALLERY:
        lay, b = find_layout(nm, a.budget)
        if lay is None:
            continue
        ps.remove_all_structures()
        V, polys = lay["V"], lay["polys"]
        m = ps.register_surface_mesh("m", V, polys, color=(0.86, 0.86, 0.84), edge_width=1.0,
                                     edge_color=(0.15, 0.15, 0.15), smooth_shade=False)
        v3, v5, _ = irregular(V, polys)
        r = 0.006
        if len(v3):
            ps.register_point_cloud("v3", V[v3], color=(0.85, 0.1, 0.1), radius=r)
        if len(v5):
            ps.register_point_cloud("v5", V[v5], color=(0.1, 0.25, 0.85), radius=r)
        p = TMP / f"gal_{nm}_{b}.png"
        shoot(p, cam, tgt)
        panels.append(p)
        labels.append(f"{NAMES[nm]}\n{lay['nfaces']} faces, {len(v3)}/{len(v5)} irr.")
        info[nm] = {"budget": b, "faces": lay["nfaces"], "val3": int(len(v3)), "val5": int(len(v5))}
    out = FIG / f"gallery_q{a.budget}.png"
    compose(2, (len(panels) + 1) // 2, panels, labels, out)
    json.dump(info, open(TMP / f"gallery_q{a.budget}.json", "w"), indent=1)
    print("wrote", out, info)


def cmd_errmap(a):
    TMP.mkdir(parents=True, exist_ok=True)
    base = Base()
    m = DR.SMPL()
    paths = sorted((OUT / "dfaust").glob("smplfit_*.npz"))
    subs = {p.stem.split("_")[1]: Subject(m, p, a.every, a.target) for p in paths}
    held = a.subject
    S = subs[held]
    # frame: the most bent one of the held-out subject (largest summed elbow + knee rotation angle)
    joints = [4, 5, 18, 19]                                              # knees, elbows in SMPL order
    ang = np.array([sum(np.linalg.norm(DR._rodinv(A_[j][:, :3]) if hasattr(DR, "_rodinv") else
                                       np.arccos(np.clip((np.trace(A_[j][:, :3]) - 1) / 2, -1, 1)))
                        for j in joints) for A_ in S.A])
    t = int(np.argmax(ang))
    print(f"subject {held}, frame {t} of {len(S.A)} (summed knee/elbow rotation {np.degrees(ang[t]):.0f} deg)",
          flush=True)
    jd = np.linalg.norm(base.V[:, None] - base.rig.J0[None, [1, 2, 4, 5, 16, 17, 18, 19]], axis=2).min(1)
    results, meshes = {}, {}
    for nm in ERRMAP:
        lay, b = find_layout(nm, a.budget)
        if lay is None:
            continue
        fit = Fitter(base, lay)
        rig = Rig(fit, lay, m, base)
        rest = {k: fit.fit(s.vs[None])[0][0] for k, s in subs.items()}
        ne = {k: rig.normal_eq(rest[k], s) for k, s in subs.items() if k != held}
        w = rig.solve(sum(v[0] for v in ne.values()), sum(v[1] for v in ne.values()))
        P = (rig.Q(rest[held], S.A[t]) @ w).reshape(-1, 3)
        Xs = fit.S @ P
        d = DE.closest_on_tris(Xs, S.X[t], base.F, k=8)[2]
        meshes[nm] = (Xs, fit.Q, d, P, lay["polys"])
        results[nm] = {"budget": b, "faces": lay["nfaces"], "mean_mm": 1e3 * float(d[fit.body].mean()),
                       "max_mm": 1e3 * float(d[fit.body].max())}
        print(nm, results[nm], flush=True)
    ps_init()
    panels, labels = [], []
    X = S.X[t]
    lo, hi = X.min(0), X.max(0)
    c = 0.5 * (lo + hi)
    h = hi[1] - lo[1]
    for nm, (Xs, Q, d, P, polys) in meshes.items():
        ps.remove_all_structures()
        s = ps.register_surface_mesh("s", Xs, Q, smooth_shade=True)
        s.add_scalar_quantity("d", 1e3 * d, defined_on="vertices", cmap="viridis", vminmax=(0, a.vmax),
                              enabled=True)
        ps.register_surface_mesh("cage", P + 0.0 * P, polys, transparency=0.0, edge_width=0.6,
                                 edge_color=(0.1, 0.1, 0.1)).set_enabled(False)
        p = TMP / f"err_{a.target}_{nm}_{a.budget}.png"
        shoot(p, c + np.array([0, 0, 1.55 * h]), c)
        panels.append(p)
        r = results[nm]
        labels.append(f"{NAMES[nm]}\n{r['faces']} faces\nmean {r['mean_mm']:.2f} / max {r['max_mm']:.0f} mm")
    out = FIG / f"errmap_{a.target}_q{a.budget}.png"
    compose(1, len(panels), panels, labels, out, cbar=(0, a.vmax, "distance to target (mm)"))
    json.dump({"subject": held, "frame": t, "methods": results}, open(TMP / f"errmap_{a.target}_q{a.budget}.json", "w"),
              indent=1)
    print("wrote", out)


def cmd_closeup(a):
    """20k layouts, close-up of the left shoulder and upper arm (front view), irregular vertices marked"""
    TMP.mkdir(parents=True, exist_ok=True)
    ps_init()
    base = Base()
    sh = base.rig.J0[16]                                  # left shoulder (SMPL joint 16)
    tgt = sh + np.array([0.06, -0.05, 0.0])
    cam = tgt + np.array([0.0, 0.0, 0.75])
    panels, labels, info = [], [], {}
    for nm in FINAL20:
        p = OUT / "layouts_final20k" / f"{nm}_q20000.npz"
        if not p.exists():
            continue
        lay = load_layout(p)
        ps.remove_all_structures()
        V, polys = lay["V"], lay["polys"]
        ps.register_surface_mesh("m", V, polys, color=(0.86, 0.86, 0.84), edge_width=0.8,
                                 edge_color=(0.2, 0.2, 0.2), smooth_shade=False)
        v3, v5, _ = irregular(V, polys)
        if len(v3):
            ps.register_point_cloud("v3", V[v3], color=(0.85, 0.1, 0.1), radius=0.0035)
        if len(v5):
            ps.register_point_cloud("v5", V[v5], color=(0.1, 0.25, 0.85), radius=0.0035)
        out = TMP / f"close_{nm}_20000.png"
        shoot(out, cam, tgt)
        panels.append(out)
        labels.append(f"{NAMES[nm]}\n{lay['nfaces']} faces, {len(v3)}/{len(v5)} irr.")
        info[nm] = {"faces": lay["nfaces"], "val3": int(len(v3)), "val5": int(len(v5))}
    compose(1, len(panels), panels, labels, FIG / "gallery_q20000.png")
    json.dump(info, open(TMP / "gallery_q20000.json", "w"), indent=1)
    print("wrote gallery_q20000.png", info)


def cmd_errcache(a):
    """error map of the 20k round from the viewer cache (no refitting)"""
    from subdiv import catmull_clark
    D = OUT / "viewer_cache" / "lbs_mean_q20k"
    fr = dict(np.load(D / "frames.npz"))
    ang = [sum(np.arccos(np.clip((np.trace(A[j][:, :3]) - 1) / 2, -1, 1)) for j in (4, 5, 18, 19)) for A in fr["A"]]
    t = int(np.argmax(ang))
    print(f"motion set {fr['subject']}, cached frame {t} (summed knee/elbow rotation {np.degrees(ang[t]):.0f} deg)")
    X = fr["X"][t]
    lo, hi = X.min(0), X.max(0)
    c = 0.5 * (lo + hi)
    h = hi[1] - lo[1]
    ps_init()
    panels, labels, res, hips = [], [], {}, []
    for nm in FINAL20:
        p = D / f"{nm}_q20000.npz"
        if not p.exists():
            continue
        mo = dict(np.load(p))
        polys = np.split(mo["faces"], np.cumsum(mo["sizes"])[:-1])
        S, Q = catmull_clark(len(mo["P"]), [list(q) for q in polys], 2)
        A = fr["A"][t]
        Ph = np.c_[mo["P"], np.ones(len(mo["P"]))]
        Pt = (mo["w"][..., None] * np.einsum("nkij,nj->nki", A[mo["bones"]], Ph)).sum(1)
        Xs = S.tocsr() @ Pt
        d = mo["d"][t].astype(float)
        res[nm] = {"faces": int(mo["nfaces"]), "mean_mm": float(d[mo["body"]].mean()),
                   "max_mm": float(d[mo["body"]].max()), "joint_mean_mm": float(d[mo["joint"]].mean())}
        ps.remove_all_structures()
        sm = ps.register_surface_mesh("s", Xs, Q, smooth_shade=True)
        sm.add_scalar_quantity("d", d, defined_on="vertices", cmap="viridis", vminmax=(0, a.vmax), enabled=True)
        out = TMP / f"errc_{nm}_20000.png"
        shoot(out, c + np.array([0, 0, 1.55 * h]), c)
        panels.append(out)
        r = res[nm]
        labels.append(f"{NAMES[nm]}\n{r['faces']} faces\nmean {r['mean_mm']:.2f} / max {r['max_mm']:.1f} mm")
        out2 = TMP / f"errc_hip_{nm}_20000.png"                       # close-up: pelvis, where the maxima are
        pel = A[0][:, :3] @ Base().rig.J0[0] + A[0][:, 3]
        shoot(out2, pel + np.array([0, -0.08, 0.55]), pel + np.array([0, -0.08, 0]))
        hips.append(out2)
        print(nm, r, flush=True)
    compose(2, len(panels), panels + hips, labels + [""] * len(hips), FIG / "errmap_lbs_mean_q20000.png",
            cbar=(0, a.vmax, "distance to target (mm)"))
    json.dump({"subject": str(fr["subject"]), "frame": t, "methods": res},
              open(TMP / "errmap_lbs_mean_q20000.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gallery", "errmap", "closeup", "errcache"])
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--target", choices=["dfaust", "lbs"], default="lbs")
    ap.add_argument("--subject", default="50002")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--vmax", type=float, default=10.0)
    a = ap.parse_args()
    {"gallery": cmd_gallery, "errmap": cmd_errmap, "closeup": cmd_closeup, "errcache": cmd_errcache}[a.cmd](a)


if __name__ == "__main__":
    main()
