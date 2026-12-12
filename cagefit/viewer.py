"""Interactive explorer for every experiment of the semester report (2026-12-11).

One Polyscope application with a custom side panel:
  Layouts   quad layouts of all methods side by side at rest; singularities, wireframe, quad-quality colouring
  Motion    the rigged-cage test: each method's skinned, subdivided cage on a held-out subject (dFAUST or pure LBS),
            play / scrub, coloured by distance to the target, per-frame statistics against a baseline
  Fields    oscillator cross fields (Knoppel / Kuramoto / Winfree) with the curvature vs. the motion (stretch)
            reference, their singularities and the AAQ stretch weight
  Artists   the three registered artist layouts (SMPL, Blender realistic, Blender stylised) on one canonical body
  Tube      the controlled joint experiment, live: any family / budget / offset / regime / pose of any geometry,
            coloured by error against the dense rig, with the offset curve from the full run
  Metrics   the report's result table (every method x metric), click a row to add the method to the scene

Data: out/layouts (meshes; 20k: out/layouts_final20k), out/viewer_cache (motion; build with viewer_cache.py;
      20k: viewer_cache/lbs_mean_q20k), report/tables/summary.json (lib/paths.py REPORT)
(metrics), out/oscillator, out/tube_patch2, datasets/consensus (see lib/paths.py).

    .venv/bin/python viewer.py
Mouse: left-drag rotate, right-drag / shift+left pan, scroll zoom. Keys: space play/pause (Motion, Tube).
"""
import json
import time
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as im

from types import SimpleNamespace

import common  # noqa: F401  (puts lib/ on the path)
from subdiv import catmull_clark

HERE = Path(__file__).resolve().parent
from common import PATHS as _P  # noqa: E402
REPORT = _P.REPORT
# (2026-12-12) the viewer reads only the committed bundle (build_viewer_bundle.py), so it runs from a plain clone
DATA = Path(__import__("os").environ.get("VIEWER_DATA", HERE / "viewer_data"))
MOTION = DATA / "motion"
DMAX = 64.0   # mm, top of the bundle's uint8 distance scale
from common import PATHS  # noqa: E402
CONSENSUS = PATHS.CONSENSUS
# UI fonts: Noto Sans if installed (or $VIEWER_FONT / $VIEWER_FONT_BOLD), else ImGui's built-in font
import os  # noqa: E402
FONT = os.environ.get("VIEWER_FONT", "/usr/share/fonts/noto/NotoSans-Regular.ttf")
FONT_BOLD = os.environ.get("VIEWER_FONT_BOLD", "/usr/share/fonts/noto/NotoSans-SemiBold.ttf")
for _d in ("/usr/share/fonts/truetype/noto", "/usr/share/fonts/google-noto", "/usr/share/fonts/noto"):
    if "VIEWER_FONT" not in os.environ and not Path(FONT).exists() and Path(_d, "NotoSans-Regular.ttf").exists():
        FONT, FONT_BOLD = str(Path(_d, "NotoSans-Regular.ttf")), str(Path(_d, "NotoSans-SemiBold.ttf"))
PANEL_W = 400
SPACING = 2.0          # T-pose layouts
SPACING_MOTION = 1.2   # A-pose dFAUST subjects

# ------------------------------------------------------------------------------------------------ methods
GROUPS = [
    ("Artist singularities", (0.93, 0.62, 0.30), [
        ("artist", "Artist + TC + uniform"), ("artist_int_uniform", "Artist + integrable + uniform"),
        ("artist_tc_H", "Artist + TC + H"), ("artist_int_H", "Artist + integrable + H")]),
    ("Animation-aware", (0.86, 0.38, 0.45), [("marcias", "AAQ (Marcias)")]),
    ("Static singularity set", (0.62, 0.62, 0.66), [("static_curvature", "Static curvature + TC")]),
    ("Oscillators, curvature ref.", (0.55, 0.70, 0.90), [
        ("osc_knoppel_curv", "Knöppel, curvature"), ("osc_kuramoto_curv", "Kuramoto, curvature"),
        ("osc_winfree_curv", "Winfree, curvature")]),
    ("Oscillators, motion ref.", (0.36, 0.78, 0.66), [
        ("osc_knoppel_stretch", "Knöppel, stretch"), ("osc_kuramoto_stretch", "Kuramoto, stretch"),
        ("osc_winfree_stretch", "Winfree, stretch")]),
    ("Complete remeshers", (0.72, 0.58, 0.90), [
        ("instant_meshes", "Instant Meshes"), ("quadriflow", "QuadriFlow"), ("neurcross", "NeurCross"),
        ("feq", "FEQ"), ("neurcross_12mm", "NeurCross, 12 mm input"), ("neurcross_20mm", "NeurCross, 20 mm input"),
        ("neurcross_10mm", "NeurCross, 10 mm input"), ("neurcross_15mm", "NeurCross, 15 mm input")]),
]
LABEL = {k: lab for _, _, ms in GROUPS for k, lab in ms}
COLOR = {k: c for _, c, ms in GROUPS for k, _ in ms}
ORDER = [k for _, _, ms in GROUPS for k, _ in ms]
BUDGETS = [1000, 2500, 20000]
BUDGET_LABEL = {1000: "1k", 2500: "2.5k", 20000: "20k (final)"}
# (2026-12-12) the 20k round: gate-passing layouts in out/layouts_final20k; motion = pure LBS on the SMPL mean body,
# held-out motion set 50002, cached in out/viewer_cache/lbs_mean_q20k (viewer_cache.py --cache-name lbs_mean_q20k)
LAYDIR = {20000: "layouts_final20k"}
FINAL = 20000

# (2026-12-12) metrics-over-time plot in the Motion tab. Distances come from the cache (cage -> target, per subdivided
# vertex); quad shape is computed on the skinned cage over the quads in the joint band, as rig_test.quad_motion.
TIME_METRICS = [
    ("jrms", "Joint RMS distance", "mm", "RMS of the cage-to-target distance over the joint band"),
    ("jmean", "Joint mean distance", "mm", "mean cage-to-target distance over the joint band"),
    ("jp95", "Joint p95 distance", "mm", "95th percentile of the cage-to-target distance over the joint band"),
    ("bmax", "Body max distance", "mm", "largest cage-to-target distance anywhere on the body"),
    ("qang", "Joint quad angle deviation", "deg", "mean |corner angle - 90| of the skinned cage's joint-band quads"),
    ("qsj", "Joint quad scaled Jacobian", "", "mean of each joint-band quad's minimum corner scaled Jacobian"),
    ("qfold", "Joint quad folds", "%", "share of joint-band quads with a non-positive corner Jacobian"),
]
# distinct per-series colours for the plot (scene order, left to right); methods in one group share a scene colour
SERIES = [(0.95, 0.62, 0.25), (0.35, 0.80, 0.68), (0.45, 0.62, 0.98), (0.93, 0.40, 0.50), (0.80, 0.62, 0.98),
          (0.95, 0.85, 0.35), (0.40, 0.85, 0.95), (0.98, 0.55, 0.80), (0.65, 0.85, 0.40), (0.85, 0.70, 0.55),
          (0.60, 0.60, 0.95), (0.95, 0.45, 0.30), (0.55, 0.95, 0.80), (0.75, 0.75, 0.78), (0.95, 0.75, 0.95)]
BEND_JOINTS = (1, 2, 4, 5, 16, 17, 18, 19)   # hips, knees, shoulders, elbows (SMPL)
PLOT_H = 250


def cache_name(target, B):
    """motion cache folder: dfaust / lbs for 1k-2.5k; the 20k round has only pure LBS on the mean body"""
    return "lbs_mean_q20k" if B == FINAL else ["dfaust", "lbs"][target]



# ------------------------------------------------------------------------------------------------ style
ACCENT = (0.36, 0.78, 0.66, 1.0)
BG = (0.105, 0.11, 0.125, 0.97)
TEXT_DIM = (0.60, 0.63, 0.68, 1.0)


def rgba(c, a=1.0):
    return (c[0], c[1], c[2], a)


def u32(c):
    return im.ColorConvertFloat4ToU32(c)


def configure_style():
    s = im.GetStyle()
    s.WindowRounding, s.ChildRounding, s.FrameRounding, s.PopupRounding = 0.0, 6.0, 5.0, 6.0
    s.GrabRounding, s.TabRounding, s.ScrollbarRounding = 5.0, 5.0, 6.0
    s.WindowPadding, s.FramePadding, s.ItemSpacing = (16.0, 14.0), (9.0, 5.0), (8.0, 7.0)
    s.ItemInnerSpacing, s.CellPadding, s.IndentSpacing = (7.0, 5.0), (6.0, 4.0), 16.0
    s.WindowBorderSize, s.FrameBorderSize, s.TabBorderSize = 0.0, 0.0, 0.0
    s.ScrollbarSize, s.GrabMinSize = 10.0, 10.0
    c = s.Colors
    pal = {
        "WindowBg": BG, "ChildBg": (0.13, 0.135, 0.155, 1.0), "PopupBg": (0.13, 0.135, 0.155, 0.98),
        "Text": (0.90, 0.91, 0.93, 1.0), "TextDisabled": TEXT_DIM, "Border": (0.22, 0.23, 0.26, 1.0),
        "FrameBg": (0.17, 0.18, 0.20, 1.0), "FrameBgHovered": (0.21, 0.22, 0.25, 1.0),
        "FrameBgActive": (0.24, 0.26, 0.29, 1.0), "TitleBg": BG, "TitleBgActive": BG,
        "Button": (0.18, 0.19, 0.22, 1.0), "ButtonHovered": (0.24, 0.26, 0.29, 1.0),
        "ButtonActive": (0.27, 0.55, 0.48, 1.0), "Header": (0.18, 0.19, 0.22, 1.0),
        "HeaderHovered": (0.22, 0.24, 0.27, 1.0), "HeaderActive": (0.25, 0.27, 0.31, 1.0),
        "CheckMark": ACCENT, "SliderGrab": ACCENT, "SliderGrabActive": (0.46, 0.88, 0.76, 1.0),
        "Separator": (0.22, 0.23, 0.26, 1.0), "Tab": (0.15, 0.16, 0.18, 1.0),
        "TabHovered": (0.24, 0.26, 0.29, 1.0), "TabSelected": (0.21, 0.23, 0.26, 1.0),
        "TabSelectedOverline": ACCENT, "TableHeaderBg": (0.16, 0.17, 0.19, 1.0),
        "TableRowBg": (0.0, 0.0, 0.0, 0.0), "TableRowBgAlt": (1.0, 1.0, 1.0, 0.025),
        "TableBorderLight": (0.20, 0.21, 0.24, 1.0), "TableBorderStrong": (0.24, 0.25, 0.28, 1.0),
        "PlotLines": ACCENT, "PlotHistogram": ACCENT, "ScrollbarBg": (0, 0, 0, 0),
        "ScrollbarGrab": (0.25, 0.26, 0.29, 1.0), "TextSelectedBg": (0.36, 0.78, 0.66, 0.35),
    }
    for k, v in pal.items():
        idx = getattr(im, f"ImGuiCol_{k}", None)
        if idx is not None:
            c[idx] = v


FONTS = {}


def prepare_fonts(atlas):
    if not (Path(FONT).exists() and Path(FONT_BOLD).exists()):
        print(f"viewer: {FONT} not found, using ImGui's default font (set VIEWER_FONT / VIEWER_FONT_BOLD)")
        f = atlas.AddFontDefault()
        FONTS.update(regular=f, bold=f, title=f)
        return f, f
    FONTS["regular"] = atlas.AddFontFromFileTTF(FONT, 16.0)
    FONTS["bold"] = atlas.AddFontFromFileTTF(FONT_BOLD, 16.0)
    FONTS["title"] = atlas.AddFontFromFileTTF(FONT_BOLD, 21.0)
    return FONTS["regular"], FONTS["bold"]


def heading(text, font="bold"):
    f = FONTS.get(font)
    if f is not None:
        im.PushFont(f, 0.0) if _pushfont_takes_size() else im.PushFont(f)
    im.Text(text)
    if f is not None:
        im.PopFont()


_PF = {}


def _pushfont_takes_size():
    if "v" not in _PF:
        _PF["v"] = "size" in (im.PushFont.__doc__ or "").split("\n")[0]
    return _PF["v"]


def hint(text):
    im.PushStyleColor(im.ImGuiCol_Text, u32(TEXT_DIM))
    im.TextWrapped(text)
    im.PopStyleColor()


def help_marker(text):
    im.SameLine()
    im.TextDisabled("(?)")
    if im.IsItemHovered():
        im.SetTooltip(text)


def colorbar(vmin, vmax, unit, cmap="viridis"):
    stops = {"viridis": [(0.267, 0.005, 0.329), (0.229, 0.322, 0.546), (0.128, 0.567, 0.551),
                         (0.369, 0.789, 0.383), (0.993, 0.906, 0.144)],
             "coolwarm": [(0.23, 0.30, 0.75), (0.55, 0.69, 0.99), (0.87, 0.87, 0.87), (0.96, 0.60, 0.48),
                          (0.71, 0.02, 0.15)]}[cmap]
    dl = im.GetWindowDrawList()
    x0, y0 = im.GetCursorScreenPos()
    w = im.GetContentRegionAvail()[0]
    h = 10.0
    seg = w / (len(stops) - 1)
    for i in range(len(stops) - 1):
        a, b = u32(rgba(stops[i])), u32(rgba(stops[i + 1]))
        dl.AddRectFilledMultiColor((x0 + i * seg, y0), (x0 + (i + 1) * seg, y0 + h), a, b, b, a)
    im.Dummy((w, h + 2))
    im.TextDisabled(f"{vmin:g} {unit}")
    lab = f"{vmax:g} {unit}"
    im.SameLine()
    im.SetCursorScreenPos((x0 + w - im.CalcTextSize(lab)[0], im.GetCursorScreenPos()[1]))
    im.TextDisabled(lab)


def swatch(c, size=11.0):
    dl = im.GetWindowDrawList()
    x, y = im.GetCursorScreenPos()
    yo = (im.GetTextLineHeight() - size) / 2 + 1
    dl.AddRectFilled((x, y + yo), (x + size, y + yo + size), u32(rgba(c)), 3.0)
    im.Dummy((size, im.GetTextLineHeight()))
    im.SameLine()


# ------------------------------------------------------------------------------------------------ geometry utils
def valences(polys, nv):
    E = {}
    for p in polys:
        p = list(p)
        for a, b in zip(p, p[1:] + p[:1]):
            e = (min(a, b), max(a, b))
            E[e] = E.get(e, 0) + 1
    val = np.zeros(nv, int)
    bnd = np.zeros(nv, bool)
    for (a, b), c in E.items():
        val[a] += 1
        val[b] += 1
        if c == 1:
            bnd[[a, b]] = True
    return val, bnd


def quad_quality(V, polys):
    """per face: mean |corner angle - 90| (deg) and min scaled Jacobian (NaN for non-quads)"""
    ang = np.full(len(polys), np.nan)
    sj = np.full(len(polys), np.nan)
    for i, p in enumerate(polys):
        if len(p) != 4:
            continue
        Q = V[list(p)]
        n = np.cross(Q[2] - Q[0], Q[3] - Q[1])
        n /= np.linalg.norm(n) + 1e-30
        a, s = [], []
        for k in range(4):
            e1, e2 = Q[(k + 1) % 4] - Q[k], Q[k - 1] - Q[k]
            l = np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-30
            a.append(abs(np.degrees(np.arccos(np.clip(e1 @ e2 / l, -1, 1))) - 90))
            s.append(np.cross(e1, e2) @ n / l)
        ang[i], sj[i] = np.mean(a), min(s)
    return ang, sj


def edges_of(polys):
    E = set()
    for p in polys:
        p = list(p)
        for a, b in zip(p, p[1:] + p[:1]):
            E.add((min(a, b), max(a, b)))
    return np.array(sorted(E))


# ------------------------------------------------------------------------------------------------ data
class Data:
    """Everything the viewer shows, read from the committed bundle viewer_data/ (build_viewer_bundle.py); no dataset,
    tool or pipeline output is needed at run time."""

    def __init__(self):
        b = np.load(DATA / "base.npz")
        self.base = SimpleNamespace(V=b["V"].astype(float), F=b["F"])
        self.layouts, self.motion, self.frames, self._lay_files = {}, {}, {}, {}
        p = next((q for q in (REPORT / "tables" / "summary.json", DATA / "metrics_summary.json") if q.exists()), None)
        self.summary = json.load(open(p)) if p else {}
        self._fields = None
        self._artists = None
        self._tube = None

    def _layout_file(self, B):
        if B not in self._lay_files:
            p = DATA / f"layouts_q{B}.npz"
            self._lay_files[B] = np.load(p) if p.exists() else None
        return self._lay_files[B]

    def layout(self, nm, B):
        key = (nm, B)
        if key not in self.layouts:
            f = self._layout_file(B)
            lay = None
            if f is not None and f"{nm}__V" in f.files:
                V = f[f"{nm}__V"].astype(float)
                polys = unflat(f[f"{nm}__faces"], f[f"{nm}__sizes"])
                val, bnd = valences(polys, len(V))
                ang, sj = quad_quality(V, polys)
                lay = dict(V=V, polys=polys, val=val, bnd=bnd, ang=ang, sj=sj, edges=edges_of(polys), nfaces=len(polys))
            self.layouts[key] = lay
        return self.layouts[key]

    def available(self, nm, B):
        f = self._layout_file(B)
        return f is not None and f"{nm}__V" in f.files

    def frames_of(self, target):
        if target not in self.frames:
            p = MOTION / target / "frames.npz"
            if p.exists():
                d = dict(np.load(p))
                d["X"] = d.pop("Xmm").astype(np.float32) / 1000.0
                self.frames[target] = d
            else:
                self.frames[target] = None
        return self.frames[target]

    def motion_of(self, target, nm, B):
        key = (target, nm, B)
        if key not in self.motion:
            p = MOTION / target / f"{nm}_q{B}.npz"
            if not p.exists():
                return None
            d = dict(np.load(p))
            polys = unflat(d["faces"], d["sizes"])
            n2 = int(d["n2"])
            S1, F1 = catmull_clark(len(d["P"]), [list(q) for q in polys], 1)
            S12, Q = catmull_clark(S1.shape[0], [list(q) for q in F1], 1)
            S = (S12 @ S1).tocsr()
            # distances are stored at level 1 (or at the cage, 20k) and interpolated to the displayed level-2 surface
            d.update(polys=polys, S=S, Q=Q, edges=edges_of(polys), interp=(S12 if int(d["level"]) == 1 else S).tocsr(),
                     joint=np.unpackbits(d["joint"])[:n2].astype(bool), body=np.unpackbits(d["body"])[:n2].astype(bool))
            self.motion[key] = d
        return self.motion[key]

    @staticmethod
    def dist(mo, f):
        """cage-to-target distance (mm) on the level-2 surface at frame f"""
        q = mo["dq"][f].astype(np.float32) / 255.0
        return mo["interp"] @ (DMAX * q * q)

    def bend(self, target):
        """per frame: summed rotation angle (deg) of the hip, knee, shoulder and elbow bones"""
        fr = self.frames_of(target)
        R = fr["A"][:, list(BEND_JOINTS), :, :3]
        tr = np.trace(R, axis1=2, axis2=3)
        return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))).sum(1)

    def series(self, target, nm, B):
        """per-frame metrics (see TIME_METRICS), precomputed at full precision by build_viewer_bundle.py"""
        mo = self.motion_of(target, nm, B)
        return {k[2:]: mo[k] for k in mo if k.startswith("s_")}

    def fields(self):
        if self._fields is None:
            f = np.load(DATA / "fields.npz")
            out = {"n": f["n"].astype(float), "sw": f["sw"]}
            for k in f.files:
                if k.endswith("__dir"):
                    nm = k[:-5]
                    out[nm] = {"dir": f[k].astype(float), "sing": f[f"{nm}__sing"].astype(int)}
            self._fields = out
        return self._fields

    def artists(self):
        if self._artists is None:
            out = {}
            p = DATA / "artists.npz"
            f = np.load(p) if p.exists() else None
            for key, lab in (("smpl", "SMPL template"), ("blender_realistic", "Blender realistic"),
                             ("blender_stylized", "Blender stylised")):
                if f is None or f"{key}__V" not in f.files:
                    continue
                V = f[f"{key}__V"].astype(float)
                polys = unflat(f[f"{key}__faces"], f[f"{key}__sizes"])
                val, bnd = valences(polys, len(V))
                out[key] = {"label": lab, "V": V, "polys": polys, "val": val, "bnd": bnd}
            self._artists = out
        return self._artists

    def tube(self):
        if self._tube is None:
            import tube_patch as T
            import tube_patch2 as T2
            curves = json.load(open(DATA / "tube_curves.json"))
            self._tube = {"T": T, "T2": T2, "tubes": T2.tubes2(), "P": T2.poses2()[0], "curves": curves, "cache": {}}
        return self._tube


def unflat(faces, sizes):
    return [list(map(int, q)) for q in np.split(faces, np.cumsum(sizes)[:-1])]


# ------------------------------------------------------------------------------------------------ app
class App:
    TABS = ["Layouts", "Motion", "Fields", "Artists", "Tube", "Metrics"]

    def __init__(self):
        self.d = Data()
        self.tab = "Layouts"
        self.scene_tab = None
        self.budget = 0
        self.sel = {k: k in ("artist", "osc_kuramoto_curv", "osc_kuramoto_stretch", "instant_meshes") for k in ORDER}
        self.baseline = "artist"
        self.dirty = True
        # layouts
        self.show_wire, self.show_sing, self.quality = True, True, 0
        # motion
        self.target = 1
        self.frame, self.playing, self.fps, self.vmax = 0, False, 15.0, 8.0
        self.show_cage, self.show_target, self.joint_only = False, False, False
        self.show_plot, self.plot_metric, self.plot_rel, self.plot_trace, self.plot_bend = True, 0, False, False, True
        self._t_last = time.perf_counter()
        # fields
        self.solver, self.fview, self.show_sw, self.field_sing = 1, 2, False, True
        # artists
        self.art_overlay = False
        # tube
        self.tb = {"geom": 0, "budget": 1, "family": 0, "offset": 3, "orient": 0, "stagger": 0, "pattern": 0,
                   "length": 0, "regime": 0, "width": 1, "pose": 24, "playing": False, "vmax": 1.5,
                   "show_ref": False}
        self._tube_t = time.perf_counter()
        self.status = ""
        self.force_tab = None

    # ---------------------------------------------------------------- selection helpers
    @property
    def B(self):
        return BUDGETS[self.budget]

    def selected(self):
        out = [k for k in ORDER if self.sel[k]]
        if self.baseline in out:
            out.remove(self.baseline)
            out.insert(0, self.baseline)
        return out

    def present(self, nm):
        if self.tab == "Motion":
            return (MOTION / cache_name(self.target, self.B) / f"{nm}_q{self.B}.npz").exists()
        return self.d.available(nm, self.B)

    # ---------------------------------------------------------------- scenes
    def clear(self):
        ps.remove_all_structures()
        ps.remove_all_groups()

    def build_layouts(self):
        self.clear()
        shown = [k for k in self.selected() if self.present(k)]
        for i, nm in enumerate(shown):
            lay = self.d.layout(nm, self.B)
            V = lay["V"] + np.array([i * SPACING, 0, 0])
            m = ps.register_surface_mesh(nm, V, lay["polys"], color=COLOR[nm], edge_width=1.0 if self.show_wire else 0.0,
                                         edge_color=(0.12, 0.12, 0.14), smooth_shade=False, material="clay")
            if self.quality == 1:
                m.add_scalar_quantity("angle deviation", np.nan_to_num(lay["ang"], nan=0.0), defined_on="faces",
                                      cmap="reds", vminmax=(0, 30), enabled=True)
            elif self.quality == 2:
                m.add_scalar_quantity("scaled Jacobian", np.nan_to_num(lay["sj"], nan=1.0), defined_on="faces",
                                      cmap="viridis", vminmax=(0.3, 1.0), enabled=True)
            if self.show_sing:
                self._sing_points(nm, V, lay["val"], lay["bnd"])
        self.shown = shown
        self.status = f"{len(shown)} layouts at {self.B} quads" if shown else "Select methods on the left"

    def _sing_points(self, nm, V, val, bnd):
        for key, mask, col in (("v3", (val == 3) & ~bnd, (0.90, 0.25, 0.25)),
                               ("v5", (val >= 5) & ~bnd, (0.25, 0.45, 0.95))):
            if mask.any():
                ps.register_point_cloud(f"{nm} {key}", V[mask], color=col, radius=0.0055, material="flat")

    def build_motion(self):
        self.clear()
        target = cache_name(self.target, self.B)
        fr = self.d.frames_of(target)
        self.shown = []
        if fr is None:
            self.status = f"No motion cache {target}. Run viewer_cache.py (see its docstring)."
            return
        self.nframes = len(fr["frames"])
        self.frame = min(self.frame, self.nframes - 1)
        for nm in self.selected():
            mo = self.d.motion_of(target, nm, self.B)
            if mo is None:
                continue
            self.shown.append(nm)
        for i, nm in enumerate(self.shown):
            mo = self.d.motion_of(target, nm, self.B)
            off = np.array([i * SPACING_MOTION, 0, 0])
            Xs, P = self._pose(mo, fr, self.frame)
            # edge_width explicit: polyscope keeps per-name options, and the Layouts tab draws "<nm>" with edges
            s = ps.register_surface_mesh(f"{nm}", Xs + off, mo["Q"], smooth_shade=True, material="wax", edge_width=0.0)
            s.add_scalar_quantity("distance (mm)", self._dist(mo), cmap="viridis", vminmax=(0, self.vmax),
                                  enabled=True)
            c = ps.register_curve_network(f"{nm} cage", P + off, mo["edges"], radius=0.0009,
                                          color=(0.08, 0.08, 0.1), enabled=self.show_cage)
            if self.show_target:
                ps.register_surface_mesh(f"{nm} target", fr["X"][self.frame] + off, fr["F"],
                                         color=(0.95, 0.95, 0.97), transparency=0.25, smooth_shade=True)
        if self.show_plot:                              # per-frame metrics for the plot (~1.5 s per new method)
            for nm in self.shown:
                self.d.series(target, nm, self.B)
        n = len(self.shown)
        held = "motion set" if self.B == FINAL else "subject"
        self.status = (f"{n} rigged cages, held-out {held} {fr['subject']}, {self.nframes} frames"
                       if n else "No cached methods selected for this target and budget")

    def _pose(self, mo, fr, f):
        A = fr["A"][f]
        P = mo["P"]
        Ph = np.c_[P, np.ones(len(P))]
        q = np.einsum("nkij,nj->nki", A[mo["bones"]], Ph)
        Pt = (mo["w"][..., None] * q).sum(1)
        return mo["S"] @ Pt, Pt

    def _dist(self, mo):
        d = self.d.dist(mo, self.frame)
        if self.joint_only:
            d = np.where(mo["joint"], d, 0.0)
        return d

    def update_motion_frame(self):
        target = cache_name(self.target, self.B)
        fr = self.d.frames_of(target)
        for i, nm in enumerate(self.shown):
            mo = self.d.motion_of(target, nm, self.B)
            off = np.array([i * SPACING_MOTION, 0, 0])
            Xs, P = self._pose(mo, fr, self.frame)
            s = ps.get_surface_mesh(nm)
            s.update_vertex_positions(Xs + off)
            s.add_scalar_quantity("distance (mm)", self._dist(mo), cmap="viridis", vminmax=(0, self.vmax),
                                  enabled=True)
            ps.get_curve_network(f"{nm} cage").update_node_positions(P + off)
            if self.show_target and ps.has_surface_mesh(f"{nm} target"):
                ps.get_surface_mesh(f"{nm} target").update_vertex_positions(fr["X"][self.frame] + off)

    def build_fields(self):
        self.clear()
        f = self.d.fields()
        b = self.d.base
        solver = ["knoppel", "kuramoto", "winfree"][self.solver]
        refs = {0: ["curv"], 1: ["stretch"], 2: ["curv", "stretch"]}[self.fview]
        cols = {"curv": (0.95, 0.60, 0.25), "stretch": (0.20, 0.70, 0.95)}
        for i, ref in enumerate(refs if self.fview != 2 else ["curv", "stretch"]):
            off = np.array([i * SPACING, 0, 0]) if self.fview == 2 else np.zeros(3)
            m = ps.register_surface_mesh(f"body {ref}", b.V + off, b.F, color=(0.90, 0.90, 0.92),
                                         edge_width=0.0, smooth_shade=True, material="clay")
            fd = f[f"{solver}_{ref}"]
            D = fd["dir"]
            m.add_tangent_vector_quantity("cross field", np.tile([1.0, 0.0], (len(D), 1)), D,
                                          np.cross(f["n"], D), n_sym=4, enabled=True, color=cols[ref],
                                          length=0.012, radius=0.0011)
            if self.show_sw:
                m.add_scalar_quantity("motion stretch weight (log)", np.log10(f["sw"] + 1e-4), defined_on="faces",
                                      cmap="blues", enabled=True)
            if self.field_sing:
                s = fd["sing"]
                for key, mask, col in (("v3", s > 0, (0.90, 0.25, 0.25)), ("v5", s < 0, (0.25, 0.45, 0.95))):
                    if mask.any():
                        ps.register_point_cloud(f"{ref} {key}", b.V[mask] + off, color=col, radius=0.006,
                                                material="flat")
        self.shown = []
        a, c = f[f"{solver}_curv"]["dir"], f[f"{solver}_stretch"]["dir"]
        t = np.arctan2((np.cross(a, c) * f["n"]).sum(1), (a * c).sum(1))
        self.field_diff = float(np.degrees(np.abs(((4 * t + np.pi) % (2 * np.pi) - np.pi) / 4)).mean())
        self.field_counts = {r: (int((f[f"{solver}_{r}"]["sing"] > 0).sum()), int((f[f"{solver}_{r}"]["sing"] < 0).sum()))
                             for r in ("curv", "stretch")}
        self.status = f"{solver.capitalize()} field: curvature vs. stretch differ by {self.field_diff:.1f}° on average"

    def build_artists(self):
        self.clear()
        A = self.d.artists()
        cols = {"smpl": (0.95, 0.55, 0.10), "blender_realistic": (0.15, 0.65, 0.25), "blender_stylized": (0.55, 0.35, 0.85)}
        if self.art_overlay:
            b = self.d.base
            ps.register_surface_mesh("body", b.V, b.F, color=(0.9, 0.9, 0.92), smooth_shade=True, material="clay")
            for key, a in A.items():
                m = ((a["val"] != 4) & ~a["bnd"])
                ps.register_point_cloud(a["label"], a["V"][m], color=cols[key], radius=0.006, material="flat")
        else:
            for i, (key, a) in enumerate(A.items()):
                V = a["V"] + np.array([i * SPACING, 0, 0])
                ps.register_surface_mesh(a["label"], V, a["polys"], color=(0.92, 0.85, 0.78), edge_width=0.8,
                                         edge_color=(0.15, 0.15, 0.17), smooth_shade=False, material="clay")
                self._sing_points(a["label"], V, a["val"], a["bnd"])
        self.shown = []
        self.status = "Artist layouts registered to the SMPL-X canonical body"

    # ---------------------------------------------------------------- tube
    TB_BUDGETS = [(10, 14), (12, 20), (16, 28)]
    TB_REGIMES = ["flex", "flex2", "twist"]
    TB_REGIME_LAB = ["Elbow flexion", "Wrist flexion", "Twist"]
    TB_WIDTHS = [0.04, 0.07, 0.10]
    T_ORIENT = ["inner_outer", "sides"]
    I_ORIENT = ["inner", "outer", "side"]
    PATTERNS = ["A", "C", "Cm"]

    def tube_offsets(self):
        fam = ["T", "I"][self.tb["family"]]
        return [-0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09] + ([0.12] if fam == "I" else [])

    def tube_candidate(self, tube, n, rows):
        tb, td = self.tb, self.d.tube()
        off = self.tube_offsets()[min(tb["offset"], len(self.tube_offsets()) - 1)]
        if tb["family"] == 0:
            cands = td["T"].candidates(n, rows, tube)
            want = dict(offset=off, orient=self.T_ORIENT[tb["orient"] % 2], stagger=[0, 2][tb["stagger"]],
                        pattern=self.PATTERNS[tb["pattern"]])
        else:
            cands = td["T2"].island_candidates(n, rows, tube)
            want = dict(offset=off, orient=self.I_ORIENT[tb["orient"] % 3], stagger=[2, 4][tb["length"]])
        for c in cands:
            if all(abs(c[k] - v) < 1e-9 if isinstance(v, float) else c[k] == v for k, v in want.items()):
                return c
        return None

    def build_tube(self):
        self.clear()
        tb, td = self.tb, self.d.tube()
        n, rows = self.TB_BUDGETS[tb["budget"]]
        tube = td["tubes"][tb["geom"]]
        cand = self.tube_candidate(tube, n, rows)
        self.shown = []
        if cand is None:
            self.status = "No candidate with these factors"
            return
        key = (tb["geom"], tb["budget"], tb["family"], cand["offset"], cand["orient"], cand["stagger"], cand["pattern"],
               tb["regime"], tb["width"])
        if key not in td["cache"]:
            lay = td["T"].build_layout(n, rows, tube, cand["units"], theta0=cand["theta0"])
            ev = td["T2"].Evaluator2(tube, lay, td["P"])
            reg, w = self.TB_REGIMES[tb["regime"]], self.TB_WIDTHS[tb["width"]]
            W = tube.weights(ev.cs, w)
            Pc = ev.cage_lbs(reg, W)
            X = ev.ref("lbs", reg, w)
            Y = np.stack([ev.S @ p for p in Pc])
            err = 1e3 * np.linalg.norm(Y - X, axis=2)
            rms = np.sqrt((err ** 2 * lay["aw"][None]).sum(1))
            val, fixed = lay["valence"], lay["fixed"]
            td["cache"][key] = dict(lay=lay, Pc=Pc, Y=Y, X=X, err=err, rms=rms, poles=np.where((val != 4) & ~fixed)[0],
                                    edges=edges_of(lay["faces"]))
            if len(td["cache"]) > 40:
                td["cache"].pop(next(iter(td["cache"])))
        self.tube_cur = td["cache"][key]
        self.tube_cand = cand
        self._tube_draw(new=True)

    @staticmethod
    def _rt(A):
        """display frame for the tube: axis z -> x, bend direction y kept, x -> -z (a rotation)"""
        return A[..., [2, 1, 0]] * np.array([1.0, 1.0, -1.0])

    def _tube_draw(self, new=False):
        c, k = self.tube_cur, self.tb["pose"]
        rt = self._rt
        lay = c["lay"]
        if new:
            s = ps.register_surface_mesh("tube", rt(c["Y"][k]), lay["F2"], smooth_shade=True, material="wax")
            ps.register_curve_network("tube cage", rt(c["Pc"][k]), c["edges"], radius=0.0006, color=(0.08, 0.08, 0.1))
            ps.register_point_cloud("poles", rt(c["Pc"][k][c["poles"]]), radius=0.0035, color=(0.95, 0.3, 0.3),
                                    material="flat")
            ref = ps.register_surface_mesh("dense rig (reference)", rt(c["X"][k]), lay["F2"], color=(0.95, 0.95, 0.97),
                                           transparency=0.3, enabled=self.tb["show_ref"])
        else:
            ps.get_surface_mesh("tube").update_vertex_positions(rt(c["Y"][k]))
            ps.get_curve_network("tube cage").update_node_positions(rt(c["Pc"][k]))
            ps.get_point_cloud("poles").update_point_positions(rt(c["Pc"][k][c["poles"]]))
            ps.get_surface_mesh("dense rig (reference)").update_vertex_positions(rt(c["X"][k]))
        ps.get_surface_mesh("tube").add_scalar_quantity("error (mm)", c["err"][k], cmap="viridis",
                                                        vminmax=(0, self.tb["vmax"]), enabled=True)
        ps.get_surface_mesh("dense rig (reference)").set_enabled(self.tb["show_ref"])
        cand = self.tube_cand
        self.status = (f"Tube {self.tb['geom']}: {lay['nquads']} quads, {len(c['poles'])} poles, offset "
                       f"{100 * cand['offset']:+.0f} cm; pose RMS {c['rms'][k]:.3f} mm")

    def tube_curve(self):
        """motion-added error vs. offset from the full run (mean over geometries and the factors not fixed)"""
        tb, td = self.tb, self.d.tube()
        fam = ["T", "I"][tb["family"]]
        n, _ = self.TB_BUDGETS[tb["budget"]]
        reg, w = self.TB_REGIMES[tb["regime"]], self.TB_WIDTHS[tb["width"]]
        key = f"R1|{w}|{reg}"
        cur = td["curves"]                           # precomputed from the full run by build_viewer_bundle.py
        return np.array([cur.get(f"{fam}|{n}|{key}|{round(off, 6)}", np.nan) for off in self.tube_offsets()])

    # ---------------------------------------------------------------- rebuild dispatcher
    def rebuild(self):
        {"Layouts": self.build_layouts, "Motion": self.build_motion, "Fields": self.build_fields,
         "Artists": self.build_artists, "Tube": self.build_tube}.get(self.scene_tab, lambda: None)()
        self.dirty = False
        sig = (self.scene_tab, tuple(getattr(self, "shown", []) or []), self.budget, self.fview, self.art_overlay,
               self.tb["family"], self.tb["budget"], self.tb["geom"])
        if sig != getattr(self, "_cam_sig", None):
            self._cam_sig = sig
            self.fit_camera()

    # ---------------------------------------------------------------- GUI
    def gui(self):
        io_w, io_h = im.GetIO().DisplaySize
        im.SetNextWindowPos((0, 0))
        im.SetNextWindowSize((PANEL_W, io_h))
        flags = (im.ImGuiWindowFlags_NoTitleBar | im.ImGuiWindowFlags_NoResize | im.ImGuiWindowFlags_NoMove |
                 im.ImGuiWindowFlags_NoCollapse | im.ImGuiWindowFlags_NoBringToFrontOnFocus)
        im.Begin("explorer", True, flags)
        f = FONTS.get("title")
        if f is not None:
            im.PushFont(f, 0.0) if _pushfont_takes_size() else im.PushFont(f)
        im.Text("Deformation-aware quad layouts")
        if f is not None:
            im.PopFont()
        hint("Semester experiments: layouts, rigged-cage motion, oscillator fields, artists, tube joint.")
        im.Spacing()

        if self.force_tab:
            self.tab = self.force_tab
            if self.tab != "Metrics":
                self.scene_tab, self.dirty = self.tab, True
            self.force_tab = None
        self.segmented()
        im.Spacing()
        footer = 3.2 * im.GetTextLineHeightWithSpacing()
        im.PushStyleColor(im.ImGuiCol_ChildBg, u32((0, 0, 0, 0)))
        im.BeginChild("body", (0, -footer), 0)
        im.PopStyleColor()
        getattr(self, f"gui_{self.tab.lower()}")()
        im.EndChild()

        # status line at the bottom
        im.Separator()
        im.PushStyleColor(im.ImGuiCol_Text, u32(TEXT_DIM))
        im.TextWrapped(self.status)
        im.PopStyleColor()
        im.End()

    def segmented(self):
        """two rows of three equal buttons acting as tabs; the active one is filled with the accent colour"""
        w = (im.GetContentRegionAvail()[0] - 2 * im.GetStyle().ItemSpacing[0]) / 3
        for i, t in enumerate(self.TABS):
            if i % 3:
                im.SameLine()
            active = self.tab == t
            if active:
                im.PushStyleColor(im.ImGuiCol_Button, u32((0.27, 0.55, 0.48, 1.0)))
                im.PushStyleColor(im.ImGuiCol_ButtonHovered, u32((0.30, 0.60, 0.52, 1.0)))
            if im.Button(t, (w, 30)) and not active:
                self.tab = t
                if t != "Metrics":
                    self.scene_tab, self.dirty = t, True
            if active:
                im.PopStyleColor(2)

    def fit_camera(self):
        """frame every registered structure in the part of the window right of the panel"""
        lo, hi = ps.get_bounding_box()
        lo, hi = np.asarray(lo), np.asarray(hi)
        if not np.all(np.isfinite(lo)) or np.any(hi < lo):
            return
        W, H = ps.get_window_size()
        frac = max((W - PANEL_W) / W, 0.3)
        ph = PLOT_H + 24 if (self.scene_tab == "Motion" and self.show_plot) else 0
        fracv = max((H - ph) / H, 0.4)
        c = 0.5 * (lo + hi)
        sw, sh = (hi - lo)[0] * 1.08, (hi - lo)[1] * 1.12
        tv = np.tan(np.radians(ps.get_view_camera_parameters().get_fov_vertical_deg() / 2))
        th = tv * W / H
        dist = max(sw / (2 * th * frac), sh / (2 * tv * fracv), 0.1) + 0.5 * (hi - lo)[2]
        shift = (PANEL_W / 2) / W * 2 * dist * th
        vshift = (ph / 2) / H * 2 * dist * tv
        tgt = c - np.array([shift, vshift, 0])
        ps.look_at(tgt + np.array([0, 0.1 * sh, dist]), tgt)

    # ---- shared method chooser
    def gui_methods(self, motion=False):
        im.SeparatorText("Budget")
        for i, B in enumerate(BUDGETS):
            if im.RadioButton(BUDGET_LABEL[B] + "##bud", self.budget == i):
                self.budget, self.dirty = i, True
            im.SameLine()
        im.NewLine()
        im.SeparatorText("Methods")
        help_marker("Shown left to right in this order; the baseline is always first.")
        if im.Button("All"):
            for k in ORDER:
                self.sel[k] = True
            self.dirty = True
        im.SameLine()
        if im.Button("None"):
            for k in ORDER:
                self.sel[k] = False
            self.dirty = True
        im.SameLine()
        if im.Button("Motion vs. static"):
            for k in ORDER:
                self.sel[k] = k in ("artist", "osc_kuramoto_curv", "osc_kuramoto_stretch", "osc_winfree_curv",
                                    "osc_winfree_stretch")
            self.dirty = True
        im.SameLine()
        if im.Button("20k leaders"):                    # (2026-12-12) best of each family in the final round
            self.budget = BUDGETS.index(FINAL)
            for k in ORDER:
                self.sel[k] = k in ("artist", "marcias", "osc_winfree_stretch", "osc_knoppel_stretch",
                                    "osc_knoppel_curv", "neurcross_12mm")
            self.dirty = True
        if im.Button("Remeshers"):
            for k in ORDER:
                self.sel[k] = k in ("artist", "marcias", "instant_meshes", "quadriflow", "neurcross", "feq",
                                    "neurcross_12mm", "neurcross_20mm")
            self.dirty = True
        im.BeginChild("methods", (0, 300), im.ImGuiChildFlags_Borders)
        for g, col, ms in GROUPS:
            im.TextDisabled(g.upper())
            for k, lab in ms:
                ok = self.present(k)
                if not ok:
                    im.BeginDisabled()
                swatch(col)
                ch, v = im.Checkbox(lab + ("" if ok else "  (n/a)") + f"##{k}", self.sel[k])
                if not ok:
                    im.EndDisabled()
                if ch:
                    self.sel[k], self.dirty = v, True
        im.EndChild()
        im.SeparatorText("Baseline")
        names = [LABEL[k] for k in ORDER]
        ch, i = im.Combo("##baseline", ORDER.index(self.baseline), names)
        if ch:
            self.baseline = ORDER[i]
            self.sel[self.baseline] = True
            self.dirty = True
        help_marker("Always shown first; Motion statistics and the Metrics tab report differences against it.")

    # ---- tabs
    def gui_layouts(self):
        self.gui_methods()
        im.SeparatorText("Display")
        for lab, attr in (("Wireframe", "show_wire"), ("Singularities", "show_sing")):
            ch, v = im.Checkbox(lab, getattr(self, attr))
            if ch:
                setattr(self, attr, v)
                self.dirty = True
            im.SameLine()
        im.NewLine()
        ch, q = im.Combo("Colour", self.quality, ["Method colour", "Corner-angle deviation", "Scaled Jacobian"])
        if ch:
            self.quality, self.dirty = q, True
        if self.quality == 1:
            colorbar(0, 30, "°", "viridis")
        elif self.quality == 2:
            colorbar(0.3, 1.0, "", "viridis")
        hint("Red points: valence 3. Blue points: valence 5 or more.")
        if self.shown and self.scene_tab == "Layouts" and not self.dirty:
            im.SeparatorText("Shown (left to right)")
            if im.BeginTable("lay", 4, im.ImGuiTableFlags_RowBg | im.ImGuiTableFlags_SizingStretchProp):
                for h in ("method", "faces", "val 3", "val 5+"):
                    im.TableSetupColumn(h)
                im.TableHeadersRow()
                for k in self.shown:
                    lay = self.d.layout(k, self.B)
                    im.TableNextRow()
                    im.TableNextColumn()
                    swatch(COLOR[k], 9)
                    im.Text(LABEL[k])
                    im.TableNextColumn()
                    im.Text(str(lay["nfaces"]))
                    im.TableNextColumn()
                    im.Text(str(int(((lay["val"] == 3) & ~lay["bnd"]).sum())))
                    im.TableNextColumn()
                    im.Text(str(int(((lay["val"] >= 5) & ~lay["bnd"]).sum())))
                im.EndTable()

    def gui_motion(self):
        im.SeparatorText("Target")
        for i, lab in enumerate(("Captured (dFAUST)", "Pure LBS")):
            if im.RadioButton(lab, self.target == i):
                self.target, self.dirty = i, True
            im.SameLine()
        im.NewLine()
        help_marker("dFAUST: real soft-tissue motion. Pure LBS: the personalised SMPL rig without pose correctives; "
                    "only the cage's own skinning interpolation differs between methods.")
        if self.B == FINAL:
            hint("20k (final): pure LBS on the SMPL mean body only; held-out motion set 50002.")
        self.gui_methods(motion=True)
        im.SeparatorText("Playback")
        nf = getattr(self, "nframes", 1)
        if im.Button("Pause" if self.playing else "Play", (70, 0)):
            self.playing = not self.playing
        im.SameLine()
        if im.Button("<"):
            self.frame = (self.frame - 1) % nf
            self.update_motion_frame()
        im.SameLine()
        if im.Button(">"):
            self.frame = (self.frame + 1) % nf
            self.update_motion_frame()
        im.SameLine()
        if im.Button("Most bent"):
            fr = self.d.frames_of(cache_name(self.target, self.B))
            if fr is not None:
                ang = [sum(np.arccos(np.clip((np.trace(A[j][:, :3]) - 1) / 2, -1, 1)) for j in (4, 5, 18, 19))
                       for A in fr["A"]]
                self.frame = int(np.argmax(ang))
                self.update_motion_frame()
        im.PushItemWidth(-1)
        ch, v = im.SliderInt("##frame", self.frame, 0, max(nf - 1, 0), "frame %d")
        if ch:
            self.frame = v
            self.update_motion_frame()
        ch, v = im.SliderFloat("##fps", self.fps, 2, 30, "%.0f fps")
        if ch:
            self.fps = v
        im.PopItemWidth()
        im.SeparatorText("Display")
        changed = False
        for lab, attr in (("Cage wireframe", "show_cage"), ("Target ghost", "show_target"),
                          ("Joint band only", "joint_only")):
            ch, v = im.Checkbox(lab, getattr(self, attr))
            if ch:
                setattr(self, attr, v)
                changed = True
        ch, v = im.Checkbox("Metrics over time (plot)", self.show_plot)
        if ch:
            self.show_plot, self._cam_sig = v, None      # refit the camera around the plot
        if changed:
            self.dirty = True
        im.PushItemWidth(-1)
        ch, v = im.SliderFloat("##vmax", self.vmax, 1, 30, "colour max %.0f mm")
        im.PopItemWidth()
        if ch:
            self.vmax = v
            self.update_motion_frame()
        colorbar(0, round(self.vmax, 1), "mm")
        if self.shown and self.scene_tab == "Motion" and not self.dirty:
            self.gui_frame_stats()

    def gui_frame_stats(self):
        target = cache_name(self.target, self.B)
        im.SeparatorText("This frame (cage to target)")
        rows = []
        for k in self.shown:
            mo = self.d.motion_of(target, k, self.B)
            if mo is None or self.frame >= len(mo["dq"]):
                continue
            s = self.d.series(target, k, self.B)      # full-precision per-frame statistics from the bundle
            f = self.frame
            rows.append((k, float(s["jmean"][f]), float(s["jp95"][f]), float(s["bmax"][f]), float(s["jmean"].mean())))
        base = next((r for r in rows if r[0] == self.baseline), None)
        flags = im.ImGuiTableFlags_RowBg | im.ImGuiTableFlags_SizingStretchProp | im.ImGuiTableFlags_BordersInnerH
        if im.BeginTable("fs", 5, flags):
            for h in ("method", "mean", "p95", "max", "all frames"):
                im.TableSetupColumn(h)
            im.TableHeadersRow()
            for k, mean, p95, mx, allm in rows:
                im.TableNextRow()
                im.TableNextColumn()
                swatch(COLOR[k], 9)
                im.Text(LABEL[k])
                im.TableNextColumn()
                im.Text(f"{mean:.2f}")
                im.TableNextColumn()
                im.Text(f"{p95:.1f}")
                im.TableNextColumn()
                im.Text(f"{mx:.0f}")
                im.TableNextColumn()
                if base is not None and k != self.baseline:
                    rel = 100 * (allm / base[4] - 1)
                    im.TextColored((0.45, 0.85, 0.6, 1) if rel < 0 else (0.95, 0.5, 0.45, 1), f"{rel:+.1f}%")
                else:
                    im.Text(f"{allm:.2f}")
            im.EndTable()
        hint("Joint band, mm. 'All frames': mean over the cached frames; relative to the baseline for the others. "
             "Distances are correspondence-free, cage side only (missing geometry shows in the Metrics tab, t->c).")

    def gui_timeplot(self):
        """floating plot under the scene: one line per shown method over all cached frames, cursor at the current
        frame; click or drag in the plot to scrub; hover for the values at that frame"""
        target = cache_name(self.target, self.B)
        ser = [(k, self.d.series(target, k, self.B)) for k in self.shown]
        key, name, unit, desc = TIME_METRICS[self.plot_metric]
        base = next((s for k, s in ser if k == self.baseline), None)
        rel = self.plot_rel and base is not None
        ys = []
        for k, s in ser:
            y = s[key].astype(float)
            if rel:
                y = (y - base[key]) if key in ("qsj", "qfold") else 100 * (y / np.maximum(base[key], 1e-12) - 1)
            ys.append(y)
        runit = ("pts" if key == "qfold" else "") if rel and key in ("qsj", "qfold") else ("%" if rel else unit)
        nf = len(ys[0])

        W, H = im.GetIO().DisplaySize
        im.SetNextWindowPos((PANEL_W + 12, H - PLOT_H - 12))
        im.SetNextWindowSize((W - PANEL_W - 24, PLOT_H))
        im.SetNextWindowBgAlpha(0.88)
        flags = (im.ImGuiWindowFlags_NoTitleBar | im.ImGuiWindowFlags_NoResize | im.ImGuiWindowFlags_NoMove |
                 im.ImGuiWindowFlags_NoCollapse | im.ImGuiWindowFlags_NoScrollbar)
        im.Begin("timeplot", True, flags)
        im.PushItemWidth(250)
        ch, v = im.Combo("##metric", self.plot_metric, [m[1] for m in TIME_METRICS])
        if ch:
            self.plot_metric = v
        im.PopItemWidth()
        im.SameLine()
        ch, v = im.Checkbox(f"vs {LABEL.get(self.baseline, self.baseline)}", self.plot_rel)
        if ch:
            self.plot_rel = v
        im.SameLine()
        ch, v = im.Checkbox("Trace while playing", self.plot_trace)
        if ch:
            self.plot_trace = v
        im.SameLine()
        ch, v = im.Checkbox("Bend", self.plot_bend)
        if ch:
            self.plot_bend = v
        im.SameLine()
        help_marker(f"{desc}. " + ("Relative to the baseline per frame (difference for Jacobian/folds). " if rel else "")
                    + "Grey line: summed hip/knee/shoulder/elbow rotation (how bent the pose is). "
                    + "Legend in scene order, left to right; the value is at the current frame, the bracket is the "
                    + "mean over all frames. Click or drag in the plot to scrub. "
                    + f"Joint-band quads: {', '.join(f'{LABEL[k]} {int(s['nq'])}' for k, s in ser)}.")

        # legend
        im.PushStyleColor(im.ImGuiCol_Text, u32(TEXT_DIM))
        right = im.GetCursorScreenPos()[0] + im.GetContentRegionAvail()[0]
        for i, ((k, s), y) in enumerate(zip(ser, ys)):
            txt = f"{LABEL[k]}  {y[self.frame]:.3g} ({np.mean(y):.3g})"
            if i:
                im.SameLine(0, 14)
                if im.GetCursorScreenPos()[0] + 16 + im.CalcTextSize(txt)[0] > right:
                    im.NewLine()
            swatch(SERIES[i % len(SERIES)], 9)
            im.Text(txt)
        im.PopStyleColor()

        # canvas
        x0, y0 = im.GetCursorScreenPos()
        cw, chh = im.GetContentRegionAvail()
        cw, chh = max(cw, 50), max(chh, 40)
        im.InvisibleButton("canvas", (cw, chh))
        hovered, active = im.IsItemHovered(), im.IsItemActive()
        mx, my = im.GetMousePos()
        dl = im.GetWindowDrawList()
        lm, bm = 52, 16                               # room for y labels and x labels
        px0, px1, py0, py1 = x0 + lm, x0 + cw - 6, y0 + 4, y0 + chh - bm
        dl.AddRectFilled((px0, py0), (px1, py1), u32((0.06, 0.065, 0.075, 1.0)), 3.0)

        shown_to = self.frame + 1 if (self.plot_trace and self.playing) else nf
        allv = np.concatenate([y[:shown_to] for y in ys])
        lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
        if rel:
            lo, hi = min(lo, 0.0), max(hi, 0.0)
        pad = 0.06 * (hi - lo) if hi > lo else max(abs(hi), 1.0) * 0.1
        lo, hi = lo - pad, hi + pad
        fx = lambda f: px0 + (px1 - px0) * f / max(nf - 1, 1)
        fy = lambda v: py1 - (py1 - py0) * (v - lo) / (hi - lo)

        if self.plot_bend:
            b = self.d.bend(target)
            bn = (b - b.min()) / max(np.ptp(b), 1e-9)
            bp = np.asfortranarray(np.c_[[fx(f) for f in range(nf)], py1 - 0.9 * (py1 - py0) * bn].astype(np.float32))
            dl.AddPolyline(bp, u32((1, 1, 1, 0.22)), 0, 1.0)
        # grid and labels
        step = 10 ** np.floor(np.log10((hi - lo) / 4))
        step *= next(m for m in (1, 2, 5, 10) if (hi - lo) / (step * m) <= 5)
        for t in np.arange(np.ceil(lo / step) * step, hi, step):
            yy = fy(t)
            dl.AddLine((px0, yy), (px1, yy), u32((1, 1, 1, 0.07)))
            dl.AddText((x0 + 2, yy - 7), u32(TEXT_DIM), f"{t:.3g}")
        dl.AddText((x0 + 2, py0), u32(TEXT_DIM), runit)
        if rel:
            dl.AddLine((px0, fy(0)), (px1, fy(0)), u32((1, 1, 1, 0.3)), 1.0)
        for f in range(0, nf, 10):
            dl.AddText((fx(f) - 6, py1 + 1), u32(TEXT_DIM), str(f))
        # series
        dl.PushClipRect((px0, py0), (px1, py1), True)
        xs = np.array([fx(f) for f in range(shown_to)], dtype=np.float32)
        for i, y in enumerate(ys):
            pts = np.asfortranarray(np.c_[xs, [fy(v) for v in y[:shown_to]]].astype(np.float32))
            thick = 2.4 if self.shown[i] == self.baseline else 1.6
            if len(pts) > 1:
                dl.AddPolyline(pts, u32(rgba(SERIES[i % len(SERIES)], 0.95)), 0, thick)
            dl.AddCircleFilled((fx(self.frame), fy(y[self.frame])), 3.5, u32(rgba(SERIES[i % len(SERIES)])))
        dl.PopClipRect()
        cx = fx(self.frame)
        dl.AddLine((cx, py0), (cx, py1), u32(ACCENT), 1.5)

        # interaction
        if (hovered or active) and px0 <= mx <= px1 + 4:
            f = int(round((min(max(mx, px0), px1) - px0) / (px1 - px0) * (nf - 1)))
            if active and f != self.frame:
                self.frame = f
                self.update_motion_frame()
            if hovered and not active:
                dl.AddLine((fx(f), py0), (fx(f), py1), u32((1, 1, 1, 0.25)))
                im.BeginTooltip()
                im.Text(f"frame {f}" + (f"   bend {self.d.bend(target)[f]:.0f} deg" if self.plot_bend else ""))
                order = np.argsort([y[f] for y in ys])
                if key == "qsj":
                    order = order[::-1]
                for i in order:
                    swatch(SERIES[i % len(SERIES)], 9)
                    im.Text(f"{LABEL[self.shown[i]]}: {ys[i][f]:.3g} {runit}")
                im.EndTooltip()
        im.End()

    def gui_fields(self):
        im.SeparatorText("Oscillator solver")
        for i, lab in enumerate(("Knöppel (convex)", "Kuramoto flow", "Winfree network")):
            if im.RadioButton(lab, self.solver == i):
                self.solver, self.dirty = i, True
        im.SeparatorText("Reference")
        for i, lab in enumerate(("Curvature (static)", "Stretch (motion)", "Both, side by side")):
            if im.RadioButton(lab, self.fview == i):
                self.fview, self.dirty = i, True
        im.SeparatorText("Display")
        for lab, attr in (("Singularities", "field_sing"), ("Motion stretch weight", "show_sw")):
            ch, v = im.Checkbox(lab, getattr(self, attr))
            if ch:
                setattr(self, attr, v)
                self.dirty = True
        if hasattr(self, "field_counts"):
            im.SeparatorText("Summary")
            for r, lab in (("curv", "curvature"), ("stretch", "stretch")):
                a, b = self.field_counts[r]
                im.BulletText(f"{lab}: {a} valence-3, {b} valence-5")
            im.BulletText(f"mean angle between the two fields: {self.field_diff:.1f}°")
        hint("Fields minimise smoothness + pinning to a reference direction. The motion reference is the "
             "stretch-weighted circular mean of the principal stretch over the PosePrior motion; its strength "
             "vanishes where the body does not deform.")

    def gui_artists(self):
        im.SeparatorText("View")
        for i, lab in enumerate(("Side by side", "Overlay singularities")):
            if im.RadioButton(lab, self.art_overlay == bool(i)):
                self.art_overlay, self.dirty = bool(i), True
        hint("Three artist layouts registered to the SMPL-X canonical body. Inter-artist F1 at 2 cm: 0.72 on the "
             "head, 0.06 on the torso (chance 0.04).")
        if self.art_overlay:
            for lab, c in (("SMPL template", (0.95, 0.55, 0.10)), ("Blender realistic", (0.15, 0.65, 0.25)),
                           ("Blender stylised", (0.55, 0.35, 0.85))):
                swatch(c)
                im.Text(lab)

    def gui_tube(self):
        tb = self.tb
        ch_any = False

        def radio_row(label, key, opts):
            nonlocal ch_any
            im.TextDisabled(label)
            for i, o in enumerate(opts):
                if i:
                    im.SameLine()
                if im.RadioButton(f"{o}##{key}", tb[key] == i):
                    tb[key] = i
                    ch_any = True

        im.SeparatorText("Layout")
        radio_row("Family", "family", ["Transition n to n-4", "Island (fixed budget)"])
        radio_row("Budget", "budget", ["~110 quads", "~210", "~400"])
        offs = self.tube_offsets()
        tb["offset"] = min(tb["offset"], len(offs) - 1)
        im.PushItemWidth(-1)
        ch, v = im.SliderInt("##off", tb["offset"], 0, len(offs) - 1, f"offset {100 * offs[tb['offset']]:+.0f} cm")
        im.PopItemWidth()
        if ch:
            tb["offset"], ch_any = v, True
        if tb["family"] == 0:
            radio_row("Orientation", "orient", ["inner/outer", "sides"])
            radio_row("Stagger", "stagger", ["same row", "2 rows"])
            radio_row("Unit pattern", "pattern", self.PATTERNS)
        else:
            radio_row("Orientation", "orient", ["inner", "outer", "side"])
            radio_row("Island length", "length", ["2 rows", "4 rows"])
        im.SeparatorText("Motion")
        radio_row("Regime", "regime", self.TB_REGIME_LAB)
        radio_row("Blend width", "width", ["4 cm", "7 cm", "10 cm"])
        im.PushItemWidth(-1)
        ch, v = im.SliderInt("##geom", tb["geom"], 0, 9, "geometry %d")
        if ch:
            tb["geom"], ch_any = v, True
        if im.Button("Pause" if tb["playing"] else "Play", (70, 0)):
            tb["playing"] = not tb["playing"]
        im.SameLine()
        ch, v = im.SliderInt("##pose", tb["pose"], 0, 24, "pose %d / 24")
        if ch and hasattr(self, "tube_cur"):
            tb["pose"] = v
            self._tube_draw()
        ch, v = im.SliderFloat("##tvmax", tb["vmax"], 0.2, 5, "colour max %.1f mm")
        if ch and hasattr(self, "tube_cur"):
            tb["vmax"] = v
            self._tube_draw()
        im.PopItemWidth()
        colorbar(0, round(tb["vmax"], 1), "mm")
        ch, v = im.Checkbox("Reference (dense rig) ghost", tb["show_ref"])
        if ch:
            tb["show_ref"] = v
            if hasattr(self, "tube_cur"):
                self._tube_draw()
        if tb["family"] == 0 and tb["regime"] == 2:
            hint("Twist for the transition family was run with the earlier rig; the offset curve is not available.")
        if ch_any:
            self.dirty = True
        im.SeparatorText("Motion-added error vs. offset (full run)")
        curve = self.tube_curve()
        if np.isfinite(curve).any():
            vals = np.nan_to_num(curve, nan=np.nanmax(curve)).astype(np.float32)
            best = int(np.nanargmin(curve))
            im.PlotLines("##curve", vals, 0, f"best {100 * offs[best]:+.0f} cm: {curve[best]:.3f} mm",
                         float(np.nanmin(curve)) * 0.9, float(np.nanmax(curve)) * 1.05, (im.GetContentRegionAvail()[0], 90))
            cur = curve[tb["offset"]]
            im.TextDisabled(f"this offset: {cur:.3f} mm ({100 * (cur / curve[best] - 1):+.0f}% vs best). "
                            f"Mean over 10 geometries and the other factors; held-out poses.")
        hint("Elbow at 0 cm, wrist at about +9 cm. The shared rig is applied to the cage and to the dense surface; "
             "colour is the cage's deviation from the dense rig at each material point.")

    def gui_metrics(self):
        S = self.d.summary
        if not S:
            hint("viewer_data/metrics_summary.json not found; run build_viewer_bundle.py.")
            return
        if not hasattr(self, "m_target"):
            self.m_target, self.m_budget = 1, 0
        for i, lab in enumerate(("dFAUST", "Pure LBS")):
            if im.RadioButton(f"{lab}##mt", self.m_target == i):
                self.m_target = i
            im.SameLine()
        im.TextDisabled("|")
        for i, lab in enumerate(("1k", "2.5k", "20k (final)")):
            im.SameLine()
            if im.RadioButton(f"{lab}##mb", self.m_budget == i):
                self.m_budget = i
        if BUDGETS[self.m_budget] == FINAL:
            rows = S.get("lbs_mean_20k", {})
            failed = [LABEL.get(k, k) for k, ok in S.get("gate_20k", {}).items() if not ok]
            hint("20k: pure LBS on the SMPL mean body, held-out motion sets (wins out of 5). No valid 20k mesh: "
                 + ", ".join(failed + ["Instant Meshes", "QuadriFlow", "FEQ"]) + ".")
        else:
            rows = S[["dfaust", "lbs"][self.m_target]].get(str(BUDGETS[self.m_budget]), {})
        cols = [("faces", "faces", "{:.0f}"), ("rel", "rel %", "{:+.1f}"), ("wins", "wins", "{:.0f}/5"),
                ("h_mean", "mean", "{:.2f}"), ("h_p95", "p95", "{:.1f}"), ("h_c2t", "c->t", "{:.0f}"),
                ("h_t2c", "t->c", "{:.0f}"), ("aniso", "s1/s2", "{:.3f}"),
                ("sj", "SJ", "{:.2f}"), ("fold", "folds", "{:.1f}")]
        if not hasattr(self, "m_sort"):
            self.m_sort = 1
        order = sorted(rows, key=lambda k: rows[k][cols[self.m_sort][0]])
        flags = (im.ImGuiTableFlags_RowBg | im.ImGuiTableFlags_ScrollX | im.ImGuiTableFlags_ScrollY |
                 im.ImGuiTableFlags_BordersInnerH | im.ImGuiTableFlags_SizingFixedFit)
        im.Spacing()
        if im.BeginTable("metrics", len(cols) + 1, flags, (0, 430)):
            im.TableSetupScrollFreeze(1, 1)
            im.TableSetupColumn("method")
            for _, h, _ in cols:
                im.TableSetupColumn(h)
            im.TableNextRow(im.ImGuiTableRowFlags_Headers)
            im.TableNextColumn()
            im.TableHeader("method")
            for j, (_, h, _) in enumerate(cols):
                im.TableNextColumn()
                if im.Selectable(h + f"##h{j}", j == self.m_sort):
                    self.m_sort = j
            for k in order:
                r = rows[k]
                im.TableNextRow()
                im.TableNextColumn()
                swatch(COLOR.get(k, (0.7, 0.7, 0.7)), 9)
                if im.Selectable(LABEL.get(k, k) + f"##m{k}", self.sel.get(k, False)):
                    self.sel[k] = not self.sel[k]
                    self.dirty = True
                for key, _, fmt in cols:
                    im.TableNextColumn()
                    v = r[key]
                    if key == "rel" and k != "artist":
                        im.TextColored((0.45, 0.85, 0.6, 1) if v < 0 else (0.95, 0.5, 0.45, 1), fmt.format(v))
                    else:
                        im.Text(fmt.format(v))
            im.EndTable()
        hint("rel %: joint-band RMS vs. artist + TC + uniform, quad-count adjusted; wins: held-out subjects better than "
             "the artist. mean/p95: two-sided surface distance (mm); c->t / t->c: maximum per direction "
             "(t->c large = missing geometry). s1/s2: per-quad principal stretch ratio. Click a header to "
             "sort, a method to toggle it in the 3D scene.")

    # ---------------------------------------------------------------- main loop
    def callback(self):
        if self.scene_tab is None:
            self.scene_tab = "Layouts"
        if self.dirty:
            try:
                self.rebuild()
            except Exception as ex:                     # keep the app alive; report in the status line
                self.status = f"Error: {ex}"
                self.dirty = False
        now = time.perf_counter()
        if self.scene_tab == "Motion" and self.playing and getattr(self, "shown", None):
            if now - self._t_last >= 1.0 / self.fps:
                self.frame = (self.frame + 1) % self.nframes
                self.update_motion_frame()
                self._t_last = now
        if self.scene_tab == "Tube" and self.tb["playing"] and hasattr(self, "tube_cur"):
            if now - self._tube_t >= 1.0 / 15:
                self.tb["pose"] = (self.tb["pose"] + 1) % 25
                self._tube_draw()
                self._tube_t = now
        if im.IsKeyPressed(im.ImGuiKey_Space, False) and not im.GetIO().WantTextInput:
            if self.scene_tab == "Motion":
                self.playing = not self.playing
            elif self.scene_tab == "Tube":
                self.tb["playing"] = not self.tb["playing"]
        self.gui()
        if self.scene_tab == "Motion" and self.show_plot and getattr(self, "shown", None) and not self.dirty:
            try:
                self.gui_timeplot()
            except Exception as ex:
                self.status = f"Plot error: {ex}"
                self.show_plot = False


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Interactive explorer for the semester experiments")
    ap.add_argument("--tab", choices=App.TABS, default="Layouts", help="tab to open first")
    a = ap.parse_args()
    ps.set_program_name("Deformation-aware quad layouts")
    ps.set_prepare_imgui_fonts_callback(prepare_fonts)
    ps.set_configure_imgui_style_callback(configure_style)
    ps.set_build_default_gui_panels(False)
    ps.set_open_imgui_window_for_user_callback(False)
    ps.init()
    ps.set_up_dir("y_up")
    ps.set_front_dir("z_front")
    ps.set_ground_plane_mode("shadow_only")
    ps.set_shadow_darkness(0.25)
    ps.set_background_color((0.010, 0.011, 0.014))  # linear; displays as ~#1b1d21 after tone mapping
    ps.set_transparency_mode("pretty")
    ps.set_SSAA_factor(2)
    app = App()
    app.force_tab = a.tab
    ps.set_user_callback(app.callback)
    ps.show()


if __name__ == "__main__":
    main()
