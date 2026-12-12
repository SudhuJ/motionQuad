"""Every machine-specific location in one place.

Defaults live inside the repository (datasets/, tools/); override any of them with the environment variable named
next to it. Nothing under datasets/ or tools/ is committed: see README.md for what goes there and where to get it.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _p(env, default):
    return Path(os.environ[env]).expanduser() if os.environ.get(env) else default


DATA = _p("SIGGRAPH_DATA", REPO / "datasets")
TOOLS = _p("SIGGRAPH_TOOLS", REPO / "tools")
REPORT = _p("SIGGRAPH_REPORT", REPO / "report")   # the LaTeX report (kept outside this repo); viewer Metrics tab and
                                                   # report_figures.py read/write report/tables, report/figures

# --- data -------------------------------------------------------------------------------------------------------
SMPLX_MODEL = DATA / "smplx" / "SMPLX_NEUTRAL_2020.npz"          # SMPL-X (licence: smpl-x.is.tue.mpg.de)
POSEPRIOR = DATA / "PosePrior"                                    # AMASS PosePrior / MPI Limits, SMPL-X stage-ii
CONSENSUS = _p("SIGGRAPH_CONSENSUS", DATA / "consensus")         # reg_{smpl,blender_realistic,blender_stylized}.npz
SMPL_FACES = _p("SIGGRAPH_SMPL_FACES", DATA / "smpl_base" / "results_50002.npz")   # key "F": closed SMPL triangles
DFAUST = _p("SIGGRAPH_DFAUST", DATA / "dfaust")                   # registrations_m.hdf5 (licence: dfaust.is.tue.mpg.de)
SMPL_ZIP = _p("SIGGRAPH_SMPL_ZIP", DATA / "smpl" / "SMPL_python_v.1.0.0.zip")   # SMPL (licence: smpl.is.tue.mpg.de)

# --- external tools (built separately) --------------------------------------------------------------------------
QEX_BIN = _p("SIGGRAPH_QEX", TOOLS / "qex")                       # cmdline_tool + libQEx.so
QUADRIFLOW = _p("SIGGRAPH_QUADRIFLOW", TOOLS / "quadriflow" / "quadriflow")
INSTANT_MESHES = _p("SIGGRAPH_INSTANT_MESHES", TOOLS / "InstantMeshes")             # the executable
NEURCROSS = _p("SIGGRAPH_NEURCROSS", TOOLS / "NeurCross")
NEURCROSS_PY = _p("SIGGRAPH_NEURCROSS_PY", Path.home() / "miniconda3/envs/neurcross/bin/python")
NEURCROSS_EXTRACT = _p("SIGGRAPH_NEURCROSS_EXTRACT", TOOLS / "neurcross_extract" / "neurcross_extract")
GEL = _p("SIGGRAPH_GEL", TOOLS / "GEL")                           # GEL build dir (pygel3d, local separators, FEQ)
