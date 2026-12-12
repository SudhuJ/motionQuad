# Deformation-aware singularities for character quad meshing

Research code for a semester study on how the placement of singularities (irregular vertices) in a character's quad
mesh affects its deformation under skinning. It builds quad layouts from many singularity sets and remeshers, skins
each layout's own vertices like a production rig, and measures the subdivided result against the target body in every
frame. Results are in the accompanying report.

## Viewer

Runs from a plain clone; no datasets or tools are needed.

```bash
cd cagefit
uv sync
uv run viewer.py            # --tab Motion to open a specific tab
```

All data it shows is in `cagefit/viewer_data/` (85 MB). Pick methods in the left panel; the first selected method
(or the one chosen as **Baseline**) is the reference for every relative number. Red points are valence-3 vertices,
blue points valence 5 or more.

**Layouts.** Every method's quad layout at rest, side by side, at 1k, 2.5k or 20k quads. Colour by method, corner-angle
deviation or scaled Jacobian. Presets select common groups (motion vs. static, remeshers, the best 20k layout of each
family).

![Layouts tab](docs/viewer_layouts.png)

**Motion.** The rigged-cage test: each layout's cage is skinned to the SMPL skeleton with fitted weights, subdivided
twice, and coloured by its distance to the target body (mm). Targets: captured dFAUST motion or pure linear blend
skinning (20k: the SMPL mean body). Play, scrub, or jump to the most bent frame. The plot underneath tracks a metric
for every method over the sequence (joint-band RMS, mean, p95, body maximum, quad angle deviation, scaled Jacobian,
folds), absolute or relative to the baseline; the grey line is how bent the pose is. Click or drag in the plot to scrub.

![Motion tab](docs/viewer_motion.png)

**Fields.** The oscillator cross fields (Knöppel, Kuramoto flow, Winfree network), pinned either to principal
curvature or to the principal stretch of the motion, with their singularities and the motion stretch weight.

![Fields tab](docs/viewer_fields.png)

**Artists.** The three artist layouts registered to one body (SMPL template, two Blender meshes), side by side or as
overlaid singularities.

![Artists tab](docs/viewer_artists.png)

**Tube.** The controlled joint experiment: an elbow-like tube with forced poles, rebuilt live for any family, budget,
pole offset, orientation, motion regime and pose, coloured by error against the densely skinned tube. The panel plot
shows error against pole offset from the full run.

![Tube tab](docs/viewer_tube.png)

**Metrics.** The report's result tables for every target and budget, sortable. Clicking a method adds it to the scene.
`rel %` is joint-band RMS relative to the baseline after adjusting for quad count (negative is better); `wins` counts
held-out subjects or motion sets on which the method beats it; `c→t` / `t→c` maxima separate cage bulges from missing
geometry.

![Metrics tab](docs/viewer_metrics.png)

## Repository

| Path | Contents |
|---|---|
| `cagefit/` | Experiments, evaluation, report figures, viewer (`uv` project) |
| `cagefit/viewer_data/` | Viewer data, built by `build_viewer_bundle.py` |
| `cagefit/out/*.json` | Final result files (everything else in `out/` is regenerated) |
| `cagefit/runs/` | Command queues that produced the 1k / 2.5k results |
| `aaq/` | SMPL-X body model, deformation features, first sanity checks |
| `lib/` | Field and meshing core (Trivial Connections, integrable fields, MIQ + QEx) and the oscillator solvers |
| `lib/paths.py` | Every machine-specific path, overridable by environment variables |
| `server/` | Build and run scripts for the 20k round on a remote machine |

## Running the experiments

### Requirements

- `uv` and Python 3.13: `cd cagefit && uv sync`. Below, `py` is `cagefit/.venv/bin/python`.
- A second environment with torch, libigl, trimesh and pymeshlab (used: Python 3.9, torch 2.0, libigl 2.6.3) for
  `oscillator_fields.py`, `remesh_base.py` and NeurCross. Set `SIGGRAPH_NEURCROSS_PY` to its Python.
- Data under `datasets/` (or `SIGGRAPH_DATA`); register on each site first:

  | Path | Source |
  |---|---|
  | `smplx/SMPLX_NEUTRAL_2020.npz` | smpl-x.is.tue.mpg.de |
  | `smpl/SMPL_python_v.1.0.0.zip` | smpl.is.tue.mpg.de |
  | `PosePrior/` (AMASS, SMPL-X) | amass.is.tue.mpg.de |
  | `dfaust/registrations_m.hdf5` | dfaust.is.tue.mpg.de |
  | `smpl_base/`, `smpl_quad/`, `consensus/`, `artist_singularities/` | derived from SMPL and the artist meshes (not distributed) |

- Tools under `tools/` (or `SIGGRAPH_TOOLS`): QEx is required; QuadriFlow, Instant Meshes, NeurCross and GEL (FEQ) are
  baselines. QEx and the NeurCross extractor build without root:

  ```bash
  server/fetch_sources.sh && source server/env.sh && server/build_qex.sh && server/build_neurcross_extract.sh
  ```

### Pipeline

Run from `cagefit/` unless noted; outputs go to `out/`.

```bash
# 0. deformation features (AAQ, stretch reference) and sanity checks E1-E3
cd ../aaq && py deform_eval.py --stride 20 && cd ../cagefit

# 1. layouts at 1k / 2.5k
py build_layouts.py --budgets 1000 2500                 # artist, perturbed, random, static curvature, AAQ
py baselines.py export
py baselines.py quadriflow|instant_meshes|feq|stage2 --budgets 1000 2500
py baselines.py neurcross_train && py baselines.py neurcross --budgets 2500
py stretch_reference.py && $SIGGRAPH_NEURCROSS_PY oscillator_fields.py && py oscillator_layouts.py --budgets 1000 2500

# 2. fitted-cage protocols
py v0.py fit && py v0.py analyse
py dfaust_residual.py && py dfaust_cage.py

# 3. rigged-cage test (targets: dfaust, smplfit, lbs, lbs_mean); layout lists in runs/queue_final_20261210.sh
py rig_test.py --target lbs --budgets 1000 2500 --layouts <names> --surface --tag _final

# 4. controlled tube joint
py tube_patch2.py g0 && py tube_patch2.py pilot && py tube_patch2.py full && py tube_patch2.py analyse

# 5. 20k round (remote machine, in tmux; see server/*.sh headers)
REMESH_MM=7 $SIGGRAPH_NEURCROSS_PY remesh_base.py
DQ_SPREAD=1 LAYDIR=layouts_rs TAG=rs server/run_rm.sh   # build, repair, validity gate, evaluate
server/resume_rs.sh                                     # retries and remaining evaluations (resumable)
server/run_nc_retry.sh 10 12 15 20                     # NeurCross on 10-20 mm inputs

# 6. viewer data
py viewer_cache.py --target lbs && py viewer_cache.py --target dfaust
py viewer_cache.py --target lbs_mean --layout-dir layouts_final20k --budgets 20000 --cache-name lbs_mean_q20k
py build_viewer_bundle.py
```

The 20k switches (`DQ_REMESH`, `DQ_SPREAD`, `DQ_GATE_RETRY`) add a 7 mm remeshed input, a minimum spacing between
same-sign singularities, and re-extraction until the mesh is one closed sphere; without them every script reproduces
the 1k / 2.5k results. `server/push.sh` and `server/pull.sh` sync with the remote machine (`DQ_HOST=user@host`).

Report figures: `py report_figures.py {gallery,errmap,closeup,errcache}` writes to `$SIGGRAPH_REPORT/figures`.

## Licences

No licence has been chosen for the code yet. `viewer_data/` contains meshes derived from SMPL, dFAUST frames of one
subject and three artist layouts; they remain under their sources' licences and are provided for academic,
non-commercial research. Third-party C++ dependencies (fetched, not included): libQEx and CoMISo (GPL-3.0), libigl and
Eigen (MPL-2.0), OpenMesh (BSD-3).
