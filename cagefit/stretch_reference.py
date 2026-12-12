"""Export the per-face motion (stretch) reference for oscillator_fields.py (2026-12-10; added to the repo 2026-12-11,
previously an inline command).

Input: the AAQ deformation features from PosePrior LBS (aaq/out/eval/features_lbs_stride20.npz; DE.OUT):
  q   per-face 4-RoSy power vector of the Marcias principal-stretch direction (angle = 4 theta in the face frame)
  sw  per-face Marcias stretch weight
Output: out/oscillator/stretch_ref.npz with V, F (SMPL body), per-face 3D unit stretch direction `dirs`,
weight w = sw * face area, and face area. oscillator_fields.stretch_reference turns this into a per-vertex
(psi_ref, strength) by summing w * exp(4i angle) over incident faces.

    .venv/bin/python stretch_reference.py
"""
import numpy as np

from common import DE, OUT, Base


def main():
    b = Base()
    m = b.mesh
    d = np.load(DE.OUT / "features_lbs_stride20.npz")
    th = np.angle(d["q"]) / 4
    dirs = np.cos(th)[:, None] * m.x + np.sin(th)[:, None] * m.y       # principal-stretch direction per face (3D)
    (OUT / "oscillator").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "oscillator/stretch_ref.npz", V=b.V, F=b.F, dirs=dirs, w=d["sw"] * m.area, area=m.area)
    print("faces", len(dirs), "unit", np.allclose(np.linalg.norm(dirs, axis=1), 1))


if __name__ == "__main__":
    main()
