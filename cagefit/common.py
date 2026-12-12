"""Shared setup: the SMPL triangle base surface, the SMPL-X rig and helpers, reused from ../aaq and ../lib."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
AAQ = HERE.parent / "aaq"
LIB = HERE.parent / "lib"
RETOPO = LIB / "anim_singularity"          # vendored from the earlier retopo code (paths only changed)
for p in (AAQ, RETOPO, LIB):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import paths as PATHS  # noqa: E402
import analyze as A  # noqa: E402
import deform_eval as DE  # noqa: E402  (Rig, smpl_rest, closest_on_tris, quad_frame_metrics, EXCLUDE)
import fields as FL  # noqa: E402
import quadmesh as QM  # noqa: E402
from body_model import clips, load_clip  # noqa: E402

EXCLUDE = DE.EXCLUDE                                  # head, jaw, eyes, hands, feet (SMPL-X joint ids)
JOINT_BAND = {16: "shoulder", 17: "shoulder", 18: "elbow", 19: "elbow", 1: "hip", 2: "hip", 4: "knee", 5: "knee"}
GROUPS = {"head": [12, 15, 22, 23, 24], "torso": [0, 3, 6, 9, 13, 14], "arms": [16, 17, 18, 19],
          "hands": [20, 21] + list(range(25, 55)), "legs": [1, 2, 4, 5], "feet": [7, 8, 10, 11]}


class Base:
    """Closed SMPL triangle mesh (male template in the SMPL-X frame, official faces), its rig attachment, regions."""

    def __init__(self):
        self.reg = np.load(PATHS.CONSENSUS / "reg_smpl.npz", allow_pickle=True)
        self.F = np.load(PATHS.SMPL_FACES)["F"].astype(np.int64)
        self.rig = DE.Rig()
        self.V = DE.smpl_rest(self.rig, self.reg)
        self.att = self.rig.attach(self.reg["face"], self.reg["bary"], self.V)
        self.joint_v = self.rig.wx[self.rig.FX[self.reg["face"]]].sum(1).argmax(1)   # dominant SMPL-X joint per vertex
        self.body_v = ~np.isin(self.joint_v, list(EXCLUDE))
        g = np.zeros(55, int)
        for i, js in enumerate(GROUPS.values()):
            g[js] = i
        self.group_v = g[self.joint_v]
        self._mesh = self._fb = self._mesh_orig = self._map = None
        # (2026-12-12) DQ_REMESH=1: stage 2 (field, MIQ/QEx, external remeshers) runs on the isotropic remesh of this
        # body (out/base_remesh.npz, remesh_base.py), because the SMPL triangulation has slivers that fold MIQ at 20k.
        # Singularity sets stay defined on the SMPL vertices (mesh_orig) and are mapped with to_stage2(); projection
        # and evaluation keep using V / F (the original surface).
        self.remesh = os.environ.get("DQ_REMESH", "") not in ("", "0")
        if self.remesh:
            r = np.load(OUT / "base_remesh.npz")
            self.V2, self.F2 = r["V"].astype(float), r["F"].astype(np.int64)
        else:
            self.V2, self.F2 = self.V, self.F

    @property
    def mesh(self):
        """the stage-2 mesh (the remesh under DQ_REMESH=1, else the SMPL triangles)"""
        if self._mesh is None:
            self._mesh = A.Mesh(self.V2, self.F2)
        return self._mesh

    @property
    def mesh_orig(self):
        """the SMPL triangles; singularity sets and per-face motion features live here"""
        if not self.remesh:
            return self.mesh
        if self._mesh_orig is None:
            self._mesh_orig = A.Mesh(self.V, self.F)
        return self._mesh_orig

    def to_stage2(self, n):
        """per-SMPL-vertex singularity indices -> per-stage-2-vertex (nearest vertex; indices add, sum preserved)"""
        if not self.remesh:
            return n
        if self._map is None:
            from scipy.spatial import cKDTree
            self._map = cKDTree(self.V2).query(self.V)[1]
        out = np.zeros(len(self.V2), dtype=n.dtype)
        np.add.at(out, self._map, n)
        return out

    @property
    def fb(self):
        if self._fb is None:
            self._fb = FL.FieldBuilder(self.mesh)
        return self._fb

    def poses(self, subjects, stride):
        return self.rig.frames(subjects, stride)

    def pose(self, poses):
        return self.rig.pose(poses, self.att)


def read_smpl_artist_quads():
    return np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:]]
                     for l in open(A.DATA / "smpl_quad/smpl_template_m_quad.obj") if l.startswith("f ")])
