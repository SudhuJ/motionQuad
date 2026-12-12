"""Minimal numpy SMPL-X (linear blend skinning + pose correctives) and AMASS/PosePrior loading. No torch.

AMASS SMPL-X `poses` (165) = root(3) | body(63) | jaw(3) | eyes(6) | hands(90): the 55 SMPL-X joints in model order,
axis-angle, hand pose absolute (no hand mean added, as in AMASS).
"""
from pathlib import Path

import numpy as np

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from paths import DATA  # noqa: E402
MODEL = DATA / "smplx" / "SMPLX_NEUTRAL_2020.npz"
POSEPRIOR = DATA / "PosePrior"

JOINTS = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
          "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
          "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw",
          "left_eye", "right_eye"] + ["left_hand"] * 15 + ["right_hand"] * 15


def rodrigues(r):
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    k = r / np.maximum(theta, 1e-12)
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    th = theta[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


class SMPLX:
    def __init__(self, path=MODEL, num_betas=16):
        d = np.load(path)  # only plain arrays are read, so no pickle
        self.v_template = d["v_template"].astype(np.float64)
        self.shapedirs = d["shapedirs"][:, :, :num_betas].astype(np.float64)
        pd = d["posedirs"]
        self.posedirs = pd.reshape(-1, pd.shape[-1]).T.astype(np.float64)  # (486, 3V)
        self.J_regressor = d["J_regressor"].astype(np.float64)
        self.weights = d["weights"].astype(np.float64)
        self.faces = d["f"].astype(np.int64)
        self.parents = d["kintree_table"][0].astype(np.int64)
        self.parents[0] = -1
        assert np.all(self.parents[1:] < np.arange(1, len(self.parents)))

    def shaped(self, betas):
        b = np.zeros(self.shapedirs.shape[2])
        n = min(len(betas), len(b))
        b[:n] = betas[:n]
        v = self.v_template + self.shapedirs @ b
        return v, self.J_regressor @ v

    def rest(self, betas):
        """Zero pose (SMPL-X T-pose) with the given shape."""
        return self.shaped(betas)[0]

    def forward(self, betas, poses, trans=None, chunk=64):
        """betas (nb,), poses (B, 165), trans (B, 3) -> vertices (B, V, 3)."""
        poses = np.atleast_2d(poses)
        v_shaped, J = self.shaped(betas)
        nj = len(self.parents)
        rel = J.copy()
        rel[1:] -= J[self.parents[1:]]
        Jh = np.concatenate([J, np.zeros((nj, 1))], 1)
        out = np.empty((len(poses), len(v_shaped), 3))
        for s in range(0, len(poses), chunk):
            P = poses[s:s + chunk]
            B = len(P)
            R = rodrigues(P.reshape(B, nj, 3))
            pf = (R[:, 1:] - np.eye(3)).reshape(B, -1)
            v_posed = v_shaped[None] + (pf @ self.posedirs).reshape(B, -1, 3)
            local = np.zeros((B, nj, 4, 4))
            local[..., :3, :3] = R
            local[..., :3, 3] = rel
            local[..., 3, 3] = 1
            G = np.empty_like(local)
            G[:, 0] = local[:, 0]
            for i in range(1, nj):
                G[:, i] = G[:, self.parents[i]] @ local[:, i]
            G[..., :3, 3] -= np.einsum("bjkl,jl->bjk", G[..., :3, :], Jh)
            T = np.einsum("vj,bjkl->bvkl", self.weights, G[..., :3, :])  # (B, V, 3, 4)
            v = np.einsum("bvkl,bvl->bvk", T[..., :3], v_posed) + T[..., 3]
            if trans is not None:
                v += trans[s:s + chunk, None, :]
            out[s:s + chunk] = v
        return out


def load_clip(path, stride=10):
    """PosePrior/AMASS SMPL-X clip, every `stride`-th frame."""
    path = Path(path)
    d = np.load(path)
    poses = d["poses"][::stride].astype(np.float64)
    assert poses.shape[1] == 165 and np.allclose(poses[:, 3:66], d["pose_body"][::stride], atol=1e-6)
    return {"name": f"{path.parent.name}/{path.stem.replace('_stageii', '')}",
            "betas": d["betas"].astype(np.float64), "poses": poses,
            "trans": d["trans"][::stride].astype(np.float64), "frames": np.arange(len(d["poses"]))[::stride]}


def clips(root=POSEPRIOR):
    return sorted(Path(root).glob("*/*_stageii.npz"))
