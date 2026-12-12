"""Oscillator fields -> singularity sets -> the fixed stage 2 -> layouts for the motion tests (2026-12-10).

Each per-vertex field from oscillator_fields.py is turned into a face power field on the cage base mesh
(u_f = sum over the face's vertices of exp(4i * angle of the vertex direction in the face frame)), its vertex
singularities are read with the same routine as the AAQ and static-curvature sets, and the set goes through exactly
the recipe of build_layouts.py (dipole cancellation at the target edge length; TC, uniform size, MIQ/QEx; budget
matched within 10 %). Layout names: osc_<solver>_<reference>, e.g. osc_kuramoto_stretch.

    .venv/bin/python oscillator_layouts.py [--fields out/oscillator/fields.npz] [--budgets 1000 2500] [--only ...]
"""
import argparse
import json

import numpy as np

from build_layouts import LAY, cancel_dipoles, matched_extract, project_rest, stage2_set
from common import OUT, A, Base, QM


def face_field(mesh, D):
    z = np.zeros(len(mesh.F), complex)
    for k in range(3):
        d = D[mesh.F[:, k]]
        z += np.exp(4j * np.arctan2((d * mesh.y).sum(1), (d * mesh.x).sum(1)))
    return z / np.maximum(np.abs(z), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", default=str(OUT / "oscillator/fields.npz"))
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000, 2500])
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--prefix", default="osc")
    a = ap.parse_args()
    QM.QDIR = OUT / "qex"
    base = Base()
    mesh = base.mesh_orig                     # fields are per SMPL vertex; sets mapped with to_stage2
    rot = base.mesh.curvature_field()
    fields = np.load(a.fields)
    art = A.load_artist(len(base.V))
    summary = {}
    for k in fields.files:
        if a.only and k not in a.only:
            continue
        n0 = mesh.singularities(face_field(mesh, fields[k]))
        assert n0.sum() == 4 * mesh.chi, (k, n0.sum())
        name = f"{a.prefix}_{k}"
        summary[name] = {"singularities": int((n0 != 0).sum()), "valence3": int((n0 > 0).sum()),
                         "valence5": int((n0 < 0).sum())}
        print(f"{name}: {summary[name]} (artist {int((art != 0).sum())})", flush=True)
        for B in a.budgets:
            h = np.sqrt(mesh.area.sum() / B)
            n = stage2_set(base, n0, h)
            qm, t = matched_extract(base, n, rot, B, f"{name}_q{B}", 0.10)
            path = LAY / f"{name}_q{B}.npz"
            if qm is None:
                np.savez(path, failed=True, budget=B, group=name)
                summary[name][f"q{B}"] = "failed"
                print(f"  q{B}: FAILED", flush=True)
                continue
            Q = [p for p in qm["P"]]
            P, _ = project_rest(base, qm["V"])
            np.savez(path, V=P, faces=np.concatenate(Q).astype(np.int64), sizes=[len(p) for p in Q], budget=B,
                     group=name, nsing=int((n != 0).sum()), nsing_input=int((n0 != 0).sum()), target_quads=t,
                     failed=False)
            m = qm["metrics"]
            summary[name][f"q{B}"] = {"faces": len(Q), "sing_after_cancel": int((n != 0).sum()),
                                      "irregular": m["irregular"]}
            print(f"  q{B}: {len(Q)} faces, sing {int((n0 != 0).sum())}->{int((n != 0).sum())}, "
                  f"irregular {m['irregular']}", flush=True)
    json.dump(summary, open(OUT / f"oscillator/layouts_summary_{a.prefix}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
