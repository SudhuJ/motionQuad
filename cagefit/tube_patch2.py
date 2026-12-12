"""Tube-patch extensions (2026-12-09): a second bending regime and a fixed-budget layout family.

Why: in tube_patch.py (2026-12-01) twist was absorbed by the twist bones (motion-added error ~0.03 mm for every
layout), so the motion-specific reversal (C2) could not be tested; and in the transition family the axial position of
the poles also moved the n vs n-4 column density, so pole position and quad count were confounded.

REGIMES (one shared 5-bone rig for all of them)
  flex   elbow flexion 0..120 deg at sj (as before)
  flex2  "wrist" flexion 0..120 deg at sj2 = sj + 0.6 (L - sj), same bend axis; nothing else moves
  twist  forearm twist +-90 deg (as before; hand bone carries the full twist)
  bones: upper arm, forearm twist bones fa0/fa1/fa2 (twist 0, 1/2, 1), hand (distal of sj2)
  weights: elbow blend h (smoothstep, width w) as before; the forearm weights hand over to the hand bone with a second
  smoothstep of the same width centred on sj2. Under elbow flexion the rig is identical to tube_patch.py's (G0);
  under twist it is not: the hand carries the full twist beyond the wrist instead of the old linear ramp to the end, so
  twist numbers are comparable only within this run.

FAMILIES (same 10 random tubes, same 3 budgets as tube_patch.py)
  T  transition: boundary loops n -> n-4, two 3->1 units (the 84 candidates of tube_patch.py), re-run for flex2
  I  island (fixed budget): both boundary loops n; an expansion unit (1 -> 3 edges) and a reduction unit (3 -> 1) at
     the same angle, m rows apart, add two columns over m rows. Every candidate of a budget has EXACTLY the same quad
     count and the same pole set (2 valence-3 + 2 valence-5 per unit). Factors: island centre offset from the elbow
     {-9..+12 cm} (8; +12 reaches the wrist), orientation {inner (-y), outer (+y), side} (3), length m in {2, 4}
     rows (2) -> 48 per budget. The quad count is fixed within each island length (m = 4 has 4 more quads).
     Reference: the regular tube with no island (fewer quads; reported, not a candidate).

CONDITIONS
  R1  shared weights sampled at the cage vertices, widths {4, 7, 10} cm; reference = the same rig on the dense surface
      (cage-sampling error; the primary reference since the 2026-12-01 G0 diagnosis)
  R3  per-pose fitted cage (capacity), same reference, width 7 cm
  metrics: whole-patch material-point RMS per pose; motion-added = RMS over poses - rest RMS

ANALYSIS (rules as in tube_patch.py)
  C1  spread (median - best) of the geometry-mean motion-added error > 3 x noise (sd over geometries of a candidate's
      deviation from the geometry median)
  C2  per geometry: L_A = argmin train error on regime A, L_B on regime B; reversal if both cross margins > 2 noise sd
      (motion-added) / >= 5% and > 2 noise (total); pairs (flex, flex2) and (flex, twist)
  C3  L_regime vs static picks (min rest RMS, min log-scale spread of cage quads, max rest scaled Jacobian, naive)
  C4  share of between-candidate variance per factor

    uv run tube_patch2.py g0 | pilot | full [--workers 7] | analyse
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import tube_patch as T

D = T.OUT / "tube_patch2"
DEG = T.DEG
ISLAND_ORIENT = {"inner": -90 * DEG, "outer": 90 * DEG, "side": 0.0}
ISLAND_LEN = [2, 4]
ISLAND_OFFSETS = T.OFFSETS + [0.12]                       # the wrist sits ~8-12 cm past the elbow
REGIMES = ["flex", "flex2", "twist"]


class Tube2(T.Tube):
    def __init__(self, *a):
        super().__init__(*a)
        self.sj2 = self.sj + 0.6 * (self.L - self.sj)
        self.J2 = np.array([0, 0, self.sj2])

    def weights(self, s, w):
        W4 = super().weights(s, w)
        h2 = T.smooth((s - self.sj2 + w / 2) / w)
        fore = W4[:, 1:].sum(1)
        W = np.zeros((len(s), 5))
        W[:, 0] = W4[:, 0]
        W[:, 1:4] = W4[:, 1:] * (1 - h2)[:, None]
        W[:, 4] = fore * h2
        return W

    def bones(self, a, phi, a2=0.0):
        B4 = super().bones(a, phi)
        out = np.zeros((5, 3, 4))
        out[:4] = B4
        # hand: elbow flex o full twist o wrist flex about J2
        W = np.eye(4)
        W[:3, :3] = T.Rx(a2)
        W[:3, 3] = self.J2 - T.Rx(a2) @ self.J2
        F = np.eye(4)
        F[:3, :] = B4[3]
        out[4] = (F @ W)[:3]
        return out

    def dense_lbs(self, s, t, a, phi, w, a2=0.0):
        X0 = self.rest(s, t)
        A = self.bones(a, phi, a2)
        W = self.weights(s, w)
        Y = np.einsum("bij,nj->nbi", A[:, :, :3], X0) + A[:, :, 3][None]
        return (W[..., None] * Y).sum(1)


def poses2():
    ang = np.linspace(0, 120, 25) * DEG
    tw = np.linspace(-90, 90, 25) * DEG
    P = {"flex": [(a, 0.0, 0.0) for a in ang], "flex2": [(0.0, 0.0, a) for a in ang],
         "twist": [(0.0, p, 0.0) for p in tw]}
    idx = np.arange(25)
    split = {r: {"train": idx % 2 == 0, "test": idx % 2 == 1} for r in P}
    return P, split


class Evaluator2(T.Evaluator):
    def ref(self, kind, regime, w=None):
        assert kind == "lbs"
        key = (kind, regime, w)
        if key not in self.refs:
            s, t = self.lay["s"], self.lay["t"]
            self.refs[key] = np.array([self.tube.dense_lbs(s, t, p[0], p[1], w, p[2]) for p in self.P[regime]])
        return self.refs[key]

    def cage_lbs(self, regime, W):
        out = []
        for p in self.P[regime]:
            A = self.tube.bones(*p)
            Y = np.einsum("bij,nj->nbi", A[:, :, :3], self.P0) + A[:, :, 3][None]
            out.append((W[..., None] * Y).sum(1))
        return np.array(out)


def island_candidates(n, rows, tube):
    out = []
    dz = tube.L / rows
    for off in ISLAND_OFFSETS:
        for on, ang in ISLAND_ORIENT.items():
            for m in ISLAND_LEN:
                r0 = int(round((tube.sj + off) / dz - m / 2))
                r0 = int(np.clip(r0, 1, rows - m - 2))
                out.append({"family": "I", "offset": off, "orient": on, "stagger": m, "pattern": "island",
                            "units": [(r0, ang, "E"), (r0 + m, ang, "A")], "theta0": ang - np.pi / n})
    return out


def eval_one(tube, n, rows, cand, P, split, regimes, ends=None):
    lay = T.build_layout(n, rows, tube, cand["units"], theta0=cand["theta0"])
    ev = Evaluator2(tube, lay, P)
    row = {k: cand[k] for k in ("family", "offset", "orient", "stagger", "pattern")}
    row.update(nquads=lay["nquads"], irregular=lay["irregular"], rest_rms=ev.rest_rms, rest_sj=ev.rest_sj,
               spread=ev.spread, err={})
    for reg in regimes:
        for w in T.WIDTHS:
            row["err"][f"R1|{w}|{reg}"] = np.asarray(ev.r1(reg, w, kind="lbs")["all"]).tolist()
        row["err"][f"R3|0.07|{reg}"] = np.asarray(ev.r3(reg, kind="lbs", w=0.07)["all"]).tolist()
    return row


def job(args):
    gi, tp, (n, rows), fam = args
    tube = Tube2(*tp)
    P, split = poses2()
    if fam == "T":
        cands = [dict(c, family="T") for c in T.candidates(n, rows, tube)]
        regimes = ["flex", "flex2"]                        # flex/twist for family T were run on 2026-12-01
    else:
        cands = island_candidates(n, rows, tube)
        regimes = REGIMES
    out = []
    for c in cands:
        try:
            r = eval_one(tube, n, rows, c, P, split, regimes)
        except ValueError as ex:
            r = {k: c[k] for k in ("family", "offset", "orient", "stagger", "pattern")}
            r["failed"] = str(ex)
        r.update(geom=gi, n=n, rows=rows)
        out.append(r)
    print(f"  {fam} geometry {gi} budget {n}/{rows}: {len(cands)} done", flush=True)
    return out


def tubes2():
    return [Tube2(*T.tparams(t)) for t in T.tubes(10)]


# ---------------------------------------------------------------- checks
def g0():
    P, split = poses2()
    tube = Tube2(0.05, 0.04, 0.30, 0.15, 1.0)
    print("G0  rig vs the 4-bone rig of tube_patch.py: must match under flexion (differs under twist by design)")
    s = np.linspace(0, 0.3, 200)
    t = np.linspace(0, 6, 200)
    for a, p in ((0.7, 0.0), (0.0, 1.2), (1.0, -0.8)):
        X0 = tube.rest(s, t)
        A4, W4 = T.Tube.bones(tube, a, p), T.Tube.weights(tube, s, 0.07)              # the genuine 4-bone rig
        Y4 = ((np.einsum("bij,nj->nbi", A4[:, :, :3], X0) + A4[:, :, 3][None]) * W4[..., None]).sum(1)
        d = np.abs(tube.dense_lbs(s, t, a, p, 0.07) - Y4).max()
        print(f"   alpha {a:.1f} phi {p:+.1f}: max |difference| {d:.2e} m")
    print("G0  fixed budget: island candidates all have the same quad count / irregular count")
    for n, rows in T.BUDGETS:
        q = set()
        irr = set()
        for c in island_candidates(n, rows, tube):
            lay = T.build_layout(n, rows, tube, c["units"], theta0=c["theta0"])
            q.add(lay["nquads"])
            irr.add(lay["irregular"])
        reg = T.build_layout(n, rows, tube, [])["nquads"]
        print(f"   budget {n}/{rows}: quad counts {sorted(q)} (one per island length {ISLAND_LEN}), irregular "
              f"{sorted(irr)}; regular tube {reg}")
    print("G0  symmetry: circular tube, twist, rotating an island layout must not change the error")
    for on, ang in ISLAND_ORIENT.items():
        e = []
        for rot in (0.0, 11 * DEG, 37 * DEG):
            units = [(8, ang + rot, "E"), (10, ang + rot, "A")]
            lay = T.build_layout(12, 20, tube, units, theta0=ang + rot - np.pi / 12)
            ev = Evaluator2(tube, lay, P)
            e.append(T.rms(ev.r1("twist", 0.07, kind="lbs")["all"]))
        e = np.array(e)
        print(f"   {on:6s}: {np.round(1e3 * e, 6)} mm, rel. spread {(e.max() - e.min()) / e.mean():.1e}")


def pilot():
    t0 = time.time()
    tube = tubes2()[0]
    P, split = poses2()
    print(f"pilot geometry sj {tube.sj * 100:.1f} sj2 {tube.sj2 * 100:.1f} L {tube.L * 100:.1f} cm")
    print(f"{'family':6s} {'offset':>6s} {'orient':12s} {'m':>2s} {'quads':>5s} {'rest mm':>7s} "
          + " ".join(f"{r + ' add':>10s}" for r in REGIMES) + "   (R1 w 7 cm, motion-added, test poses, mm)")
    cs = [c for c in island_candidates(12, 20, tube) if c["stagger"] == 2 and c["orient"] in ("inner", "side")
          and c["offset"] in (-0.06, 0.0, 0.06)]
    cs += [dict(c, family="T") for c in T.candidates(12, 20, tube) if c["pattern"] == "A" and c["stagger"] == 0
           and c["orient"] == "sides" and c["offset"] in (-0.06, 0.0, 0.06)]
    for c in cs:
        r = eval_one(tube, 12, 20, c, P, split, REGIMES)
        v = [1e3 * (T.rms(np.asarray(r["err"][f"R1|0.07|{g}"])[split[g]["test"]]) - r["rest_rms"]) for g in REGIMES]
        print(f"{c['family']:6s} {100 * c['offset']:6.0f} {c['orient']:12s} {c['stagger']:2d} {r['nquads']:5d} "
              f"{1e3 * r['rest_rms']:7.3f} " + " ".join(f"{x:10.3f}" for x in v))
    print(f"pilot {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- analysis
def analyse(rows):
    P, split = poses2()
    lines = []
    pr = lambda s="": (print(s), lines.append(s))
    ok = [r for r in rows if "failed" not in r]
    pr(f"rows {len(rows)}, construction failures {len(rows) - len(ok)}")
    cid = lambda r: (r["offset"], r["orient"], r["stagger"], r["pattern"])
    for fam, pairs, factors in (("I", [("flex", "flex2"), ("flex", "twist"), ("flex2", "twist")],
                                 {"offset": 0, "orient": 1, "length": 2}),
                                ("T", [("flex", "flex2")], {"offset": 0, "orient": 1, "stagger": 2, "pattern": 3})):
        F = [r for r in ok if r["family"] == fam]
        if not F:
            continue
        regs = sorted({k.split("|")[2] for k in F[0]["err"]}, key=REGIMES.index)
        pr(f"\n################ family {fam} ({'fixed budget island' if fam == 'I' else 'transition n -> n-4'})")
        for n, nr in T.BUDGETS:
            B = [r for r in F if r["n"] == n]
            if not B:
                continue
            geoms = sorted({r["geom"] for r in B})
            adm = []
            for g in geoms:
                G = [r for r in B if r["geom"] == g]
                med = np.median([r["rest_rms"] for r in G])
                adm += [r for r in G if r["rest_rms"] <= 2 * med and r["rest_sj"] > 0.1]
            ids = sorted({cid(r) for r in adm})
            gs = [g for g in geoms if sum(r["geom"] == g for r in adm) == len(ids)]
            G = {(r["geom"], cid(r)): r for r in adm}
            q = sorted({r["nquads"] for r in B})
            pr(f"\n=== budget n={n}, {nr} rows: quads {q[0]}..{q[-1]}, rest rejects {len(B) - len(adm)}/{len(B)}, "
               f"{len(gs)} complete geometries, {len(ids)} candidates; rest RMS median "
               f"{1e3 * np.median([r['rest_rms'] for r in B]):.3f} mm")
            rest = np.array([[G[(g, c)]["rest_rms"] for c in ids] for g in gs])
            for cond in ("R1|0.04", "R1|0.07", "R1|0.1", "R3|0.07"):
                E = {}
                for reg in regs:
                    for part in ("train", "test"):
                        E[(reg, part)] = np.array([[T.rms(np.asarray(G[(g, c)]["err"][f"{cond}|{reg}"])
                                                          [split[reg][part]]) for c in ids] for g in gs])
                noise = {}
                for reg in regs:
                    A = E[(reg, "test")] - rest
                    dev = A - np.median(A, 1, keepdims=True)
                    noise[reg] = float(np.mean(np.std(dev, 0)))
                    m = dev.mean(0)
                    sp_ = float(np.median(m) - m.min())
                    share = {}
                    tot = float(((m - m.mean()) ** 2).sum()) + 1e-30
                    for fn, fi in factors.items():
                        grp = {}
                        for c, v in zip(ids, m):
                            grp.setdefault(c[fi], []).append(v)
                        share[fn] = sum(len(v) * (np.mean(v) - m.mean()) ** 2 for v in grp.values()) / tot
                    best, worst = ids[int(np.argmin(m))], ids[int(np.argmax(m))]
                    pr(f"{cond:8s} {reg:5s}: added median {1e3 * np.median(A):6.3f} mm; spread {1e3 * sp_:6.3f} "
                       f"(worst-best {1e3 * (m.max() - m.min()):6.3f}) vs noise {1e3 * noise[reg]:6.3f} -> "
                       f"{'PASS' if sp_ > 3 * noise[reg] else 'fail'} | shares "
                       + " ".join(f"{k} {v:.2f}" for k, v in share.items())
                       + f" | best {best[:3]} worst {worst[:3]}")
                for ra, rb in pairs:
                    if ra not in regs or rb not in regs:
                        continue
                    rev = rev_tot = same = 0
                    mg = []
                    c3 = {ra: 0, rb: 0}
                    for gi, g in enumerate(gs):
                        La = int(np.argmin(E[(ra, "train")][gi]))
                        Lb = int(np.argmin(E[(rb, "train")][gi]))
                        same += La == Lb
                        aa, ba = E[(ra, "test")][gi, La], E[(ra, "test")][gi, Lb]
                        bb, ab = E[(rb, "test")][gi, Lb], E[(rb, "test")][gi, La]
                        mg.append((ba - aa, ab - bb))
                        rev += (ba - aa > 2 * noise[ra]) and (ab - bb > 2 * noise[rb])
                        rev_tot += ((ba - aa) / ba >= max(0.05, 2 * noise[ra] / ba)) and \
                                   ((ab - bb) / ab >= max(0.05, 2 * noise[rb] / ab))
                        Gg = {c: G[(g, c)] for c in ids}
                        statics = {int(np.argmin([Gg[c]["rest_rms"] for c in ids])),
                                   int(np.argmin([Gg[c]["spread"] for c in ids])),
                                   int(np.argmax([Gg[c]["rest_sj"] for c in ids]))}
                        for reg, L in ((ra, La), (rb, Lb)):
                            mine = E[(reg, "test")][gi, L]
                            c3[reg] += L not in statics and all(E[(reg, "test")][gi, s_] - mine > 2 * noise[reg]
                                                               for s_ in statics)
                    mg = np.array(mg)
                    pr(f"{cond:8s} C2 {ra}/{rb}: reversal {rev}/{len(gs)} (total-error rule {rev_tot}/{len(gs)}; "
                       f"same winner {same}); median margins {1e3 * np.median(mg[:, 0]):+.3f} / "
                       f"{1e3 * np.median(mg[:, 1]):+.3f} mm | C3 beats static picks: {ra} {c3[ra]}/{len(gs)}, "
                       f"{rb} {c3[rb]}/{len(gs)}")
            # per-offset table (R1 w 7, motion-added, mean over geometries and other factors)
            for reg in regs:
                A = np.array([[T.rms(np.asarray(G[(g, c)]["err"][f"R1|0.07|{reg}"])[split[reg]["test"]])
                               - G[(g, c)]["rest_rms"] for c in ids] for g in gs])
                cells = []
                for off in sorted({c[0] for c in ids}):
                    sel = [i for i, c in enumerate(ids) if c[0] == off]
                    cells.append(f"{100 * off:+.0f}:{1e3 * A[:, sel].mean():.3f}")
                pr(f"   by offset, {reg:5s} (R1 7cm, added mm): " + "  ".join(cells))
            if fam == "I":
                for reg in regs:
                    A = {c: np.array([T.rms(np.asarray(G[(g, c)]["err"][f"R1|0.07|{reg}"])[split[reg]["test"]])
                                      - G[(g, c)]["rest_rms"] for g in gs]) for c in ids}
                    cells = []
                    for on in ISLAND_ORIENT:
                        cells.append(f"{on}:{1e3 * np.mean([A[c].mean() for c in ids if c[1] == on]):.3f}")
                    pr(f"   by orientation, {reg:5s}: " + "  ".join(cells))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["g0", "pilot", "full", "analyse"])
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    if a.stage == "g0":
        return g0()
    if a.stage == "pilot":
        return pilot()
    if a.stage == "full":
        t0 = time.time()
        jobs = [(gi, T.tparams(t), b, fam) for b in T.BUDGETS[::-1] for fam in ("I", "T")
                for gi, t in enumerate(T.tubes(10))]
        with Pool(a.workers) as pool:
            rows = sum(pool.map(job, jobs, chunksize=1), [])
        json.dump(rows, open(D / "results.json", "w"))
        print(f"full run {time.time() - t0:.0f} s, {len(rows)} rows", flush=True)
    rows = json.load(open(D / "results.json"))
    (D / "analysis.txt").write_text("\n".join(analyse(rows)) + "\n")


if __name__ == "__main__":
    sys.exit(main())
