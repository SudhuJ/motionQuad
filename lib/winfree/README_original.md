# Winfree cross-field test

Frame-independent Winfree oscillator network that predicts 4-RoSy cross fields, using the
principal curvature direction as the Winfree reference and FEQ quad layouts as supervision.

```
conda run -n neurcross python prepare.py            # cache/<mesh>.pkl  (geometry, curvature, Knöppel baselines, FEQ ground truth)
conda run -n neurcross python test_model.py wolf    # frame-rotation + gradient-flow checks
conda run -n neurcross python train.py              # runs/<stamp>/  (models, metrics.md, per-mesh fields)
python3 plot_results.py runs/<stamp>                # results.png
python3 ../kuramoto_test/visualize.py runs/<stamp>/<mesh> --runs feq_gt knoppel_aligned winfree_learned
```

## Model (`model.py`)

State `psi = 4 theta` per vertex, in the intrinsic (angle-scaled one-ring) frame. Reference
`psi_ref = 4 x (k1 direction)`, strength `aniso = (|k1|-|k2|)/(|k1|+|k2|)`. Relative phase
`phi = psi - psi_ref` is frame independent, so S and I can be arbitrary functions of it.

Inner step, L layers × T steps, gradient flow of E while the layer parameters are fixed:

```
dpsi_i = sum_j c_ij sin(psi_j - psi_i - 4 kappa_ij)       Kuramoto + transport
       + P_i'(phi_i) * sum_j c_ij P_j(phi_j)              Winfree: S = P', I = P
       - lambda_i aniso_i sin(phi_i)                      curvature pinning
E = sum_e c_e (1 - cos D_e) - sum_e c_e P_i P_j - sum_i lambda_i aniso_i cos phi_i
```

`c_ij`, `lambda_i` and the Fourier coefficients of `P_i` come from frame-independent features h
(curvature, anisotropy, Gaussian curvature, dihedral strength, at 3 diffusion scales). Between
layers there is a transport convolution on `e^{i psi}` and a slow update of h. `mode="kuramoto"`
drops the Winfree term (ablation). The initial field is the curvature-aligned Knöppel solve.

## Data

Train: armadillo, feline, hand, octopus, rings, torus, warrior. Test: bunny, fertility, wolf.
Ground truth is the FEQ quad mesh (`benchmark/results/feq`), read at each triangle vertex from
the nearest quad and weighted by a confidence (cross orthogonality × normal agreement).
The ground-truth field is piecewise constant per quad, so its own singularity count is noisy;
singularity placement is scored against FEQ's irregular vertices instead.
