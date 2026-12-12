"""Frame-independent Winfree oscillator network for cross fields (torch).

State: psi_i = 4 theta_i in vertex i's intrinsic frame. Reference: psi_ref_i = 4 x (k1 direction),
with strength aniso_i. Relative phase phi_i = psi_i - psi_ref_i is frame independent.

Inner step (gradient flow of E when c, lambda, P are fixed inside a layer):
    dpsi_i = sum_j c_ij sin(psi_j - psi_i - 4 kappa_ij)        Kuramoto with transport
           + S_i(phi_i) * sum_j c_ij I_j(phi_j)                Winfree, S = P', I = P
           - lambda_i aniso_i sin(phi_i)                       curvature pinning
    E = sum_e c_e (1 - cos D_e) - sum_e c_e P_i P_j - sum_i lambda_i aniso_i cos(phi_i)

P_i(phi) = sum_k a_ik cos(k phi) + b_ik sin(k phi) is a per-vertex Fourier potential whose
coefficients come from the frame-independent features h_i.

Between layers: transport convolution on z = e^{i psi} (frame-correct analogue of WONN eq. 8)
and a slow update of h from (cos phi, sin phi) (analogue of WONN's frequency update).
"""
import torch
import torch.nn as nn


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class Mesh:
    """Tensors for one mesh; edges are undirected (i < j), kappa transports i -> j."""

    def __init__(self, d, device, dtype=torch.float32):
        t = lambda x: torch.as_tensor(x, dtype=dtype, device=device)
        self.n = len(d["V"])
        self.i = torch.as_tensor(d["edges"][:, 0], device=device)
        self.j = torch.as_tensor(d["edges"][:, 1], device=device)
        self.kappa4 = 4 * t(d["kappa"])
        self.feats = t(d["feats"])
        self.psi_ref = t(d["psi_ref"])
        self.aniso = t(d["aniso"])


class WinfreeCrossField(nn.Module):
    def __init__(self, nfeat, hidden=32, layers=3, steps=32, gamma=0.05, harmonics=2,
                 mode="winfree"):
        super().__init__()
        assert mode in ("winfree", "kuramoto")
        self.layers, self.steps, self.gamma, self.K, self.mode = layers, steps, gamma, harmonics, mode
        self.enc = mlp(nfeat, hidden, hidden)
        self.edge = nn.ModuleList(mlp(2 * hidden, hidden, 1) for _ in range(layers))
        self.lam = nn.ModuleList(mlp(hidden, hidden, 1) for _ in range(layers))
        self.pot = nn.ModuleList(mlp(hidden, hidden, 2 * harmonics) for _ in range(layers))
        self.tw = nn.ModuleList(mlp(2 * hidden, hidden, 1) for _ in range(layers - 1))
        self.tself = nn.ModuleList(mlp(hidden, hidden, 2) for _ in range(layers - 1))
        self.hupd = nn.ModuleList(mlp(hidden + 2, hidden, hidden) for _ in range(layers - 1))
        for m in list(self.pot) + list(self.tw) + list(self.tself):
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        for m in self.tself:
            m[-1].bias.data[0] = 3.0  # transition starts close to identity

    # ---- per-layer parameters (functions of h only, fixed during the inner loop) ----
    def layer_params(self, l, h, M):
        hi, hj = h[M.i], h[M.j]
        sym = torch.cat([hi + hj, (hi - hj).abs()], 1)
        c = torch.sigmoid(self.edge[l](sym)).squeeze(1)
        lam = 2 * torch.sigmoid(self.lam[l](h)).squeeze(1)
        coef = torch.tanh(self.pot[l](h)) if self.mode == "winfree" else None
        return c, lam, coef

    def potential(self, phi, coef):
        k = torch.arange(1, self.K + 1, device=phi.device, dtype=phi.dtype)
        kp = phi[:, None] * k
        a, b = coef[:, :self.K], coef[:, self.K:]
        P = (a * torch.cos(kp) + b * torch.sin(kp)).sum(1)
        dP = (k * (-a * torch.sin(kp) + b * torch.cos(kp))).sum(1)
        return P, dP

    def velocity(self, psi, M, c, lam, coef):
        D = psi[M.j] - psi[M.i] - M.kappa4
        s = c * torch.sin(D)
        v = torch.zeros_like(psi).index_add(0, M.i, s).index_add(0, M.j, -s)
        phi = psi - M.psi_ref
        v = v - lam * M.aniso * torch.sin(phi)
        if coef is not None:
            P, dP = self.potential(phi, coef)
            field = torch.zeros_like(psi).index_add(0, M.i, c * P[M.j]).index_add(0, M.j, c * P[M.i])
            v = v + dP * field
        return v

    def energy(self, psi, M, c, lam, coef):
        D = psi[M.j] - psi[M.i] - M.kappa4
        phi = psi - M.psi_ref
        E = (c * (1 - torch.cos(D))).sum() - (lam * M.aniso * torch.cos(phi)).sum()
        if coef is not None:
            P, _ = self.potential(phi, coef)
            E = E - (c * P[M.i] * P[M.j]).sum()
        return E

    def transition(self, l, psi, h, M):
        z = torch.polar(torch.ones_like(psi), psi)
        hi, hj = h[M.i], h[M.j]
        w = self.tw[l](torch.cat([hi + hj, (hi - hj).abs()], 1)).squeeze(1)
        rot = torch.polar(torch.ones_like(M.kappa4), M.kappa4)
        agg = torch.zeros_like(z).index_add(0, M.i, w * z[M.j] / rot).index_add(0, M.j, w * z[M.i] * rot)
        ws = self.tself[l](h)
        ref = torch.polar(M.aniso, M.psi_ref)
        z = torch.nn.functional.softplus(ws[:, 0]) * z + agg + ws[:, 1] * ref
        psi = torch.atan2(z.imag, z.real)
        phi = psi - M.psi_ref
        h = h + self.hupd[l](torch.cat([h, torch.cos(phi)[:, None], torch.sin(phi)[:, None]], 1))
        return psi, h

    def forward(self, M, psi0, return_energy=False):
        h = self.enc(M.feats)
        psi = psi0
        energies = []
        for l in range(self.layers):
            c, lam, coef = self.layer_params(l, h, M)
            for _ in range(self.steps):
                psi = psi + self.gamma * self.velocity(psi, M, c, lam, coef)
            if return_energy:
                energies.append(self.energy(psi, M, c, lam, coef))
            if l < self.layers - 1:
                psi, h = self.transition(l, psi, h, M)
        psi = torch.remainder(psi + torch.pi, 2 * torch.pi) - torch.pi
        return (psi, energies) if return_energy else psi
