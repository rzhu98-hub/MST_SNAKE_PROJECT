"""
model.py — Physics-informed CNN for density-snake detection and characterization.

Architecture
────────────
Stage 1 — PhysicsEncoder (analytical, no learned weights):
  Input : (B, T, 11)  raw chord data
  For each time step, project 11-chord profile onto sinusoidal spatial modes:
    DC(t)    = mean over chords
    a_m(t)   = Σ n(t,r_i) · sin(m·π·r_i)   ← sine projection, mode m
    b_m(t)   = Σ n(t,r_i) · cos(m·π·r_i)   ← cosine projection, mode m
    A_m(t)   = sqrt(a_m² + b_m²)            ← mode amplitude
  coherence  = A_1² / (A_1² + A_2² + ε)    ← fraction of variance in m=1
  Output: (B, T, N_FEAT)  where N_FEAT = 1 + 4*n_modes + 1 = 8 for n_modes=2

Stage 2 — TemporalCNN (learned):
  Input : (B, N_FEAT, T)  physics features as 1-D multi-channel signal
  1-D residual CNN captures temporal dynamics (oscillation, onset, decay)
  Output: (B, feat_dim) global feature vector

Heads:
  detection  → (B, 1)  raw logit  (sigmoid → snake probability)
  regression → (B, 5)  [A, f_Hz, phi_rad, width, coherence_score]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import config


# ── Stage 1: Physics-informed spatial encoder ─────────────────────────────────

class PhysicsEncoder(nn.Module):
    """
    Analytical projection of 11-chord profiles onto sinusoidal spatial modes.
    No learnable parameters — pure physics.

    For n_modes=2 the output features per time step are:
        [DC, a1, b1, A1, a2, b2, A2, coherence]   →  8 channels
    """

    def __init__(self, n_chords: int = config.N_CHORDS, n_modes: int = 2):
        super().__init__()
        self.n_chords = n_chords
        self.n_modes  = n_modes

        r = torch.linspace(-1.0, 1.0, n_chords)   # normalised chord positions

        # Build basis matrix: rows = [sin(m·π·r), cos(m·π·r)] for m=1..n_modes
        # Shape: (2*n_modes, n_chords)
        rows = []
        for m in range(1, n_modes + 1):
            rows.append(torch.sin(m * torch.pi * r))
            rows.append(torch.cos(m * torch.pi * r))
        basis = torch.stack(rows, dim=0)   # (2*n_modes, 11)
        self.register_buffer("basis", basis)

        # Output feature dim: DC + 2*n_modes raw projections + n_modes amplitudes + coherence
        self.out_dim = 1 + 2 * n_modes + n_modes + 1   # = 8 for n_modes=2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, T, 11)

        Returns
        -------
        features : (B, T, out_dim)
        """
        B, T, C = x.shape

        # DC component
        dc = x.mean(dim=2, keepdim=True)            # (B, T, 1)

        # Project onto sinusoidal modes: (B, T, 11) @ (11, 2*n_modes) → (B, T, 2*n_modes)
        proj = x @ self.basis.T                      # (B, T, 2*n_modes)

        # Mode amplitudes A_m = sqrt(a_m² + b_m²)
        proj_r = proj.reshape(B, T, self.n_modes, 2)
        A_m = proj_r.norm(dim=3)                     # (B, T, n_modes)

        # Coherence: A_1² / (Σ A_m² + ε) — how dominant is the m=1 snake mode
        A1_sq     = A_m[:, :, 0:1] ** 2             # (B, T, 1)
        A_sum_sq  = (A_m ** 2).sum(dim=2, keepdim=True).clamp(min=1e-8)
        coherence = A1_sq / A_sum_sq                 # (B, T, 1)

        # Concatenate all features: [DC, proj(2*n_modes), A_m(n_modes), coherence]
        features = torch.cat([dc, proj, A_m, coherence], dim=2)  # (B, T, out_dim)
        return features


# ── Stage 2: 1-D temporal residual CNN ───────────────────────────────────────

class ResBlock1D(nn.Module):
    """1-D residual block with two Conv1d layers. Preserves time dimension."""

    def __init__(self, channels: int, kernel: int = 7):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + x)


class TemporalCNN(nn.Module):
    """
    1-D CNN along the time axis.
    Input : (B, in_ch, T)
    Output: (B, feat_dim)  global average-pooled feature vector

    Sized for the MST dataset (~1000 training windows). Channels are kept
    small (32/64/128) to reduce overfitting on the limited data.
    """

    def __init__(self, in_ch: int, feat_dim: int = 64, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            # Stem
            nn.Conv1d(in_ch, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            ResBlock1D(32, kernel=7),

            # Down 1: T → T/2
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            ResBlock1D(64, kernel=5),

            # Down 2: T/2 → T/4
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            ResBlock1D(128, kernel=3),

            # Down 3: T/4 → T/8  →  feat_dim channels
            nn.Conv1d(128, feat_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            ResBlock1D(feat_dim, kernel=3),
        )
        self.pool    = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.feat_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)                  # (B, feat_dim, T')
        x = self.pool(x).squeeze(-1)     # (B, feat_dim)
        return self.dropout(x)


# ── Full model ────────────────────────────────────────────────────────────────

class SnakeCNN(nn.Module):
    """
    Physics-informed snake detector and characterizer.

    External interface is unchanged:
        Input  : (B, 1, T, 11)
        Output : (det_logit (B,1),  reg_out (B,5))

    Regression targets: [A, f_Hz, phi_rad, width, coherence_score]
    """

    def __init__(
        self,
        n_chords:       int   = config.N_CHORDS,
        n_modes:        int   = 2,
        feat_dim:       int   = 64,
        regression_dim: int   = config.REGRESSION_DIM,
        dropout:        float = 0.5,
    ):
        super().__init__()
        self.physics_encoder = PhysicsEncoder(n_chords, n_modes)
        in_ch = self.physics_encoder.out_dim      # 8 for n_modes=2

        self.temporal_cnn = TemporalCNN(in_ch, feat_dim, dropout)

        # Detection head — small: feat_dim → 32 → 1
        self.det_head = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

        # Regression head — 5 outputs: A, f_Hz, phi_rad, width, coherence
        # Kept proportionally small relative to feat_dim
        self.reg_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, regression_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x : (B, 1, T, 11)
        Returns det_logit (B,1), reg_out (B,5)
        """
        x = x.squeeze(1)                          # (B, T, 11)
        feats = self.physics_encoder(x)            # (B, T, 8)
        feats = feats.permute(0, 2, 1)            # (B, 8, T)  → channels-first for Conv1d
        vec   = self.temporal_cnn(feats)           # (B, feat_dim)
        return self.det_head(vec), self.reg_head(vec)

    def predict(self, x: torch.Tensor, threshold: float = 0.5):
        self.eval()
        with torch.no_grad():
            logit, reg = self.forward(x)
            prob = torch.sigmoid(logit).squeeze(-1)
            pred = prob >= threshold
        return prob, pred, reg

    def encode_physics(self, x: torch.Tensor) -> torch.Tensor:
        """
        Expose the physics features for interpretability / baseline comparison.
        x : (B, T, 11)  →  (B, T, 8)  [DC, a1, b1, A1, a2, b2, A2, coherence]
        """
        return self.physics_encoder(x)


# ── Loss ──────────────────────────────────────────────────────────────────────

class SnakeLoss(nn.Module):
    """
    Detection (BCE) + regression (Huber, snake windows only).
    Regression targets: [A, f_Hz, phi_rad, width, coherence]
    """

    PARAM_SCALE = torch.tensor(
        [0.05,     # A
         1500.0,   # f_Hz
         np.pi,    # phi_rad
         0.5,      # width
         1.0],     # coherence (already in [0,1])
        dtype=torch.float32,
    )

    def __init__(self, char_weight: float = config.CHAR_WEIGHT, pos_weight=None):
        super().__init__()
        self.char_weight = char_weight
        self._pos_weight = pos_weight

    def forward(
        self,
        det_logit: torch.Tensor,   # (B, 1)
        reg_out:   torch.Tensor,   # (B, 5)
        labels:    torch.Tensor,   # (B,)
        params:    torch.Tensor,   # (B, 5)
    ) -> Tuple[torch.Tensor, dict]:

        # Detection loss
        n_pos = labels.sum().clamp(min=1)
        n_neg = (1 - labels).sum().clamp(min=1)
        pw    = self._pos_weight or (n_neg / n_pos)
        pw    = torch.tensor([float(pw)], device=det_logit.device)
        det_loss = F.binary_cross_entropy_with_logits(
            det_logit.squeeze(-1), labels, pos_weight=pw
        )

        # Regression loss (snake windows only)
        mask = labels.bool()
        if mask.any():
            scale = self.PARAM_SCALE.to(reg_out.device)
            reg_loss = F.huber_loss(
                reg_out[mask] / scale,
                params[mask]  / scale,
                delta=1.0,
            )
        else:
            reg_loss = torch.tensor(0.0, device=det_logit.device)

        total = det_loss + self.char_weight * reg_loss
        return total, {
            "loss_det":   det_loss.item(),
            "loss_reg":   reg_loss.item(),
            "loss_total": total.item(),
        }


# ── Sanity check ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    B, T = 4, 256
    x = torch.randn(B, 1, T, config.N_CHORDS)
    m = SnakeCNN()
    det, reg = m(x)
    print("det:", det.shape)   # (4, 1)
    print("reg:", reg.shape)   # (4, 5)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Trainable params: {n:,}")

    # Show physics features for one batch
    phys = m.encode_physics(x.squeeze(1))
    print("Physics features:", phys.shape)  # (4, 256, 8)
    print("Feature names: [DC, a1, b1, A1, a2, b2, A2, coherence]")
