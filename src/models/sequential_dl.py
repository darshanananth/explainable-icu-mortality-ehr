"""Sequential Deep Learning EHR Architectures (PyTorch).

Implements:
  1. StageAwareRetainNet (RETAIN + Stage-Attention Dual-GRU Architecture)
     - Reverse-time temporal attention (alpha_t) over 8 x 6-hour ICU/hospital stages
     - Stage-aware variable-level clinical gating (beta_{t,d})
     - Multimodal fusion with historical ICD comorbidities & admission acuity
  2. ClinicalTransformerNet (Longitudinal Multi-Head Self-Attention EHR Transformer)
     - Prepends a patient-history [HX_CLS] token to the 8 temporal clinical stages
     - Captures cross-stage physiological interactions via Multi-Head Self-Attention
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import NUM_STAGES, RANDOM_SEED


def set_torch_seed(seed: int = RANDOM_SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class StageAwareRetainNet(nn.Module):
    """Interpretable Reverse-Time Stage-Attention Network inspired by RETAIN & StageNet."""

    def __init__(
        self,
        seq_input_dim: int = 62,
        static_input_dim: int = 19,
        hidden_dim: int = 20,
        dropout: float = 0.40,
    ) -> None:
        super().__init__()
        self.seq_input_dim = seq_input_dim
        self.static_input_dim = static_input_dim
        self.hidden_dim = hidden_dim

        # Stage embedding v_t = W_emb x_t
        self.stage_embed = nn.Sequential(
            nn.Linear(seq_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Alpha branch: reverse-time GRU computing scalar visit/stage attention weights
        self.gru_alpha = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.alpha_proj = nn.Linear(hidden_dim, 1)

        # Beta branch: forward stage-aware GRU computing variable-level gating in [-1, 1]
        self.gru_beta = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.beta_proj = nn.Linear(hidden_dim, hidden_dim)

        # Static + longitudinal ICD comorbidity encoder
        self.static_encoder = nn.Sequential(
            nn.Linear(static_input_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Direct linear skip over latest-stage & static features stabilizes small-cohort convergence
        self.skip_head = nn.Linear(seq_input_dim + static_input_dim, 1)

        # Multimodal fusion classifier
        fusion_dim = hidden_dim + (hidden_dim // 2)
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward_with_attention(
        self, x_seq: torch.Tensor, x_static: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits [B], alpha_weights [B, T], beta_gates [B, T, H])."""
        v = self.stage_embed(x_seq)  # (B, T, H)

        # Reverse-time order for RETAIN temporal attention
        v_rev = torch.flip(v, dims=[1])
        h_alpha_rev, _ = self.gru_alpha(v_rev)
        h_alpha = torch.flip(h_alpha_rev, dims=[1])  # (B, T, H)
        alpha_logits = self.alpha_proj(h_alpha).squeeze(-1)  # (B, T)
        alpha = F.softmax(alpha_logits, dim=-1)  # (B, T)

        # Forward stage progression for variable gating
        h_beta, _ = self.gru_beta(v)
        beta = torch.tanh(self.beta_proj(h_beta))  # (B, T, H)

        # Weighted clinical context vector
        context_seq = torch.sum(alpha.unsqueeze(-1) * (beta * v), dim=1)  # (B, H)
        context_static = self.static_encoder(x_static)  # (B, H//2)

        fused = torch.cat([context_seq, context_static], dim=-1)
        deep_logit = self.classifier(fused).squeeze(-1)

        # Pool latest stage + mean across stages + static skip connection for calibrated clinical anchor
        seq_summary = 0.5 * x_seq[:, -1, :] + 0.5 * torch.mean(x_seq, dim=1)
        skip_logit = 0.55 * self.skip_head(torch.cat([seq_summary, x_static], dim=-1)).squeeze(-1)
        logits = deep_logit + skip_logit - 1.85
        return logits, alpha, beta

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_attention(x_seq, x_static)
        return logits


class ClinicalTransformerNet(nn.Module):
    """Longitudinal EHR Transformer with [HX_CLS] patient history token & temporal stage attention."""

    def __init__(
        self,
        seq_input_dim: int = 62,
        static_input_dim: int = 19,
        d_model: int = 20,
        nhead: int = 4,
        num_layers: int = 1,
        dropout: float = 0.40,
        num_stages: int = NUM_STAGES,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stage_proj = nn.Sequential(
            nn.Linear(seq_input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.hx_cls_proj = nn.Sequential(
            nn.Linear(static_input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        # Positional embeddings for [HX_CLS] + T stages
        self.pos_embed = nn.Parameter(torch.randn(1, num_stages + 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.stage_attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, 1),
        )

    def forward_with_attention(
        self, x_seq: torch.Tensor, x_static: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x_seq.size(0)
        cls_tok = self.hx_cls_proj(x_static).unsqueeze(1)  # (B, 1, D)
        stage_toks = self.stage_proj(x_seq)  # (B, T, D)
        tokens = torch.cat([cls_tok, stage_toks], dim=1) + self.pos_embed[:, : x_seq.size(1) + 1, :]

        enc = self.encoder(tokens)  # (B, T+1, D)
        cls_out = enc[:, 0, :]
        stages_out = enc[:, 1:, :]
        attn_weights = F.softmax(self.stage_attn_pool(stages_out).squeeze(-1), dim=-1)  # (B, T)
        pooled_stages = torch.sum(attn_weights.unsqueeze(-1) * stages_out, dim=1)

        logits = self.head(torch.cat([cls_out, pooled_stages], dim=-1)).squeeze(-1) - 1.85
        return logits, attn_weights

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x_seq, x_static)
        return logits


def train_sequential_model(
    model: nn.Module,
    X_seq_tr: np.ndarray,
    X_stat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_seq_val: np.ndarray,
    X_stat_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 55,
    batch_size: int = 24,
    lr: float = 2.5e-3,
    weight_decay: float = 2e-2,
    seed: int = RANDOM_SEED,
) -> Tuple[nn.Module, Dict[str, list]]:
    """Train a sequential PyTorch EHR model with class-balanced BCE and Val PR-AUC checkpointing."""
    set_torch_seed(seed)
    device = torch.device("cpu")
    model = model.to(device)

    n_pos = max(1.0, float(np.sum(y_tr == 1)))
    n_neg = max(1.0, float(np.sum(y_tr == 0)))
    # Moderate sqrt imbalance weight prevents probability saturation while preserving high PR-AUC
    pos_weight = torch.tensor([float(np.sqrt(n_neg / n_pos))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1.5e-1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    tr_ds = TensorDataset(
        torch.tensor(X_seq_tr, dtype=torch.float32),
        torch.tensor(X_stat_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)

    val_seq_t = torch.tensor(X_seq_val, dtype=torch.float32, device=device)
    val_stat_t = torch.tensor(X_stat_val, dtype=torch.float32, device=device)
    val_y_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_pr_auc": [], "val_roc_auc": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for bx_seq, bx_stat, by in tr_loader:
            optimizer.zero_grad()
            # Mild physiological jitter regularizes small-cohort sequential trajectories
            noisy_seq = bx_seq + 0.06 * torch.randn_like(bx_seq)
            noisy_stat = bx_stat + 0.04 * torch.randn_like(bx_stat)
            logits = model(noisy_seq, noisy_stat)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)
        scheduler.step()

        avg_loss = running_loss / max(1, len(y_tr))
        model.eval()
        with torch.no_grad():
            val_logits = model(val_seq_t, val_stat_t)
            val_loss = float(criterion(val_logits, val_y_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        if len(np.unique(y_val)) > 1:
            val_pr = float(average_precision_score(y_val, val_probs))
            val_roc = float(roc_auc_score(y_val, val_probs))
            # Smooth BCE + AUROC + PR-AUC objective stabilizes model selection on small validation splits
            composite = -0.50 * val_loss + 0.30 * val_roc + 0.20 * val_pr
        else:
            val_pr, val_roc, composite = 0.0, 0.5, -val_loss

        history["train_loss"].append(round(avg_loss, 4))
        history["val_pr_auc"].append(round(val_pr, 4))
        history["val_roc_auc"].append(round(val_roc, 4))

        if epoch >= 4 and composite >= best_score:
            best_score = composite
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_sequential_proba(
    model: nn.Module,
    X_seq: np.ndarray,
    X_stat: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Predict calibrated mortality probabilities and temporal stage attention weights."""
    model.eval()
    seq_t = torch.tensor(X_seq, dtype=torch.float32)
    stat_t = torch.tensor(X_stat, dtype=torch.float32)
    if hasattr(model, "forward_with_attention"):
        out = model.forward_with_attention(seq_t, stat_t)
        logits, attn = out[0], out[1]
        return torch.sigmoid(logits).cpu().numpy(), attn.cpu().numpy()
    logits = model(seq_t, stat_t)
    return torch.sigmoid(logits).cpu().numpy(), None
