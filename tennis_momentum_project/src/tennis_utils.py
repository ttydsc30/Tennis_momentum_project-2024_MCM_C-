"""
Shared utilities for tennis momentum project.
Designed for notebook-first usage (no CLI required).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ---------------------------
# Time parsing
# ---------------------------
def parse_elapsed_to_seconds(s: str) -> float:
    """Parse 'HH:MM:SS' to seconds. Handles NaN/empty gracefully."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return float("nan")
    s = str(s).strip()
    if not s:
        return float("nan")
    parts = s.split(":")
    if len(parts) != 3:
        return float("nan")
    h, m, sec = parts
    return int(h) * 3600 + int(m) * 60 + float(sec)


# ---------------------------
# Vocabulary / encoding
# ---------------------------
PAD = 0
UNK = 1

def build_vocab(series: pd.Series, min_freq: int = 1) -> Dict[str, int]:
    """Build token->id vocab with PAD=0, UNK=1."""
    vc = series.fillna("UNK").astype(str).value_counts()
    vocab = {"<PAD>": PAD, "<UNK>": UNK}
    idx = 2
    for tok, cnt in vc.items():
        if cnt >= min_freq and tok not in vocab:
            vocab[tok] = idx
            idx += 1
    return vocab

def encode_series(series: pd.Series, vocab: Dict[str, int]) -> np.ndarray:
    s = series.fillna("UNK").astype(str).values
    out = np.empty(len(s), dtype=np.int64)
    unk_id = vocab.get("<UNK>", UNK)
    for i, tok in enumerate(s):
        out[i] = vocab.get(tok, unk_id)
    return out


# ---------------------------
# Preprocess
# ---------------------------
@dataclass
class PreprocessConfig:
    cat_cols: List[str]
    num_cols: List[str]
    label_col_point: str = "point_victor"
    match_col: str = "match_id"
    sort_cols: Tuple[str, ...] = ("set_no", "game_no", "point_no")
    k_break_ahead: int = 8  # for swing/break forecasting label
    seed: int = 42

def make_labels(df: pd.DataFrame, cfg: PreprocessConfig) -> pd.DataFrame:
    """
    Create:
      - y_next_point: next point winner (1 if player1 wins next point else 0)
      - y_game_winner: winner of current game (broadcasted) (1 if player1 wins game else 0)
      - break_event: at game-ending point, 1 if server loses the game (break)
      - y_break_ahead: for each point, whether a break occurs within next K points
    """
    df = df.copy()

    # sort within match
    df = df.sort_values([cfg.match_col, *cfg.sort_cols]).reset_index(drop=True)

    # point winner -> binary (1 if p1 wins point)
    y_point = (df[cfg.label_col_point] == 1).astype(np.int64)

    # next point label (shift by -1 within match)
    df["y_next_point"] = (
        df.groupby(cfg.match_col, sort=False)[cfg.label_col_point]
          .shift(-1)
          .fillna(0)
          .astype(int)
          .eq(1)
          .astype(np.int64)
    )

    # game winner broadcast
    def broadcast_game_winner(g: pd.DataFrame) -> pd.Series:
        nonzero = g["game_victor"].values
        w = nonzero[nonzero != 0]
        winner = int(w[-1]) if len(w) else 0
        # map winner to p1=1 else 0; unknown -> 0
        return pd.Series(np.where(winner == 1, 1, 0), index=g.index, dtype=np.int64) if winner != 0 else pd.Series(0, index=g.index, dtype=np.int64)

    df["y_game_winner"] = (
        df.groupby([cfg.match_col, "set_no", "game_no"], sort=False)
          .apply(broadcast_game_winner)
          .reset_index(level=[0,1,2], drop=True)
    ).astype(np.int64)

    # break event defined at game-ending point: (game_victor != 0) and (winner != server_of_game)
    # server_of_game: mode of server within game (fallback first)
    def game_server_mode(g: pd.DataFrame) -> int:
        if "server" not in g:
            return 0
        m = g["server"].mode()
        return int(m.iloc[0]) if len(m) else int(g["server"].iloc[0])

    break_event = np.zeros(len(df), dtype=np.int64)
    for _, g in df.groupby([cfg.match_col, "set_no", "game_no"], sort=False):
        gv = g["game_victor"].values
        end_mask = gv != 0
        if not end_mask.any():
            continue
        end_idx = g.index[end_mask][-1]
        winner = int(df.loc[end_idx, "game_victor"])
        server = game_server_mode(g)
        if winner != 0 and server != 0 and winner != server:
            break_event[df.index.get_loc(end_idx)] = 1

    df["break_event"] = break_event

    # label: break occurs within next K points (within match)
    K = int(cfg.k_break_ahead)
    df["y_break_ahead"] = 0
    for mid, g in df.groupby(cfg.match_col, sort=False):
        idx = g.index.to_numpy()
        be = g["break_event"].to_numpy()
        # rolling forward max in window (t+1..t+K)
        ahead = np.zeros(len(g), dtype=np.int64)
        for i in range(len(g)):
            j = min(len(g), i + K + 1)
            ahead[i] = 1 if be[i+1:j].max(initial=0) > 0 else 0
        df.loc[idx, "y_break_ahead"] = ahead

    return df


def preprocess_and_save(
    raw_csv_path: str,
    out_parquet_path: str,
    out_meta_json_path: str,
    cfg: PreprocessConfig,
) -> Dict:
    """Load raw CSV, parse time, build encoders & scaler, encode features, create labels, save parquet + meta."""
    df = pd.read_csv(raw_csv_path)

    # time features
    df["elapsed_seconds"] = df["elapsed_time"].apply(parse_elapsed_to_seconds)
    df["delta_t"] = df.groupby(cfg.match_col, sort=False)["elapsed_seconds"].diff().fillna(0.0)
    df["delta_t"] = df["delta_t"].clip(lower=0.0)

    # labels
    df = make_labels(df, cfg)

    # Build vocabs for categorical columns
    vocabs = {}
    for c in cfg.cat_cols:
        vocabs[c] = build_vocab(df[c], min_freq=1)
        df[c] = encode_series(df[c], vocabs[c]).astype(np.int64)

    # Numeric: fillna with group median, then scale
    num_df = df[cfg.num_cols].copy()
    for c in cfg.num_cols:
        if num_df[c].isna().any():
            num_df[c] = num_df.groupby(df[cfg.match_col])[c].transform(lambda s: s.fillna(s.median()))
            num_df[c] = num_df[c].fillna(num_df[c].median())
    scaler = StandardScaler()
    df[cfg.num_cols] = scaler.fit_transform(num_df.values)

    # Save processed
    df.to_parquet(out_parquet_path, index=False)

    meta = {
        "cat_cols": cfg.cat_cols,
        "num_cols": cfg.num_cols,
        "match_col": cfg.match_col,
        "sort_cols": list(cfg.sort_cols),
        "label_cols": ["y_next_point", "y_game_winner", "y_break_ahead"],
        "vocabs": {k: {"size": len(v), "sample": list(v)[:8]} for k, v in vocabs.items()},
    }

    # Save vocabs + scaler params
    meta_full = {
        **meta,
        "vocab_maps": vocabs,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    with open(out_meta_json_path, "w", encoding="utf-8") as f:
        json.dump(meta_full, f, ensure_ascii=False, indent=2)

    return meta


def load_processed(parquet_path: str, meta_json_path: str) -> Tuple[pd.DataFrame, Dict]:
    df = pd.read_parquet(parquet_path)
    with open(meta_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return df, meta


# ---------------------------
# Dataset (windowed sequences)
# ---------------------------
class TennisSequenceDataset(Dataset):
    """
    Returns (x_cat, x_num, y_point, y_game, y_break) for a given window ending at time t.
    - x_cat: (L, Cc) int64
    - x_num: (L, Cn) float32
    - labels are for t (predicting t+1 point), i.e., y_next_point at row t
    """
    def __init__(
        self,
        df: pd.DataFrame,
        meta: Dict,
        window: int = 32,
        split_match_ids: Optional[List[str]] = None,
        multitask: bool = False,
        cat_cols: Optional[List[str]] = None,
        num_cols: Optional[List[str]] = None,
    ):
        self.df = df.copy()
        self.meta = meta
        self.window = int(window)
        self.multitask = bool(multitask)

        self.cat_cols = cat_cols if cat_cols is not None else meta["cat_cols"]
        self.num_cols = num_cols if num_cols is not None else meta["num_cols"]
        self.match_col = meta["match_col"]
        self.sort_cols = meta["sort_cols"]

        # sort
        self.df = self.df.sort_values([self.match_col, *self.sort_cols]).reset_index(drop=True)

        if split_match_ids is not None:
            self.df = self.df[self.df[self.match_col].isin(split_match_ids)].reset_index(drop=True)

        # build index mapping: all valid t where we have label and enough history
        self.groups = []
        self.indices = []  # (group_id, t_idx_in_group)
        for mid, g in self.df.groupby(self.match_col, sort=False):
            g = g.reset_index(drop=True)
            # exclude last row since y_next_point at last is invalid (shifted fill)
            max_t = len(g) - 2
            for t in range(max(0, self.window - 1), max_t + 1):
                self.indices.append((mid, t))
            self.groups.append(mid)

        # cache per match arrays for fast slicing
        self.cache = {}
        for mid, g in self.df.groupby(self.match_col, sort=False):
            g = g.reset_index(drop=True)
            self.cache[mid] = {
                "cat": g[self.cat_cols].to_numpy(np.int64),
                "num": g[self.num_cols].to_numpy(np.float32),
                "y_point": g["y_next_point"].to_numpy(np.int64),
                "y_game": g["y_game_winner"].to_numpy(np.int64),
                "y_break": g["y_break_ahead"].to_numpy(np.int64),
            }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        mid, t = self.indices[i]
        arr = self.cache[mid]
        L = self.window
        start = t - L + 1
        x_cat = arr["cat"][start:t+1]
        x_num = arr["num"][start:t+1]
        y_point = arr["y_point"][t]
        y_game = arr["y_game"][t]
        y_break = arr["y_break"][t]
        if self.multitask:
            return x_cat, x_num, y_point, y_game, y_break
        return x_cat, x_num, y_point

def collate_batch(batch):
    """No padding needed (fixed window). Convert to tensors."""
    if len(batch[0]) == 3:
        x_cat, x_num, y = zip(*batch)
        return (
            torch.tensor(np.stack(x_cat), dtype=torch.long),
            torch.tensor(np.stack(x_num), dtype=torch.float32),
            torch.tensor(np.array(y), dtype=torch.float32),
        )
    else:
        x_cat, x_num, y1, y2, y3 = zip(*batch)
        return (
            torch.tensor(np.stack(x_cat), dtype=torch.long),
            torch.tensor(np.stack(x_num), dtype=torch.float32),
            torch.tensor(np.array(y1), dtype=torch.float32),
            torch.tensor(np.array(y2), dtype=torch.float32),
            torch.tensor(np.array(y3), dtype=torch.float32),
        )


# ---------------------------
# Models
# ---------------------------
class CatNumEmbedder(nn.Module):
    def __init__(self, vocab_maps: Dict[str, Dict[str, int]], cat_cols: List[str], num_dim: int, emb_dim: int = 16):
        super().__init__()
        self.cat_cols = cat_cols
        self.emb_layers = nn.ModuleDict()
        for c in cat_cols:
            size = len(vocab_maps[c])
            self.emb_layers[c] = nn.Embedding(size, emb_dim, padding_idx=PAD)
        self.out_dim = len(cat_cols) * emb_dim + num_dim

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        # x_cat: (B, L, Cc), x_num: (B, L, Cn)
        embs = []
        for i, c in enumerate(self.cat_cols):
            embs.append(self.emb_layers[c](x_cat[:, :, i]))
        x = torch.cat(embs + [x_num], dim=-1)
        return x


class LSTMPointModel(nn.Module):
    def __init__(self, embedder: CatNumEmbedder, hidden: int = 128, dropout: float = 0.2, multitask: bool = False):
        super().__init__()
        self.embedder = embedder
        self.multitask = multitask
        self.lstm = nn.LSTM(input_size=embedder.out_dim, hidden_size=hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head_point = nn.Linear(hidden, 1)
        if multitask:
            self.head_game = nn.Linear(hidden, 1)
            self.head_break = nn.Linear(hidden, 1)

    def forward(self, x_cat, x_num):
        x = self.embedder(x_cat, x_num)
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        logit_point = self.head_point(h).squeeze(-1)
        if not self.multitask:
            return logit_point
        return logit_point, self.head_game(h).squeeze(-1), self.head_break(h).squeeze(-1)


class GRUAttentionPointModel(nn.Module):
    def __init__(self, embedder: CatNumEmbedder, hidden: int = 128, dropout: float = 0.2, multitask: bool = False):
        super().__init__()
        self.embedder = embedder
        self.multitask = multitask
        self.gru = nn.GRU(input_size=embedder.out_dim, hidden_size=hidden, num_layers=1, batch_first=True, bidirectional=False)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Linear(hidden, 1)
        self.head_point = nn.Linear(hidden, 1)
        if multitask:
            self.head_game = nn.Linear(hidden, 1)
            self.head_break = nn.Linear(hidden, 1)

    def forward(self, x_cat, x_num):
        x = self.embedder(x_cat, x_num)
        h, _ = self.gru(x)  # (B, L, H)
        # attention over time
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)  # (B, L)
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)  # (B, H)
        ctx = self.drop(ctx)
        logit_point = self.head_point(ctx).squeeze(-1)
        if not self.multitask:
            return logit_point, w
        return (logit_point, self.head_game(ctx).squeeze(-1), self.head_break(ctx).squeeze(-1), w)


class TransformerPointModel(nn.Module):
    def __init__(self, embedder: CatNumEmbedder, d_model: int = 256, nhead: int = 4, num_layers: int = 2, dropout: float = 0.1, multitask: bool = False):
        super().__init__()
        self.embedder = embedder
        self.multitask = multitask
        self.proj = nn.Linear(embedder.out_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.drop = nn.Dropout(dropout)
        self.head_point = nn.Linear(d_model, 1)
        if multitask:
            self.head_game = nn.Linear(d_model, 1)
            self.head_break = nn.Linear(d_model, 1)

    def forward(self, x_cat, x_num):
        x = self.embedder(x_cat, x_num)
        x = self.proj(x)
        z = self.enc(x)
        h = self.drop(z[:, -1, :])  # last token pooling
        logit_point = self.head_point(h).squeeze(-1)
        if not self.multitask:
            return logit_point
        return logit_point, self.head_game(h).squeeze(-1), self.head_break(h).squeeze(-1)


# ---------------------------
# Train / Eval
# ---------------------------

# ---------------------------
# Extra metrics / calibration
# ---------------------------
from sklearn.metrics import log_loss, brier_score_loss, precision_recall_curve, auc as sk_auc

def compute_prob_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_prob = np.clip(y_prob.astype(float), 1e-6, 1-1e-6)
    out = {}
    # AUC
    out["auc"] = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    # PR-AUC
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    out["prauc"] = sk_auc(rec, prec) if len(rec) > 1 else float("nan")
    # LogLoss & Brier
    out["logloss"] = log_loss(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    out["brier"] = brier_score_loss(y_true, y_prob)
    # F1/Acc at 0.5
    y_hat = (y_prob >= 0.5).astype(int)
    out["f1"] = f1_score(y_true, y_hat, zero_division=0)
    out["acc"] = accuracy_score(y_true, y_hat)
    return out

def safe_wandb_init(config: Dict, project: str = "tennis-momentum", name: Optional[str] = None):
    """
    Optional W&B init. If wandb isn't installed or login not set, this will no-op.
    Returns (run, enabled).
    """
    try:
        import wandb
        run = wandb.init(project=project, config=config, name=name, reinit=True)
        return run, True
    except Exception:
        return None, False

def safe_wandb_log(enabled: bool, data: Dict, step: Optional[int] = None):
    if not enabled:
        return
    try:
        import wandb
        wandb.log(data, step=step)
    except Exception:
        pass

@torch.no_grad()
def eval_binary_classifier(model, loader, device, multitask: bool = False):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        if not multitask:
            x_cat, x_num, y = batch
            x_cat, x_num = x_cat.to(device), x_num.to(device)
            logit = model(x_cat, x_num)
            p = torch.sigmoid(logit).cpu().numpy()
            ys.append(y.numpy())
            ps.append(p)
        else:
            x_cat, x_num, y_point, y_game, y_break = batch
            x_cat, x_num = x_cat.to(device), x_num.to(device)
            logits = model(x_cat, x_num)
            logit_point = logits[0] if isinstance(logits, (tuple, list)) else logits
            p = torch.sigmoid(logit_point).cpu().numpy()
            ys.append(y_point.numpy())
            ps.append(p)
    y_true = np.concatenate(ys).astype(int)
    y_prob = np.concatenate(ps)
    return compute_prob_metrics(y_true, y_prob)

def train_one_epoch(model, loader, optimizer, device, loss_fn, multitask: bool = False, loss_weights=(1.0, 0.3, 0.3)):
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)

        if not multitask:
            x_cat, x_num, y = batch
            x_cat, x_num, y = x_cat.to(device), x_num.to(device), y.to(device)
            logit = model(x_cat, x_num)
            loss = loss_fn(logit, y)
        else:
            x_cat, x_num, y_point, y_game, y_break = batch
            x_cat, x_num = x_cat.to(device), x_num.to(device)
            y_point, y_game, y_break = y_point.to(device), y_game.to(device), y_break.to(device)
            out = model(x_cat, x_num)
            if len(out) == 4:  # GRU-attn returns weights too
                logit_point, logit_game, logit_break, _ = out
            else:
                logit_point, logit_game, logit_break = out
            loss = (loss_weights[0] * loss_fn(logit_point, y_point)
                    + loss_weights[1] * loss_fn(logit_game, y_game)
                    + loss_weights[2] * loss_fn(logit_break, y_break))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total += float(loss.item()) * (len(batch[0]) if hasattr(batch[0], "__len__") else 1)
        n += (batch[0].shape[0] if isinstance(batch[0], torch.Tensor) else 1)

    return total / max(1, n)


def server_adjusted_momentum(prob: np.ndarray, server: np.ndarray, baseline_server_p1: float = 0.64, baseline_return_p1: float = 0.36, eps: float = 1e-6) -> np.ndarray:
    """
    Compute server-adjusted momentum in log-odds space.
    server: 1 if player1 serves else 2 (or other)
    baseline_server_p1: P1 win prob when P1 serves (estimated from train set)
    baseline_return_p1: P1 win prob when P2 serves
    """
    p = np.clip(prob, eps, 1 - eps)
    logit = np.log(p / (1 - p))
    base = np.where(server == 1, baseline_server_p1, baseline_return_p1)
    base = np.clip(base, eps, 1 - eps)
    blogit = np.log(base / (1 - base))
    return logit - blogit

def ema(x: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    if len(x) == 0:
        return y
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i-1]
    return y
