"""Sequence forecasters: a compact PatchTST and zero-shot time-series foundation models.

**PatchTST** (Nie et al., ICLR 2023) - channel-independent: every asset's
last ``L`` daily log returns are cut into patches, embedded, passed through a
Transformer encoder and mapped to one score per horizon. Each sequence is
divided by its own standard deviation (instance normalisation), so the model
sees shapes, not volatility levels. Small by design (~25k parameters) so
that CPCV re-training runs on a laptop CPU.

**Chronos** (Ansari et al. 2024; Chronos-Bolt / Chronos-2) - zero-shot: the
pretrained model forecasts each asset's price path from its last ``context``
closes; the score is the median forecast return over the target window
(``t+lag`` -> ``t+lag+h``). No training, so no CPCV re-fit. Caveat recorded
in the report: the pretraining corpora may overlap the evaluation period
(memorisation risk), so a positive IC here is weaker evidence than for the
re-trained models. Needs the optional ``tsfm`` extra and downloads weights
from Hugging Face on first use.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from pfo.signals.models import Forecaster, inner_split
from pfo.signals.panel import SignalPanel


def return_sequences(panel: SignalPanel, length: int) -> np.ndarray:
    """(D, N, length) daily log returns ending at each decision row (NaN -> 0), instance-normalised."""
    assert panel.close is not None
    logp = np.log(panel.close.to_numpy(float))
    lr = np.diff(logp, axis=0, prepend=np.nan)
    out = np.zeros((panel.n_dates, len(panel.tickers), length), dtype=np.float32)
    for k, r in enumerate(panel.rows):
        lo = r - length + 1
        if lo < 0:
            continue
        w = lr[lo:r + 1].T  # (N, L)
        w = np.where(np.isfinite(w), w, 0.0)
        sd = w.std(axis=1, keepdims=True)
        out[k] = (w / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    return out


class PatchTSTForecaster(Forecaster):
    """Multi-horizon PatchTST trained on rank-Gauss excess-return targets."""

    name = "patchtst"

    def __init__(self, length: int = 63, patch: int = 7, d_model: int = 32, n_heads: int = 4, n_layers: int = 2,
                 epochs: int = 6, batch: int = 1024, lr: float = 1e-3, max_samples: int = 60_000,
                 seed: int = 0) -> None:
        self.length, self.patch, self.d_model = length, patch, d_model
        self.n_heads, self.n_layers = n_heads, n_layers
        self.epochs, self.batch, self.lr = epochs, batch, lr
        self.max_samples, self.seed = max_samples, seed
        self.net: Any = None
        self._seq: np.ndarray | None = None
        self._seq_key: int | None = None
        self.horizons: tuple[int, ...] = ()
        self._fitted_on: bytes | None = None

    def _sequences(self, panel: SignalPanel) -> np.ndarray:
        if self._seq is None or self._seq_key != id(panel):
            self._seq = return_sequences(panel, self.length)
            self._seq_key = id(panel)
        return self._seq

    def _build(self, n_out: int) -> Any:
        import torch
        from torch import nn

        n_patch = self.length // self.patch
        patch, d_model = self.patch, self.d_model

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Linear(patch, d_model)
                self.pos = nn.Parameter(torch.zeros(1, n_patch, d_model))
                layer = nn.TransformerEncoderLayer(d_model, n_heads_, dim_feedforward=2 * d_model, dropout=0.1,
                                                   batch_first=True)
                self.enc = nn.TransformerEncoder(layer, n_layers_)
                self.head = nn.Linear(n_patch * d_model, n_out)

            def forward(self, x: Any) -> Any:
                b = x.shape[0]
                z = x[:, -n_patch * patch:].reshape(b, n_patch, patch)
                z = self.enc(self.embed(z) + self.pos)
                return self.head(z.reshape(b, -1))

        n_heads_, n_layers_ = self.n_heads, self.n_layers
        return Net()

    def _xy(self, panel: SignalPanel, idx: np.ndarray, horizons: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        seq = self._sequences(panel)[idx]  # (d, N, L)
        ys = np.stack([panel.y_rank[h][idx] for h in horizons], axis=-1)  # (d, N, H)
        ok = panel.eligible[idx] & np.isfinite(ys).any(axis=-1)
        return seq[ok], ys[ok]

    def fit(self, panel: SignalPanel, train_idx: np.ndarray, h: int) -> None:
        key = np.sort(train_idx).tobytes()
        if self._fitted_on == key and self.net is not None:
            return  # one multi-horizon fit per split serves every horizon
        import torch

        torch.manual_seed(self.seed)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.horizons = tuple(panel.horizons)
        purge = max(panel.purge(hh) for hh in self.horizons)
        fit_idx, val_idx = inner_split(train_idx, purge)
        xf, yf = self._xy(panel, fit_idx, self.horizons)
        xv, yv = self._xy(panel, val_idx, self.horizons)
        rng = np.random.default_rng(self.seed)
        if len(xf) > self.max_samples:
            keep = rng.choice(len(xf), self.max_samples, replace=False)
            xf, yf = xf[keep], yf[keep]
        net = self._build(len(self.horizons))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        xt, yt = torch.from_numpy(xf), torch.from_numpy(yf.astype(np.float32))
        xvt, yvt = torch.from_numpy(xv), torch.from_numpy(yv.astype(np.float32))

        def masked_mse(pred: Any, target: Any) -> Any:
            m = torch.isfinite(target)
            return ((pred - torch.nan_to_num(target)) ** 2 * m).sum() / m.sum().clamp(min=1)

        best_state, best_val, bad = None, float("inf"), 0
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(xt))
            for b in range(0, len(xt), self.batch):
                sel = perm[b:b + self.batch]
                opt.zero_grad()
                loss = masked_mse(net(xt[sel]), yt[sel])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float(masked_mse(net(xvt), yvt)) if len(xvt) else 0.0
            if val < best_val - 1e-4:
                best_val, bad = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 2:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net
        self._fitted_on = key

    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        import torch

        assert self.net is not None, "fit first"
        seq = self._sequences(panel)[idx]
        d, n, length = seq.shape
        with torch.no_grad():
            out = self.net(torch.from_numpy(seq.reshape(-1, length))).numpy()
        col = self.horizons.index(h)
        pred = out[:, col].reshape(d, n)
        return np.where(panel.eligible[idx], pred, np.nan)


class ChronosForecaster(Forecaster):
    """Zero-shot median forecast return from a Chronos model (no training)."""

    needs_fit = False

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", context: int = 256, batch: int = 64,
                 pipeline: Any = None) -> None:
        self.model_id = model_id
        self.context = context
        self.batch = batch
        self.name = "chronos_" + model_id.split("/")[-1].replace("-", "_")
        self._pipeline = pipeline
        self._cache: dict[int, np.ndarray] = {}

    @property
    def pipeline(self) -> Any:
        if self._pipeline is None:
            from chronos import BaseChronosPipeline

            self._pipeline = BaseChronosPipeline.from_pretrained(self.model_id, device_map="cpu")
        return self._pipeline

    def _paths(self, panel: SignalPanel, idx: np.ndarray) -> np.ndarray:
        """(len(idx), N, max_h + lag) median price-ratio paths relative to the decision close."""
        import torch

        assert panel.close is not None
        horizon = max(panel.horizons) + panel.lag
        closes = panel.close.to_numpy(float)
        out = np.full((len(idx), len(panel.tickers), horizon), np.nan)
        for k, d in enumerate(idx):
            if int(d) in self._cache:
                out[k] = self._cache[int(d)]
                continue
            r = panel.rows[d]
            names = np.flatnonzero(panel.eligible[d])
            ctx, keep = [], []
            for i in names:
                s = closes[max(0, r - self.context + 1):r + 1, i]
                s = s[np.isfinite(s)]
                if len(s) >= 64:
                    ctx.append(torch.tensor(np.log(s / s[-1]), dtype=torch.float32))
                    keep.append(i)
            res = np.full((len(panel.tickers), horizon), np.nan)
            for b in range(0, len(ctx), self.batch):
                q, _ = self.pipeline.predict_quantiles(ctx[b:b + self.batch], prediction_length=horizon,
                                                       quantile_levels=[0.5])
                # Bolt: tensor (B, H, Q); Chronos-2: list of (1, H, Q) per series
                q = torch.stack(list(q)) if isinstance(q, list | tuple) else q
                med = q[..., 0].reshape(len(ctx[b:b + self.batch]), horizon)
                res[keep[b:b + self.batch]] = np.exp(med.numpy().astype(float))
            self._cache[int(d)] = res
            out[k] = res
        return out

    def predict(self, panel: SignalPanel, idx: np.ndarray, h: int) -> np.ndarray:
        paths = self._paths(panel, idx)
        start = paths[:, :, panel.lag - 1] if panel.lag > 0 else np.ones(paths.shape[:2])
        end = paths[:, :, panel.lag + h - 1]
        pred = end / start - 1.0
        return np.where(panel.eligible[idx], pred, np.nan)
