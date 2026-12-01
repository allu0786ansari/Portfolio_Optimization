"""Phase 3 reinforcement learning: a redesigned asset allocator and a meta-allocator (proposal section 11).

Both agents act every ``step`` sessions (weekly) on the point-in-time universe:

* **AllocatorEnv** - one slot per eligible name (up to ``K``). Observation per
  slot: walk-forward signal score, its conformal width, 63-day volatility, 12-1
  momentum (all rank-Gauss within the date) and the current weight; plus the
  market state (filtered risk-off probability, 21-day market return, 63-day
  market volatility). Action: ``K`` logits and one **temperature** output, so
  the policy can choose how concentrated to be; weights = softmax over the
  eligible slots, then projected onto the 15 % cap.
* **MetaAllocatorEnv** - blends the target portfolios of ``M`` convex
  strategies (equal weight, min-variance, risk parity, MVO, robust MVO).
  Observation: market state, each strategy's trailing 63-day return and
  volatility, the current blend. Action: ``M`` logits (softmax). A much smaller
  action space - the proposal's hypothesis is that this is where RL helps.

Timing contract: observation at the close of decision row *t*, trade at the
close of *t+1*, earn rows *t+2 .. t+1+step*; costs on drifted weights.
Reward: **differential Sharpe ratio** (Moody & Saffell 2001) of the net step
return, divided by a scale fitted on the training rows only.

Protocol (``train_walk_forward``): per fold, train on rows before the fold
(minus a purge), several seeds, early stopping on the last 20 % of the
training rows, deterministic seed-ensemble (mean weights) on the test rows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from loguru import logger

from pfo.signals.panel import rank_gauss


def capped_simplex(w: np.ndarray, cap: float) -> np.ndarray:
    """Project non-negative weights summing to 1 onto {w <= cap} by water-filling (keeps the order)."""
    w = np.asarray(w, dtype=float).copy()
    n = int((w > 0).sum())
    if n == 0 or cap * n < 1.0:
        return w
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = (w < cap - 1e-12) & (w > 0)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


@dataclass
class MarketTape:
    """Daily data + decision rows shared by both environments."""

    returns: np.ndarray  # (T, N) daily simple returns (NaN -> 0 inside the env)
    decision_rows: np.ndarray  # weekly decision rows (calendar indices)
    state: np.ndarray  # (D, S) market state per decision row
    lag: int = 1
    step: int = 5
    cost_bps: float = 15.0

    def period_returns(self, k: int) -> np.ndarray:
        """(step, N) daily returns earned by a decision taken at decision_rows[k]."""
        t = self.decision_rows[k]
        a = t + self.lag + 1
        return np.nan_to_num(self.returns[a:a + self.step], nan=0.0)


def market_state(bench: np.ndarray, risk_off: np.ndarray, rows: np.ndarray) -> np.ndarray:
    lr = np.diff(np.log(bench), prepend=np.nan)
    out = np.zeros((len(rows), 3))
    for k, t in enumerate(rows):
        r21 = np.nansum(lr[max(0, t - 20):t + 1])
        v63 = np.nanstd(lr[max(0, t - 62):t + 1]) * np.sqrt(252)
        out[k] = [np.nan_to_num(risk_off[t], nan=0.5), r21 * 10, v63 * 5]
    return out


class _DSR:
    """Differential Sharpe ratio with EMA rate ``eta``."""

    def __init__(self, eta: float = 0.05) -> None:
        self.eta, self.a, self.b = eta, 0.0, 1e-4

    def __call__(self, r: float) -> float:
        da, db = r - self.a, r * r - self.b
        denom = (self.b - self.a**2) ** 1.5
        d = (self.b * da - 0.5 * self.a * db) / denom if denom > 1e-12 else 0.0
        self.a += self.eta * da
        self.b += self.eta * db
        return float(np.clip(d, -10, 10))


class _BaseEnv(gym.Env):
    metadata: dict[str, Any] = {}

    def __init__(self, tape: MarketTape, start: int, end: int, episode_len: int = 52, seed: int = 0,
                 reward_scale: float = 1.0) -> None:
        super().__init__()
        self.tape, self.start, self.end = tape, start, end  # indices into tape.decision_rows, end exclusive
        self.episode_len = episode_len
        self.reward_scale = reward_scale
        self.rng = np.random.default_rng(seed)
        self.k = start
        self.t_end = end
        self.w = np.zeros(tape.returns.shape[1])
        self.dsr = _DSR()

    def _weights(self, action: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _obs(self) -> np.ndarray:
        raise NotImplementedError

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        full = bool((options or {}).get("full", False))
        span = self.end - self.start
        if full or span <= self.episode_len:
            self.k, self.t_end = self.start, self.end
        else:
            self.k = int(self.rng.integers(self.start, self.end - self.episode_len))
            self.t_end = self.k + self.episode_len
        self.w = np.zeros(self.tape.returns.shape[1])
        self.dsr = _DSR()
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        return self.advance(self._weights(np.asarray(action, dtype=float)))

    def advance(self, target: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Hold ``target`` for one step (used directly by the seed ensemble)."""
        turnover = float(np.abs(target - self.w).sum())
        cost = turnover * self.tape.cost_bps / 1e4
        rets = self.tape.period_returns(self.k)
        growth = np.cumprod(1.0 + rets, axis=0)
        value = growth @ target + (1.0 - target.sum())
        period = float(value[-1] * (1 - cost) - 1.0)
        self.w = target * growth[-1] / value[-1] if value[-1] > 0 else target
        reward = self.dsr(period) / self.reward_scale
        self.k += 1
        done = self.k >= self.t_end
        info = {"period_return": period, "turnover": turnover, "weights": target}
        return self._obs() if not done else self._obs_terminal(), reward, done, False, info

    def _obs_terminal(self) -> np.ndarray:
        k = self.k
        self.k = min(self.k, len(self.tape.decision_rows) - 1)
        o = self._obs()
        self.k = k
        return o


class AllocatorEnv(_BaseEnv):
    """Asset-level allocator over up to K eligible slots."""

    def __init__(self, tape: MarketTape, slot_feats: np.ndarray, slot_ids: np.ndarray, cap: float = 0.15,
                 **kw: Any) -> None:
        # slot_feats (D, K, F) per decision row; slot_ids (D, K) asset index or -1
        super().__init__(tape, **kw)
        self.slot_feats, self.slot_ids, self.cap = slot_feats, slot_ids, cap
        d, k, f = slot_feats.shape
        self.n_slots = k
        self.observation_space = spaces.Box(-10, 10, shape=(k * (f + 1) + tape.state.shape[1],), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, shape=(k + 1,), dtype=np.float32)

    def _weights(self, action: np.ndarray) -> np.ndarray:
        ids = self.slot_ids[self.k]
        valid = ids >= 0
        out = np.zeros(self.tape.returns.shape[1])
        if not valid.any():
            return out
        temp = np.exp(1.5 * float(np.clip(action[-1], -1, 1)))  # temperature in [0.22, 4.5]
        logits = np.clip(action[:-1], -1, 1) * 3.0 * temp
        logits = np.where(valid, logits, -np.inf)
        e = np.exp(logits - logits[valid].max())
        w = capped_simplex(e / e.sum(), self.cap)
        out[ids[valid]] = w[valid]
        return out

    def _obs(self) -> np.ndarray:
        k = min(self.k, len(self.tape.decision_rows) - 1)
        ids = self.slot_ids[k]
        cur = np.where(ids >= 0, self.w[np.clip(ids, 0, None)], 0.0) * len(ids)
        feats = np.concatenate([self.slot_feats[k], cur[:, None]], axis=1).ravel()
        return np.clip(np.concatenate([feats, self.tape.state[k]]), -10, 10).astype(np.float32)


class MetaAllocatorEnv(_BaseEnv):
    """Blend the targets of M base strategies."""

    def __init__(self, tape: MarketTape, base_targets: np.ndarray, base_stats: np.ndarray, **kw: Any) -> None:
        # base_targets (D, M, N) latest monthly target of each strategy at each decision row; base_stats (D, M, 2)
        super().__init__(tape, **kw)
        self.base_targets, self.base_stats = base_targets, base_stats
        m = base_targets.shape[1]
        self.m = m
        self.blend = np.full(m, 1.0 / m)
        self.observation_space = spaces.Box(-10, 10, shape=(m * 3 + tape.state.shape[1],), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, shape=(m,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        self.blend = np.full(self.m, 1.0 / self.m)
        return super().reset(seed=seed, options=options)

    def _weights(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(action, -1, 1) * 3.0
        e = np.exp(a - a.max())
        self.blend = e / e.sum()
        return self.blend @ self.base_targets[self.k]

    def _obs(self) -> np.ndarray:
        k = min(self.k, len(self.tape.decision_rows) - 1)
        o = np.concatenate([self.base_stats[k].ravel(), self.blend * self.m, self.tape.state[k]])
        return np.clip(o, -10, 10).astype(np.float32)


# --------------------------------------------------------------------- data builders
def allocator_slots(eligible: np.ndarray, rows: np.ndarray, feats: list[np.ndarray], k_max: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Slot features (D, K, F) and asset ids (D, K) from per-row (T, N) feature arrays, rank-Gauss per date."""
    d = len(rows)
    ids = np.full((d, k_max), -1, dtype=int)
    out = np.zeros((d, k_max, len(feats)), dtype=np.float32)
    for j, t in enumerate(rows):
        names = np.flatnonzero(eligible[t])[:k_max]
        ids[j, :len(names)] = names
        for f, arr in enumerate(feats):
            v = arr[t, names] if arr.ndim == 2 else np.zeros(len(names))
            z = rank_gauss(v[None, :], axis=1)[0] if len(names) > 1 else np.zeros(len(names))
            out[j, :len(names), f] = np.nan_to_num(z, nan=0.0)
    return out, ids


# --------------------------------------------------------------------- training protocol
@dataclass
class RLConfig:
    timesteps: int = 20_000
    seeds: int = 3
    chunks: int = 5
    episode_len: int = 52
    val_frac: float = 0.2
    purge_steps: int = 2
    ppo_kwargs: dict = field(default_factory=lambda: {
        "n_steps": 512, "batch_size": 128, "learning_rate": 3e-4, "gamma": 0.95, "gae_lambda": 0.9,
        "ent_coef": 0.0, "policy_kwargs": {"net_arch": [64, 64]}})


def _rollout(env: _BaseEnv, policy: Callable[[np.ndarray], np.ndarray]) -> tuple[list[float], list[np.ndarray]]:
    obs, _ = env.reset(options={"full": True})
    rets, ws = [], []
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        rets.append(info["period_return"])
        ws.append(info["weights"])
    return rets, ws


def _sharpe(r: list[float]) -> float:
    x = np.asarray(r)
    return float(x.mean() / x.std() * np.sqrt(52)) if len(x) > 2 and x.std() > 0 else -np.inf


def reward_scale(make_env: Callable[..., _BaseEnv], start: int, end: int, seed: int = 0) -> float:
    """Std of the DSR reward under random actions on the training rows (fitted on the training fold only)."""
    env = make_env(start=start, end=end, seed=seed, reward_scale=1.0)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(options={"full": True})
    rs, done = [], False
    while not done:
        obs, r, done, _, _ = env.step(np.asarray(rng.uniform(-1, 1, env.action_space.shape)))
        rs.append(r)
    s = float(np.std(rs))
    return s if s > 1e-8 else 1.0


def train_fold(make_env: Callable[..., _BaseEnv], train: tuple[int, int], test: tuple[int, int], cfg: RLConfig,
               base_seed: int = 0) -> tuple[list[np.ndarray], dict]:
    """Train ``cfg.seeds`` PPO agents on ``train`` (early stopping on its tail) and run the seed ensemble on ``test``."""
    from stable_baselines3 import PPO

    t0, t1 = train
    n_val = max(4, int((t1 - t0) * cfg.val_frac))
    fit_end, val_start = t1 - n_val - cfg.purge_steps, t1 - n_val
    scale = reward_scale(make_env, t0, fit_end, base_seed)
    models, val_scores = [], []
    for s in range(cfg.seeds):
        seed = base_seed * 100 + s
        env = make_env(start=t0, end=fit_end, seed=seed, reward_scale=scale, episode_len=cfg.episode_len)
        model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **cfg.ppo_kwargs)
        best, best_params = -np.inf, None
        for _ in range(cfg.chunks):
            model.learn(total_timesteps=max(cfg.timesteps // cfg.chunks, cfg.ppo_kwargs["n_steps"]),
                        reset_num_timesteps=False)
            venv = make_env(start=val_start, end=t1, seed=seed, reward_scale=scale)
            def act(o: np.ndarray, m: Any = model) -> np.ndarray:
                return np.asarray(m.predict(o, deterministic=True)[0])

            rets, _ = _rollout(venv, act)
            sc = _sharpe(rets)
            if sc > best:
                best, best_params = sc, {k: v.clone() for k, v in model.policy.state_dict().items()}
        if best_params is not None:
            model.policy.load_state_dict(best_params)
        models.append(model)
        val_scores.append(best)

    tenv = make_env(start=test[0], end=test[1], seed=base_seed, reward_scale=scale)
    obs, _ = tenv.reset(options={"full": True})
    weights: list[np.ndarray] = []
    done = False
    while not done:
        # seed ensemble: the mean of the portfolios the individual agents would hold
        ws, blends = [], []
        for m in models:
            ws.append(tenv._weights(np.asarray(m.predict(obs, deterministic=True)[0], dtype=float)))
            blends.append(getattr(tenv, "blend", None))
        w = np.mean(ws, axis=0)
        if isinstance(tenv, MetaAllocatorEnv):
            tenv.blend = np.mean(np.stack([b for b in blends if b is not None]), axis=0)  # observed = ensemble blend
        obs, _, done, _, _ = tenv.advance(w)
        weights.append(w)
    return weights, {"val_sharpe": [float(v) for v in val_scores], "reward_scale": scale}


def run_walk_forward(make_env: Callable[..., _BaseEnv], folds: list[tuple[int, int]], train_start: int,
                     cfg: RLConfig, label: str) -> dict[int, np.ndarray]:
    """Weights per decision index over all test folds."""
    out: dict[int, np.ndarray] = {}
    for f, (a, b) in enumerate(folds):
        train_end = a - cfg.purge_steps
        if train_end - train_start < 40:
            logger.warning(f"{label}: fold {f} skipped (only {train_end - train_start} training steps)")
            continue
        ws, info = train_fold(make_env, (train_start, train_end), (a, b), cfg, base_seed=f)
        for j, w in enumerate(ws):
            out[a + j] = w
        logger.info(f"{label}: fold {f} trained ({info['val_sharpe']}), {len(ws)} test decisions")
    return out
