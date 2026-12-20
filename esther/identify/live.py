"""Live operation (spec §6.7): a recursive filter that degrades, not refuses.

Identification wants nothing to do with a guess, so it ends a segment at a
gap (§6.1). A controller still has to act, so live the opposite holds
(N6): the filter takes whatever arrived, says how much that told it, and
the gate is the estimate itself — too uncertain, or inconsistent with the
measurements — never an input's age.

:class:`LiveFilter` holds the posterior between calls (:class:`LiveState`,
which round-trips through JSON so that an integration stores it with the
plan and a restart resumes it). Each :meth:`LiveFilter.advance` moves it
from its time to ``now`` on the identification grid:

- per step, a **prediction** with that step's inputs, then an **update**
  with each measurement present, one scalar at a time (R is diagonal,
  §4.3). A gap is a run of predictions with the covariance growing: there
  are no segments and no minimum length;
- each **input** (and modulation) takes the first rung of its chain that
  has a value (:class:`InputRule`): **live** (in its step), **held** (its
  last live value, at any age while its source is up, else up to
  ``hold``), **fallback** (a forecast or profile value the caller passes
  for the step), **default**. A rung below live adds the input's
  uncertainty as process noise, ``Gd diag(σ²) Gdᵀ`` — the input's error
  held over the step (zero-order hold), independent between steps (§12
  item 7: honest for a short gap, optimistic for a long one). A
  modulation's rung is reported but adds no noise: it scales ``A``, which
  additive noise cannot express;
- after the last step, the **gate**: the sd of each node in ``max_sd`` is
  within its bound, and the normalised innovations squared over
  ``nis_window`` are inside their χ² bound at ``nis_alpha``. The innovation
  tested is **per measured state**: its sensors' precision-weighted mean
  against the predicted state, before the step's update (the same fusion
  the identification filter uses). A sensor's own slow wander about its
  state — a room warmer for an hour — is not a disagreement between the
  model and the house; per sensor, it reads as one (the reference plant's
  rooms: lag-1 h autocorrelation 0.8–0.9, and a per-sensor test refused most
  rounds with all rooms present).

It **bootstraps** — the same rules from the prior over ``bootstrap_window``
of history — when it has no state, when the state is for another model
version, or when it is older than ``bootstrap_after``.

Conventions are the identification filter's (:mod:`.kalman`): a frame is
indexed by step start; a step's inputs are its means, held over it, and
drive ``x_k → x_{k+1}``; its measurement observes ``x_k``. Only steps that
have **ended** by ``now`` are read. The estimate is of the state at the
start of the newest step, after its measurement (``time`` says which), as
:func:`.state.estimate_state` reports it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..core.model import LinearModel, Signal, discretise
from .kalman import FilterOptions
from .state import StateEstimate

__all__ = [
    "InputRule",
    "LiveError",
    "LiveEstimate",
    "LiveFilter",
    "LiveOptions",
    "LiveState",
    "open_loop_error",
]

RUNGS = ("live", "held", "fallback", "default")


class LiveError(RuntimeError):
    """The filter cannot run at all: a configuration error (an input with no
    value on any rung) or no measurement to bootstrap from. Not a refusal —
    a refusal is an estimate with :attr:`LiveEstimate.refusal` set."""


@dataclass(frozen=True)
class InputRule:
    """An input's fallback chain (§6.7), in the units the model reads (SI).

    ``hold`` (s): how long the last live value is held when the source's
    liveness is unknown (while it is known up, at any age; known down, not
    at all). ``sigma_held``, ``sigma_fallback``, ``sigma_default``: the
    input's uncertainty (sd) on each rung below live; ``sigma_default``
    defaults to half of ``range`` when that is given. ``default``: the
    last-resort value; without it the last value ever seen is used."""

    hold: float = 1800.0
    sigma_held: float = 0.0
    sigma_fallback: float = 0.0
    sigma_default: float | None = None
    default: float | None = None
    range: tuple[float, float] | None = None

    def sigma(self, rung: str) -> float:
        if rung == "held":
            return self.sigma_held
        if rung == "fallback":
            return self.sigma_fallback
        if rung == "default":
            if self.sigma_default is not None:
                return self.sigma_default
            if self.range is not None:
                return 0.5 * (self.range[1] - self.range[0])
            return 0.0
        return 0.0


@dataclass(frozen=True)
class LiveOptions:
    """``rules``: per input or modulation signal (unlisted: ``InputRule()``).
    ``max_sd``: per state, the largest sd (K) a plan may start from; states
    not listed are not gated. ``nis_window`` (s) and ``nis_alpha``: the
    consistency test; ``nis_states``: the measured states it gates on (None:
    every one). A state left out is still reported in ``nis["mean"]``: a
    plant whose model is known to be poor for one state (its open-loop error
    says so) need not stop planning the others on it. ``bootstrap_window`` and ``bootstrap_after`` (s): see
    the module. ``prior``: the bootstrap's initial-state sds."""

    rules: Mapping[str, InputRule] = field(default_factory=dict)
    max_sd: Mapping[str, float] = field(default_factory=dict)
    nis_window: float = 6 * 3600.0
    nis_alpha: float = 1e-3
    nis_states: tuple[str, ...] | None = None
    bootstrap_window: float = 86400.0
    bootstrap_after: float = 86400.0
    prior: FilterOptions = field(default_factory=FilterOptions)

    def rule(self, signal: str) -> InputRule:
        return self.rules.get(signal, InputRule())


@dataclass
class LiveState:
    """What persists between calls. ``time`` is the start of the newest
    processed step; ``x``/``P`` are after its update. ``inputs`` are that
    step's resolved inputs (value, rung) — they drive the next prediction.
    ``last`` is each input's last live value and its step; ``seen`` each
    measurement's last step present; ``nis`` the recent innovations per
    measured state, ``(step, state, e²/v)``."""

    version: str
    time: pd.Timestamp
    x: np.ndarray
    P: np.ndarray
    inputs: dict[str, tuple[float, str]]
    last: dict[str, tuple[float, pd.Timestamp]]
    seen: dict[str, pd.Timestamp]
    nis: list[tuple[pd.Timestamp, str, float]]
    since: pd.Timestamp  # when this run bootstrapped

    def to_json(self) -> str:
        def ts(t: pd.Timestamp) -> str:
            return pd.Timestamp(t).isoformat()

        return json.dumps(
            {
                "format": "esther-live-state/1",
                "version": self.version,
                "time": ts(self.time),
                "since": ts(self.since),
                "x": [float(v) for v in self.x],
                "P": [[float(v) for v in row] for row in self.P],
                "inputs": {k: [float(v), r] for k, (v, r) in self.inputs.items()},
                "last": {k: [float(v), ts(t)] for k, (v, t) in self.last.items()},
                "seen": {k: ts(t) for k, t in self.seen.items()},
                "nis": [[ts(t), s, float(v)] for t, s, v in self.nis],
            },
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, text: str) -> LiveState:
        d = json.loads(text)
        if d.get("format") != "esther-live-state/1":
            raise ValueError(f"not a live state: format {d.get('format')!r}")
        T = pd.Timestamp
        return cls(
            version=d["version"],
            time=T(d["time"]),
            since=T(d["since"]),
            x=np.array(d["x"], dtype=float),
            P=np.array(d["P"], dtype=float),
            inputs={k: (float(v), r) for k, (v, r) in d["inputs"].items()},
            last={k: (float(v), T(t)) for k, (v, t) in d["last"].items()},
            seen={k: T(t) for k, t in d["seen"].items()},
            nis=[(T(t), s, float(v)) for t, s, v in d["nis"]],
        )


@dataclass
class LiveEstimate(StateEstimate):
    """A :class:`StateEstimate` (``n_steps``: steps since the bootstrap) with
    what it was degraded by and the gate's verdict.

    ``degraded``: per input or modulation not live at the newest step,
    ``{"rung": ..., "age_s": seconds since its last live value or None}``;
    per measurement missing at it, ``{"rung": "missing", "age_s": ...}``.
    ``nis``: ``{"sum", "dof", "bound", "worst", "worst_mean", "mean"}`` over
    the window: the sum, its count and χ² bound over the gated states,
    ``worst`` the gated state with the largest mean, ``mean`` every measured
    state's mean (gated or not).
    ``refusal``: None, or why no plan should start from this."""

    degraded: dict[str, dict] = field(default_factory=dict)
    nis: dict = field(default_factory=dict)
    refusal: str | None = None
    bootstrapped: bool = False

    @property
    def refused(self) -> bool:
        return self.refusal is not None


class LiveFilter:
    """The live filter for one model and parameter vector (§6.7)."""

    def __init__(
        self,
        model: LinearModel,
        theta: Sequence[float] | Mapping[str, float],
        step: float,
        version: str,
        options: LiveOptions | None = None,
        levels: int = 20,
    ) -> None:
        if isinstance(theta, Mapping):
            missing = [n for n in model.param_names if n not in theta]
            if missing:
                raise KeyError(f"no value for parameter(s): {', '.join(missing)}")
            theta = [float(theta[n]) for n in model.param_names]
        self.model = model
        self.theta = np.asarray(theta, dtype=float)
        self.step = float(step)
        self.version = version
        self.opts = options or LiveOptions()
        self.levels = levels
        self.M = model.matrices(self.theta)
        self.states = tuple(model.states)
        self.outputs = tuple(model.outputs)
        self.signals = [u.name for u in model.inputs if isinstance(u, Signal)]
        self.chain = list(dict.fromkeys(self.signals + list(model.modulations)))
        self.obs_node = self.M.H.argmax(axis=1) if len(self.outputs) else np.zeros(0, dtype=int)
        self._col = {u.name: i for i, u in enumerate(model.inputs) if isinstance(u, Signal)}
        self._disc: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        unknown = [s for s in self.opts.max_sd if s not in self.states]
        if unknown:
            raise KeyError(f"max_sd names no state: {', '.join(unknown)}")
        measured = {self.states[j] for j in self.obs_node}
        unknown = [s for s in self.opts.nis_states or () if s not in measured]
        if unknown:
            raise KeyError(f"nis_states names no measured state: {', '.join(unknown)}")

    # -- the model on one step ----------------------------------------------
    def _system(self, mods: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = tuple((np.clip(np.round(mods * self.levels), 0, self.levels) / self.levels).tolist())
        if q not in self._disc:
            A, E = self.M.at(q)
            d = discretise(A[None], E[None], self.M.Qc[None], self.step)
            self._disc[q] = (d.Ad[0], d.Gd[0], d.Qd[0])
        return self._disc[q]

    def _drive(self, resolved: dict[str, tuple[float, str]], t: pd.Timestamp):
        """Input vector, modulation levels and input-noise variances of a step."""
        row = pd.DataFrame({s: [resolved[s][0]] for s in self.chain}, index=pd.DatetimeIndex([t]))
        d = self.model.input_array(row)[0]
        mods = np.array([resolved[m][0] for m in self.model.modulations], dtype=float)
        var = np.zeros(len(self.model.inputs))
        for s in self.signals:
            _v, rung = resolved[s]
            var[self._col[s]] = self.opts.rule(s).sigma(rung) ** 2
        return d, mods, var

    # -- one step's inputs ----------------------------------------------------
    @staticmethod
    def _alive(liveness, signal: str, t: pd.Timestamp) -> bool | None:
        if liveness is None or signal not in liveness:
            return None
        v = liveness[signal]
        if isinstance(v, pd.Series):
            v = v[v.index <= t]
            if v.empty:
                return None
            v = v.iloc[-1]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return bool(v)

    def _resolve(self, st: LiveState, row, fb_row, liveness, t: pd.Timestamp) -> dict[str, tuple[float, str]]:
        out = {}
        for s in self.chain:
            rule = self.opts.rule(s)
            v = row.get(s, np.nan) if row is not None else np.nan
            if v is not None and np.isfinite(v):
                out[s] = (float(v), "live")
                st.last[s] = (float(v), t)
                continue
            alive = self._alive(liveness, s, t)
            if s in st.last and alive is not False:
                lv, lt = st.last[s]
                if alive or (t - lt).total_seconds() <= rule.hold:
                    out[s] = (lv, "held")
                    continue
            f = fb_row.get(s, np.nan) if fb_row is not None else np.nan
            if f is not None and np.isfinite(f):
                out[s] = (float(f), "fallback")
                continue
            if rule.default is not None:
                out[s] = (float(rule.default), "default")
            elif s in st.last:
                out[s] = (st.last[s][0], "default")
            else:
                raise LiveError(f"input {s!r} has no value on any rung and no default")
        return out

    # -- measurement update ---------------------------------------------------
    def _update(self, st: LiveState, row, t: pd.Timestamp) -> None:
        if row is None:
            return
        x, P = st.x, st.P
        c, R = self.M.c, np.diag(self.M.R)
        present = []
        for o, sig in enumerate(self.outputs):
            y = row.get(sig, np.nan)
            if y is not None and np.isfinite(y):
                present.append((o, sig, float(y)))
        # the consistency test's innovation, per measured state, before the
        # update: the sensors' precision-weighted mean against the prediction
        by_state: dict[int, list[tuple[float, float]]] = {}
        for o, _, y in present:
            by_state.setdefault(int(self.obs_node[o]), []).append((y - c[o], 1.0 / R[o]))
        for j, ys in by_state.items():
            w = sum(wi for _, wi in ys)
            e = sum(yi * wi for yi, wi in ys) / w - x[j]
            v = P[j, j] + 1.0 / w
            st.nis.append((t, self.states[j], e * e / v))
        # the update, one sensor at a time (R is diagonal: the same posterior)
        for o, sig, y in present:
            j = self.obs_node[o]
            e = y - x[j] - c[o]
            v = P[j, j] + R[o]
            K = P[:, j] / v
            x = x + K * e
            P = P - np.outer(K, P[j])
            st.seen[sig] = t
        st.x, st.P = x, 0.5 * (P + P.T)

    # -- bootstrap ------------------------------------------------------------
    def _bootstrap(self, frame: pd.DataFrame, now: pd.Timestamp) -> LiveState:
        lo = now - pd.Timedelta(seconds=self.opts.bootstrap_window)
        grid = self._grid(frame, lo, now)
        if not len(grid):
            raise LiveError(f"no step on the grid between {lo} and {now}")
        # start at the first step where every input has a value of its own
        # or a default: before it, the prediction would have nothing to run on
        sub = frame.reindex(grid)
        ok = np.ones(len(grid), dtype=bool)
        for s in self.chain:
            if self.opts.rule(s).default is None:
                ok &= sub[s].notna().to_numpy() if s in sub else False
        if not ok.any():
            raise LiveError(
                f"no step in the {self.opts.bootstrap_window / 3600:g} h before {now} has every input "
                f"({', '.join(self.chain)}) or a default for it"
            )
        grid = grid[int(np.argmax(ok)) :]
        sub = sub.loc[grid]
        n = len(self.states)
        c = self.M.c
        first = {}
        for o, sig in enumerate(self.outputs):
            col = sub[sig] if sig in sub else pd.Series(dtype=float)
            col = col.dropna()
            if len(col):
                first.setdefault(int(self.obs_node[o]), []).append(float(col.iloc[0]) - c[o])
        if not first:
            raise LiveError(f"no measurement in the {self.opts.bootstrap_window / 3600:g} h before {now}")
        allmean = float(np.mean([v for vs in first.values() for v in vs]))
        x0 = np.full(n, allmean)
        sd = np.full(n, self.opts.prior.x0_sd_unmeasured)
        for i, vs in first.items():
            x0[i] = float(np.mean(vs))
            sd[i] = self.opts.prior.x0_sd_measured
        t0 = grid[0]
        st = LiveState(
            version=self.version,
            time=t0 - pd.Timedelta(seconds=self.step),
            x=x0,
            P=np.diag(sd**2),
            inputs={},
            last={},
            seen={},
            nis=[],
            since=t0,
        )
        return st

    def _grid(
        self, frame: pd.DataFrame, after: pd.Timestamp, now: pd.Timestamp, anchor=None
    ) -> pd.DatetimeIndex:
        """Step starts after ``after`` (exclusive unless it is on the grid and
        no anchor is given) whose step has ended by ``now``, on the grid of
        ``anchor`` (or the frame's)."""
        dt = pd.Timedelta(seconds=self.step)
        if anchor is None:
            if not len(frame.index):
                return pd.DatetimeIndex([], tz="UTC")
            anchor = frame.index[0]
        k0 = math.ceil((after - anchor) / dt)
        start = anchor + k0 * dt
        if start < after:
            start += dt
        end = now - dt
        if end < start:
            return pd.DatetimeIndex([], tz=anchor.tz)
        return pd.date_range(start, end, freq=dt)

    # -- the call ---------------------------------------------------------------
    def advance(
        self,
        state: LiveState | None,
        frame: pd.DataFrame,
        now,
        *,
        liveness: Mapping | None = None,
        fallback: pd.DataFrame | None = None,
    ) -> tuple[LiveState, LiveEstimate]:
        """Advance ``state`` (None: bootstrap) to ``now`` and return the new
        state and the estimate.

        ``frame`` is indexed by step start on the identification grid and
        holds the model's inputs, modulations and measurements, NaN where
        missing or masked; rows for steps the state already processed are
        ignored, and missing rows are missing steps. ``liveness`` maps a
        signal to its source's liveness (bool, None, or a boolean series over
        time). ``fallback`` holds, per step, a forecast or profile value for
        inputs (rung 3)."""
        now = pd.Timestamp(now)
        if now.tzinfo is None:
            raise ValueError(f"{now!r} has no time zone; times are UTC with an explicit offset")
        idx = frame.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
            raise ValueError("the frame needs a tz-aware DatetimeIndex")
        boot = (
            state is None
            or state.version != self.version
            or (now - state.time).total_seconds() > self.opts.bootstrap_after
            or len(state.x) != len(self.states)
        )
        # a copy: the caller's state is never mutated
        st = self._bootstrap(frame, now) if boot else LiveState.from_json(state.to_json())
        dt = pd.Timedelta(seconds=self.step)
        grid = self._grid(frame, st.time + dt, now, anchor=st.time)
        rows = frame.reindex(grid)
        fb = fallback.reindex(grid) if fallback is not None else None
        for t in grid:
            if st.inputs:  # predict across the previous step with its inputs
                d, mods, var = self._drive(st.inputs, st.time)
                Ad, Gd, Qd = self._system(mods)
                st.x = Ad @ st.x + Gd @ d
                st.P = Ad @ st.P @ Ad.T + Qd + (Gd * var) @ Gd.T
            row = rows.loc[t]
            st.inputs = self._resolve(st, row, fb.loc[t] if fb is not None else None, liveness, t)
            self._update(st, row, t)
            st.time = t
        cut = st.time - pd.Timedelta(seconds=self.opts.nis_window)
        st.nis = [r for r in st.nis if r[0] > cut]
        return st, self._estimate(st, boot)

    def _estimate(self, st: LiveState, boot: bool) -> LiveEstimate:
        P = 0.5 * (st.P + st.P.T)
        sd = np.sqrt(np.clip(np.diag(P), 0.0, None))
        degraded: dict[str, dict] = {}
        for s, (_, rung) in st.inputs.items():
            if rung != "live":
                lt = st.last.get(s)
                age = (st.time - lt[1]).total_seconds() if lt else None
                degraded[s] = {"rung": rung, "age_s": age}
        for sig in self.outputs:
            seen = st.seen.get(sig)
            if seen != st.time:
                degraded[sig] = {
                    "rung": "missing",
                    "age_s": (st.time - seen).total_seconds() if seen else None,
                }
        # the consistency test (§6.7)
        per: dict[str, list[float]] = {}
        for _, sig, v in st.nis:
            per.setdefault(sig, []).append(v)
        gated = {k: v for k, v in per.items() if self.opts.nis_states is None or k in self.opts.nis_states}
        tot = float(sum(sum(v) for v in gated.values()))
        dof = sum(len(v) for v in gated.values())
        worst = max(gated, key=lambda k: float(np.mean(gated[k]))) if gated else None
        bound = float(chi2.isf(self.opts.nis_alpha, dof)) if dof else math.inf
        nis = {
            "sum": tot,
            "dof": dof,
            "bound": bound,
            "worst": worst,
            "worst_mean": float(np.mean(per[worst])) if worst else None,
            "mean": {k: float(np.mean(v)) for k, v in per.items()},
        }
        reasons = []
        for s, lim in self.opts.max_sd.items():
            v = float(sd[self.states.index(s)])
            if v > lim:
                reasons.append(f"too uncertain: {s} sd {v:.2f} K over {lim:g} K")
        if dof and tot > bound:
            reasons.append(
                f"inconsistent: NIS {tot:.0f} over {bound:.0f} ({dof} updates in "
                f"{self.opts.nis_window / 3600:g} h; worst {worst}, mean {nis['worst_mean']:.1f})"
            )
        n_steps = round((st.time - st.since).total_seconds() / self.step) + 1
        return LiveEstimate(
            time=st.time,
            states=self.states,
            mean=dict(zip(self.states, st.x.tolist(), strict=True)),
            sd=dict(zip(self.states, sd.tolist(), strict=True)),
            covariance=P,
            n_steps=n_steps,
            degraded=degraded,
            nis=nis,
            refusal="; ".join(reasons) or None,
            bootstrapped=boot,
        )


def open_loop_error(
    model: LinearModel,
    theta: Sequence[float] | Mapping[str, float],
    frame: pd.DataFrame,
    start: StateEstimate,
    step: float,
    hours: float = 24.0,
    levels: int = 20,
) -> dict[str, float | None]:
    """The gate's quantity, live (spec §10.3): the model run open-loop for
    ``hours`` from ``start`` on the inputs that then happened (``frame``,
    as the filter reads it; a missing input holds its last value, and with
    none yet the window is not scored), against what was measured.

    Returns the RMSE (K) per measurement, and per measured state the RMSE
    over all its sensors (``"state:<name>"``); None where under half the
    steps have a measurement."""
    if isinstance(theta, Mapping):
        theta = [float(theta[n]) for n in model.param_names]
    M = model.matrices(np.asarray(theta, dtype=float))
    dt = pd.Timedelta(seconds=float(step))
    t0 = pd.Timestamp(start.time)
    n_steps = round(hours * 3600.0 / float(step))
    grid = pd.date_range(t0, periods=n_steps + 1, freq=dt)
    sub = frame.reindex(grid)
    chain = list(
        dict.fromkeys([u.name for u in model.inputs if isinstance(u, Signal)] + list(model.modulations))
    )
    filled = sub[[c for c in chain if c in sub]].ffill()
    missing = [c for c in chain if c not in filled or filled[c].isna().any()]
    if missing:
        raise ValueError(f"no value for input(s) {', '.join(missing)} at the window's start")
    D = model.input_array(filled.assign(**{c: filled[c] for c in chain}))
    mods = (
        filled[list(model.modulations)].to_numpy(dtype=float)
        if model.modulations
        else np.zeros((len(grid), 0))
    )
    cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    x = np.array([start.mean[s] for s in model.states], dtype=float)
    obs = M.H.argmax(axis=1) if len(model.outputs) else np.zeros(0, dtype=int)
    err: dict[str, list[float]] = {o: [] for o in model.outputs}
    for k in range(n_steps):
        q = tuple((np.clip(np.round(mods[k] * levels), 0, levels) / levels).tolist())
        if q not in cache:
            A, E = M.at(q)
            d = discretise(A[None], E[None], M.Qc[None], float(step))
            cache[q] = (d.Ad[0], d.Gd[0])
        Ad, Gd = cache[q]
        x = Ad @ x + Gd @ D[k]
        t = grid[k + 1]
        for o, sig in enumerate(model.outputs):
            y = sub.at[t, sig] if sig in sub else np.nan
            err[sig].append(x[obs[o]] + M.c[o] - y if np.isfinite(y) else np.nan)
    out: dict[str, float | None] = {}
    for sig, e in err.items():
        a = np.array(e, dtype=float)
        ok = np.isfinite(a)
        out[sig] = float(np.sqrt(np.mean(a[ok] ** 2))) if ok.mean() >= 0.5 else None
    for i, s in enumerate(model.states):
        sigs = [sig for o, sig in enumerate(model.outputs) if obs[o] == i]
        if not sigs:
            continue
        a = np.array([err[sig] for sig in sigs], dtype=float)  # (sensors, steps)
        step_ok = np.isfinite(a).any(axis=0)
        if step_ok.mean() < 0.5:
            out[f"state:{s}"] = None
        else:
            out[f"state:{s}"] = float(np.sqrt(np.nanmean(a[:, step_ok] ** 2)))
    return out
