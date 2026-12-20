"""Live operation (spec §6.7, §10.3's synthetic outage tests).

The positive control first: on complete data the live filter IS the
identification filter (``estimate_state`` over the same window), and
advancing it in 15-min calls through a JSON round-trip changes nothing. Then
the outages, each on data the model simulated, each with the check that
could have failed:

- one sensor of a zone removed for longer than any window: the estimate
  stays on the truth, the sd hardly moves;
- every sensor of the zone removed: the sd grows past ``max_sd`` and the
  estimate is refused, naming the state; a control without the outage is not;
- an input removed: each rung of its chain in turn, no refusal, the sd grows
  with the rung;
- an unmodelled heat input: the innovation test refuses; the control
  without it does not;
- one room wandering slowly about the house (an hour warm, an hour cool):
  the test, which is per state, does not refuse; a per-sensor test would.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import synthetic as syn

from esther import loads_house
from esther.core.model import ModelError, compose
from esther.identify import estimate_state, simulate
from esther.identify.live import (
    InputRule,
    LiveError,
    LiveFilter,
    LiveOptions,
    LiveState,
    open_loop_error,
)

K = syn.K
STEP = 600.0
HOUR = 3600.0

MEAN_ZONE = (
    """\
schema = 1
name = "synthetic-mean"

[[component]]
type = "Ambient"
name = "outdoor"
signal = "t_out"

[[component]]
type = "Zone"
name = "zone"
mean_of_sensors = true

[[component]]
type = "Sensor"
name = "s1"
node = "zone"
signal = "t1"

[[component]]
type = "Sensor"
name = "s2"
node = "zone"
signal = "t2"

[[component]]
type = "Sensor"
name = "s3"
node = "zone"
signal = "t3"
"""
    + syn.MASS
    + syn.ENVELOPE
    + syn.RADIATORS
    + syn.KNOWN_HEAT
)

TRUTH = {
    "zone.C": 4e6,
    "zone.sigma_w": 0.05,
    "s1.bias": -0.4,
    "s1.sigma_v": 0.05,
    "s2.bias": 0.1,
    "s2.sigma_v": 0.05,
    "s3.bias": 0.5,
    "s3.sigma_v": 0.05,
    "mass.C": 3e7,
    "mass.UA": 400.0,
    "env.UA": 120.0,
    "radiators.UA_rad": 200.0,
}
SINGLE = {
    "zone.C": 4e6,
    "zone.sigma_w": 0.05,
    "zone.sigma_v": 0.03,
    "mass.C": 3e7,
    "mass.UA": 400.0,
    "env.UA": 120.0,
    "radiators.UA_rad": 200.0,
}


@pytest.fixture(scope="module")
def mean_house():
    m = compose(loads_house(MEAN_ZONE))
    frame = syn.inputs(4.0, STEP, seed=3)
    sim = simulate(m, TRUTH, frame, STEP, x0=[K + 20.0, K + 24.0], rng=np.random.default_rng(11))
    return m, sim


@pytest.fixture(scope="module")
def single_house():
    m = syn.compose_house(syn.MASS, syn.ENVELOPE, syn.RADIATORS, syn.KNOWN_HEAT)
    frame = syn.inputs(3.0, STEP, seed=0)
    sim = simulate(m, SINGLE, frame, STEP, x0=[K + 20.0, K + 30.0], rng=np.random.default_rng(7))
    return m, sim


def at(sim, t, node):
    return float(sim.loc[t, f"x:{node}"])


def run(lf, sim, start, end, every=None, state=None, **kw):
    """Advance from ``state`` to ``end``, in calls every ``every`` (None: one),
    each through a JSON round-trip, reading only rows before each call."""
    t = start if every else end
    est = None
    while True:
        st_in = LiveState.from_json(state.to_json()) if state is not None else None
        state, est = lf.advance(st_in, sim[sim.index < t], t, **kw)
        if t >= end:
            return state, est
        t = min(t + every, end)


# -- the model: a zone that is its sensors' mean ----------------------------


def test_mean_reference_centres_the_biases(mean_house):
    m, _ = mean_house
    M = m.matrices(TRUTH)
    assert abs(M.c.sum()) < 1e-12
    # a common shift of the biases changes nothing
    shifted = {**TRUTH, **{f"s{i}.bias": TRUTH[f"s{i}.bias"] + 0.7 for i in (1, 2, 3)}}
    assert np.allclose(m.matrices(shifted).c, M.c)
    # control: without the mean reference the raw biases (summing to 0.2) stand
    plain = compose(loads_house(MEAN_ZONE.replace("mean_of_sensors = true", "")))
    assert np.allclose(plain.matrices(TRUTH).c, [-0.4, 0.1, 0.5])
    assert np.allclose(M.c, np.array([-0.4, 0.1, 0.5]) - 0.2 / 3)


def test_mean_reference_needs_two_sensors():
    text = MEAN_ZONE.split('[[component]]\ntype = "Sensor"\nname = "s2"')[0] + syn.MASS + syn.ENVELOPE
    with pytest.raises(ModelError, match="at least two"):
        compose(loads_house(text))


def test_mean_reference_has_no_reference_signal():
    with pytest.raises(Exception, match="no reference signal"):
        loads_house(MEAN_ZONE.replace("mean_of_sensors = true", 'mean_of_sensors = true\nsignal = "t1"'))


# -- the positive control ---------------------------------------------------


def test_complete_data_is_the_identification_filter(single_house):
    m, sim = single_house
    now = sim.index[0] + pd.Timedelta(hours=30)
    batch = estimate_state(m, SINGLE, sim, STEP, now, window=24 * HOUR, min_steps=6)
    lf = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(bootstrap_window=24 * HOUR))
    _, est = lf.advance(None, sim[sim.index < now], now)
    assert est.time == batch.time
    assert est.n_steps == batch.n_steps
    assert np.allclose(est.x, batch.x, atol=1e-9)
    assert np.allclose(est.covariance, batch.covariance, atol=1e-12)
    assert est.degraded == {} and not est.refused and est.bootstrapped


def test_incremental_calls_with_json_round_trip_change_nothing(single_house):
    m, sim = single_house
    start = sim.index[0] + pd.Timedelta(hours=26)
    end = start + pd.Timedelta(hours=6)
    lf = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(bootstrap_window=24 * HOUR))
    st0, _ = lf.advance(None, sim[sim.index < start], start)
    _, once = lf.advance(st0, sim[sim.index < end], end)
    _, inc = run(lf, sim, start, end, every=pd.Timedelta(minutes=15), state=st0)
    assert once.time == inc.time
    assert np.allclose(once.x, inc.x, atol=1e-9)
    assert np.allclose(once.covariance, inc.covariance, atol=1e-12)
    assert not inc.bootstrapped


def test_bootstraps_on_a_new_version_or_an_old_state(single_house):
    m, sim = single_house
    now = sim.index[0] + pd.Timedelta(hours=26)
    lf = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(bootstrap_window=12 * HOUR, bootstrap_after=6 * HOUR))
    st, _ = lf.advance(None, sim[sim.index < now], now)
    later = now + pd.Timedelta(hours=1)
    assert not lf.advance(st, sim[sim.index < later], later)[1].bootstrapped
    lf2 = LiveFilter(m, SINGLE, STEP, "v2", LiveOptions(bootstrap_window=12 * HOUR))
    assert lf2.advance(st, sim[sim.index < later], later)[1].bootstrapped
    much_later = now + pd.Timedelta(hours=8)
    assert lf.advance(st, sim[sim.index < much_later], much_later)[1].bootstrapped


# -- outages ----------------------------------------------------------------


def test_one_sensor_gone_for_good(mean_house):
    m, sim = mean_house
    gone = sim.index[0] + pd.Timedelta(hours=12)
    now = sim.index[0] + pd.Timedelta(days=3.5)  # longer than any window
    cut = sim.copy()
    cut.loc[cut.index >= gone, "t2"] = np.nan
    lf = LiveFilter(m, TRUTH, STEP, "v1", LiveOptions(max_sd={"zone": 0.3}))
    _, full = run(lf, sim, sim.index[0] + pd.Timedelta(hours=1), now, every=pd.Timedelta(hours=6))
    _st, est = run(lf, cut, sim.index[0] + pd.Timedelta(hours=1), now, every=pd.Timedelta(hours=6))
    true = at(sim, est.time, "zone")
    assert abs(est.mean["zone"] - true) < 3 * est.sd["zone"] + 0.02
    assert est.sd["zone"] < 1.3 * full.sd["zone"]
    assert not est.refused
    assert est.degraded["t2"]["rung"] == "missing" and est.degraded["t2"]["age_s"] > 2 * 86400


def test_every_sensor_gone_is_refused_on_the_sd(mean_house):
    m, sim = mean_house
    now = sim.index[0] + pd.Timedelta(days=2)
    gone = now - pd.Timedelta(hours=8)
    cut = sim.copy()
    cut.loc[cut.index >= gone, ["t1", "t2", "t3"]] = np.nan
    # max_sd is a house setting, and it has to be set against the sd the
    # node has while measured: an sd is the model's own uncertainty, and a
    # stable zone driven by known inputs is predictable for a long while
    # (here 0.02 K measured, ~0.05 K after 8 h blind). Twice the measured sd.
    probe = LiveFilter(m, TRUTH, STEP, "v1")
    informed = probe.advance(None, sim[sim.index < gone], gone)[1].sd["zone"]
    opts = LiveOptions(max_sd={"zone": 2 * informed})
    lf = LiveFilter(m, TRUTH, STEP, "v1", opts)
    st, _ = lf.advance(None, sim[sim.index < gone], gone)
    sds = []
    for h in range(1, 9):
        t = gone + pd.Timedelta(hours=h)
        st, est = lf.advance(st, cut[cut.index < t], t)
        sds.append(est.sd["zone"])
    assert all(b > a for a, b in itertools.pairwise(sds))  # it grows
    assert est.refused and "too uncertain: zone" in est.refusal
    # control: the same hours with the sensors present are not refused
    st2, _ = lf.advance(None, sim[sim.index < gone], gone)
    _, ok = lf.advance(st2, sim[sim.index < now], now)
    assert not ok.refused and ok.sd["zone"] < 2 * informed


def test_an_input_walks_down_its_chain(single_house):
    m, sim = single_house
    now = sim.index[0] + pd.Timedelta(hours=36)
    gone = now - pd.Timedelta(hours=6)
    cut = sim.copy()
    cut.loc[cut.index >= gone, "t_out"] = np.nan
    rule = InputRule(hold=HOUR, sigma_held=0.5, sigma_fallback=1.0, sigma_default=5.0, default=K + 3.0)
    lf = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(rules={"t_out": rule}))
    st0, _ = lf.advance(None, sim[sim.index < gone], gone)

    def at_hours(h, **kw):
        t = gone + pd.Timedelta(hours=h)
        return lf.advance(st0, cut[cut.index < t], t, **kw)[1]

    _, live = lf.advance(st0, sim[sim.index < gone + pd.Timedelta(hours=4)], gone + pd.Timedelta(hours=4))
    held = at_hours(0.5)
    assert held.degraded["t_out"]["rung"] == "held"
    fb = sim[["t_out"]] + 0.3  # a forecast, slightly off
    fallback = at_hours(4, fallback=fb)
    default = at_hours(4)
    assert fallback.degraded["t_out"]["rung"] == "fallback"
    assert default.degraded["t_out"]["rung"] == "default"
    # alive: held at any age; known down: never held
    assert at_hours(4, liveness={"t_out": True}).degraded["t_out"]["rung"] == "held"
    assert at_hours(0.5, liveness={"t_out": False}).degraded["t_out"]["rung"] == "default"
    # the sd grows with the rung, none refuses
    assert live.sd["mass"] < fallback.sd["mass"] < default.sd["mass"]
    assert not any(e.refused for e in (held, fallback, default))


def test_an_input_with_no_value_anywhere_is_a_configuration_error(single_house):
    m, sim = single_house
    now = sim.index[0] + pd.Timedelta(hours=12)
    cut = sim.copy()
    cut["t_out"] = np.nan
    with pytest.raises(LiveError, match="t_out"):
        LiveFilter(m, SINGLE, STEP, "v1").advance(None, cut[cut.index < now], now)


def test_unmodelled_heat_is_inconsistent(single_house):
    m, sim = single_house
    # a 2 kW heat the model is not told about, for the last 6 h
    start = sim.index[0] + pd.Timedelta(hours=30)
    frame = sim[["t_out", "t_sup", "pump", "q_heat", "sun"]].copy()
    extra = frame.copy()
    extra.loc[extra.index >= start, "q_heat"] += 2000.0
    biased = simulate(m, SINGLE, extra, STEP, x0=[K + 20.0, K + 30.0], rng=np.random.default_rng(7))
    biased["q_heat"] = frame["q_heat"]  # the filter sees the heat it was told about
    now = start + pd.Timedelta(hours=6)
    lf = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(nis_window=6 * HOUR))
    _, bad = lf.advance(None, biased[biased.index < now], now)
    _, good = lf.advance(None, sim[sim.index < now], now)
    assert bad.refused and "inconsistent" in bad.refusal and "worst zone" in bad.refusal
    assert not good.refused and good.nis["sum"] < good.nis["bound"]

    # Leaving the state out of the gate: not refused, and still reported. The
    # control is the same filter gating on it, above.
    lf_off = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(nis_window=6 * HOUR, nis_states=()))
    _, off = lf_off.advance(None, biased[biased.index < now], now)
    assert not off.refused and off.nis["dof"] == 0
    assert off.nis["mean"]["zone"] == pytest.approx(bad.nis["mean"]["zone"])
    _, on = LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(nis_window=6 * HOUR, nis_states=("zone",))).advance(
        None, biased[biased.index < now], now)
    assert on.refused and on.nis["sum"] == pytest.approx(bad.nis["sum"])
    with pytest.raises(KeyError, match="nis_states names no measured state: mass"):
        LiveFilter(m, SINGLE, STEP, "v1", LiveOptions(nis_states=("mass",)))


# -- the live 24 h error (§10.3) ----------------------------------------------


def test_open_loop_error_scores_the_model_not_the_plan(mean_house):
    m, sim = mean_house
    now = sim.index[0] + pd.Timedelta(days=2)
    lf = LiveFilter(m, TRUTH, STEP, "v1")
    _, est = lf.advance(None, sim[sim.index < now], now)
    right = open_loop_error(m, TRUTH, sim, est, STEP, hours=24)
    wrong = open_loop_error(m, {**TRUTH, "env.UA": 2.5 * TRUTH["env.UA"]}, sim, est, STEP, hours=24)
    assert right["state:zone"] < 0.5
    assert wrong["state:zone"] > 3 * right["state:zone"]
    assert set(right) == {"t1", "t2", "t3", "state:zone"}


def test_a_room_wandering_about_its_state_is_not_inconsistent(mean_house):
    # Rooms wander about the house's mean: one an hour warm while another is
    # cool, the mean unchanged (an AR(1) with a 2 h time constant, sd 0.6 K,
    # added to t1 and taken from t2), against a declared white noise of
    # 0.35 K -- the reference plant's winter, against a fit on its autumn.
    # Per state the fused innovation does not see it: the house is where the
    # model says. Per sensor (the control: the same filter, the innovation
    # tested per sensor, as first built) it refuses.
    m, sim = mean_house
    rng = np.random.default_rng(5)
    n, a = len(sim), np.exp(-STEP / (2 * HOUR))
    w = np.zeros(n)
    for k in range(1, n):
        w[k] = a * w[k - 1] + rng.normal(0.0, 0.6 * np.sqrt(1 - a * a))
    wander = sim.copy()
    wander["t1"] = sim["t1"] + w
    wander["t2"] = sim["t2"] - w
    theta = {**TRUTH, "s1.sigma_v": 0.35, "s2.sigma_v": 0.35, "s3.sigma_v": 0.35}
    now = sim.index[0] + pd.Timedelta(days=3)
    lf = LiveFilter(m, theta, STEP, "v1", LiveOptions(nis_window=6 * HOUR))
    _, est = lf.advance(None, wander[wander.index < now], now)
    assert not est.refused, est.refusal
    assert est.nis["worst"] == "zone"
    # the control: the SAME filter with the innovation tested per sensor (the
    # first M5b build) refuses on the same data
    def per_sensor(self, st, row, t):
        x, P = st.x, st.P
        c, R = self.M.c, np.diag(self.M.R)
        for o, sig in enumerate(self.outputs):
            y = row.get(sig, np.nan)
            if not np.isfinite(y):
                continue
            j = self.obs_node[o]
            e, v = float(y) - x[j] - c[o], P[j, j] + R[o]
            K = P[:, j] / v
            x, P = x + K * e, P - np.outer(K, P[j])
            st.nis.append((t, sig, e * e / v))
            st.seen[sig] = t
        st.x, st.P = x, 0.5 * (P + P.T)

    ctl = LiveFilter(m, theta, STEP, "v1", LiveOptions(nis_window=6 * HOUR))
    ctl._update = per_sensor.__get__(ctl)
    _, ctl_est = ctl.advance(None, wander[wander.index < now], now)
    assert ctl_est.refused and ("worst t1" in ctl_est.refusal or "worst t2" in ctl_est.refusal)
