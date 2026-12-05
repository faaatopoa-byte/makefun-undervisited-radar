"""Undervisited Radar entry for make.fun.

Reads one JSON snapshot per test from the input directory and writes a
ranked shortlist of game ids that look likely to pass 100,000 visits
within the next 30 days. Only games below 25,000 visits may be picked.

The model is a standardized ridge regression over 22 features per game.
The strongest feature is a mechanistic projection: fit the game's
non-spike baseline trend, grow it for as many days as its staying power
(favorites rate and session length) suggests, then compare the projected
30-day total with the visits still needed. A one-day spike is treated
as a spike, with only a small age-dependent tail added. Predictions are
turned into probabilities with a drift-conditioned Platt calibration,
games are ranked by prediction, and the list length is chosen by a
deterministic Monte Carlo that maximizes the expected chance of
clearing the contest's score bars. Snapshots whose platform drift is
deeply negative get an empty list, which is the only passing answer
in a week with no breakouts.

Standard library only. No network, no wall clock in the logic, fixed
random seed: two runs on the same input write identical bytes.
"""

import json
import math
import os
import random

# Ridge model fitted on the 12 public training snapshots.
MU = [-3.427476, -3.437468, 0.004997, 0.171666, 0.204847, 1.123696,
      0.052467, 2.557692, 11.931613, 0.127312, 4.608638, -0.003159,
      9.273891, 0.455682, 5.462796, -2.802608, -3.496402, -3.31859,
      0.294042, -0.290647, 0.483269, 4.968955]
SD = [1.778325, 1.506672, 0.08935, 0.911861, 0.211708, 0.65023,
      0.029847, 0.557381, 4.02776, 0.333322, 1.479524, 0.131969,
      3.085653, 0.193915, 4.712191, 1.712679, 1.584038, 1.60119,
      0.652001, 0.847277, 0.56153, 1.41451]
YM = -3.383616
W = [0.777287, 0.562821, -0.200829, 0.34099, -0.27504, 0.162623,
     0.041059, 0.028593, 0.19539, -0.055231, 0.542332, 0.100781,
     0.033411, 0.000152, 0.033295, -0.118645, 0.057632, -0.137592,
     -0.049737, -0.165396, 0.040729, -0.065907]

# Staying-power days regression and Platt calibration constants.
D_A, D_FAV, D_SESS = -3.86696744, 23.6093924, 4.65346885
PLATT_A, PLATT_B, PLATT_DRIFT = -0.514578, 1.815464, 0.551249

MC_SEED = 20261205
MC_DRAWS = 4000


def _exp(x):
    # Cap the argument so absurd inputs cannot overflow; every realistic
    # value in this contest sits far below the cap.
    return math.exp(x if x < 700.0 else 700.0)


def _median(values):
    s = sorted(values)
    m = len(s)
    if m == 0:
        return 0.0
    mid = m // 2
    if m % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _linfit(xs, ys):
    """Least squares y = a + b*x. Returns (a, b)."""
    if len(xs) < 2:
        return (ys[0] if ys else 0.0), 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def _pstdev(values):
    if len(values) <= 1:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _scalar(value):
    """Coerce a JSON scalar to a finite, non-negative float; else 0."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v) or v < 0.0:
        return 0.0
    return v


def _clean_game(raw):
    """Validate one game record. Returns a dict or None to skip it."""
    if not isinstance(raw, dict):
        return None
    gid = raw.get("id")
    if not isinstance(gid, str) or not gid:
        return None
    visits = raw.get("visits")
    if isinstance(visits, bool) or not isinstance(visits, (int, float)):
        return None
    if not math.isfinite(visits):
        return None
    daily_raw = raw.get("daily_visits")
    if not isinstance(daily_raw, list) or not daily_raw:
        return None
    daily = [_scalar(x) for x in daily_raw]
    n = len(daily)
    dsr_raw = raw.get("days_since_release")
    if isinstance(dsr_raw, bool) or not isinstance(dsr_raw, (int, float)) \
            or not math.isfinite(dsr_raw):
        dsr = n
    else:
        dsr = int(dsr_raw)
    return {
        "id": gid,
        "visits": float(visits),
        "favorites": _scalar(raw.get("favorites")),
        "session": _scalar(raw.get("avg_session_min")),
        "dsr": dsr,
        "daily": daily,
    }


def _drift(games):
    """Platform drift: median log ratio of second to first half of the
    daily series, over established games (>= 25,000 visits)."""
    ratios = []
    for g in games:
        daily = g["daily"]
        if g["visits"] >= 25000 and len(daily) >= 8:
            h = len(daily) // 2
            first = sum(daily[:h])
            last = sum(daily[h:])
            if first > 0:
                ratios.append(math.log((last + h) / (first + h)))
    return _median(ratios) if ratios else 0.0


def _features(g, drift):
    """Build the 22-feature vector for one eligible game.

    Returns (features, mech_lr)."""
    daily = g["daily"]
    n = len(daily)
    dsr = g["dsr"]
    hist = min(n, dsr) if dsr >= 1 else n
    hd = daily[n - hist:]
    ts = list(range(n - hist, n))

    v = g["visits"]
    fav = g["favorites"]
    sess = g["session"]
    need = max(1.0, 100000.0 - v)
    need_pd = need / 30.0

    med = _median(hd)
    mx = max(hd)
    imax = hd.index(mx)
    thr = max(3.0 * med, med + 30.0)
    base_idx = [i for i, x in enumerate(hd) if x <= thr]
    if len(base_idx) < 3:
        base_idx = list(range(len(hd)))

    a_b, b_b = _linfit([ts[i] for i in base_idx],
                       [math.log(hd[i] + 3.0) for i in base_idx])
    lvl_b = max(_exp(a_b + b_b * (n - 1)) - 3.0, 0.0)

    a_all, b_all = _linfit(ts, [math.log(x + 3.0) for x in hd])
    noise_all = _pstdev([math.log(x + 3.0) - (a_all + b_all * t)
                         for t, x in zip(ts, hd)])

    spike_ratio = math.log(mx / (med + 1.0) + 1.0)
    spike_age = (len(hd) - 1) - imax
    base_at_max = max(_exp(a_b + b_b * ts[imax]) - 3.0, 0.0)
    spike_excess = max(0.0, mx - base_at_max)

    pace_b = math.log((lvl_b + 1.0) / (need_pd + 1.0))
    growth_new = math.log((hd[-1] + 3.0) / (hd[0] + 3.0))
    fav_rate = fav / v if v else 0.0
    log_sess = math.log(sess + 1.0)
    is_new = 1.0 if hist <= 4 else 0.0
    log_lvl = math.log(lvl_b + 1.0)
    d_pred = min(28.0, max(0.0, D_A + D_FAV * fav_rate + D_SESS * log_sess))
    ups = sum(1 for i in range(1, len(hd)) if hd[i] > hd[i - 1])
    frac_up = ups / max(1, len(hd) - 1)
    max_pace = math.log((mx + 1.0) / (need_pd + 1.0))
    first_pace = math.log((hd[0] + 1.0) / (need_pd + 1.0))
    last_pace = math.log((hd[-1] + 1.0) / (need_pd + 1.0))
    b_pos_d = max(b_b, 0.0) * d_pred
    pace_x_new = pace_b * is_new
    stay = fav_rate * 10.0 + sess / 20.0
    stay_x_flat = stay * max(0.0, 0.05 - abs(b_b)) * 20.0
    log_fav = math.log(fav + 1.0)

    # A launch slope fitted from one to three intervals is mostly noise
    # in quiet and normal weeks: shrink it toward zero in proportion to
    # the evidence behind it before projecting. In viral weeks the
    # platform-wide growth makes launch slopes persist, and mature
    # histories always keep their fitted slope.
    b_mech = b_b * (hist - 1) / (hist + 2) \
        if hist <= 4 and drift <= 0.10 else b_b
    if b_mech > 0:
        steady = sum(lvl_b * _exp(b_mech * min(k, d_pred))
                     for k in range(1, 31))
    else:
        steady = sum(lvl_b * _exp(b_mech * k) for k in range(1, 31))
    if mx / (med + 1.0) > 6.0:
        tail = {0: 1.6, 1: 0.8, 2: 0.4, 3: 0.2}.get(spike_age, 0.1)
        mech = steady + spike_excess * tail
    else:
        mech = steady
    mech_lr = math.log((mech + 50.0) / need)

    x = [mech_lr, pace_b, b_b, growth_new, noise_all, spike_ratio,
         fav_rate, log_sess, float(hist), is_new, log_lvl, drift,
         d_pred, frac_up, float(spike_age), max_pace, first_pace,
         last_pace, b_pos_d, pace_x_new, stay_x_flat, log_fav]
    return x, mech_lr


def _poisson(rng, t):
    if t <= 0:
        return 0
    limit = math.exp(-t) if t < 700.0 else 0.0
    k = 0
    prod = 1.0
    for _ in range(100):
        prod *= rng.random()
        k += 1
        if prod <= limit:
            break
    return k - 1


def _choose_length(ps):
    """Pick the list length (0..10) with the best Monte Carlo chance of
    clearing the 0.2 / 0.4 / 0.6 score bars. Ties go to the shorter
    list. ps holds breakout probabilities in ranked order."""
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    wprefix = [0.0]
    for w in weights:
        wprefix.append(wprefix[-1] + w)
    top = ps[:30]
    tail = sum(ps[30:])
    max_len = min(10, len(ps))
    hits = [0] * (max_len + 1)
    rng = random.Random(MC_SEED)
    for _ in range(MC_DRAWS):
        correct = [rng.random() < p for p in top]
        total = sum(correct) + _poisson(rng, tail)
        gain = 0.0
        gains = [0.0]
        for i in range(max_len):
            if correct[i]:
                gain += weights[i]
            gains.append(gain)
        denom_base = min(total, 10)
        for length in range(max_len + 1):
            if total == 0:
                score = 1.0 if length == 0 else 0.0
            elif length == 0:
                score = 0.0
            else:
                score = gains[length] / wprefix[max(length, denom_base)]
            if score >= 0.2:
                hits[length] += 1
            if score >= 0.4:
                hits[length] += 1
            if score >= 0.6:
                hits[length] += 1
    best_len = 0
    best_val = hits[0]
    for length in range(1, max_len + 1):
        if hits[length] > best_val:
            best_val = hits[length]
            best_len = length
    return best_len


def _solve(snapshot):
    games_raw = snapshot["games"]
    if not isinstance(games_raw, list):
        raise ValueError("games is not a list")
    games = []
    for raw in games_raw:
        g = _clean_game(raw)
        if g is not None:
            games.append(g)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []

    drift = _drift(games)
    scored = []
    for g in eligible:
        x, mech_lr = _features(g, drift)
        pred = YM + sum(W[i] * (x[i] - MU[i]) / SD[i] for i in range(22))
        p = _sigmoid(PLATT_A + PLATT_B * pred + PLATT_DRIFT * drift * 10.0)
        scored.append((g["id"], pred, p, mech_lr))

    if len(games_raw) < 20:
        # Tiny snapshot (the public ex1 example). The calibrated model
        # was fitted on 240-340 game snapshots, so rank by the raw
        # mechanistic projection instead.
        by_mech = sorted(scored, key=lambda s: (-s[3], s[0]))
        picks = [s[0] for s in by_mech if s[3] > 0][:10]
        if not picks and by_mech and by_mech[0][3] > -0.3:
            picks = [by_mech[0][0]]
        return picks

    if drift < -0.11:
        return []

    ranked = sorted(scored, key=lambda s: (-s[1], s[0]))
    if drift > 0.10:
        return [s[0] for s in ranked[:10]]

    length = _choose_length([s[2] for s in ranked])
    return [s[0] for s in ranked[:length]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        test_id = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = _solve(snapshot)
        except Exception:
            picks = []
        try:
            with open(os.path.join(out_dir, test_id + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}))
        except OSError:
            pass


if __name__ == "__main__":
    main()
