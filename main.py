import json, math, os

LP = math.log
EX = math.exp
CH = ("sustained_rise", "step_stable", "spike_recovery")
TR = []


def med(a):
    b = sorted(a)
    n = len(b)
    return b[n // 2] if n % 2 else 0.5 * (b[n // 2 - 1] + b[n // 2])


def q(a, p):
    b = sorted(a)
    if not b:
        return 0.0
    i = int(round(p * (len(b) - 1)))
    return b[min(len(b) - 1, max(0, i))]


def win_curve(t, v, ngrid=48):
    """time-windowed geometric-mean level curve, log space"""
    t0 = t[0]
    span = max(t[-1] - t0, 1e-9)
    n = len(t)
    w = 8.0 * span / n
    w = min(max(w, 4.0), max(span / 10.0, 4.0))
    logs = [LP(max(x, 1e-12)) for x in v]
    xs, ys = [], []
    lo = hi = 0
    for g in range(ngrid):
        c = t0 + span * (g + 0.5) / ngrid
        a, b = c - 0.5 * w, c + 0.5 * w
        while lo < n and t[lo] < a:
            lo += 1
        if hi < lo:
            hi = lo
        while hi < n and t[hi] < b:
            hi += 1
        if hi > lo:
            xs.append(c)
            ys.append(sum(logs[lo:hi]) / (hi - lo))
    return xs, ys


def split_curve(xs, ys, t0, span):
    m = len(ys)
    best = None
    for i in range(2, m - 1):
        if xs[i] < t0 + 0.12 * span or xs[i] > t0 + span - 0.10 * span:
            continue
        a, b = ys[:i], ys[i:]
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        s = sum((y - ma) ** 2 for y in a) + sum((y - mb) ** 2 for y in b)
        if best is None or s < best[0]:
            best = (s, i)
    return None if best is None else best[1]


def classify(t, v):
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    xs, ys = win_curve(t, v)
    m = len(ys)
    if m < 6:
        return "no_change", None
    si = split_curve(xs, ys, t0, span)
    if si is None:
        return "no_change", None
    ts = xs[si]
    pre = [ys[j] for j in range(m) if ts - 0.40 * span <= xs[j] <= ts]
    post = [ys[j] for j in range(m) if xs[j] >= ts]
    base, fin = med(pre), med(post)
    delta = fin - base
    TR.append("split=%.1f base=%.3g fin=%.3g delta=%.3f" % (ts, EX(base), EX(fin), delta))
    # ---------------- spike: a bounded elevation that comes back
    pki = max(range(m), key=lambda j: ys[j])
    tp, pk = xs[pki], ys[pki]
    if t0 + 0.10 * span < tp < t1 - 0.08 * span:
        bef = [ys[j] for j in range(m) if xs[j] < tp - 0.02 * span]
        aft = [ys[j] for j in range(m) if xs[j] > tp + 0.02 * span]
        if len(bef) >= 2 and len(aft) >= 2:
            B, A = med(bef), med(aft)
            if pk - B > LP(1.35) and (A - B) < 0.45 * (pk - B) and pk - A > LP(1.25):
                on = spike_onset(t, v, tp, B, span)
                if on is not None:
                    return "spike_recovery", on
    # ---------------- persistent level change
    if delta > LP(1.15):
        tail = med(ys[-max(2, m // 8):])
        tot = tail - base
        TR.append("tail=%.3g tot=%.3f tailfin=%.3f" % (EX(tail), tot, tail - fin))
        if tot > 0 and tail - fin > 0.10 * tot and tail - fin > LP(1.03):
            return "sustained_rise", rise_onset(xs, ys, span)
        return "step_stable", step_onset(t, v, ts, span, base, fin)
    return "no_change", None


def spike_onset(t, v, xp, B, span):
    """first reading of the elevated run that peaks near xp"""
    lo = xp - 0.35 * span
    cand = [k for k in range(len(t)) if lo <= t[k] <= xp + 0.10 * span]
    if not cand:
        return None
    ip = max(cand, key=lambda k: v[k])
    pre = [v[k] for k in range(len(v)) if t[k] < t[ip] - 0.10 * span]
    if len(pre) < 6:
        pre = [v[k] for k in cand if t[k] < t[ip]]
    if len(pre) < 4:
        return None
    thr = max(1.30 * q(pre, 0.85), 1.35 * EX(B))
    if v[ip] < thr:
        return None
    k = ip
    miss = 0
    j = ip - 1
    while j >= 0:
        if v[j] > thr:
            k = j
            miss = 0
        else:
            miss += 1
            if miss >= 3:
                break
        j -= 1
    return t[0] if k == 0 else 0.5 * (t[k - 1] + t[k])


def rise_onset(xs, ys, span):
    m = len(ys)
    base = med([ys[j] for j in range(m) if xs[j] <= xs[0] + 0.22 * span])
    fin = med(ys[-3:])
    if fin - base < LP(1.2):
        return None
    thr = base + 0.12 * (fin - base)
    j = m - 1
    while j >= 0 and ys[j] >= thr:
        j -= 1
    if j < 0:
        return None
    return 0.5 * (xs[j] + xs[min(j + 1, m - 1)])


def step_onset(t, v, ts, span, base, fin):
    """onset of a persistent level change: an abrupt jump, or the start of a ramp"""
    n = len(t)
    lg = [LP(max(x, 1e-12)) for x in v]
    ps = [0.0]
    for x in lg:
        ps.append(ps[-1] + x)
    w = max(1.0, span / 55.0)
    best = None
    i1 = i2 = 0
    for k in range(1, n):
        while t[i1] < t[k] - w:
            i1 += 1
        if i2 < k:
            i2 = k
        while i2 < n and t[i2] < t[k] + w:
            i2 += 1
        if i1 >= k or i2 <= k or abs(t[k] - ts) > 0.30 * span:
            continue
        a = (ps[k] - ps[i1]) / (k - i1)
        b = (ps[i2] - ps[k]) / (i2 - k)
        if best is None or b - a > best[1]:
            best = (k, b - a)
    if best is None:
        return ts
    k, jump = best
    total = max(fin - base, 1e-6)
    if jump > 0.45 * total and jump > LP(1.10):
        return 0.5 * (t[k - 1] + t[k])
    thr = base + 0.12 * total
    j = k - 1
    while j > 0 and lg[j] > thr:
        j -= 1
    return 0.5 * (t[j] + t[j + 1])


def solve(t, v):
    n = len(t)
    if n < 4:
        return "no_change", None
    # ---- isolated glitches: one reading far outside two agreeing neighbourhoods
    glitch = [False] * n
    for k in range(2, n - 2):
        ml = med(v[k - 2:k])
        mh = med(v[k + 1:k + 3])
        if ml <= 0 or mh <= 0 or not (0.6 < ml / mh < 1.7):
            continue
        if v[k] > 4.5 * max(ml, mh) or v[k] < min(ml, mh) / 4.5:
            glitch[k] = True
    clean = [v[k] for k in range(n) if not glitch[k]]
    # ---- inactive floor readings: a near-zero cluster set apart by a wide factor
    sv = sorted(clean)
    m = len(sv)
    cut = None
    for i in range(m - 1):
        a = sv[i]
        if a <= 0 or m - 1 - i < 6:
            continue
        if sv[i + 1] >= 4.0 * a and med(sv[: i + 1]) <= 0.12 * med(sv[i + 1:]):
            cut = a
            break
    at, av, dt, dv = [], [], [], []
    for k in range(n):
        if cut is not None and v[k] <= cut:
            continue
        at.append(t[k])
        av.append(v[k])
        if not glitch[k]:
            dt.append(t[k])
            dv.append(v[k])
    na = len(at)
    if na < 4:
        return "no_change", None
    # ---- rules A and B
    if na < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    if len(dt) < 10:
        dt, dv = at, av
    lab, on = classify(dt, dv)
    if lab in CH and on is None:
        lab = None
    if lab in CH:
        # ---- confirmation: 6 readings over 10 days before, 7 over 14 days after
        nb = sum(1 for x in at if x < on)
        nf = na - nb
        if nb >= 6 and at[nb - 1] - at[0] >= 10.0 and nf >= 7 and at[-1] - at[nb] >= 14.0:
            return lab, on
        lab = None
    if tail_departure(at, dt, dv):
        return "insufficient_data", None
    return "no_change", None


def tail_departure(at, dt, dv):
    """rule C: a clear upward departure only at the very end"""
    m = len(dv)
    for k in range(max(1, m - 5), m - 1):
        pre, tail = dv[:k], dv[k:]
        if len(pre) < 6:
            continue
        b, bh = med(pre), q(pre, 0.9)
        if med(tail) < 1.45 * b or med(tail) < 1.2 * bh:
            continue
        lp = None
        for x in at:
            if x < dt[k]:
                lp = x
        if lp is None:
            continue
        if at[-1] - 0.5 * (lp + dt[k]) < 7.0:
            return True
    return False


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(ind))
    except OSError:
        names = []
    for nm in names:
        if not nm.endswith(".in"):
            continue
        label, onset = "no_change", None
        try:
            with open(os.path.join(ind, nm), "r", encoding="utf-8") as f:
                obj = json.load(f)
            t = [float(x) for x in obj["timestamps"]]
            v = [float(x) for x in obj["values"]]
            if len(t) != len(v) or len(t) < 4:
                raise ValueError("bad length")
            if any(v[k] <= 0 for k in range(len(v))):
                raise ValueError("bad value")
            if any(t[k] >= t[k + 1] for k in range(len(t) - 1)):
                raise ValueError("bad time")
            label, onset = solve(t, v)
        except Exception:
            label, onset = "no_change", None
        o = None
        if onset is not None:
            try:
                o = float(onset)
                if not math.isfinite(o):
                    o = None
            except (TypeError, ValueError):
                o = None
            if o is None:
                label = "no_change"
            else:
                o = min(max(o, t[0]), t[-1])
        with open(os.path.join(outd, nm[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": o}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
