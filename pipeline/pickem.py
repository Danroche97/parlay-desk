"""Pick'em support: how NFL final margins really fall, so the app can price any spread.

The market spread is the best center for the margin. Real margins bunch on key
numbers (3, 7, 10, 6, 4, 14...), which matters a lot when a push counts as a
loss. We fit, from regular- and post-season games 2002-2025:
  P(margin = k | spread s) = Normal(k; s, sd) x key[k], renormalized over whole numbers.
key[k] = how often margin k really happened / how often the normal curve says.
Checked on 2020-2025 games after fitting on 2002-2019. Writes data/pickem-params.json.
"""
import json
import os

import numpy as np
import pandas as pd

import sources

KMAX = 45


def npdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def fit(g):
    sd = float((g.result - g.spread_line).std())
    ks = np.arange(-KMAX, KMAX + 1)
    expect = np.zeros(len(ks))
    for s in g.spread_line.values:
        expect += npdf(ks, s, sd)
    seen = np.array([(g.result == k).sum() for k in ks], dtype=float)
    # margins are symmetric in shape (a 3-point win or loss), so pool |k| to steady the estimate
    key = {}
    for k in range(0, KMAX + 1):
        e = expect[ks == k].sum() + (expect[ks == -k].sum() if k else 0)
        o = seen[ks == k].sum() + (seen[ks == -k].sum() if k else 0)
        key[k] = float((o + 2) / (e + 2))  # light smoothing
    return sd, key


def dist(s, sd, key):
    ks = np.arange(-KMAX, KMAX + 1)
    p = npdf(ks, s, sd) * np.array([key[abs(k)] for k in ks])
    return ks, p / p.sum()


def check(g, sd, key):
    """Calibration on held-out games: predicted vs real push and cover rates."""
    pushes, covers = [], []
    for s, r in zip(g.spread_line, g.result):
        ks, p = dist(s, sd, key)
        line = round(s * 2) / 2  # the market line itself
        pushes.append((p[ks == line].sum(), r == line))
        covers.append((p[ks > line].sum(), r > line))
    pp, pr = np.mean([a for a, _ in pushes]), np.mean([b for _, b in pushes])
    # pushes at the key numbers 3 and 7 (|line|), where it matters most
    out = {"games": int(len(g)), "push_pred": round(float(pp), 4), "push_real": round(float(pr), 4)}
    for k in (3, 7):
        sel = [(a, b) for (a, b), s in zip(pushes, g.spread_line) if abs(round(s * 2) / 2) == k]
        if sel:
            out[f"push_at_{k}"] = {"n": len(sel), "pred": round(float(np.mean([a for a, _ in sel])), 3), "real": round(float(np.mean([b for _, b in sel])), 3)}
    # favorites winning straight up, by spread size (vs what the curve says)
    fav = []
    for s, r in zip(g.spread_line, g.result):
        if s == 0:
            continue
        ks, p = dist(abs(s), sd, key)
        fav.append((abs(s), p[ks > 0].sum() + 0.5 * p[ks == 0].sum(), (r > 0) if s > 0 else (r < 0)))
    f = pd.DataFrame(fav, columns=["s", "pred", "won"])
    f["band"] = pd.cut(f.s, [0, 3, 6.5, 10, 30], labels=["0.5-3", "3.5-6.5", "7-10", "10.5+"])
    out["fav_wins"] = [{"band": str(b), "n": int(len(x)), "pred": round(float(x.pred.mean()), 3), "real": round(float(x.won.mean()), 3)}
                       for b, x in f.groupby("band", observed=True)]
    return out


def main():
    g = sources.games()
    g = g[g.season.between(2002, 2025) & g.result.notna() & g.spread_line.notna()]
    tr, te = g[g.season <= 2019], g[g.season >= 2020]
    sd, key = fit(tr)
    held = check(te, sd, key)
    sd_all, key_all = fit(g)
    out = {"sd": round(sd_all, 3), "key": {k: round(v, 3) for k, v in key_all.items()}, "kmax": KMAX,
           "check_2020_2025": held, "fit_games": int(len(g))}
    json.dump(out, open(os.path.join(sources.ROOT, "data", "pickem-params.json"), "w"), indent=1)
    print(json.dumps({"sd": out["sd"], "key3": out["key"][3], "key7": out["key"][7], "key0": out["key"][0], "check": held}, indent=1))


if __name__ == "__main__":
    main()
