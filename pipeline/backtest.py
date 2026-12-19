"""Replay past weeks with only the data known before each week, and grade the model
against the closing lines and the actual scores.

Writes data/model-params.json (spreads of the errors, weather effect, how much to
trust the model vs the market) and data/track-record.json (what the app shows).

  python3 pipeline/backtest.py
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources  # noqa: E402
from model import Ratings, team_games, no_vig, norm_cdf, implied  # noqa: E402

ROOT = sources.ROOT
MAX_ODDS = -150  # the group's rule: -150 or better


def eligible(odds):
    return odds is not None and not pd.isna(odds) and float(odds) >= MAX_ODDS


def wind_adj(wind, temp, roof, coef):
    if roof not in ("outdoors", "open", "outdoor"):
        return 0.0
    adj = 0.0
    if wind is not None and not pd.isna(wind):
        adj += coef["wind"] * max(0.0, float(wind) - coef["wind_free"])
    if temp is not None and not pd.isna(temp) and float(temp) < 25:
        adj += coef["cold"]
    return adj


def load():
    games = sources.games()
    frames = [sources.pbp_with_ftn(s) for s in range(2024, 2027)]
    tg = team_games(pd.concat([f for f in frames if f is not None]), games)
    return games, tg


def run(seasons=(2025, 2026), first_week=3, cfg=None, data=None):
    games, tg = data or load()
    starters = {(r.game_id, r.team): r.qb for r in tg.itertuples()}
    rows = []
    for season in seasons:
        done = games[(games.season == season) & (games.game_type == "REG") & games.home_score.notna()]
        for week in sorted(done.week.unique()):
            if week < first_week:
                continue
            r = Ratings(tg, season, week, cfg)
            for g in done[done.week == week].itertuples():
                # the starters are known before kickoff, so using them is fair
                pr = r.project(g.home_team, g.away_team, neutral=(g.location == "Neutral"),
                               home_qb=starters.get((g.game_id, g.home_team)),
                               away_qb=starters.get((g.game_id, g.away_team)),
                               home_rest=g.home_rest, away_rest=g.away_rest)
                rows.append(dict(season=season, week=int(week), game_id=g.game_id, weekday=g.weekday,
                                 home=g.home_team, away=g.away_team,
                                 proj_total=pr["total"], proj_margin=pr["margin"],
                                 total=g.home_score + g.away_score, margin=g.home_score - g.away_score,
                                 total_line=g.total_line, spread_line=g.spread_line,
                                 over_odds=g.over_odds, under_odds=g.under_odds,
                                 home_ml=g.home_moneyline, away_ml=g.away_moneyline,
                                 home_spread_odds=g.home_spread_odds, away_spread_odds=g.away_spread_odds,
                                 roof=g.roof, wind=g.wind, temp=g.temp))
    return pd.DataFrame(rows)


def fit_params(bt):
    bt = bt.dropna(subset=["total_line", "spread_line"]).copy()
    # weather: how far actual totals fell below the model in wind and cold
    out = bt[bt.roof.isin(["outdoors", "open"])].copy()
    resid = out.total - out.proj_total
    best = None
    for free in (8, 10, 12):
        X = np.vstack([np.ones(len(out)), np.maximum(0, out.wind.fillna(0) - free),
                       (out.temp.fillna(60) < 25).astype(float)]).T
        b, res, *_ = np.linalg.lstsq(X, resid.values, rcond=None)
        sse = float(((X @ b - resid.values) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, free, b)
    _, free, b = best
    # keep the effect conservative and in the expected direction
    coef = {"wind_free": free, "wind": float(np.clip(b[1], -0.5, 0.0)), "cold": float(np.clip(b[2], -3.0, 0.0))}
    bt["proj_total"] = bt.proj_total + [wind_adj(w, t, rf, coef) for w, t, rf in zip(bt.wind, bt.temp, bt.roof)]
    # recentre: the model's league-wide scoring level drifts; the market's doesn't
    sd_total = float(np.std(bt.total - bt.proj_total))
    sd_margin = float(np.std(bt.margin - bt.proj_margin))
    return coef, sd_total, sd_margin, bt


def market_probs(r):
    """No-vig market probabilities for: home cover, over, home win."""
    hc = no_vig(r.home_spread_odds, r.away_spread_odds)[0] if not pd.isna(r.home_spread_odds) else 0.5
    ov = no_vig(r.over_odds, r.under_odds)[0] if not pd.isna(r.over_odds) else 0.5
    hw = no_vig(r.home_ml, r.away_ml)[0] if not pd.isna(r.home_ml) else None
    return hc, ov, hw


def weight(w, kind):
    """The model's share of a bet's chance: one number, or one per kind of bet."""
    if isinstance(w, dict):
        return w.get("spread" if kind == "moneyline" else kind, 0.1)
    return w


def legs_for(r, sd_total, sd_margin, w):
    """Every bet on a past game with its blended probability and whether it hit."""
    hc_m, ov_m, hw_m = market_probs(r)
    # nflverse spread_line = expected home margin, so home's spread is -spread_line
    p_hc = norm_cdf((r.proj_margin - r.spread_line) / sd_margin)
    p_hw = norm_cdf(r.proj_margin / sd_margin)
    p_ov = 1 - norm_cdf((r.total_line - r.proj_total) / sd_total)
    out = []
    def add(kind, label, odds, p_mod, p_mkt, result):
        if p_mkt is None or pd.isna(odds):
            return
        if result is None:  # push
            return
        out.append(dict(kind=kind, label=label, odds=float(odds), p_model=p_mod, p_market=p_mkt,
                        p=(1 - weight(w, kind)) * p_mkt + weight(w, kind) * p_mod, hit=bool(result)))
    m, t = r.margin, r.total
    hc = None if m - r.spread_line == 0 else (m - r.spread_line > 0)
    ov = None if t == r.total_line else (t > r.total_line)
    hs = -r.spread_line
    add("spread", f"{r.home} {hs:+g}", r.home_spread_odds, p_hc, hc_m, hc)
    add("spread", f"{r.away} {-hs:+g}", r.away_spread_odds, 1 - p_hc, 1 - hc_m, None if hc is None else not hc)
    add("total", f"Over {r.total_line:g}", r.over_odds, p_ov, ov_m, ov)
    add("total", f"Under {r.total_line:g}", r.under_odds, 1 - p_ov, 1 - ov_m, None if ov is None else not ov)
    if hw_m is not None and m != 0:
        add("moneyline", f"{r.home} ML", r.home_ml, p_hw, hw_m, m > 0)
        add("moneyline", f"{r.away} ML", r.away_ml, 1 - p_hw, 1 - hw_m, m < 0)
    return out


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def evaluate(bt, sd_total, sd_margin):
    # How much should the model move the market's number? For totals and for
    # spreads separately, pick the weight with the best log loss (moneylines follow
    # spreads, since both come from the projected margin).
    by = {"total": [], "spread": []}
    for r in bt.itertuples():
        for leg in legs_for(r, sd_total, sd_margin, 0):
            if leg["kind"] in by:
                by[leg["kind"]].append((leg["p_model"], leg["p_market"], leg["hit"]))
    grid = np.round(np.arange(0, 1.01, 0.05), 2)
    w, w_raw, ll = {}, {}, {}
    for kind, rows in by.items():
        a = np.array(rows, dtype=float)
        losses = {float(x): logloss((1 - x) * a[:, 1] + x * a[:, 0], a[:, 2]) for x in grid}
        w_raw[kind] = min(losses, key=losses.get)
        w[kind] = float(np.clip(w_raw[kind], 0.05, 0.5))  # a small voice at least, never a shout
        ll[kind] = {"market": losses[0.0], "blend": losses[min(grid, key=lambda g: abs(g - w[kind]))]}

    # Picks where model and line disagree by a lot
    def disagree(col_p, col_l, actual, thresh):
        d = bt[col_p] - bt[col_l] if col_l == "total_line" else bt[col_p] - bt[col_l]
        sel = bt[np.abs(d) >= thresh]
        wins = ((np.sign(d[sel.index]) * np.sign(sel[actual] - sel[col_l])) > 0).sum()
        pushes = (sel[actual] == sel[col_l]).sum()
        return int(wins), int(len(sel) - pushes)

    tot = {th: disagree("proj_total", "total_line", "total", th) for th in (2, 3, 4, 5)}
    spr = {th: disagree("proj_margin", "spread_line", "margin", th) for th in (2, 3, 4, 5)}

    # The weekly game: one leg from a Saturday/Sunday/Monday game, -150 or better
    # (Saturday games only happen late in the season, and then they're in the parlay).
    weekly = []
    for (season, week), grp in bt.groupby(["season", "week"]):
        legs = []
        for r in grp.itertuples():
            if r.weekday not in ("Saturday", "Sunday", "Monday"):
                continue
            for leg in legs_for(r, sd_total, sd_margin, w):
                if eligible(leg["odds"]):
                    leg["game"] = f"{r.away} @ {r.home}"
                    legs.append(leg)
        if not legs:
            continue
        top = max(legs, key=lambda x: x["p"])
        fav = max(legs, key=lambda x: x["p_market"])  # what you'd pick from the odds alone
        weekly.append(dict(season=int(season), week=int(week), pick=f'{top["game"]}: {top["label"]} ({top["odds"]:+.0f})',
                           p=round(top["p"], 3), hit=top["hit"], market_pick_hit=fav["hit"]))
    return dict(
        blend_weights=w, blend_weights_raw=w_raw, logloss=ll,
        total_mae_model=float(np.abs(bt.total - bt.proj_total).mean()),
        total_mae_line=float(np.abs(bt.total - bt.total_line).mean()),
        margin_mae_model=float(np.abs(bt.margin - bt.proj_margin).mean()),
        margin_mae_line=float(np.abs(bt.margin - bt.spread_line).mean()),
        totals_when_disagree={str(k): v for k, v in tot.items()},
        spreads_when_disagree={str(k): v for k, v in spr.items()},
        weekly=weekly,
    )


def main():
    bt = run()
    coef, sd_total, sd_margin, bt = fit_params(bt)
    ev = evaluate(bt, sd_total, sd_margin)
    params = dict(sd_total=round(sd_total, 2), sd_margin=round(sd_margin, 2), weather=coef,
                  blend_weights=ev["blend_weights"], fitted=str(date.today()), games=len(bt))
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "model-params.json"), "w") as f:
        json.dump(params, f, indent=1)
    wk = ev["weekly"]
    rec = dict(params=params, **{k: v for k, v in ev.items() if k != "weekly"},
               weekly=wk,
               weekly_hits=sum(x["hit"] for x in wk), weekly_n=len(wk),
               market_pick_hits=sum(x["market_pick_hit"] for x in wk))
    with open(os.path.join(ROOT, "data", "track-record.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in rec.items() if k != "weekly"}, indent=1, default=float))


if __name__ == "__main__":
    main()
