"""Test ideas before they go into the model, and write the results to
data/research.json for the app's "What we tested" page.

Each test asks one question: does this predict the next game better, or does it
hold up from one season (or half-season) to the next? Ideas that fail stay out of
the numbers, and the app says so.

  python3 pipeline/research.py      # a few minutes
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest  # noqa: E402
import sources  # noqa: E402
from model import CONFIG  # noqa: E402

ROOT = sources.ROOT
r3 = lambda x: None if x is None or pd.isna(x) else round(float(x), 3)


def mae(bt):
    bt = bt.dropna(subset=["total_line", "spread_line"])
    return dict(margin=r3(np.abs(bt.margin - bt.proj_margin).mean()), total=r3(np.abs(bt.total - bt.proj_total).mean()),
                margin_line=r3(np.abs(bt.margin - bt.spread_line).mean()), total_line=r3(np.abs(bt.total - bt.total_line).mean()))


def team_tests(data):
    old = dict(use_qb=False, use_rest=False, half_life=8, ridge=3, ridge_qb=3, epa_share=0.6)
    variants = [
        ("Original model", old),
        ("+ a rating for each QB", {**old, "use_qb": True}),
        ("+ rest and travel", {**old, "use_rest": True}),
        ("Current model (QB ratings, tuned)", {}),
        ("Current model + rest and travel", {"use_rest": True}),
    ]
    out = [{"name": n, **mae(backtest.run(cfg=c, data=data))} for n, c in variants]
    rec = [{"half_life": hl, **mae(backtest.run(cfg={"half_life": hl}, data=data))} for hl in (3, 5, 10, 20)]
    return out, rec


def _norm(s):
    return (s.str.lower().str.replace(r"[^a-z ]", "", regex=True)
            .str.replace(r"\b(jr|sr|ii|iii|iv|v)\b", "", regex=True).str.strip())


def player_tests():
    pw = pd.concat([sources.player_weeks(s) for s in (2025, 2026)])
    sn = pd.concat([sources.snaps(s) for s in (2025, 2026)])
    pw = pw.assign(k=_norm(pw.player_display_name))
    sn = sn.assign(k=_norm(sn.player))
    pw = pw.merge(sn[["game_id", "team", "k", "offense_pct"]], on=["game_id", "team", "k"], how="left")
    pw = pw[pw.position.isin(["WR", "TE", "RB"]) & pw.offense_pct.notna()].sort_values(["player_id", "season", "week"])
    stats = ("receiving_yards", "receptions", "rushing_yards")
    hls = (1.5, 3, 6, 999)
    err = {(s, h): [] for s in stats for h in hls}
    snap = {s: {"avg": [], "with_snaps": []} for s in stats}
    for _, g in pw.groupby("player_id"):
        sh = g.offense_pct.values
        for s in stats:
            v = g[s].fillna(0).values
            for i in range(4, len(v)):
                for h in hls:
                    w = 0.5 ** ((i - 1 - np.arange(i)) / h)
                    p = (v[:i] * w).sum() / w.sum()
                    err[(s, h)].append(abs(v[i] - p))
                    if h == 6:
                        rate = (v[:i] * w).sum() / max(1e-6, (sh[:i] * w).sum())
                        snap[s]["avg"].append(abs(v[i] - p))
                        snap[s]["with_snaps"].append(abs(v[i] - (p + rate * sh[i - 2:i].mean()) / 2))
    recency = [{"stat": s, **{("season" if h == 999 else f"hl_{h}"): r3(np.mean(err[(s, h)])) for h in hls}} for s in stats]
    snaps = [{"stat": s, "avg": r3(np.mean(snap[s]["avg"])), "with_snaps": r3(np.mean(snap[s]["with_snaps"]))} for s in stats]
    return recency, snaps


def _gap(p, key, flag, minn):
    g = p.groupby([key, flag]).epa.agg(["size", "mean"]).unstack()
    g = g[(g["size"][True] >= minn) & (g["size"][False] >= minn)]
    return g["mean"][True] - g["mean"][False]


def _pair_corr(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return r3(j.a.corr(j.b)), len(j)


def coverage_tests():
    res = []
    cov = {}
    for s in (2024, 2025):
        pa = sources.participation(s)
        p = sources.pbp(s)
        p = p[(p.qb_dropback == 1) & p.epa.notna()]
        p = p.merge(pa[["nflverse_game_id", "play_id", "defense_man_zone_type", "was_pressure"]],
                    left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "play_id"])
        p = p[p.defense_man_zone_type.isin(["MAN_COVERAGE", "ZONE_COVERAGE"])]
        p["man"] = p.defense_man_zone_type == "MAN_COVERAGE"
        cov[s] = p
    c, n = _pair_corr(_gap(cov[2024], "receiver_player_id", "man", 15), _gap(cov[2025], "receiver_player_id", "man", 15))
    res.append({"name": "A receiver's man-vs-zone split (EPA per target)", "test": "2024 vs 2025", "corr": c, "n": n, "verdict": "noise"})
    c, n = _pair_corr(_gap(cov[2024], "passer_player_id", "man", 60), _gap(cov[2025], "passer_player_id", "man", 60))
    res.append({"name": "A QB's man-vs-zone split", "test": "2024 vs 2025", "corr": c, "n": n, "verdict": "noise"})
    c, n = _pair_corr(cov[2024].groupby("defteam").man.mean(), cov[2025].groupby("defteam").man.mean())
    res.append({"name": "How often a defense plays man", "test": "2024 vs 2025", "corr": c, "n": n, "verdict": "real"})
    p = cov[2025]
    c, n = _pair_corr(p[p.week <= 9].groupby("defteam").was_pressure.mean(), p[p.week > 9].groupby("defteam").was_pressure.mean())
    res.append({"name": "A defense's pressure rate", "test": "2025 first half vs second half", "corr": c, "n": n, "verdict": "real"})

    def blitz(s):
        f = sources.ftn(s)
        p = sources.pbp(s)
        p = p[(p.qb_dropback == 1) & p.epa.notna()]
        p = p.merge(f[["nflverse_game_id", "nflverse_play_id", "n_blitzers"]],
                    left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"])
        p = p[p.n_blitzers.notna()]
        p["blitz"] = p.n_blitzers >= 1
        return p
    b25, b26 = blitz(2025), blitz(2026)
    c, n = _pair_corr(_gap(b25, "passer_player_id", "blitz", 40), _gap(b26, "passer_player_id", "blitz", 40))
    res.append({"name": "A QB being worse (or better) when blitzed", "test": "2025 vs 2026", "corr": c, "n": n, "verdict": "noise"})
    c, n = _pair_corr(_gap(b25[b25.week <= 9], "passer_player_id", "blitz", 25), _gap(b25[b25.week > 9], "passer_player_id", "blitz", 25))
    res.append({"name": "A QB being worse (or better) when blitzed", "test": "2025 first half vs second half", "corr": c, "n": n, "verdict": "noise"})
    c, n = _pair_corr(b25.groupby("defteam").blitz.mean(), b26.groupby("defteam").blitz.mean())
    res.append({"name": "How often a defense blitzes", "test": "2025 vs 2026", "corr": c, "n": n, "verdict": "real"})
    big = b25.groupby("passer_player_id").filter(lambda g: len(g) > 200)
    big26 = b26.groupby("passer_player_id").filter(lambda g: len(g) > 200)
    c, n = _pair_corr(big.groupby("passer_player_id").epa.mean(), big26.groupby("passer_player_id").epa.mean())
    res.append({"name": "A QB's overall EPA per dropback (for comparison)", "test": "2025 vs 2026", "corr": c, "n": n, "verdict": "real"})
    for r in res:  # let the data, not the label above, have the last word
        r["verdict"] = "real" if (r["corr"] or 0) >= 0.3 else "weak" if (r["corr"] or 0) >= 0.15 else "noise"
    return res


def luck_tests(data):
    """1) Does taking turnover/field-goal luck out make the model more accurate?
    2) Does the market misprice lucky teams? (fumble + FG luck, comparable back to 2015)"""
    from model import _luck, TURNOVER_PTS
    model_rows = [{"name": "No luck adjustment", **mae(backtest.run(cfg={"luck": 0.0}, data=data))},
                  {"name": "Half the luck taken out", **mae(backtest.run(cfg={"luck": 0.5}, data=data))},
                  {"name": "All the luck taken out", **mae(backtest.run(cfg={"luck": 1.0}, data=data))}]
    games = sources.games()
    rows = []
    for season in range(2015, 2027):
        p = sources.pbp(season)
        if p is None:
            continue
        p = p.copy()
        p["is_interception_worthy"] = np.nan
        L = _luck(p)
        L["lp"] = TURNOVER_PTS * L.fum_luck + 3 * L.fg_luck
        gm = games[games.season == season][["game_id", "week", "home_team", "away_team"]]
        L = L.merge(gm, on="game_id")
        L["opp"] = np.where(L.posteam == L.home_team, L.away_team, L.home_team)
        o = L[["game_id", "posteam", "lp"]].rename(columns={"posteam": "opp", "lp": "olp"})
        L = L.merge(o, on=["game_id", "opp"])
        L["net"] = L.lp - L.olp
        g = games[(games.season == season) & (games.game_type == "REG") & games.result.notna() & games.spread_line.notna()]
        for x in g.itertuples():
            if x.week < 5 or x.result == x.spread_line:
                continue
            pr = L[L.week < x.week]
            lh, la = pr[pr.posteam == x.home_team].net.mean(), pr[pr.posteam == x.away_team].net.mean()
            if np.isnan(lh) or np.isnan(la) or abs(lh - la) < 2:
                continue
            rows.append((season, (x.result > x.spread_line) == (lh > la)))
    d = pd.DataFrame(rows, columns=["season", "luckier_covers"])
    eras = [("2015-19", d[d.season < 2020]), ("2020-23", d[(d.season >= 2020) & (d.season < 2024)]),
            ("2024+", d[d.season >= 2024]), ("All", d)]
    cover = [{"era": n, "rate": r3(x.luckier_covers.mean()), "n": int(len(x))} for n, x in eras]
    return {"model": model_rows, "cover": cover}


def main():
    data = backtest.load()
    team, team_recency = team_tests(data)
    recency, snaps = player_tests()
    stability = coverage_tests()
    luck = luck_tests(data)
    out = dict(run=str(date.today()), config=CONFIG, team=team, team_recency=team_recency,
               player_recency=recency, snaps=snaps, stability=stability, luck=luck)
    with open(os.path.join(ROOT, "data", "research.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
