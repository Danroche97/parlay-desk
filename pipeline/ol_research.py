"""Offensive line and rushing-yard props, 2016-2026. Writes data/ol-research.json.

Run blocking: adjusted line yards (ALY) per designed run, the Football Outsiders
idea: losses count 120%, the first 4 yards 100%, yards 5-10 half, nothing past 10
(long runs are mostly the back). Also stuff rate (runs for 0 or less).
O-line health: each team's 5 usual linemen (most offensive snaps over its last
4 games); a starter is "out" if he played under half the snaps.

For every RB game from week 4 on with a prop-sized average (30+ rush yds), the
plain guess is his recency-weighted average (half-life 6) from earlier games that
season. We check whether the run-blocking matchup or missing linemen move
actual/plain, in each era (2016-19, 2020-23, 2024-26).
"""
import json
import os

import numpy as np
import pandas as pd

import sources

HL = 6
SEASONS = range(2016, 2027)
OL = ("T", "G", "C", "OT", "OG", "OL")
ERAS = {"2016-19": (2016, 2019), "2020-23": (2020, 2023), "2024-26": (2024, 2026)}


FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def aly(y):
    y = np.asarray(y, dtype=float)
    return np.where(y < 0, 1.2 * y, np.where(y <= 4, y, np.where(y <= 10, 4 + 0.5 * (y - 4), 7.0)))


def run_blocking(pbp):
    r = pbp[(pbp.play_type == "run") & (pbp.qb_scramble.fillna(0) == 0) & pbp.yards_gained.notna()].copy()
    r["aly"] = aly(r.yards_gained)
    r["stuff"] = (r.yards_gained <= 0).astype(float)
    off = r.groupby(["season", "week", "posteam"]).agg(off_aly=("aly", "mean"), off_stuff=("stuff", "mean"), off_n=("aly", "size")).reset_index()
    de = r.groupby(["season", "week", "defteam"]).agg(def_aly=("aly", "mean"), def_stuff=("stuff", "mean")).reset_index()
    return off.rename(columns={"posteam": "team"}), de.rename(columns={"defteam": "team"})


def prior(df, team, week, col, hl=10):
    x = df[(df.team == team) & (df.week < week)]
    if len(x) < 3:
        return np.nan
    w = 0.5 ** ((x.week.max() - x.week.values) / hl)
    return float((x[col].values * w).sum() / w.sum())


def ol_status(snaps):
    """Per team-game: usual OL starters (by snaps over the last 4 games) who played < 50%."""
    s = snaps[snaps.position.isin(OL) & (snaps.offense_snaps > 0)]
    out = {}
    for team, t in s.groupby("team"):
        weeks = sorted(t.week.unique())
        for w in weeks:
            prev = t[(t.week < w) & (t.week >= w - 5)]
            if prev.week.nunique() < 2:
                continue
            usual = prev.groupby("pfr_player_id").offense_snaps.sum().nlargest(5).index
            now = t[t.week == w].set_index("pfr_player_id").offense_pct
            missing = [p for p in usual if now.get(p, 0) < 0.5]
            gid = t[t.week == w].game_id.iloc[0]
            out[(gid, team)] = len(missing)
    return out


def rows():
    games = sources.games()
    out = []
    for season in SEASONS:
        pbp, pw, sn = sources.pbp(season), sources.player_weeks(season), sources.snaps(season)
        if pbp is None or pw is None or sn is None:
            continue
        pbp = pbp.assign(posteam=pbp.posteam.replace(FIX), defteam=pbp.defteam.replace(FIX))
        sn = sn.assign(team=sn.team.replace(FIX))
        off, de = run_blocking(pbp)
        lg_aly, lg_stuff = off.off_aly.mean(), off.off_stuff.mean()
        ols = ol_status(sn)
        pw = pw[(pw.season_type == "REG") & (pw.position == "RB")]
        pw = pw.assign(team=pw.team.replace(FIX), opponent_team=pw.opponent_team.replace(FIX))
        for pid, g in pw.sort_values("week").groupby("player_id"):
            g = g.reset_index(drop=True)
            for i in range(3, len(g)):
                r = g.iloc[i]
                if r.week < 4:
                    continue
                h = g.iloc[:i]
                wt = 0.5 ** ((len(h) - 1 - np.arange(len(h))) / HL)
                plain = float((h.rushing_yards.fillna(0).values * wt).sum() / wt.sum())
                if plain < 30:
                    continue
                t, o = r.team, r.opponent_team
                out_now = ols.get((r.game_id, t))
                past = [ols.get((gid, t)) for gid in h.game_id]
                past_w = [(x, ww) for x, ww in zip(past, wt) if x is not None]
                out_before = sum(x * ww for x, ww in past_w) / sum(ww for _, ww in past_w) if past_w else np.nan
                out.append({
                    "season": season, "week": int(r.week), "pid": pid, "team": t, "opp": o,
                    "plain": plain, "actual": float(r.rushing_yards or 0) if pd.notna(r.rushing_yards) else 0.0,
                    "off_aly": prior(off, t, r.week, "off_aly") - lg_aly, "def_aly": prior(de, o, r.week, "def_aly") - lg_aly,
                    "off_stuff": prior(off, t, r.week, "off_stuff") - lg_stuff, "def_stuff": prior(de, o, r.week, "def_stuff") - lg_stuff,
                    "ol_out": out_now, "ol_out_before": out_before,
                })
        print(season, len(out))
    return pd.DataFrame(out)


def group(e, mask, med):
    g = e[mask]
    if len(g) < 30:
        return {"n": int(len(g))}
    ratio = g.actual / g.plain
    return {"n": int(len(g)), "rel": round(float(ratio.median() / med), 3), "over": round(float((g.actual > g.plain * med).mean()), 3)}


def main():
    path = os.path.join(sources.CACHE, "ol_rows.parquet")
    df = pd.read_parquet(path) if os.path.exists(path) and os.environ.get("REBUILD") != "1" else rows()
    df.to_parquet(path)
    df["matchup"] = df.def_aly - (-df.off_aly)  # + = defense allows more than this line usually gets... see below
    df["matchup"] = df.off_aly + df.def_aly  # good line + soft run defense = high
    df["ol_change"] = df.ol_out - df.ol_out_before
    res = {}
    for era, (a, b) in list(ERAS.items()) + [("all", (2016, 2026))]:
        e = df[df.season.between(a, b)].dropna(subset=["off_aly", "def_aly"])
        med = float((e.actual / e.plain).median())
        R = {}
        for name, col in (("line (offense ALY)", "off_aly"), ("run defense (ALY allowed)", "def_aly"), ("matchup (both)", "matchup"),
                          ("line stuff rate", "off_stuff"), ("defense stuff rate", "def_stuff")):
            lo, hi = e[col].quantile([0.2, 0.8])
            R[name] = {"bottom20": group(e, e[col] <= lo, med), "top20": group(e, e[col] >= hi, med)}
        oo = e.dropna(subset=["ol_out", "ol_out_before"])
        R["ol_out"] = {k: group(oo, m, med) for k, m in (("0 out", oo.ol_out == 0), ("1 out", oo.ol_out == 1), ("2+ out", oo.ol_out >= 2))}
        R["ol_change"] = {k: group(oo, m, med) for k, m in (("healthier than usual", oo.ol_change <= -0.75), ("same", oo.ol_change.abs() < 0.75),
                                                           ("1 more out than usual", (oo.ol_change >= 0.75) & (oo.ol_change < 1.75)),
                                                           ("2+ more out", oo.ol_change >= 1.75))}
        res[era] = R
    json.dump(res, open(os.path.join(sources.ROOT, "data", "ol-research.json"), "w"), indent=1)
    for era, R in res.items():
        print("\n==", era)
        for k, v in R.items():
            print(f"  {k:28}", "  ".join(f"{kk}: {vv}" for kk, vv in v.items()))


if __name__ == "__main__":
    main()
