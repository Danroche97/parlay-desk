"""Strength of schedule for the prop model's defense inputs. Writes data/sos-research.json.

Raw: a defense's average allowed (recent games weigh more).
Adjusted: each game is judged against what that offense usually does, and the
offenses are judged against the defenses they faced, alternating a few times
(the same idea as the game model's opponent-adjusted ratings, done simply).

Inputs tested, raw vs adjusted:
  opp_pos       yards/catches allowed to the player's position (a ratio)
  opp_pass_epa  EPA per dropback allowed
  opp_hit_rate  QB hit/sack rate
  opp_run_aly   line yards per run allowed
  own_line_aly  his line's line yards per run (adjusted for the run defenses it faced)
Each is swapped into the prop model and scored as before: fit 2024 -> test 2025,
fit 2024-25 -> test 2026. Run blocking also gets the 2016-2026 test from ol_research.
"""
import json
import os

import numpy as np
import pandas as pd

import sources
import ol_research as OL
import prop_research as PR

HL_DEF = 10
PASSES = 3


def weighted(vals, weeks, w, hl):
    m = weeks < w
    if m.sum() < 3:
        return np.nan
    wt = 0.5 ** ((weeks[m].max() - weeks[m]) / hl)
    return float((vals[m] * wt).sum() / wt.sum())


def adjust_additive(g, w, hl=HL_DEF):
    """g: game rows with off, de, week, v (value from the defense's view, e.g. EPA allowed).
    Returns (raw_def, adj_def, raw_off, adj_off) as dicts of deviations from league, using games before week w."""
    x = g[g.week < w]
    if x.week.nunique() < 3:
        return None
    lg = x.v.mean()
    wt = 0.5 ** ((x.week.max() - x.week) / hl)
    x = x.assign(wt=wt)
    wmean = lambda df, col: (df[col] * df.wt).groupby(df.key).sum() / df.wt.groupby(df.key).sum()
    raw_def = wmean(x.assign(key=x.de, r=x.v - lg), "r")
    raw_off = wmean(x.assign(key=x.off, r=x.v - lg), "r")
    d, o = raw_def.copy(), raw_off.copy()
    for _ in range(PASSES):
        d = wmean(x.assign(key=x.de, r=x.v - lg - x.off.map(o).fillna(0)), "r")
        o = wmean(x.assign(key=x.off, r=x.v - lg - x.de.map(d).fillna(0)), "r")
    return raw_def.to_dict(), d.to_dict(), raw_off.to_dict(), o.to_dict()


def adjust_ratio(g, w):
    """Position yards allowed: g has off, de, week, v. Ratio factors (1 = average), plain season means as in the app."""
    x = g[g.week < w]
    if x.week.nunique() < 3:
        return None
    lg = x.v.mean()
    raw = (x.groupby("de").v.mean() / lg)
    d = raw.copy()
    o = x.groupby("off").v.mean() / lg
    for _ in range(PASSES):
        d = (x.v / (lg * x.off.map(o).fillna(1))).groupby(x.de).mean()
        o = (x.v / (lg * x.de.map(d).fillna(1))).groupby(x.off).mean()
    return raw.to_dict(), d.to_dict()


def team_games(pbp):
    p = pbp[pbp.play_type.isin(["pass", "run"])].copy()
    p["db"] = p.qb_dropback.fillna(0)
    p["carry"] = ((p.rush == 1) & (p.qb_scramble.fillna(0) == 0)).astype(int)
    key = ["week", "game_id", "posteam", "defteam"]
    pa = p[p.db == 1].groupby(key).epa.mean().rename("pass_epa")
    hit = p[p.db == 1].assign(h=lambda z: (z.qb_hit.fillna(0) + z.sack.fillna(0)) > 0).groupby(key).h.mean().rename("hit")
    ru = p[(p.play_type == "run") & (p.carry == 1) & p.yards_gained.notna()]
    al = ru.assign(a=OL.aly(ru.yards_gained)).groupby(key).a.mean().rename("aly")
    return pd.concat([pa, hit, al], axis=1).reset_index().rename(columns={"posteam": "off", "defteam": "de"})


def opponents(season):
    g = sources.games()
    g = g[(g.season == season) & (g.game_type == "REG")]
    return {**{(t, w): o for t, w, o in zip(g.home_team, g.week, g.away_team)},
            **{(t, w): o for t, w, o in zip(g.away_team, g.week, g.home_team)}}


def build():
    rows = pd.read_parquet(os.path.join(sources.CACHE, "prop_rows.parquet"))
    out = []
    for season in (2024, 2025, 2026):
        r = rows[rows.season == season].copy()
        opp = opponents(season)
        r["opp"] = [opp.get((t, w)) for t, w in zip(r.team, r.week)]
        tg = team_games(sources.pbp(season))
        pw = sources.player_weeks(season)
        pw = pw[pw.season_type == "REG"]
        for w in sorted(r.week.unique()):
            rw = r[r.week == w].copy()
            feats = {}
            for col, name in (("pass_epa", "opp_pass_epa"), ("hit", "opp_hit_rate"), ("aly", "opp_run_aly")):
                a = adjust_additive(tg.rename(columns={col: "v"})[["week", "off", "de", "v"]].dropna(), w)
                if a is None:
                    continue
                raw_d, adj_d, raw_o, adj_o = a
                rw[name + "_raw2"] = rw.opp.map(raw_d)
                rw[name + "_adj"] = rw.opp.map(adj_d)
                if col == "aly":
                    rw["own_line_aly_raw2"] = rw.team.map(raw_o)
                    rw["own_line_aly_adj"] = rw.team.map(adj_o)
            for stat in ("receiving_yards", "receptions", "rushing_yards", "passing_yards"):
                for pos in PR.STATS[stat]:
                    m = (rw.stat == stat) & (rw.pos == pos)
                    if not m.any():
                        continue
                    a = pw[pw.position == pos].groupby(["week", "team", "opponent_team"])[stat].sum().reset_index()
                    a = a.rename(columns={"team": "off", "opponent_team": "de", stat: "v"})
                    res = adjust_ratio(a, w)
                    if res is None:
                        continue
                    raw, adj = res
                    rw.loc[m, "opp_pos_raw2"] = rw.loc[m, "opp"].map(raw).values
                    rw.loc[m, "opp_pos_adj"] = rw.loc[m, "opp"].map(adj).values
            out.append(rw)
        print(season, "done")
    return pd.concat(out)


def run_model(df, stat, feats):
    d = df[df.stat == stat].replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    res = {}
    for f, (tr, te) in {"A": ((2024,), 2025), "B": ((2024, 2025), 2026)}.items():
        x = PR._score(d[d.season.isin(tr)], d[d.season == te], feats)
        res[f] = {"gain_pct": x["gain_pct"], "lean_hit": x["lean_hit"], "n": x["n"]}
    return res


def main():
    path = os.path.join(sources.CACHE, "sos_rows.parquet")
    df = pd.read_parquet(path) if os.path.exists(path) and os.environ.get("REBUILD") != "1" else build()
    df.to_parquet(path)
    df = df[df.apply(lambda r: r.plain >= PR.PROP_FLOOR[r.stat], axis=1)].copy()
    # opp_pos in the model is (factor - 1); keep the same form
    for v in ("raw2", "adj"):
        df[f"opp_pos_{v}"] = df[f"opp_pos_{v}"] + 0  # factor; _x subtracts 1 only for the name "opp_pos"
    res = {"single": [], "model": []}
    swaps = {"opp_pos": "opp_pos", "opp_pass_epa": "opp_pass_epa", "opp_hit_rate": "opp_hit_rate",
             "opp_run_aly": "opp_run_aly", "own_line_aly": "own_line_aly"}
    for stat in PR.STATS:
        for base in swaps:
            for v in ("raw2", "adj"):
                col = f"{base}_{v}"
                if col not in df:
                    continue
                d = df.copy()
                d["tmp"] = d[col] - 1 if base == "opp_pos" else d[col]
                r = run_model(d, stat, ["tmp"])
                res["single"].append({"stat": stat, "input": base, "version": v, **r})
        # the app's model for this stat, with its defense inputs raw vs adjusted
        feats = PR.CHOSEN[stat]
        for v in ("raw2", "adj"):
            d = df.copy()
            fs = []
            for f in feats:
                if f in swaps and f"{f}_{v}" in d:
                    d[f"{f}__{v}"] = d[f"{f}_{v}"] - 1 if f == "opp_pos" else d[f"{f}_{v}"]
                    fs.append(f"{f}__{v}")
                else:
                    fs.append(f)
            # _x() treats names literally; opp_pos is handled above, volume needs its own name
            res["model"].append({"stat": stat, "version": v, "features": fs, **run_model(d, stat, fs)})

    # long history for run blocking: 2016-2026 RB rows from ol_research, raw vs adjusted
    ol = pd.read_parquet(os.path.join(sources.CACHE, "ol_rows.parquet"))
    hist = []
    for season in sorted(ol.season.unique()):
        pbp = sources.pbp(int(season))
        pbp = pbp.assign(posteam=pbp.posteam.replace(OL.FIX), defteam=pbp.defteam.replace(OL.FIX))
        tg = team_games(pbp)[["week", "off", "de", "aly"]].rename(columns={"aly": "v"}).dropna()
        o = ol[ol.season == season].copy()
        for w in sorted(o.week.unique()):
            a = adjust_additive(tg, w)
            if a is None:
                continue
            raw_d, adj_d, raw_o, adj_o = a
            m = o.week == w
            o.loc[m, "def_raw"] = o.loc[m, "opp"].map(raw_d)
            o.loc[m, "def_adj"] = o.loc[m, "opp"].map(adj_d)
            o.loc[m, "off_raw"] = o.loc[m, "team"].map(raw_o)
            o.loc[m, "off_adj"] = o.loc[m, "team"].map(adj_o)
        hist.append(o)
    h = pd.concat(hist).dropna(subset=["def_raw", "def_adj", "off_raw", "off_adj"])
    long = []
    for v in ("raw", "adj"):
        fs = [f"def_{v}", f"off_{v}"]
        for name, (tr, te) in {"16-19 to 20-23": ((2016, 2019), (2020, 2023)), "16-23 to 24-26": ((2016, 2023), (2024, 2026))}.items():
            x = PR._score(h[h.season.between(*tr)], h[h.season.between(*te)], fs)
            long.append({"version": v, "fold": name, "gain_pct": x["gain_pct"], "lean_hit": x["lean_hit"], "n": x["n"]})
    res["run_blocking_2016_2026"] = long
    json.dump(res, open(os.path.join(sources.ROOT, "data", "sos-research.json"), "w"), indent=1)
    for k in ("single", "model"):
        print("==", k)
        for x in res[k]:
            print(f"  {x['stat']:16} {x.get('input', ''):14} {x['version']:5} A {x['A']['gain_pct']:+.2f}% lean {x['A']['lean_hit']:.3f} | B {x['B']['gain_pct']:+.2f}% lean {x['B']['lean_hit']:.3f}")
    print("== run blocking 2016-2026")
    for x in long:
        print(" ", x)


if __name__ == "__main__":
    main()
