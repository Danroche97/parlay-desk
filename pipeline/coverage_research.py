"""Man vs zone for WR and TE props. Writes data/coverage-research.json.

nflverse's participation data (2024 and 2025 only) labels each dropback man or
zone and lists who was on the field. A WR/TE on the field on a dropback is
counted as running a route. For each player and coverage type we get targets,
catches and yards per route.

Questions:
 1. As a group, do WRs or TEs do better against man or zone?
 2. Does a player's own man/zone split carry over (2024 split -> 2025 split)?
 3. Does mixing his split with the opponent's man rate improve his projection?
    Fit on 2024 games, scored on 2025 (the only test possible).
"""
import json
import os

import numpy as np
import pandas as pd

import sources
import prop_research as PR

SHRINK = 150  # routes of league-average split added to each player's split


def plays(season):
    part = sources.participation(season)
    pbp = sources.pbp(season)
    db = pbp[(pbp.qb_dropback == 1) & (pbp.season_type == "REG")][
        ["game_id", "play_id", "week", "posteam", "defteam", "receiver_player_id", "yards_gained", "complete_pass", "pass"]]
    p = part.rename(columns={"nflverse_game_id": "game_id"})[["game_id", "play_id", "offense_players", "defense_man_zone_type"]]
    m = db.merge(p, on=["game_id", "play_id"])
    m["cov"] = m.defense_man_zone_type.map({"MAN_COVERAGE": "man", "ZONE_COVERAGE": "zone"})
    return m[m["cov"].notna()]


def routes_table(m, pos):
    x = m.assign(pid=m.offense_players.str.split(";")).explode("pid")
    x = x[x.pid.map(pos).isin(["WR", "TE"])]
    x["tgt"] = (x.receiver_player_id == x.pid).astype(int)
    x["rec"] = x.tgt * x.complete_pass.fillna(0)
    x["yds"] = x.rec * x.yards_gained.fillna(0)
    return x.groupby(["game_id", "week", "posteam", "defteam", "pid", "cov"]).agg(
        routes=("tgt", "size"), tgt=("tgt", "sum"), rec=("rec", "sum"), yds=("yds", "sum")).reset_index()


def split(r):
    """Per player: yards/catches per route vs man and zone, shrunk toward his position's split."""
    g = r.groupby(["pid", "pos", "cov"])[["routes", "rec", "yds"]].sum().unstack("cov").fillna(0)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    lg = r.groupby(["pos", "cov"])[["routes", "rec", "yds"]].sum()
    out = {}
    for (pid, pos), row in g.iterrows():
        d = {}
        for stat in ("yds", "rec"):
            for c in ("man", "zone"):
                lgr = lg.loc[(pos, c), stat] / lg.loc[(pos, c), "routes"]
                d[f"{stat}_{c}"] = (row[f"{stat}_{c}"] + SHRINK * lgr) / (row[f"routes_{c}"] + SHRINK)
            d["routes"] = row.routes_man + row.routes_zone
        out[pid] = d
    return out


def main():
    pw = pd.concat([sources.player_weeks(s) for s in (2024, 2025)])
    pos = pw.drop_duplicates("player_id").set_index("player_id").position.to_dict()
    R, TC = {}, {}
    for s in (2024, 2025):
        m = plays(s)
        TC[s] = m.groupby(["defteam", "week", "cov"]).size().unstack("cov").fillna(0)
        r = routes_table(m, pos)
        r["season"] = s
        r["pos"] = r.pid.map(pos)
        R[s] = r
    res = {}

    # 1. group level
    allr = pd.concat(R.values())
    grp = allr.groupby(["season", "pos", "cov"])[["routes", "tgt", "rec", "yds"]].sum()
    grp["yprr"], grp["tprr"], grp["cprr"] = grp.yds / grp.routes, grp.tgt / grp.routes, grp.rec / grp.routes
    res["group"] = [{"season": int(s), "pos": p, "cov": c, "routes": int(v.routes), "yds_per_route": round(float(v.yprr), 3),
                     "tgt_per_route": round(float(v.tprr), 3), "catch_per_route": round(float(v.cprr), 3)}
                    for (s, p, c), v in grp.iterrows()]

    # 2. does a player's split carry over? (yards per route vs zone / vs man), 300+ routes each year
    sp = {}
    for s in (2024, 2025):
        g = R[s].groupby(["pid", "cov"])[["routes", "yds"]].sum().unstack("cov")
        g = g[(g[("routes", "man")] >= 80) & (g[("routes", "zone")] >= 200)]
        sp[s] = (g[("yds", "zone")] / g[("routes", "zone")]) / (g[("yds", "man")] / g[("routes", "man")])
    both = pd.concat([sp[2024].rename("a"), sp[2025].rename("b")], axis=1).dropna()
    both = both[np.isfinite(both.a) & np.isfinite(both.b)]
    res["split_carryover"] = {"players": int(len(both)), "corr_2024_2025": round(float(np.corrcoef(np.log(both.a), np.log(both.b))[0, 1]), 3)}

    # 3. predictive test on prop-sized games
    rows = pd.read_parquet(os.path.join(sources.CACHE, "prop_rows.parquet"))
    rows = rows[rows.season.isin([2024, 2025]) & rows.stat.isin(["receiving_yards", "receptions"]) & rows.pos.isin(["WR", "TE"])]
    rows = rows[rows.apply(lambda x: x.plain >= PR.PROP_FLOOR[x.stat], axis=1)]
    feats = []
    for s in (2024, 2025):
        r = R[s]
        team_cov = TC[s]
        for w in sorted(r.week.unique()):
            prev = r[r.week < w]
            if prev.week.nunique() < 3:
                continue
            # player splits: last season (if any) + this season before week w
            hist = pd.concat([R[s - 1], prev]) if s - 1 in R else prev
            spl = split(hist)
            tc = team_cov[team_cov.index.get_level_values("week") < w].groupby("defteam").sum()
            man_rate = tc.man / (tc.man + tc.zone)
            lg_man = float(tc.man.sum() / (tc.man.sum() + tc.zone.sum()))
            for x in rows[(rows.season == s) & (rows.week == w)].itertuples():
                if x.pid not in spl:
                    continue
                opp = r[(r.pid == x.pid) & (r.week == w)].defteam
                if not len(opp) or opp.iloc[0] not in man_rate.index:
                    continue
                m = float(man_rate[opp.iloc[0]])
                k = "yds" if x.stat == "receiving_yards" else "rec"
                d = spl[x.pid]
                own = (m * d[f"{k}_man"] + (1 - m) * d[f"{k}_zone"]) / (lg_man * d[f"{k}_man"] + (1 - lg_man) * d[f"{k}_zone"])
                feats.append({"season": s, "week": int(w), "pid": x.pid, "stat": x.stat, "pos": x.pos,
                              "cov_player": own - 1, "opp_man": m - lg_man})
    f = pd.DataFrame(feats)
    df = rows.merge(f, on=["season", "week", "pid", "stat", "pos"])
    tests = []
    for stat in ("receiving_yards", "receptions"):
        for pos_ in ("WR", "TE", "both"):
            d = df[df.stat == stat] if pos_ == "both" else df[(df.stat == stat) & (df.pos == pos_)]
            for feat in ("cov_player", "opp_man"):
                tr, te = d[d.season == 2024], d[d.season == 2025]
                if len(tr) < 150 or len(te) < 150:
                    continue
                d2 = d.copy()
                X = lambda z: np.c_[z.plain.values, z.plain.values * z[feat].values]
                b = np.linalg.lstsq(X(tr), tr.actual.values, rcond=None)[0]
                b0 = np.linalg.lstsq(np.c_[tr.plain.values], tr.actual.values, rcond=None)[0]
                p0, p1 = te.plain.values * b0[0], X(te) @ b
                mae0, mae1 = np.abs(te.actual - p0).mean(), np.abs(te.actual - p1).mean()
                line = p0 * np.median(te.actual / p0)
                lean = p1 / p0 - 1
                lo, hi = np.quantile(lean, [0.2, 0.8])
                k = (lean <= lo) | (lean >= hi)
                right = np.where(lean[k] > 0, te.actual.values[k] > line[k], te.actual.values[k] < line[k])
                tests.append({"stat": stat, "pos": pos_, "feature": feat, "n_test": int(len(te)), "coef": round(float(b[1]), 3),
                              "gain_pct": round(100 * float((mae0 - mae1) / mae0), 2), "lean_hit": round(float(right.mean()), 3)})
    res["prop_tests"] = tests
    json.dump(res, open(os.path.join(sources.ROOT, "data", "coverage-research.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "group"}, indent=1))
    for g in res["group"]:
        print(g)


if __name__ == "__main__":
    main()
