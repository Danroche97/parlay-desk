"""Other factors: rest, byes, division, travel, primetime, bounce-backs (game lines),
and returning from missed games, age, rookies, rest (player props).
Writes data/factors-research.json.

Game lines, 2010-2025 regular season, against nflverse closing lines: how often the
team in the situation covered, and how often the game went over. An "edge" needs
150+ games, 53%+ (or 47%-), and the same lean in 2010-17 and 2018-25.

Props, 2016-2026: actual vs the player's recent-form guess (half-life 6, earlier
games that season), as a share of games over a line that splits normal games 50/50.
"""
import json
import os

import numpy as np
import pandas as pd

import sources

PACIFIC = {"SF", "LA", "LAR", "LAC", "SD", "LV", "OAK", "SEA"}
EASTERN = {"NE", "NYJ", "NYG", "BUF", "MIA", "PHI", "PIT", "BAL", "WAS", "CLE", "CIN", "DET", "ATL", "CAR", "TB", "JAX", "IND"}
INTL = {"Wembley Stadium", "Tottenham Stadium", "Tottenham Hotspur Stadium", "Azteca Stadium", "Estadio Banorte", "Twickenham Stadium",
        "Allianz Arena", "FC Bayern Munich Stadium", "Deutsche Bank Park", "Rogers Centre", "Arena Corinthians", "Maracana Stadium",
        "Melbourne Cricket Ground", "Stade de France", "Bernabeu", "Croke Park"}


def records(g):
    """(season, team, week) -> (wins, losses) before that game, ties as half."""
    rows = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        rows.append(pd.DataFrame({"season": g.season, "week": g.week, "team": g[f"{side}_team"], "m": sign * g.result}))
    t = pd.concat(rows).dropna().sort_values(["team", "season", "week"])
    t["w"] = (t.m > 0) + 0.5 * (t.m == 0)
    t["l"] = (t.m < 0) + 0.5 * (t.m == 0)
    grp = t.groupby(["team", "season"])
    t["w_before"], t["l_before"] = grp.w.cumsum() - t.w, grp.l.cumsum() - t.l
    return {(r.season, r.team, r.week): (r.w_before, r.l_before) for r in t.itertuples()}


ERAS_G = {"2010-17": (2010, 2017), "2018-25": (2018, 2025)}
ERAS_P = {"2016-19": (2016, 2019), "2020-23": (2020, 2023), "2024-26": (2024, 2026)}


# ---------------- game lines ----------------
def team_rows():
    g = sources.games()
    g = g[(g.game_type == "REG") & g.season.between(2010, 2025) & g.result.notna() & g.spread_line.notna()].copy()
    g["hour"] = pd.to_numeric(g.gametime.str.slice(0, 2), errors="coerce")
    rows = []
    for side, other, sign in (("home", "away", 1), ("away", "home", -1)):
        rows.append(pd.DataFrame({
            "game_id": g.game_id, "season": g.season, "week": g.week, "team": g[f"{side}_team"], "opp": g[f"{other}_team"],
            "is_home": side == "home", "neutral": g.location == "Neutral",
            "margin": sign * g.result, "spread": -sign * g.spread_line,  # team's spread (- = favored)
            "rest": g[f"{side}_rest"], "opp_rest": g[f"{other}_rest"], "div": g.div_game == 1,
            "total": g.total, "total_line": g.total_line, "hour": g.hour, "weekday": g.weekday, "roof": g.roof,
            "intl": g.stadium.isin(INTL), "turf": g.surface.str.strip().ne("grass") & g.surface.notna()}))
    t = pd.concat(rows).sort_values(["team", "season", "week"])
    rec = records(g)
    wl = [rec.get((s_, t_, w_), (0, 0)) for s_, t_, w_ in zip(t.season, t.team, t.week)]
    owl = [rec.get((s_, t_, w_), (0, 0)) for s_, t_, w_ in zip(t.season, t.opp, t.week)]
    t["wins"], t["losses"] = [a for a, _ in wl], [b for _, b in wl]
    t["opp_wins"], t["opp_losses"] = [a for a, _ in owl], [b for _, b in owl]
    t["cover"] = np.where(t.margin + t.spread > 0, 1.0, np.where(t.margin + t.spread < 0, 0.0, np.nan))
    t["over"] = np.where(t.total > t.total_line, 1.0, np.where(t.total < t.total_line, 0.0, np.nan))
    # previous game, same season
    grp = t.groupby(["team", "season"])
    t["prev_margin"] = grp.margin.shift(1)
    t["prev_home"] = grp.is_home.shift(1)
    t["prev2_home"] = grp.is_home.shift(2)
    t["prev_cover"] = grp.cover.shift(1)
    # earlier meeting this season with this opponent
    t["met_lost"] = False
    seen = {}
    for i, r in t.sort_values(["season", "week"]).iterrows():
        k = (r.season, r.team, r.opp)
        if k in seen:
            t.at[i, "met_lost"] = seen[k] < 0
        seen[k] = r.margin
    return t


def lean(x, col):
    x = x[x[col].notna()]
    return {"n": int(len(x)), "rate": round(float(x[col].mean()), 3) if len(x) else None}


def game_tests(t):
    sits = [
        ("Short rest vs rested opponent (3+ fewer days)", (t.rest - t.opp_rest <= -3) & (t.opp_rest < 13), "cover"),
        ("Coming off a bye vs non-bye opponent", (t.rest >= 13) & (t.opp_rest < 13), "cover"),
        ("Facing a team coming off a bye", (t.opp_rest >= 13) & (t.rest < 13), "cover"),
        ("Rest edge of 2+ days (no byes)", (t.rest - t.opp_rest >= 2) & (t.rest < 13) & (t.opp_rest < 13), "cover"),
        ("Division game, underdog", t["div"] & (t.spread > 0), "cover"),
        ("Division rematch, lost the first meeting", t["div"] & t.met_lost, "cover"),
        ("West Coast team at an East Coast 1 PM game", t.team.isin(PACIFIC) & t.opp.isin(EASTERN) & ~t.is_home & (t.hour == 13), "cover"),
        ("East Coast team at a West Coast night game", t.team.isin(EASTERN) & t.opp.isin(PACIFIC) & ~t.is_home & (t.hour >= 19), "cover"),
        ("After losing by 20+", t.prev_margin <= -20, "cover"),
        ("After winning by 20+", t.prev_margin >= 20, "cover"),
        ("Third straight road game", ~t.is_home & (t.prev_home == False) & (t.prev2_home == False) & ~t.neutral, "cover"),
        ("Home underdog", t.is_home & (t.spread > 0) & ~t.neutral, "cover"),
        ("Denver at home (altitude)", (t.team == "DEN") & t.is_home, "cover"),
        ("International game, favorite", t.intl & (t.spread < 0), "cover"),
        ("Lost season: 2 or fewer wins, week 10+", (t.week >= 10) & (t.wins <= 2), "cover"),
        ("Lost season: 4 or fewer wins, week 14+", (t.week >= 14) & (t.wins <= 4), "cover"),
        ("Lost-season team vs a winning team, week 12+", (t.week >= 12) & (t.wins <= 3) & (t.opp_wins > t.opp_losses), "cover"),
        ("Week 18, team with 12+ wins (may rest starters)", (t.week >= 17) & (t.season >= 2021) & (t.week == 18) & (t.wins >= 12)
         | (t.season < 2021) & (t.week == 17) & (t.wins >= 12), "cover"),
        ("Road team on artificial turf", ~t.is_home & t.turf, "cover"),
    ]
    tot = t[t.is_home | t.neutral].drop_duplicates("game_id")  # one row per game for totals
    tsits = [
        ("Thursday games", tot.weekday == "Thursday", "over"),
        ("Night games (8 PM ET or later)", tot.hour >= 20, "over"),
        ("Division games", tot["div"], "over"),
        ("Either team off a bye", (tot.rest >= 13) | (tot.opp_rest >= 13), "over"),
        ("Both teams on short rest", (tot.rest <= 4) & (tot.opp_rest <= 4), "over"),
        ("Late season (week 15+)", tot.week >= 15, "over"),
        ("International games", tot.intl, "over"),
        ("Artificial turf", tot.turf, "over"),
        ("Grass", ~tot.turf, "over"),
        ("A lost-season team (4 or fewer wins), week 14+", (tot.week >= 14) & ((tot.wins <= 4) | (tot.opp_wins <= 4)), "over"),
    ]
    out = []
    for name, mask, col in [(n, m, c) for n, m, c in sits] + [(n, m, c) for n, m, c in tsits]:
        base = t if col == "cover" else tot
        x = base[mask.reindex(base.index).fillna(False).astype(bool)]
        res = {"situation": name, "bet": "cover" if col == "cover" else "over", "all": lean(x, col)}
        for e, (a, b) in ERAS_G.items():
            res[e] = lean(x[x.season.between(a, b)], col)
        r, eras = res["all"]["rate"], [res[e]["rate"] for e in ERAS_G]
        res["edge"] = bool(r is not None and res["all"]["n"] >= 150 and all(v is not None for v in eras)
                           and ((r >= 0.53 and all(v > 0.5 for v in eras)) or (r <= 0.47 and all(v < 0.5 for v in eras))))
        out.append(res)
    return out


# ---------------- props ----------------
STATS = {"WR": "receiving_yards", "TE": "receiving_yards", "RB": "rushing_yards", "QB": "passing_yards"}
FLOOR = {"receiving_yards": 25, "rushing_yards": 30, "passing_yards": 170}


def player_rows():
    path = os.path.join(sources.CACHE, "players.csv")
    if not os.path.exists(path):
        open(path, "wb").write(sources.fetch("https://github.com/nflverse/nflverse-data/releases/download/players/players.csv", timeout=120))
    pl = pd.read_csv(path, usecols=["gsis_id", "birth_date", "rookie_season"]).dropna(subset=["gsis_id"])
    born = dict(zip(pl.gsis_id, pd.to_datetime(pl.birth_date, errors="coerce")))
    rookie = dict(zip(pl.gsis_id, pl.rookie_season))
    g = sources.games()
    g = g[g.game_type == "REG"]
    info = {}
    rec = records(g[g.result.notna()])
    for side, other in (("home", "away"), ("away", "home")):
        for gid, t, rest, day, gt, sf, st, se, wk in zip(g.game_id, g[f"{side}_team"], g[f"{side}_rest"], g.gameday, g.gametime,
                                                      g.surface, g.stadium, g.season, g.week):
            info[(gid, t)] = (rest, pd.Timestamp(day), gt, isinstance(sf, str) and sf.strip() != "grass", st in INTL,
                              rec.get((se, t, wk), (np.nan, np.nan))[0])
    out = []
    for season in range(2016, 2027):
        pw = sources.player_weeks(season)
        if pw is None:
            continue
        pw = pw[(pw.season_type == "REG") & pw.position.isin(list(STATS))]
        team_weeks = pw.groupby("team").week.apply(lambda s: sorted(set(s))).to_dict()
        for pid, x in pw.sort_values("week").groupby("player_id"):
            x = x.reset_index(drop=True)
            pos = x.position.iloc[0]
            stat = STATS[pos]
            for i in range(3, len(x)):
                r = x.iloc[i]
                if r.week < 4:
                    continue
                h = x.iloc[:i]
                wt = 0.5 ** ((len(h) - 1 - np.arange(len(h))) / 6)
                plain = float((h[stat].fillna(0).values * wt).sum() / wt.sum())
                if plain < FLOOR[stat]:
                    continue
                tw = [w for w in team_weeks.get(r.team, []) if h.week.iloc[-1] < w < r.week]
                rest, day, gt, turf, intl, wins = info.get((r.game_id, r.team), (np.nan, None, None, None, False, np.nan))
                b = born.get(pid)
                out.append({"season": season, "week": int(r.week), "pid": pid, "pos": pos, "stat": stat, "plain": plain,
                            "actual": float(r[stat]) if pd.notna(r[stat]) else 0.0, "missed": len(tw),
                            "age": (day - b).days / 365.25 if day is not None and pd.notna(b) else np.nan,
                            "rookie": rookie.get(pid) == season, "rest": rest,
                            "night": isinstance(gt, str) and gt >= "19:00", "turf": turf, "intl": intl, "wins": wins})
        print(season, len(out))
    return pd.DataFrame(out)


def prop_tests(d):
    out = []
    groups = [
        ("Back after missing 1 game", lambda x: x.missed == 1),
        ("Back after missing 2-3 games", lambda x: x.missed.between(2, 3)),
        ("Back after missing 4+ games", lambda x: x.missed >= 4),
        ("Short rest (Thursday after Sunday)", lambda x: x.rest <= 4),
        ("Off a bye", lambda x: x.rest >= 13),
        ("Night game", lambda x: x.night),
        ("Rookie, weeks 4-9", lambda x: x.rookie & (x.week <= 9)),
        ("Rookie, weeks 10+", lambda x: x.rookie & (x.week >= 10)),
        ("Age 30+, weeks 12+", lambda x: (x.age >= 30) & (x.week >= 12)),
        ("RB age 28+", lambda x: (x.pos == "RB") & (x.age >= 28)),
        ("RB age 28+, weeks 12+", lambda x: (x.pos == "RB") & (x.age >= 28) & (x.week >= 12)),
        ("WR age 30+", lambda x: (x.pos == "WR") & (x.age >= 30)),
        ("QB age 35+", lambda x: (x.pos == "QB") & (x.age >= 35)),
        ("Age 24 or younger", lambda x: x.age <= 24),
        ("On artificial turf", lambda x: x.turf == True),
        ("On grass", lambda x: x.turf == False),
        ("WR on turf", lambda x: (x.pos == "WR") & (x.turf == True)),
        ("RB on turf", lambda x: (x.pos == "RB") & (x.turf == True)),
        ("International game", lambda x: x.intl == True),
        ("Lost season (4 or fewer wins), week 12+", lambda x: (x.week >= 12) & (x.wins <= 4)),
        ("Lost season (2 or fewer wins), week 10+", lambda x: (x.week >= 10) & (x.wins <= 2)),
    ]
    for name, f in groups:
        res = {"group": name}
        eras_over = []
        for e, (a, b) in list(ERAS_P.items()) + [("all", (2016, 2026))]:
            x = d[d.season.between(a, b)]
            med = x.groupby("stat").apply(lambda z: (z.actual / z.plain).median())  # per stat
            x = x.assign(line=x.plain * x.stat.map(med))
            sel = x[f(x).fillna(False).astype(bool)]
            if len(sel) < 30:
                res[e] = {"n": int(len(sel))}
                continue
            over = float((sel.actual > sel.line).mean())
            rel = float((sel.actual / sel.line).median())
            res[e] = {"n": int(len(sel)), "over": round(over, 3), "rel": round(rel, 3)}
            if e != "all":
                eras_over.append(over)
        n = res["all"].get("n", 0)
        res["edge"] = bool(n >= 300 and len(eras_over) == 3 and (all(o >= 0.53 for o in eras_over) or all(o <= 0.47 for o in eras_over)))
        res["lean"] = bool(n >= 300 and len(eras_over) == 3 and (all(o > 0.5 for o in eras_over) or all(o < 0.5 for o in eras_over)))
        out.append(res)
    return out


def main():
    t = team_rows()
    games = game_tests(t)
    path = os.path.join(sources.CACHE, "factor_rows.parquet")
    d = pd.read_parquet(path) if os.path.exists(path) and os.environ.get("REBUILD") != "1" else player_rows()
    d.to_parquet(path)
    props = prop_tests(d)
    for r in props:  # the app applies the 2+ groups together
        r["used"] = r["group"] in ("Back after missing 2-3 games", "Back after missing 4+ games")
    # applied in the app: players back after missing 2+ games (passes in every era)
    med = d.groupby("stat").apply(lambda z: (z.actual / z.plain).median())
    back = d[d.missed >= 2]
    apply = {"returning_2plus": {"factor": round(float((back.actual / (back.plain * back.stat.map(med))).median()), 3),
                                 "over_rate": round(float((back.actual > back.plain * back.stat.map(med)).mean()), 3), "n": int(len(back))}}
    json.dump({"games": games, "props": props, "apply": apply}, open(os.path.join(sources.ROOT, "data", "factors-research.json"), "w"), indent=1)
    print("== game lines (cover/over rate: all | 2010-17 | 2018-25)")
    for r in games:
        print(f"  {'EDGE ' if r['edge'] else '     '}{r['situation']:48} {r['bet']:5} n={r['all']['n']:5} {r['all']['rate']} | {r['2010-17']['rate']} | {r['2018-25']['rate']}")
    print("== props (over rate vs his form: all | 2016-19 | 2020-23 | 2024-26)")
    for r in props:
        tag = "EDGE " if r["edge"] else "lean " if r["lean"] else "     "
        print(f"  {tag}{r['group']:36} n={r['all'].get('n', 0):5} {r['all'].get('over')} rel {r['all'].get('rel')} | "
              + " | ".join(str(r[e].get("over")) for e in ERAS_P))


if __name__ == "__main__":
    main()
