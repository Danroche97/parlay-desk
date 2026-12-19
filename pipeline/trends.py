"""Betting records and situational history, scored against the closing line.

- Team records this season: against the spread (ATS), as favorite/underdog and
  home/away, average cover margin, and over/under record.
- Situations since 2010: over rate by wind, temperature, roof, divisional games,
  and how often favorites cover by spread size. Each is split into two eras
  (2010-17, 2018-on), and a situation is only called an edge if it held in both.

Team records are shown for context: research.py found a team's cover or over
rate says nothing about its next games.
"""
import numpy as np
import pandas as pd

FIRST = 2010
ERA_SPLIT = 2018


def _closed(g):
    return g[(g.game_type == "REG") & g.result.notna() & g.total_line.notna() & g.spread_line.notna()]


def team_records(games, season):
    g = _closed(games[games.season == season])
    out = {}
    for r in g.itertuples():
        for team, side in ((r.home_team, 1), (r.away_team, -1)):
            ats = side * (r.result - r.spread_line)   # > 0: covered
            spread = -side * r.spread_line            # this team's spread, e.g. -3.5
            rec = out.setdefault(team, {"ats": [0, 0, 0], "fav": [0, 0, 0], "dog": [0, 0, 0], "home": [0, 0, 0],
                                        "away": [0, 0, 0], "ou": [0, 0, 0], "margins": [], "vs_total": []})
            k = 0 if ats > 0 else 1 if ats < 0 else 2
            rec["ats"][k] += 1
            if spread != 0:
                rec["fav" if spread < 0 else "dog"][k] += 1
            rec["home" if side == 1 else "away"][k] += 1
            o = r.total - r.total_line
            rec["ou"][0 if o > 0 else 1 if o < 0 else 2] += 1
            rec["margins"].append(float(ats))
            rec["vs_total"].append(float(o))
    for t, rec in out.items():
        m, v = rec.pop("margins"), rec.pop("vs_total")
        rec["avg_cover"] = round(float(np.mean(m)), 1)
        rec["avg_vs_total"] = round(float(np.mean(v)), 1)
        rec["games"] = len(m)
        # how often they covered by each margin
        b = pd.cut(pd.Series(m), [-100, -10.01, -3.01, 0, 3, 10, 100],
                   labels=["lost by 10+", "lost by 3-10", "lost by <3", "won by <3", "won by 3-10", "won by 10+"])
        rec["cover_by"] = {k: int(v) for k, v in b.value_counts().reindex(b.cat.categories, fill_value=0).items()}
    return out


def _rate(df, col):
    d = df[df[col].notna()]
    return float(d[col].mean()) if len(d) else None, int(len(d))


def situations(games, through_season):
    g = _closed(games[(games.season >= FIRST) & (games.season <= through_season)]).copy()
    g["era"] = np.where(g.season >= ERA_SPLIT, "recent", "early")
    g["over"] = (g.total > g.total_line).astype(float).where(g.total != g.total_line)
    g["fav_home"] = g.spread_line > 0
    g["size"] = g.spread_line.abs()
    g["fav_cover"] = np.where(g.fav_home, g.result > g.spread_line, g.result < g.spread_line).astype(float)
    g["fav_cover"] = g.fav_cover.where(g.result != g.spread_line)
    g["home_cover"] = (g.result > g.spread_line).astype(float).where(g.result != g.spread_line)
    g["away_cover"] = (1 - g.home_cover).where(g.home_cover.notna())
    # mid-season head-coach change: the team's coach differs from its Week 1 coach
    first = {}
    for r in g.sort_values(["season", "week"]).itertuples():
        first.setdefault((r.season, r.home_team), r.home_coach)
        first.setdefault((r.season, r.away_team), r.away_coach)
    hn = np.array([c != first.get((s_, t)) for s_, t, c in zip(g.season, g.home_team, g.home_coach)])
    an = np.array([c != first.get((s_, t)) for s_, t, c in zip(g.season, g.away_team, g.away_coach)])
    g["newc_cover"] = np.where(hn & ~an, g.home_cover, np.where(an & ~hn, g.away_cover, np.nan))
    west, east = {"SF", "LA", "LAR", "LAC", "SD", "LV", "OAK", "SEA"}, {"NE", "NYJ", "NYG", "BUF", "MIA", "PHI", "PIT", "BAL", "WAS", "CLE", "CIN", "DET", "ATL", "CAR", "TB", "JAX", "IND"}
    outdoor = g.roof.isin(["outdoors", "open"])
    defs = [
        ("wind_0_9", "over", "Outdoor, wind under 10 mph", outdoor & (g.wind < 10)),
        ("wind_10_14", "over", "Outdoor, wind 10-14 mph", outdoor & (g.wind >= 10) & (g.wind < 15)),
        ("wind_15_19", "over", "Outdoor, wind 15-19 mph", outdoor & (g.wind >= 15) & (g.wind < 20)),
        ("wind_20", "over", "Outdoor, wind 20+ mph", outdoor & (g.wind >= 20)),
        ("cold", "over", "Outdoor, under 25°F", outdoor & (g.temp < 25)),
        ("dome", "over", "Dome or closed roof", g.roof.isin(["dome", "closed"])),
        ("division", "over", "Division games", g.div_game == 1),
        ("total_low", "over", "Totals of 38 or less", g.total_line <= 38),
        ("total_mid_low", "over", "Totals of 38.5-41.5", (g.total_line > 38) & (g.total_line <= 41.5)),
        ("total_mid", "over", "Totals of 42-49.5", (g.total_line > 41.5) & (g.total_line <= 49.5)),
        ("total_high", "over", "Totals of 50-53.5", (g.total_line > 49.5) & (g.total_line <= 53.5)),
        ("total_very_high", "over", "Totals of 54 or more", g.total_line >= 54),
        ("fav_0_3", "fav_cover", "Favorites of 3 or less", (g["size"] > 0) & (g["size"] <= 3)),
        ("fav_3_7", "fav_cover", "Favorites of 3.5-7", (g["size"] > 3) & (g["size"] <= 7)),
        ("fav_7_10", "fav_cover", "Favorites of 7.5-10", (g["size"] > 7) & (g["size"] <= 10)),
        ("fav_10", "fav_cover", "Favorites of 10.5+", g["size"] > 10),
        ("home", "home_cover", "Home teams", g.location != "Neutral"),
        ("new_coach", "newc_cover", "Team that changed head coaches mid-season", g.newc_cover.notna()),
        ("west_early", "away_cover", "West Coast team at an East Coast 1 PM game",
         g.away_team.isin(west) & g.home_team.isin(east) & (g.gametime.astype(str).str.startswith("13:")) & (g.location != "Neutral")),
    ]
    out = {}
    for key, col, label, mask in defs:
        d = g[mask]
        rate, n = _rate(d, col)
        e, ne = _rate(d[d.era == "early"], col)
        r, nr = _rate(d[d.era == "recent"], col)
        # an edge: 53%+ (or 47%-) overall AND leaning the same way in both eras
        lean = None
        if rate is not None and n >= 150 and e is not None and r is not None:
            if rate <= 0.47 and e < 0.5 and r < 0.5:
                lean = "under" if col == "over" else "against"
            elif rate >= 0.53 and e > 0.5 and r > 0.5:
                lean = "over" if col == "over" else "for"
        out[key] = {"label": label, "stat": col, "rate": round(rate, 3) if rate is not None else None, "n": n,
                    "early": round(e, 3) if e is not None else None, "n_early": ne,
                    "recent": round(r, 3) if r is not None else None, "n_recent": nr, "lean": lean}
    return out


def persistence(games, through_season):
    """Does a team's cover/over rate in Weeks 1-9 say anything about the rest of the season?"""
    g = _closed(games[(games.season >= FIRST) & (games.season <= through_season)])
    rows = []
    for r in g.itertuples():
        for t, s in ((r.home_team, 1), (r.away_team, -1)):
            a = s * (r.result - r.spread_line)
            o = r.total - r.total_line
            rows.append((r.season, r.week, t, np.nan if a == 0 else float(a > 0), np.nan if o == 0 else float(o > 0)))
    t = pd.DataFrame(rows, columns=["season", "week", "team", "cov", "ovr"])
    res = {}
    for col, name in (("cov", "cover"), ("ovr", "over")):
        hot, cold, nh, nc = [], [], 0, 0
        for s in t.season.unique():
            a = t[(t.season == s) & (t.week <= 9)].groupby("team")[col].mean()
            b = t[(t.season == s) & (t.week > 9)]
            h = b[b.team.isin(a[a >= 0.65].index)][col].dropna()
            c = b[b.team.isin(a[a <= 0.35].index)][col].dropna()
            hot += list(h)
            cold += list(c)
        res[name] = {"hot_then": round(float(np.mean(hot)), 3), "n_hot": len(hot),
                     "cold_then": round(float(np.mean(cold)), 3), "n_cold": len(cold)}
    return res


WEST = {"SF", "LA", "LAC", "LV", "SEA"}
EAST = {"NE", "NYJ", "NYG", "BUF", "MIA", "PHI", "PIT", "BAL", "WAS", "WSH", "CLE", "CIN", "DET", "ATL", "CAR", "TB", "JAX", "IND"}


def new_coaches(games, season):
    """Teams whose latest head coach this season isn't their Week 1 coach."""
    g = games[(games.season == season) & (games.game_type == "REG")].sort_values("week")
    out = set()
    for t in set(g.home_team) | set(g.away_team):
        c = pd.concat([g[g.home_team == t][["week", "home_coach"]].set_axis(["week", "c"], axis=1),
                       g[g.away_team == t][["week", "away_coach"]].set_axis(["week", "c"], axis=1)]).dropna().sort_values("week")
        if len(c) >= 2 and c.c.iloc[-1] != c.c.iloc[0]:
            out.add(t)
    return out


def notes_for(game_lines, wx, roof, div_game, sit, home=None, away=None, hour_et=None, new_coach=()):
    """'History says' notes that apply to one upcoming game."""
    out = []
    def add(key, text):
        s = sit.get(key)
        if s and s["rate"] is not None:
            out.append({"key": key, "stat": s["stat"], "lean": s["lean"], "rate": s["rate"], "n": s["n"],
                        "text": text.format(r=round(100 * s["rate"]), u=round(100 * (1 - s["rate"])), n=s["n"],
                                            e=round(100 * (s["early"] or 0)), rc=round(100 * (s["recent"] or 0)))})
    if roof == "outdoor" and wx and not wx.get("error") and wx.get("wind") is not None:
        w = wx["wind"]
        k = "wind_0_9" if w < 10 else "wind_10_14" if w < 15 else "wind_15_19" if w < 20 else "wind_20"
        if k != "wind_0_9":
            add(k, "Wind like this: since 2010, unders hit {u}% of the time ({n} games; overs {e}% in 2010-17, {rc}% since).")
        if wx.get("temp") is not None and wx["temp"] < 25:
            add("cold", "Under 25°F: overs have hit {r}% since 2010 ({n} games).")
    tl = game_lines.get("total")
    if tl is not None:
        k = ("total_low" if tl <= 38 else "total_mid_low" if tl <= 41.5 else "total_mid" if tl <= 49.5
             else "total_high" if tl <= 53.5 else "total_very_high")
        if k != "total_mid":
            add(k, "Totals set this " + ("low" if tl <= 41.5 else "high") + ": overs have hit {r}% since 2010 ({n} games).")
    if div_game:
        add("division", "Division game: overs have hit {r}% since 2010 ({n} games).")
    hs = game_lines.get("home_spread")
    if hs is not None and hs != 0:
        size = abs(hs)
        k = "fav_0_3" if size <= 3 else "fav_3_7" if size <= 7 else "fav_7_10" if size <= 10 else "fav_10"
        add(k, "Favorites of this size have covered {r}% since 2010 ({n} games), so the underdog covered {u}%.")
    nc = [t for t in (home, away) if t in new_coach]
    if len(nc) == 1:
        add("new_coach", f"{nc[0]} changed head coaches this season: since 2010, teams after a mid-season change have covered "
            + "{r}% ({n} games; {e}% in 2010-17, {rc}% since). Only about 30 coaching changes, so treat it lightly.")
    if away in WEST and home in EAST and hour_et == 13:
        add("west_early", f"West Coast team ({away}) at a 1 PM ET game: since 2010 they've covered " + "{r}% ({n} games; {e}% in 2010-17, {rc}% since). The body-clock worry looks overpriced.")
    return out
