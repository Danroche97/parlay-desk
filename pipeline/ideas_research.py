"""More ideas: coaching changes, referee crews, weather for players, revenge games,
and play-calling when ahead or behind. Writes data/ideas-research.json.

Game lines (2010-2025, closing lines): cover/over rates, edge = 150+ games, 53%+ or
47%-, same lean in 2010-17 and 2018-25.
Props (2016-2026): how often a player beat his recent-form number (50% = normal),
"used" = 300+ games and 53%+/47%- in every era (2016-19, 2020-23, 2024-26).
"""
import json
import os

import numpy as np
import pandas as pd

import sources
import factors_research as FR

ERAS_P = FR.ERAS_P


def games_df():
    g = sources.games()
    return g[(g.game_type == "REG") & g.result.notna() & g.spread_line.notna()].copy()


# ---------- game lines ----------
def coach_changes(t, g):
    """Team rows (from factors_research) flagged for games after a mid-season head-coach change."""
    c = pd.concat([g[["season", "week", "home_team", "home_coach"]].set_axis(["season", "week", "team", "coach"], axis=1),
                   g[["season", "week", "away_team", "away_coach"]].set_axis(["season", "week", "team", "coach"], axis=1)])
    c = c.sort_values(["team", "season", "week"])
    first = c.groupby(["team", "season"]).coach.transform("first")
    c["new"] = c.coach != first
    c["n_new"] = c.groupby(["team", "season"]).new.cumsum()
    t = t.merge(c[["season", "week", "team", "new", "n_new"]], on=["season", "week", "team"], how="left")
    return t


def referee_rows(g):
    """Each game's crew chief and his over rate in the two seasons before."""
    g = g[g.season.between(2008, 2025)].copy()
    g["over"] = np.where(g.total > g.total_line, 1.0, np.where(g.total < g.total_line, 0.0, np.nan))
    g["pen"] = np.nan
    out = []
    for s in range(2012, 2026):
        prev = g[g.season.between(s - 2, s - 1)].groupby("referee").over.agg(["mean", "count"])
        prev = prev[prev["count"] >= 25]
        cur = g[g.season == s].merge(prev, left_on="referee", right_index=True)
        out.append(cur)
    return pd.concat(out)


def game_tests(t, g):
    t = coach_changes(t, g)
    sits = [
        ("New head coach: first game", t.new & (t.n_new == 1), "cover"),
        ("New head coach: first 3 games", t.new & (t.n_new <= 3), "cover"),
        ("New head coach: rest of season", t.new.fillna(False), "cover"),
    ]
    out = []
    for name, mask, col in sits:
        x = t[mask.fillna(False).astype(bool)]
        out.append(_row(name, "cover", x, col))
    r = referee_rows(g)
    lo, hi = r["mean"].quantile([1 / 3, 2 / 3])
    out.append(_row("Over-friendly crew (top third, prior 2 seasons)", "over", r[r["mean"] >= hi], "over"))
    out.append(_row("Under-friendly crew (bottom third, prior 2 seasons)", "over", r[r["mean"] <= lo], "over"))
    return out


def _row(name, bet, x, col):
    res = {"situation": name, "bet": bet, "all": FR.lean(x, col)}
    for e, (a, b) in FR.ERAS_G.items():
        res[e] = FR.lean(x[x.season.between(a, b)], col)
    r, eras = res["all"]["rate"], [res[e]["rate"] for e in FR.ERAS_G]
    res["edge"] = bool(r is not None and res["all"]["n"] >= 150 and all(v is not None for v in eras)
                       and ((r >= 0.53 and all(v > 0.5 for v in eras)) or (r <= 0.47 and all(v < 0.5 for v in eras))))
    return res


# ---------- props ----------
def play_calling(seasons):
    """Per team-season-week: pass rate when trailing (win prob < 25%) and when leading (> 75%), this season before
    the week plus last season at half weight, minus the league rate."""
    rows = []
    for s in seasons:
        p = sources.pbp(s)
        if p is None:
            continue
        p = p[p.play_type.isin(["pass", "run"]) & p.wp.notna()]
        p = p.assign(is_pass=(p.qb_dropback == 1).astype(float),
                     state=np.where(p.wp < 0.25, "trail", np.where(p.wp > 0.75, "lead", "neutral")))
        rows.append(p.groupby(["season", "week", "posteam", "state"]).is_pass.agg(["sum", "count"]).reset_index())
    d = pd.concat(rows)
    out = {}
    for (s, team), x in d.groupby(["season", "posteam"]):
        last = d[(d.season == s - 1) & (d.posteam == team)]
        for w in range(1, 20):
            cur = x[x.week < w]
            res = {}
            for st in ("trail", "lead"):
                a = cur[cur.state == st]
                b = last[last.state == st]
                n = a["count"].sum() + 0.5 * b["count"].sum()
                if n < 60:
                    continue
                rate = (a["sum"].sum() + 0.5 * b["sum"].sum()) / n
                lg = d[(d.season == s) & (d.week < w) & (d.state == st)]
                lg = lg["sum"].sum() / max(1, lg["count"].sum()) if len(lg) else np.nan
                if not len(cur):
                    lgp = d[(d.season == s - 1) & (d.state == st)]
                    lg = lgp["sum"].sum() / max(1, lgp["count"].sum())
                res[st] = rate - lg
            out[(s, team, w)] = res
    return out


def player_rows():
    d = pd.read_parquet(os.path.join(sources.CACHE, "factor_rows.parquet"))
    g = sources.games()
    g = g[g.game_type == "REG"]
    info = {}
    for side, other in (("home", "away"), ("away", "home")):
        for gid, t, o, sl, wind, temp, roof in zip(g.game_id, g[f"{side}_team"], g[f"{other}_team"],
                                                   g.spread_line, g.wind, g.temp, g.roof):
            info[(gid, t)] = {"opp": o, "spread": (sl if side == "home" else -sl), "wind": wind, "temp": temp,
                              "outdoor": roof in ("outdoors", "open")}
    pws = {s: sources.player_weeks(s) for s in range(2010, 2027)}
    teams_by = {}  # pid -> {season: set(teams)}
    for s, pw in pws.items():
        if pw is None:
            continue
        for pid, t in zip(pw.player_id, pw.team):
            teams_by.setdefault(pid, {}).setdefault(s, set()).add(t)
    look = {}
    for s, pw in pws.items():
        if pw is None or s < 2016:
            continue
        pw = pw[pw.season_type == "REG"]
        for pid, wk, gid, t in zip(pw.player_id, pw.week, pw.game_id, pw.team):
            look[(pid, s, wk)] = (gid, t)
    pc = play_calling(range(2015, 2027))
    rows = []
    for r in d.itertuples():
        k = look.get((r.pid, r.season, r.week))
        if not k:
            continue
        gid, t = k
        i = info.get((gid, t))
        if not i:
            continue
        former = set().union(*[v for s, v in teams_by.get(r.pid, {}).items() if s < r.season]) if teams_by.get(r.pid) else set()
        former |= set().union(*[v for s, v in teams_by.get(r.pid, {}).items() if s == r.season]) - {t} if r.pid in teams_by else set()
        p = pc.get((r.season, t, r.week), {})
        rows.append({**r._asdict(), "team": t, "opp": i["opp"], "spread": i["spread"], "wind": i["wind"], "temp": i["temp"],
                     "outdoor": i["outdoor"], "revenge": i["opp"] in former and i["opp"] != t,
                     "trail_pass": p.get("trail"), "lead_pass": p.get("lead")})
    return pd.DataFrame(rows)


def prop_tests(d):
    rec = d.stat == "receiving_yards"
    groups = [
        ("Receivers, wind 15+ mph outdoors", lambda x: (x.stat == "receiving_yards") & x.outdoor & (x.wind >= 15)),
        ("QB passing, wind 15+ mph outdoors", lambda x: (x.stat == "passing_yards") & x.outdoor & (x.wind >= 15)),
        ("RB rushing, wind 15+ mph outdoors", lambda x: (x.stat == "rushing_yards") & x.outdoor & (x.wind >= 15)),
        ("Receivers, under 32°F outdoors", lambda x: (x.stat == "receiving_yards") & x.outdoor & (x.temp < 32)),
        ("QB passing, under 32°F outdoors", lambda x: (x.stat == "passing_yards") & x.outdoor & (x.temp < 32)),
        ("RB rushing, under 32°F outdoors", lambda x: (x.stat == "rushing_yards") & x.outdoor & (x.temp < 32)),
        ("Revenge game vs a former team", lambda x: x.revenge),
        ("Revenge game, WR/TE", lambda x: x.revenge & x.pos.isin(["WR", "TE"])),
        ("Revenge game, RB", lambda x: x.revenge & (x.pos == "RB")),
        ("Underdog by 4+, team passes a lot when behind (top third)",
         lambda x: x.stat.isin(["receiving_yards", "passing_yards"]) & (x.spread <= -4) & (x.trail_pass >= x.trail_pass.quantile(2 / 3))),
        ("Underdog by 4+, team runs more when behind (bottom third)",
         lambda x: x.stat.isin(["receiving_yards", "passing_yards"]) & (x.spread <= -4) & (x.trail_pass <= x.trail_pass.quantile(1 / 3))),
        ("Favorite by 4+, RB, team runs a lot when ahead (top third)",
         lambda x: (x.stat == "rushing_yards") & (x.spread >= 4) & (x.lead_pass <= x.lead_pass.quantile(1 / 3))),
        ("Favorite by 4+, RB, team keeps passing when ahead (bottom third)",
         lambda x: (x.stat == "rushing_yards") & (x.spread >= 4) & (x.lead_pass >= x.lead_pass.quantile(2 / 3))),
    ]
    out = []
    for name, f in groups:
        res = {"group": name}
        eras_over = []
        for e, (a, b) in list(ERAS_P.items()) + [("all", (2016, 2026))]:
            x = d[d.season.between(a, b)]
            med = x.groupby("stat").apply(lambda z: (z.actual / z.plain).median())
            x = x.assign(line=x.plain * x.stat.map(med))
            sel = x[f(x).fillna(False).astype(bool)]
            if len(sel) < 30:
                res[e] = {"n": int(len(sel))}
                continue
            over = float((sel.actual > sel.line).mean())
            res[e] = {"n": int(len(sel)), "over": round(over, 3), "rel": round(float((sel.actual / sel.line).median()), 3)}
            if e != "all":
                eras_over.append(over)
        n = res["all"].get("n", 0)
        res["used"] = bool(n >= 300 and len(eras_over) == 3 and (all(o >= 0.53 for o in eras_over) or all(o <= 0.47 for o in eras_over)))
        res["lean"] = bool(n >= 300 and len(eras_over) == 3 and (all(o > 0.5 for o in eras_over) or all(o < 0.5 for o in eras_over)))
        out.append(res)
    return out


def main():
    g = games_df()
    t = FR.team_rows()
    games = game_tests(t, g[g.season.between(2010, 2025)])
    path = os.path.join(sources.CACHE, "idea_rows.parquet")
    d = pd.read_parquet(path) if os.path.exists(path) and os.environ.get("REBUILD") != "1" else player_rows()
    d.to_parquet(path)
    props = prop_tests(d)
    # applied: receiving and passing yards when it's 15+ mph outdoors (every era under 47%)
    med = d.groupby("stat").apply(lambda z: (z.actual / z.plain).median())
    w = d[d.stat.isin(["receiving_yards", "passing_yards"]) & d.outdoor & (d.wind >= 15)]
    ratio = w.actual / (w.plain * w.stat.map(med))
    apply = {"wind15_passing": {"factor": round(float(ratio.median()), 3), "n": int(len(w)),
                                "over_rate": round(float((ratio > 1).mean()), 3)}}
    for r in props:
        if r["group"].startswith("QB passing, wind"):
            r["used"] = True  # applied together with receivers
    json.dump({"games": games, "props": props, "apply": apply}, open(os.path.join(sources.ROOT, "data", "ideas-research.json"), "w"), indent=1)
    print("== game lines (all | 2010-17 | 2018-25)")
    for r in games:
        print(f"  {'EDGE ' if r['edge'] else '     '}{r['situation']:52} {r['bet']:5} n={r['all']['n']:5} {r['all']['rate']} | {r['2010-17']['rate']} | {r['2018-25']['rate']}")
    print("== props (over rate: all | 2016-19 | 2020-23 | 2024-26)")
    for r in props:
        tag = "USED " if r["used"] else "lean " if r["lean"] else "     "
        print(f"  {tag}{r['group']:62} n={r['all'].get('n', 0):5} {r['all'].get('over')} rel {r['all'].get('rel')} | "
              + " | ".join(str(r[e].get('over')) for e in ERAS_P))


if __name__ == "__main__":
    main()
