"""Which player metrics help predict props? Writes data/prop-research.json.

For every player-game from week 4 on (2024-2026), rebuild the app's projection
using only games before it, then ask whether a candidate metric moves the guess
closer to what really happened. Fit on earlier seasons, scored on a later one:
  fold A: fit 2024 -> test 2025 (the only fold for route data, which stops after 2025)
  fold B: fit 2024+2025 -> test 2026
"Lean" = when the metric pushes the projection 8%+ away from the plain one, how
often the real number landed on that side of the plain one. The plain projection
stands in for the sportsbook line (books set prop lines close to recent form);
there's no free history of real prop lines, so this is the closest honest test.
"""
import json
import os

import numpy as np
import pandas as pd

import sources

HL = 6
SEASONS = (2024, 2025, 2026)
STATS = {  # stat: positions
    "receiving_yards": ("WR", "TE", "RB"),
    "receptions": ("WR", "TE", "RB"),
    "rushing_yards": ("RB", "QB"),
    "passing_yards": ("QB",),
}


def _norm(s):
    s = s.fillna("").str.lower().str.replace(r"[^a-z ]", "", regex=True)
    return s.str.replace(r"\b(jr|sr|ii|iii|iv|v)\b", "", regex=True).str.strip()


def team_weeks(pbp):
    """Per team-game: offense volume and what the defense allowed."""
    p = pbp[pbp.play_type.isin(["pass", "run"])].copy()
    p["db"] = p.qb_dropback.fillna(0)
    p["carry"] = ((p.rush == 1) & (p.qb_scramble.fillna(0) == 0)).astype(int)
    off = p.groupby(["season", "week", "game_id", "posteam"]).agg(
        dropbacks=("db", "sum"), carries=("carry", "sum"), plays=("epa", "size")).reset_index()
    pa = p[p.db == 1].groupby(["season", "week", "defteam"]).agg(def_pass_epa=("epa", "mean"), def_pass_n=("epa", "size"))
    ru = p[p.carry == 1].groupby(["season", "week", "defteam"]).agg(def_rush_epa=("epa", "mean"), def_rush_n=("epa", "size"))
    d = pa.join(ru).reset_index()
    pr = p[p.db == 1].assign(pr=lambda x: x.qb_hit.fillna(0) + x.sack.fillna(0) > 0)
    d = d.merge(pr.groupby(["season", "week", "defteam"]).pr.mean().rename("def_hit_rate").reset_index())
    # run blocking: adjusted line yards per designed run (see ol_research.py), for and against
    import ol_research
    ru = p[(p.play_type == "run") & (p.carry == 1) & p.yards_gained.notna()].assign(aly=lambda x: ol_research.aly(x.yards_gained))
    d = d.merge(ru.groupby(["season", "week", "defteam"]).aly.mean().rename("def_aly").reset_index(), how="left")
    d = d.merge(ru.groupby(["season", "week", "posteam"]).aly.mean().rename("off_aly").reset_index()
                .rename(columns={"posteam": "defteam"}), how="left")
    return off.rename(columns={"posteam": "team", "dropbacks": "tm_db", "carries": "tm_car", "plays": "tm_plays"}), d.rename(columns={"defteam": "team"})


def routes(season, pbp):
    """Dropbacks each player was on the field for (a stand-in for routes run)."""
    part = sources.participation(season)
    if part is None:
        return None
    db = pbp[(pbp.season == season) & (pbp.qb_dropback == 1)][["game_id", "play_id"]]
    m = part.rename(columns={"nflverse_game_id": "game_id"}).merge(db, on=["game_id", "play_id"])
    m = m.assign(pid=m.offense_players.str.split(";")).explode("pid")
    return m.groupby(["game_id", "pid"]).size().rename("routes").reset_index().rename(columns={"pid": "player_id"})


def prior(series_by_week, weeks, hl=HL):
    """Recency-weighted mean of values from weeks before each week (same season)."""
    out = []
    for w in weeks:
        s = series_by_week[series_by_week.index < w]
        if not len(s):
            out.append(np.nan)
            continue
        wt = 0.5 ** ((s.index.max() - s.index.values) / hl)
        out.append(float((s.values * wt).sum() / wt.sum()))
    return out


def build_rows():
    games = sources.games()
    games = games[(games.game_type == "REG") & games.season.isin(SEASONS)]
    rows = []
    for season in SEASONS:
        pbp = sources.pbp(season)
        pw = sources.player_weeks(season)
        if pw is None or pbp is None:
            continue
        pw = pw[pw.season_type == "REG"]
        off, dfn = team_weeks(pbp)
        sn = sources.snaps(season)
        if sn is not None:
            pw = pw.assign(k=_norm(pw.player_display_name)).merge(
                sn.assign(k=_norm(sn.player))[["game_id", "team", "k", "offense_pct"]], on=["game_id", "team", "k"], how="left")
        else:
            pw["offense_pct"] = np.nan
        rt = routes(season, pbp)
        pw = pw.merge(rt, on=["game_id", "player_id"], how="left") if rt is not None else pw.assign(routes=np.nan)
        pw = pw.merge(off, on=["season", "week", "game_id", "team"], how="left")
        if rt is not None:
            pw["routes"] = pw.routes.fillna(0)

        g = games[games.season == season]
        home = g[["game_id", "home_team", "spread_line", "total_line", "wind", "roof"]]
        pw = pw.merge(home, on="game_id", how="left")
        pw["is_home"] = (pw.team == pw.home_team).astype(int)
        sign = np.where(pw.is_home == 1, 1, -1)
        pw["spread"] = sign * pw.spread_line  # + = this team favored
        pw["implied"] = pw.total_line / 2 + pw.spread / 2
        pw["wind15"] = ((pw.roof.isin(["outdoors", "open"])) & (pw.wind.fillna(0) >= 15)).astype(int)

        weeks = sorted(pw.week.unique())
        # team volume before each week
        tv = {}
        for t, x in off.groupby("team"):
            x = x.set_index("week").sort_index()
            tv[t] = {c: dict(zip(weeks, prior(x[c], weeks))) for c in ("tm_db", "tm_car", "tm_plays")}
        dv = {}
        for t, x in dfn.groupby("team"):
            x = x.set_index("week").sort_index()
            dv[t] = {c: dict(zip(weeks, prior(x[c], weeks, hl=10))) for c in ("def_pass_epa", "def_rush_epa", "def_hit_rate", "def_aly", "off_aly")}
        league = {c: dfn.groupby("week")[c].mean().mean() for c in ("def_pass_epa", "def_rush_epa", "def_hit_rate", "def_aly", "off_aly")}

        # yards allowed to each position, before each week
        allowed = {}
        for stat, poss in STATS.items():
            for pos in poss:
                a = pw[pw.position == pos].groupby(["opponent_team", "week"])[stat].sum().reset_index()
                for w in weeks:
                    b = a[a.week < w]
                    if not len(b):
                        continue
                    m = b.groupby("opponent_team")[stat].mean()
                    allowed[(stat, pos, w)] = (m / m.mean()).to_dict()

        for pid, pg in pw.sort_values("week").groupby("player_id"):
            pg = pg.reset_index(drop=True)
            pos = pg.position.iloc[0]
            for i in range(3, len(pg)):
                r = pg.iloc[i]
                if r.week < 4:
                    continue
                h = pg.iloc[:i]
                wt = 0.5 ** ((len(h) - 1 - np.arange(len(h))) / HL)
                W = lambda c: float((h[c].fillna(0).values * wt).sum() / wt.sum())
                t = r.team
                vol = {c: tv.get(t, {}).get(c, {}).get(r.week, np.nan) for c in ("tm_db", "tm_car", "tm_plays")}
                dd = {c: dv.get(r.opponent_team, {}).get(c, {}).get(r.week, np.nan) for c in league}
                base = dict(season=season, week=int(r.week), pid=pid, pos=pos, team=t)
                for stat, poss in STATS.items():
                    if pos not in poss:
                        continue
                    avg = W(stat)
                    if avg <= (1 if stat == "receptions" else 8):
                        continue  # bit players never get props
                    snap_ok = h.offense_pct.notna().sum() >= 3
                    plain = avg
                    if snap_ok:
                        hs = h[h.offense_pct.notna()]
                        w2 = 0.5 ** ((len(hs) - 1 - np.arange(len(hs))) / HL)
                        rate = (hs[stat].fillna(0).values * w2).sum() / max(1e-6, (hs.offense_pct.values * w2).sum())
                        plain = 0.5 * avg + 0.5 * rate * hs.offense_pct.tail(2).mean()
                    f_opp = allowed.get((stat, pos, r.week), {}).get(r.opponent_team, 1.0)
                    proj = plain * (1 + 0.5 * (f_opp - 1)) if stat != "receptions" else plain
                    row = dict(base, stat=stat, actual=float(r[stat] if pd.notna(r[stat]) else 0), proj=proj, plain=plain,
                               opp_pos=f_opp, n_games=len(h))
                    # volume: share of team volume x the team's usual volume
                    tgt_sh = (h.targets.fillna(0).values * wt).sum() / max(1e-6, (h.tm_db.fillna(0).values * wt).sum())
                    car_sh = (h.carries.fillna(0).values * wt).sum() / max(1e-6, (h.tm_car.fillna(0).values * wt).sum())
                    if stat == "receiving_yards":
                        ypt = W("receiving_yards") / max(1e-6, W("targets"))
                        row["volume"] = tgt_sh * vol["tm_db"] * ypt
                        row["adot"] = W("receiving_air_yards") / max(1e-6, W("targets"))
                    elif stat == "receptions":
                        row["volume"] = tgt_sh * vol["tm_db"] * W("receptions") / max(1e-6, W("targets"))
                        row["adot"] = W("receiving_air_yards") / max(1e-6, W("targets"))
                    elif stat == "rushing_yards":
                        row["volume"] = car_sh * vol["tm_car"] * W("rushing_yards") / max(1e-6, W("carries"))
                    elif stat == "passing_yards":
                        row["volume"] = vol["tm_db"] * W("passing_yards") / max(1e-6, W("tm_db"))
                    if stat in ("receiving_yards", "receptions") and h.routes.notna().any() and season <= 2025:
                        rr = W("routes")
                        if rr > 3:
                            per_route = W(stat) / rr
                            rp = h.routes.fillna(0).tail(2).sum() / max(1, h.tm_db.fillna(0).tail(2).sum())
                            row["routes"] = per_route * rp * vol["tm_db"]
                        row["wopr"] = W("wopr") if "wopr" in h else np.nan
                    row["tgt_trend"] = (h.target_share.fillna(0).tail(2).mean() - W("target_share")) if stat in ("receiving_yards", "receptions") else np.nan
                    row["implied"] = r.implied
                    row["spread"] = r.spread
                    row["wind15"] = r.wind15
                    row["is_home"] = r.is_home
                    row["opp_pass_epa"] = dd["def_pass_epa"] - league["def_pass_epa"]
                    row["opp_rush_epa"] = dd["def_rush_epa"] - league["def_rush_epa"]
                    row["opp_hit_rate"] = dd["def_hit_rate"] - league["def_hit_rate"]
                    row["opp_run_aly"] = dd["def_aly"] - league["def_aly"]
                    own = {c: dv.get(t, {}).get(c, {}).get(r.week, np.nan) for c in ("off_aly",)}
                    row["own_line_aly"] = own["off_aly"] - league["off_aly"]
                    row["team_plays"] = vol["tm_plays"]
                    rows.append(row)
        print(season, len(rows))
    return pd.DataFrame(rows)


# Each candidate is turned into a multiplier-style input: log(candidate / plain) for
# alternative projections, raw value for context numbers.
RATIO = ("volume", "routes")
CONTEXT = ("opp_run_aly", "own_line_aly", "opp_pos", "opp_pass_epa", "opp_rush_epa", "opp_hit_rate", "implied", "spread", "wind15", "is_home",
           "team_plays", "adot", "wopr", "tgt_trend")
LABELS = {
    "opp_run_aly": "Opponent run defense (line yards allowed per run)",
    "own_line_aly": "His O-line's run blocking (line yards per run)",
    "opp_pos": "Opponent vs this position (what it allows per game)",
    "volume": "Volume: share of team targets/carries x team's usual plays",
    "routes": "Routes run: per-route production x recent route share (2024-25 only)",
    "opp_pass_epa": "Opponent pass defense (EPA per dropback allowed)",
    "opp_rush_epa": "Opponent run defense (EPA per carry allowed)",
    "opp_hit_rate": "Opponent pass rush (QB hit/sack rate)",
    "implied": "Vegas implied team total",
    "spread": "Point spread (game script: favored or not)",
    "wind15": "Wind 15+ mph outdoors",
    "is_home": "Home game",
    "team_plays": "Team pace (plays per game)",
    "adot": "Depth of target (aDOT)",
    "wopr": "WOPR (target share + air-yard share)",
    "tgt_trend": "Target share last 2 games vs usual",
}


def _x(df, feat):
    if feat in RATIO:
        return np.log(np.clip(df[feat], 0.5, None) / np.clip(df.plain, 0.5, None))
    if feat == "opp_pos":
        return df.opp_pos - 1
    return df[feat]


# only players big enough to get a prop line
PROP_FLOOR = {"receiving_yards": 25, "receptions": 2.5, "rushing_yards": 30, "passing_yards": 170}


def _score(tr, te, feats):
    """Fit actual ~ plain*(a + sum b*x) on train; score on test."""
    X = lambda d: np.c_[[d.plain.values] + [d.plain.values * _x(d, f).values for f in feats]].T
    b = np.linalg.lstsq(X(tr), tr.actual.values, rcond=None)[0]
    b0 = np.linalg.lstsq(np.c_[tr.plain.values], tr.actual.values, rcond=None)[0]
    p0, p1 = te.plain.values * b0[0], X(te) @ b
    mae0, mae1 = np.abs(te.actual - p0).mean(), np.abs(te.actual - p1).mean()
    # the "line": plain projection scaled so half of all games go over it
    line = p0 * np.median(te.actual.values / np.maximum(p0, 1e-6))
    lean = p1 / np.maximum(p0, 1e-6) - 1
    lo, hi = np.quantile(lean, [0.2, 0.8])
    pick = (lean <= lo) | (lean >= hi)  # the 40% of games where the metric leans hardest
    right = np.where(lean[pick] > 0, te.actual.values[pick] > line[pick], te.actual.values[pick] < line[pick])
    return {"n": int(len(te)), "mae_plain": round(float(mae0), 2), "mae_with": round(float(mae1), 2),
            "gain_pct": round(100 * float((mae0 - mae1) / mae0), 2), "coef": [round(float(x), 3) for x in b[1:]],
            "lean_n": int(pick.sum()), "lean_hit": round(float(right.mean()), 3)}


def evaluate(df):
    out = []
    folds = {"A": ((2024,), 2025), "B": ((2024, 2025), 2026)}
    df = df[df.apply(lambda r: r.plain >= PROP_FLOOR[r.stat], axis=1)]
    for stat in STATS:
        d0 = df[df.stat == stat]
        for feat in ("opp_pos",) + RATIO + tuple(c for c in CONTEXT if c != "opp_pos"):
            res = {"stat": stat, "feature": feat, "label": LABELS[feat]}
            for fname, (train, test) in folds.items():
                if feat not in d0:
                    continue
                d = d0[d0[feat].notna() & np.isfinite(d0[feat])]
                tr, te = d[d.season.isin(train)], d[d.season == test]
                if len(tr) < 200 or len(te) < 150:
                    continue
                res[fname] = _score(tr, te, [feat])
            if "A" in res or "B" in res:
                out.append(res)
    return out


# What the app uses, per stat: chosen because the mix beat the plain projection in
# both test seasons (fit 2024 -> test 2025, fit 2024-25 -> test 2026).
CHOSEN = {
    "receiving_yards": ["volume", "opp_pos"],
    "receptions": ["opp_pos", "volume", "adot"],
    "rushing_yards": ["spread", "opp_pass_epa", "opp_run_aly", "own_line_aly"],
    "passing_yards": ["implied", "team_plays", "is_home", "opp_hit_rate"],
}


def fit_model(df):
    """Coefficients for the app, fit on every season: multiplier = (a + sum b*x) / a0."""
    df = df[df.apply(lambda r: r.plain >= PROP_FLOOR[r.stat], axis=1)]
    model, checks = {}, []
    for stat, feats in CHOSEN.items():
        d = df[df.stat == stat].dropna(subset=feats)
        X = np.c_[[d.plain.values] + [d.plain.values * _x(d, f).values for f in feats]].T
        b = np.linalg.lstsq(X, d.actual.values, rcond=None)[0]
        a0 = np.linalg.lstsq(np.c_[d.plain.values], d.actual.values, rcond=None)[0][0]
        model[stat] = {"features": feats, "a0": round(float(a0), 4), "a": round(float(b[0]), 4),
                       "b": [round(float(x), 5) for x in b[1:]], "n": int(len(d))}
        for f, (tr, te) in {"A": ((2024,), 2025), "B": ((2024, 2025), 2026)}.items():
            checks.append({"stat": stat, "fold": f, "features": feats, **_score(d[d.season.isin(tr)], d[d.season == te], feats)})
    return model, checks


def main():
    path = os.path.join(sources.CACHE, "prop_rows.parquet")
    if os.path.exists(path) and os.environ.get("REBUILD") != "1":
        df = pd.read_parquet(path)
    else:
        df = build_rows()
        df.to_parquet(path)
    res = evaluate(df)
    model, checks = fit_model(df)
    json.dump(model, open(os.path.join(sources.ROOT, "data", "prop-model.json"), "w"), indent=1)
    json.dump({"rows": int(len(df)), "tests": res, "chosen": checks},
              open(os.path.join(sources.ROOT, "data", "prop-research.json"), "w"), indent=1)
    for c in checks:
        print("CHOSEN", c["stat"], c["fold"], c["gain_pct"], c["lean_hit"])
    for r in res:
        line = f"{r['stat']:16} {r['feature']:13}"
        for f in ("A", "B"):
            if f in r:
                x = r[f]
                line += f" | {f}: n={x['n']:5} gain {x['gain_pct']:+5.2f}% coef {x['coef'][0]:+.3f} lean {x['lean_hit']} ({x['lean_n']})"
        print(line)


if __name__ == "__main__":
    main()
