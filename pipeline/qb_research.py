"""Do pass catchers do worse than their recent form when a backup QB starts?

For every WR/TE/RB game from week 4 on, 2016-2026: the "plain" guess is his
recency-weighted average (half-life 6 games) from earlier games that season.
A game is a backup game when the team's starter (nflverse games.csv) isn't the
QB who started most of its earlier games that season. We compare actual/plain
in backup games vs normal games, by era, position, role and backup quality.
Writes data/qb-research.json.
"""
import json
import os

import numpy as np
import pandas as pd

import sources

HL = 6
WEAK_GAP = 0.15  # EPA per dropback
MIN_DROPBACKS = 100
SEASONS = range(2016, 2027)
STATS = ("receiving_yards", "receptions")


def starters(games, season):
    g = games[(games.season == season) & (games.game_type == "REG")]
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        rows.append(pd.DataFrame({"game_id": g.game_id, "week": g.week, "team": g[f"{side}_team"],
                                  "qb": g[f"{side}_qb_id"], "qb_name": g[f"{side}_qb_name"]}))
    s = pd.concat(rows).sort_values("week")
    out = []
    for t, x in s.groupby("team"):
        x = x.reset_index(drop=True)
        for i in range(len(x)):
            prev = x.qb.iloc[:i]
            usual = prev.mode().iloc[0] if len(prev) >= 3 else None
            starts = int((prev == usual).sum()) if usual else 0
            out.append({**x.iloc[i].to_dict(), "usual": usual, "usual_starts": starts,
                        "backup": usual is not None and x.qb.iloc[i] != usual,
                        "backup_start_n": int((prev == x.qb.iloc[i]).sum())})  # earlier starts by this QB
    return pd.DataFrame(out)


def qb_epa(pw_all):
    """EPA per dropback by QB and season, to rate starters vs backups."""
    q = pw_all[pw_all.attempts.fillna(0) > 0]
    g = q.groupby(["player_id", "season"]).agg(epa=("passing_epa", "sum"), db=("attempts", "sum"), sk=("sacks_suffered", "sum"))
    g["n"] = g.db + g.sk.fillna(0)
    return g.reset_index()


def rows():
    games = sources.games()
    pws, out = [], []
    for season in SEASONS:
        pw = sources.player_weeks(season)
        if pw is None:
            continue
        pw = pw[pw.season_type == "REG"]
        pws.append(pw)
    allpw = pd.concat(pws)
    qe = qb_epa(allpw)

    def qb_rate(pid, season):
        """EPA/dropback over this and the previous 2 seasons, weeks before now not tracked:
        a rough talent number, fine for sorting backups into better/worse."""
        x = qe[(qe.player_id == pid) & qe.season.between(season - 2, season)]
        n = x.n.sum()
        return float(x.epa.sum() / n) if n >= MIN_DROPBACKS else None

    for pw in pws:
        season = int(pw.season.iloc[0])
        st = starters(games, season)
        top = {}  # team's target leader before each week
        pw = pw[pw.position.isin(["WR", "TE", "RB"])].merge(st[["game_id", "team", "qb", "qb_name", "usual", "backup", "backup_start_n"]],
                                                            on=["game_id", "team"], how="inner")
        rates = {}
        for pid, g in pw.sort_values("week").groupby("player_id"):
            g = g.reset_index(drop=True)
            for i in range(3, len(g)):
                r = g.iloc[i]
                if r.week < 4 or r.usual is None or pd.isna(r.usual):
                    continue
                h = g.iloc[:i]
                usual_h = h[h.qb == r.usual]  # his games with the usual starter
                if len(usual_h) < 3:
                    continue
                wt = 0.5 ** ((len(usual_h) - 1 - np.arange(len(usual_h))) / HL)
                for stat in STATS:
                    plain = float((usual_h[stat].fillna(0).values * wt).sum() / wt.sum())
                    if plain < (2.5 if stat == "receptions" else 25):
                        continue  # prop-sized players only
                    row = {"season": season, "week": int(r.week), "pid": pid, "pos": r.position, "team": r.team,
                           "stat": stat, "plain": plain, "actual": float(r[stat] if pd.notna(r[stat]) else 0),
                           "backup": bool(r.backup), "backup_start_n": int(r.backup_start_n),
                           "tgt_share": float(np.average(usual_h.target_share.fillna(0), weights=wt))}
                    if r.backup:
                        for k, q in (("rate_usual", r.usual), ("rate_backup", r.qb)):
                            key = (q, season)
                            if key not in rates:
                                rates[key] = qb_rate(q, season)
                            row[k] = rates[key]
                    out.append(row)
        print(season, len(out))
    return pd.DataFrame(out)


def summarize(d, normal_med):
    """actual/plain for a group, and how often it beat a line that splits normal games 50/50."""
    ratio = d.actual / d.plain
    return {"n": int(len(d)), "median_ratio": round(float(ratio.median()), 3), "mean_ratio": round(float(ratio.mean()), 3),
            "over_rate": round(float((d.actual > d.plain * normal_med).mean()), 3),
            "rel_median": round(float(ratio.median() / normal_med), 3)}


def main():
    path = os.path.join(sources.CACHE, "qb_rows.parquet")
    df = pd.read_parquet(path) if os.path.exists(path) and os.environ.get("REBUILD") != "1" else rows()
    df.to_parquet(path)
    res = {}
    eras = {"2016-19": (2016, 2019), "2020-23": (2020, 2023), "2024-26": (2024, 2026)}
    for stat in STATS:
        d = df[df.stat == stat]
        R = {}
        for era, (a, b) in list(eras.items()) + [("all", (2016, 2026))]:
            e = d[d.season.between(a, b)]
            med = float((e[~e.backup].actual / e[~e.backup].plain).median())
            R[era] = {"normal": summarize(e[~e.backup], med), "backup": summarize(e[e.backup], med)}
        allmed = float((d[~d.backup].actual / d[~d.backup].plain).median())
        b = d[d.backup]
        for pos in ("WR", "TE", "RB"):
            R[f"pos_{pos}"] = summarize(b[b.pos == pos], float((d[(~d.backup) & (d.pos == pos)].actual / d[(~d.backup) & (d.pos == pos)].plain).median()))
        # role: the team's top target (25%+ share) vs the rest
        R["role_top"] = summarize(b[b.tgt_share >= 0.25], allmed)
        R["role_other"] = summarize(b[b.tgt_share < 0.25], allmed)
        # backup quality: drop-off in EPA/dropback vs the usual starter
        q = b.dropna(subset=["rate_usual", "rate_backup"]).assign(gap=lambda x: x.rate_usual - x.rate_backup)
        R["gap_big"] = summarize(q[q.gap >= 0.15], allmed)
        R["gap_small"] = summarize(q[q.gap < 0.15], allmed)
        R["no_history"] = summarize(b[b.rate_backup.isna()], allmed) if "rate_backup" in b else None
        # first start vs later starts (markets and coaches adjust)
        R["first_start"] = summarize(b[b.backup_start_n == 0], allmed)
        R["later_start"] = summarize(b[b.backup_start_n >= 1], allmed)
        res[stat] = R
    # What the app applies: WR/RB with a clearly weaker backup (EPA/dropback 0.15+ worse
    # than the usual starter, or under 100 dropbacks in 3 seasons). Kept only if every era agrees.
    apply = {}
    for stat in STATS:
        d = df[df.stat == stat]
        per_era = []
        for era, (a, b_) in eras.items():
            e = d[d.season.between(a, b_)]
            med = float((e[~e.backup].actual / e[~e.backup].plain).median())
            g = e[e.backup & (e.pos != "TE")]
            g = g[(g.rate_backup.isna()) | (g.rate_usual - g.rate_backup >= WEAK_GAP)]
            per_era.append({"era": era, "n": int(len(g)), "rel": round(float((g.actual / g.plain).median() / med), 3),
                            "over_rate": round(float((g.actual > g.plain * med).mean()), 3)})
        n = sum(x["n"] for x in per_era)
        rel = sum(x["rel"] * x["n"] for x in per_era) / n
        if all(x["rel"] < 0.95 and x["over_rate"] < 0.47 for x in per_era):
            apply[stat] = {"factor": round(rel, 3), "eras": per_era}
    res["apply"] = apply
    json.dump(res, open(os.path.join(sources.ROOT, "data", "qb-research.json"), "w"), indent=1)
    print("APPLY", json.dumps(apply))
    for stat, R in res.items():
        if stat == "apply":
            continue
        print("\n==", stat)
        for k, v in R.items():
            if isinstance(v, dict) and "normal" in v:
                print(f"{k:10} normal {v['normal']}  |  backup {v['backup']}")
            else:
                print(f"{k:12} {v}")


if __name__ == "__main__":
    main()
