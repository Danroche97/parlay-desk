"""Player props from The Odds API (optional: set ODDS_API_KEY).

Each prop is priced by the market (no-vig) and by a simple projection: the
player's recent games (recent ones count more), nudged by what the opponent
allows to his position and by teammates being out.

Credits: one call per game, 4 markets each, so about 60 credits for a Sunday
slate. The free plan has 500 a month, so props are only fetched when
FETCH_PROPS=1 (the Sunday-morning run sets it) and reused from data/props-raw.json otherwise.
"""
import json
import os
import re
import time

import numpy as np
import pandas as pd

import sources
from model import no_vig, norm_cdf

MARKETS = {
    "player_pass_yds": ("passing_yards", "Pass yds"),
    "player_rush_yds": ("rushing_yards", "Rush yds"),
    "player_reception_yds": ("receiving_yards", "Rec yds"),
    "player_receptions": ("receptions", "Receptions"),
}
BOOKS = ["draftkings", "fanduel", "betmgm", "caesars"]
CACHE = os.path.join(sources.ROOT, "data", "props-raw.json")  # committed, so later runs reuse it
W = 0.05  # model weight: no free history of real prop lines to test it against, so it barely votes


def _norm(n):
    n = re.sub(r"[^a-z ]", "", (n or "").lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n).strip()


def fetch(games):
    if os.environ.get("FETCH_PROPS") != "1" and os.path.exists(CACHE):
        return json.load(open(CACHE)), "cached"
    if not os.environ.get("ODDS_API_KEY"):
        return None, "off (no ODDS_API_KEY)"
    events = sources.odds_api("sports/americanfootball_nfl/events") or []
    want = {(g["home_name"], g["away_name"]): g for g in games if g["day"] in ("Sunday", "Monday")}
    out = {}
    for e in events:
        g = want.get((e["home_team"], e["away_team"]))
        if not g:
            continue
        try:
            out[g["id"]] = sources.odds_api(f"sports/americanfootball_nfl/events/{e['id']}/odds",
                                            regions="us", markets=",".join(MARKETS), oddsFormat="american",
                                            bookmakers=",".join(BOOKS))
        except Exception as ex:
            print("props fetch failed for", g["name"], ex)
    os.makedirs(sources.CACHE, exist_ok=True)
    json.dump({"fetched": time.time(), "events": out}, open(CACHE, "w"))
    return {"fetched": time.time(), "events": out}, "fresh"


def offers(event):
    """{(player, market, point): {"over": odds, "under": odds, "book": key}}, best book first."""
    res = {}
    books = {b["key"]: b for b in event.get("bookmakers", [])}
    for bk in BOOKS:
        b = books.get(bk)
        if not b:
            continue
        for m in b.get("markets", []):
            for o in m.get("outcomes", []):
                key = (o.get("description"), m["key"], o.get("point"))
                slot = res.setdefault(key, {"book": bk})
                if slot["book"] != bk:
                    continue
                slot[o["name"].lower()] = o["price"]
    return res


HALF_LIFE = 6  # games; tested in pipeline/research.py: shorter "hot hand" weighting predicted worse
# Calibration so the chances match how often props really hit. A typical game sits
# below a player's average (a few big games pull it up), and outcomes vary more
# than his own history shows. (centre x, spread x), fit on 2025 player games and
# checked on 2026; before this, "80%" props hit about 65-70%.
CALIB = {"receptions": (0.80, 1.2), "receiving_yards": (0.84, 1.4), "rushing_yards": (0.90, 1.2), "passing_yards": (1.0, 1.0)}


def project(players, pid, stat, opp, pos, S, bump=None):
    """Projection = half recent-weighted average, half (per-snap rate x snap share
    over the last 2 games), then opponent and teammate adjustments."""
    g = players[players.player_id == pid].sort_values("week")
    vals = g[stat].fillna(0).values.astype(float)
    if len(vals) < 3:
        return None
    wts = 0.5 ** ((len(vals) - 1 - np.arange(len(vals))) / HALF_LIFE)
    avg = float((vals * wts).sum() / wts.sum())
    sd = float(max(np.sqrt(((vals - vals.mean()) ** 2 * wts).sum() / wts.sum()), 0.35 * avg, 1.2 if stat == "receptions" else 12))
    mean = avg
    why = [f"{len(vals)} games, weighted avg {avg:.1f}"]
    last3 = float(vals[-3:].mean())
    if abs(last3 - vals.mean()) >= max(0.25 * vals.mean(), 1 if stat == "receptions" else 10):
        why.append(f"last 3 games {last3:.1f} vs {vals.mean():.1f} season ({'hot' if last3 > vals.mean() else 'cold'} streak, not weighted extra)")
    if len(S.snap):
        sn = S.snap[S.snap.player_id == pid].merge(g[["game_id", stat]], on="game_id")
        if len(sn) >= 3:
            w2 = 0.5 ** ((len(sn) - 1 - np.arange(len(sn))) / HALF_LIFE)
            rate = float((sn[stat].fillna(0).values * w2).sum() / max(1e-6, (sn.offense_pct.values * w2).sum()))
            recent = float(sn.offense_pct.tail(2).mean())
            mean = 0.5 * avg + 0.5 * rate * recent
            if abs(recent - sn.offense_pct.mean()) >= 0.1:
                why.append(f"snap share {recent:.0%} last 2 games vs {sn.offense_pct.mean():.0%} season")
    # opponent: yards allowed to the position vs league, pulled halfway to average
    if stat != "receptions":
        pl = players
        allowed = pl[pl.position == pos].groupby(["opponent_team", "game_id"])[stat].sum().groupby("opponent_team").mean()
        if opp in allowed.index and allowed.mean() > 0:
            f = 1 + 0.5 * (allowed[opp] / allowed.mean() - 1)
            mean *= f
            why.append(f"{opp} allows {allowed[opp]:.0f} {pos} {stat.replace('_', ' ')}/game vs {allowed.mean():.0f} avg (x{f:.2f})")
    if bump is not None:
        mean = 0.5 * mean + 0.5 * bump[0]
        why.append(bump[1])
    c, k = CALIB.get(stat, (0.9, 1.3))
    return mean * c, sd * k, why


def build(games, players, S, week, sd_total):
    if players is None:
        return [], "off (no player data)"
    data, status = fetch(games)
    if not data:
        return [], status
    legs = []
    byid = {g["id"]: g for g in games}
    for gid, ev in (data.get("events") or {}).items():
        g = byid.get(gid)
        if not g or not ev:
            continue
        roster = players[players.team.isin([g["home"], g["away"]])].drop_duplicates("player_id")
        names = {_norm(n): (pid, t, p) for n, pid, t, p in zip(roster.player_display_name, roster.player_id, roster.team, roster.position)}
        for (who, mkey, point), o in offers(ev).items():
            if point is None or "over" not in o or "under" not in o:
                continue
            hit = names.get(_norm(who))
            if not hit:
                continue
            pid, team, pos = hit
            stat, label = MARKETS[mkey]
            opp = g["away"] if team == g["home"] else g["home"]
            bump = None
            for n in g["next_man_up"]:
                if n["team"] != team:
                    continue
                for m in n["mates"]:
                    if _norm(m["name"]) == _norm(who) and stat in m:
                        bump = (m[stat][1], f"Without {n['out']} ({n['games_missed']} games): {m[stat][1]} vs {m[stat][0]} with him")
            pr = project(players, pid, stat, opp, pos, S, bump)
            if not pr:
                continue
            mean, sd, why = pr
            p_over_mkt = no_vig(o["over"], o["under"])[0]
            p_over = 1 - norm_cdf((point - mean) / sd)
            for side, odds, pm, pmod in (("Over", o["over"], p_over_mkt, p_over), ("Under", o["under"], 1 - p_over_mkt, 1 - p_over)):
                p = (1 - W) * pm + W * pmod
                sl = S.snap_line(pid)
                snap_note = {"before": sl[0], "now": sl[1]} if sl and sl[2] >= 4 and abs(sl[1] - sl[0]) >= 0.1 else None
                legs.append({"game": f"{g['away']} @ {g['home']}", "game_id": gid, "day": g["day"], "kind": "prop",
                             "player": who, "team": team, "proj": round(mean, 1), "line": point, "snap_note": snap_note,
                             "label": f"{who} {side} {point:g} {label}", "odds": float(odds), "book": o["book"],
                             "eligible": odds >= -150, "p_market": round(pm, 4), "p_model": round(pmod, 4),
                             "p": round(p, 4), "agree": pmod >= 0.5,
                             "why": f"Typical game {mean:.1f} ({'; '.join(why)})"})
    age = (time.time() - data.get("fetched", time.time())) / 3600
    return legs, f"{status}, {len(legs)} prop bets, fetched {age:.0f}h ago"
