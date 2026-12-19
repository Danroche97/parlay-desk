"""Player props from The Odds API (optional: set ODDS_API_KEY).

Each prop is priced by the market (no-vig) and by a simple projection: the
player's recent games (recent ones count more), nudged by what the opponent
allows to his position and by teammates being out.

Credits: one call per game, 4 markets each, so about 60 credits for a Sunday
slate. The free plan has 500 a month, so props are only fetched when
FETCH_PROPS is set, and reused from data/props-raw.json otherwise:
  FETCH_PROPS=1    every parlay game (Sat/Sun/Mon) that hasn't kicked off (Sunday-morning run)
  FETCH_PROPS=sat  the same, but only in weeks with a Saturday game still to play
                   (Saturday-morning run, late season); otherwise no credits are spent
Late in the season the parlay covers Saturday and Sunday games, so Saturday counts.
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


PARLAY_DAYS = ("Saturday", "Sunday", "Monday")


def _upcoming(games):
    now = time.time()
    return [g for g in games if g["day"] in PARLAY_DAYS
            and pd.Timestamp(g["kickoff"]).timestamp() > now]


def fetch(games):
    mode = os.environ.get("FETCH_PROPS", "0")
    cached = json.load(open(CACHE)) if os.path.exists(CACHE) else None
    upcoming = _upcoming(games)
    if mode == "sat" and not any(g["day"] == "Saturday" for g in upcoming):
        print("no Saturday games to play: skipping the Saturday props pull")
        mode = "0"
    if mode not in ("1", "sat"):
        return cached, "cached"
    if not os.environ.get("ODDS_API_KEY"):
        return cached, "off (no ODDS_API_KEY)"
    events = sources.odds_api("sports/americanfootball_nfl/events") or []
    want = {(g["home_name"], g["away_name"]): g for g in upcoming}
    on_slate = {g["id"] for g in games}
    # keep earlier pulls for games on this slate (e.g. Saturday's after it kicks off)
    out = {k: v for k, v in ((cached or {}).get("events") or {}).items() if k in on_slate}
    pulled = (cached or {}).get("pulled", {})
    pulled = {k: v for k, v in pulled.items() if k in on_slate}
    for e in events:
        g = want.get((e["home_team"], e["away_team"]))
        if not g:
            continue
        try:
            out[g["id"]] = sources.odds_api(f"sports/americanfootball_nfl/events/{e['id']}/odds",
                                            regions="us", markets=",".join(MARKETS), oddsFormat="american",
                                            bookmakers=",".join(BOOKS))
            pulled[g["id"]] = time.time()
        except Exception as ex:
            print("props fetch failed for", g["name"], ex)
    data = {"fetched": time.time(), "pulled": pulled, "events": out}
    json.dump(data, open(CACHE, "w"))
    return data, "fresh"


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


MODEL_PATH = os.path.join(sources.ROOT, "data", "prop-model.json")
MODEL = json.load(open(MODEL_PATH)) if os.path.exists(MODEL_PATH) else {}
# plain-English names for the "why" text
FEAT_TEXT = {
    "volume": "his usual share of the team's targets/carries x how often the team throws/runs",
    "opp_pos": "what the defense allows to his position",
    "adot": "how far downfield he's targeted",
    "spread": "game script (favorites run more)",
    "opp_pass_epa": "the opponent's pass defense",
    "implied": "the team's Vegas implied points",
    "team_plays": "team pace",
    "is_home": "home field",
    "opp_hit_rate": "the opponent's pass rush",
    "opp_run_aly": "the opponent's run defense (line yards allowed)",
    "own_line_aly": "his O-line's run blocking (a strong line is already in his average, and then some)",
}


FACTORS_PATH = os.path.join(sources.ROOT, "data", "factors-research.json")
RETURNING = (json.load(open(FACTORS_PATH)).get("apply") or {}).get("returning_2plus") if os.path.exists(FACTORS_PATH) else None


def missed_games(players, g, team):
    """Team games since his last game (byes don't count): he's coming back if this is 1+."""
    weeks = set(players[players.team == team].week.unique())
    return sum(1 for w in weeks if w > g.week.max())


IDEAS_PATH = os.path.join(sources.ROOT, "data", "ideas-research.json")
WIND = (json.load(open(IDEAS_PATH)).get("apply") or {}).get("wind15_passing") if os.path.exists(IDEAS_PATH) else None


QB_PATH = os.path.join(sources.ROOT, "data", "qb-research.json")
QB_APPLY = (json.load(open(QB_PATH)).get("apply") or {}) if os.path.exists(QB_PATH) else {}


def qb_context(season):
    """QB EPA per dropback over 3 seasons, and each game's starter, as in qb_research."""
    import qb_research as Q
    pws = [x for x in (sources.player_weeks(s) for s in (season - 2, season - 1, season)) if x is not None]
    if not pws:
        return None
    qe = Q.qb_epa(pd.concat(pws))
    rate = {}
    for pid, x in qe.groupby("player_id"):
        n = x.n.sum()
        rate[pid] = float(x.epa.sum() / n) if n >= Q.MIN_DROPBACKS else None
    g = sources.games()
    g = g[g.season == season]
    start = {}
    for side in ("home", "away"):
        start.update({(gid, t): q for gid, t, q in zip(g.game_id, g[f"{side}_team"], g[f"{side}_qb_id"])})
    return {"rate": rate, "start": start, "weak_gap": Q.WEAK_GAP}


def backup_factor(g, stat, pos, team, game, qctx):
    """(multiplier, reason) when a clearly weaker QB starts for a WR/RB's team."""
    a = QB_APPLY.get(stat)
    q = (game or {}).get("qbs", {}).get(team)
    if not a or not q or not qctx or pos not in ("WR", "RB") or not q.get("id") or q["id"] == q.get("usual"):
        return 1.0, None
    r_new, r_old = qctx["rate"].get(q["id"]), qctx["rate"].get(q["usual"])
    if r_new is not None and (r_old is None or r_old - r_new < qctx["weak_gap"]):
        return 1.0, None  # backup about as good: no consistent effect in testing
    # his recent games already played with this QB count against the drop
    wt = 0.5 ** ((len(g) - 1 - np.arange(len(g))) / HALF_LIFE)
    with_usual = np.array([qctx["start"].get((gid, team)) == q["usual"] for gid in g.game_id], dtype=float)
    share = float((with_usual * wt).sum() / wt.sum())
    f = 1 - (1 - a["factor"]) * share
    if f > 0.98:
        return 1.0, None
    who = q.get("name") or "a backup"
    return f, f"{who} starting for {q.get('usual_name') or 'the usual QB'}: WRs/RBs have done about {1 - a['factor']:.0%} worse with a clearly weaker backup (-{1 - f:.0%} here)"


def context(S):
    """Team volume and opponent defense going into next week, same math as prop_research."""
    import prop_research as R
    if not len(S.p):
        return {}
    off, dfn = R.team_weeks(S.p)
    nxt = int(S.p.week.max()) + 1
    ctx = {"off": {}, "def": {}, "weekly": off}
    for t, x in off.groupby("team"):
        x = x.set_index("week").sort_index()
        ctx["off"][t] = {c: R.prior(x[c], [nxt])[0] for c in ("tm_db", "tm_car", "tm_plays")}
    league = {c: dfn.groupby("week")[c].mean().mean() for c in ("def_pass_epa", "def_rush_epa", "def_hit_rate", "def_aly", "off_aly")}
    for t, x in dfn.groupby("team"):
        x = x.set_index("week").sort_index()
        ctx["def"][t] = {c: R.prior(x[c], [nxt], hl=10)[0] - league[c] for c in league}
    d = pd.DataFrame(ctx["def"]).T
    ctx["ranks"] = {t: {"line": int(d.off_aly.rank(ascending=False)[t]), "run_d": int(d.def_aly.rank()[t])}
                    for t in d.index if pd.notna(d.off_aly[t]) and pd.notna(d.def_aly[t])}
    return ctx


def _features(g, stat, ctx, team, opp, f_opp, game):
    """The inputs prop_research tested, for one player going into this game."""
    wk = ctx.get("weekly")
    if wk is None:
        return {}
    h = g.merge(wk[["game_id", "team", "tm_db", "tm_car"]], on=["game_id", "team"], how="left")
    wt = 0.5 ** ((len(h) - 1 - np.arange(len(h))) / HALF_LIFE)
    W = lambda c: float((h[c].fillna(0).values * wt).sum() / wt.sum()) if c in h else 0.0
    vol = ctx["off"].get(team, {})
    dd = ctx["def"].get(opp, {})
    L = game.get("lines") or {}
    home = team == game["home"]
    hs = L.get("home_spread") if home else L.get("away_spread")
    spread = -hs if hs is not None else None  # + = this team favored
    f = {"opp_pos": f_opp - 1, "is_home": int(home), "team_plays": vol.get("tm_plays"),
         "opp_pass_epa": dd.get("def_pass_epa"), "opp_hit_rate": dd.get("def_hit_rate"), "spread": spread,
         "opp_run_aly": dd.get("def_aly"), "own_line_aly": ctx["def"].get(team, {}).get("off_aly"),
         "implied": (L["total"] / 2 + spread / 2) if L.get("total") and spread is not None else None}
    tgt_sh = W("targets") / max(1e-6, W("tm_db"))
    if stat == "receiving_yards":
        f["volume"] = tgt_sh * vol.get("tm_db", np.nan) * W("receiving_yards") / max(1e-6, W("targets"))
    elif stat == "receptions":
        f["volume"] = tgt_sh * vol.get("tm_db", np.nan) * W("receptions") / max(1e-6, W("targets"))
    elif stat == "rushing_yards":
        f["volume"] = W("carries") / max(1e-6, W("tm_car")) * vol.get("tm_car", np.nan) * W("rushing_yards") / max(1e-6, W("carries"))
    if stat in ("receiving_yards", "receptions"):
        f["adot"] = W("receiving_air_yards") / max(1e-6, W("targets"))
    return f


def _multiplier(stat, plain, feats):
    """How much the tested metrics move the plain projection (capped at +-25%)."""
    m = MODEL.get(stat)
    if not m or plain <= 0:
        return 1.0, None
    x = []
    for name in m["features"]:
        v = feats.get(name)
        if v is None or not np.isfinite(v):
            return 1.0, None
        x.append(float(np.log(max(v, 0.5) / max(plain, 0.5))) if name == "volume" else float(v))
    mult = (m["a"] + sum(b * xi for b, xi in zip(m["b"], x))) / m["a0"]
    mult = float(np.clip(mult, 0.75, 1.25))
    # the input that moved it most, for the "why"
    parts = [(abs(b * xi), FEAT_TEXT[n], b * xi) for n, b, xi in zip(m["features"], m["b"], x) if n != "implied"]
    if "implied" in m["features"]:  # implied points are judged against a typical 22
        i = m["features"].index("implied")
        parts.append((abs(m["b"][i] * (x[i] - 22)), FEAT_TEXT["implied"], m["b"][i] * (x[i] - 22)))
    same = [x for x in parts if (x[2] > 0) == (mult > 1)]  # explain with an input that pushed the same way
    top = max(same) if same else None
    return mult, top


def project(players, pid, stat, opp, pos, S, bump=None, ctx=None, game=None):
    """Projection = half recent-weighted average, half (per-snap rate x snap share
    over the last 2 games), then the tested adjustments (data/prop-model.json,
    from pipeline/prop_research.py) and teammates being out."""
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
    # opponent: what it allows to the position vs league
    allowed = players[players.position == pos].groupby(["opponent_team", "game_id"])[stat].sum().groupby("opponent_team").mean()
    f_opp = float(allowed[opp] / allowed.mean()) if opp in allowed.index and allowed.mean() > 0 else 1.0
    feats = _features(g, stat, ctx, players[players.player_id == pid].team.iloc[-1], opp, f_opp, game) if ctx and game else {}
    mult, top = _multiplier(stat, mean, feats)
    if top is None and stat != "receptions" and not MODEL.get(stat):  # no tested model: the old halfway opponent nudge
        mult = 1 + 0.5 * (f_opp - 1)
    mean *= mult
    if abs(mult - 1) >= 0.03:
        why.append(f"{'+' if mult > 1 else '-'}{abs(mult - 1):.0%} from matchup and usage" + (f", mostly {top[1]}" if top else ""))
    if abs(f_opp - 1) >= 0.15:
        why.append(f"{opp} allows {allowed[opp]:.1f} {stat.replace('_', ' ')} per game to {pos}s vs {allowed.mean():.1f} average")
    team = players[players.player_id == pid].team.iloc[-1]
    missed = missed_games(players, g, team)
    if RETURNING and missed >= 2:
        mean *= RETURNING["factor"]
        why.append(f"back after missing {missed} games: players returning from 2+ missed games have beaten their usual number only "
                   f"{RETURNING['over_rate']:.0%} of the time since 2016 (-{1 - RETURNING['factor']:.0%} here)")
    wx = (game or {}).get("weather") or {}
    windy = (WIND and (game or {}).get("roof") == "outdoor" and not wx.get("error") and (wx.get("wind") or 0) >= 15
             and stat in ("receiving_yards", "passing_yards"))
    if windy:
        mean *= WIND["factor"]
        why.append(f"wind {wx['wind']:.0f} mph: in 15+ mph wind, receivers and QBs have beaten their usual yards only "
                   f"{WIND['over_rate']:.0%} of the time since 2016 (-{1 - WIND['factor']:.0%} here)")
    rk = (ctx or {}).get("ranks", {})
    if stat == "rushing_yards" and pos == "RB" and team in rk and opp in rk:
        why.append(f"run blocking: {team} line ranks {rk[team]['line']} of 32 in line yards per run; {opp} run defense ranks {rk[opp]['run_d']} (1 = stingiest)")
    bf, bwhy = backup_factor(g, stat, pos, team, game, (ctx or {}).get("qb"))
    if bwhy:
        mean *= bf
        why.append(bwhy)
    if bump is not None:
        mean = 0.5 * mean + 0.5 * bump[0]
        why.append(bump[1])
    c, k = CALIB.get(stat, (0.9, 1.3))
    return mean * c, sd * k, why, missed, bool(windy)


# A line this far from his projection means the books expect a different role than his
# history shows (usually a teammate out). The model only knows the old role, so it sits out.
ROLE_GAP = {"receiving_yards": 20, "receptions": 1.5, "rushing_yards": 25, "passing_yards": 60}


def role_change(stat, mean, line, game, team, pos):
    gap = ROLE_GAP.get(stat, 20)
    if line >= max(1.75 * mean, mean + gap):
        way = "up"
    elif line <= 0.55 * mean and mean - line >= gap:
        way = "down"
    else:
        return None
    side = "home" if team == game["home"] else "away"
    why = None
    if way == "up":  # a same-position teammate out is the usual reason
        for i in (game.get("injuries") or {}).get(side, []):
            if i.get("pos") == pos and i.get("status") in ("Out", "Doubtful") and i.get("role"):
                why = f"{i['name']} ({i['role']}) is {i['status'].lower()}"
                break
    return {"way": way, "because": why}


def build(games, players, S, week, sd_total):
    if players is None:
        return [], "off (no player data)"
    data, status = fetch(games)
    if not data:
        return [], status
    ctx = context(S)
    ctx["qb"] = qb_context(int(players.season.max()))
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
            pr = project(players, pid, stat, opp, pos, S, bump, ctx, g)
            if not pr:
                continue
            mean, sd, why, missed, windy = pr
            p_over_mkt = no_vig(o["over"], o["under"])[0]
            p_over = 1 - norm_cdf((point - mean) / sd)
            role = role_change(stat, mean, point, g, team, pos)
            if role:  # model sits out: hit chance is the market's alone
                p_over = p_over_mkt
            for side, odds, pm, pmod in (("Over", o["over"], p_over_mkt, p_over), ("Under", o["under"], 1 - p_over_mkt, 1 - p_over)):
                p = (1 - W) * pm + W * pmod
                sl = S.snap_line(pid)
                snap_note = {"before": sl[0], "now": sl[1]} if sl and sl[2] >= 4 and abs(sl[1] - sl[0]) >= 0.1 else None
                legs.append({"game": f"{g['away']} @ {g['home']}", "game_id": gid, "day": g["day"], "kind": "prop",
                             "player": who, "team": team, "proj": round(mean, 1), "line": point, "snap_note": snap_note,
                             "role_change": role, "stat": stat, "missed": missed, "windy": windy,
                             "label": f"{who} {side} {point:g} {label}", "odds": float(odds), "book": o["book"],
                             "eligible": odds >= -150, "p_market": round(pm, 4), "p_model": round(pmod, 4),
                             "p": round(p, 4), "agree": pmod >= 0.5,
                             "why": f"Typical game {mean:.1f} ({'; '.join(why)})"})
    # age of the stalest pull among games still to play
    up = [data.get("pulled", {}).get(g["id"]) for g in _upcoming(games) if g["id"] in (data.get("events") or {})]
    up = [t for t in up if t] or [data.get("fetched", time.time())]
    age = (time.time() - min(up)) / 3600
    return legs, f"{status}, {len(legs)} prop bets, fetched {age:.0f}h ago"
