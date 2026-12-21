"""Build data/slate.json for the current NFL week: lines, weather, injuries,
projections, matchup notes and every qualifying leg, ranked.

  python3 pipeline/build.py            # the week ESPN shows as current
  python3 pipeline/build.py --week 16  # a given week of the current season
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sources  # noqa: E402
import props as propmod  # noqa: E402
import trends  # noqa: E402
import explain  # noqa: E402
from matchups import Season, SHELLS  # noqa: E402
from model import CONFIG, TURNOVER_PTS, Ratings, team_games, no_vig, norm_cdf  # noqa: E402
from stadiums import STADIUMS, team as nv  # noqa: E402

ROOT = sources.ROOT
ET = ZoneInfo("America/New_York")
MAX_ODDS = -150

# Points a team's projection loses when a non-QB is out (doubtful counts 75%,
# questionable 25%). Rough, round numbers: the notes say so. A QB's value comes
# from the model's QB ratings instead.
STATUS_WEIGHT = {"Out": 1.0, "Injured Reserve": 1.0, "Suspension": 1.0, "Doubtful": 0.75, "Questionable": 0.25}


def amer(x):
    if x in (None, "", "OFF"):
        return None
    try:
        return float(str(x).replace("+", ""))
    except ValueError:
        return None if str(x).upper() != "EVEN" else 100.0


def line_num(x):
    if x in (None, ""):
        return None
    m = re.search(r"[-+]?\d+(\.\d+)?", str(x))
    return float(m.group()) if m else None


def fmt_odds(o):
    return f"{o:+.0f}" if o is not None else ""


def espn_lines(comp):
    odds = (comp.get("odds") or [{}])[0]
    def side(block, key):
        b = (odds.get(block) or {}).get(key) or {}
        cur = b.get("close") or b.get("current") or b.get("open") or {}
        return cur
    hs, as_ = side("pointSpread", "home"), side("pointSpread", "away")
    ov, un = side("total", "over"), side("total", "under")
    hm, am = side("moneyline", "home"), side("moneyline", "away")
    out = {
        "book": (odds.get("provider") or {}).get("name"),
        "home_spread": line_num(hs.get("line")), "home_spread_odds": amer(hs.get("odds")),
        "away_spread": line_num(as_.get("line")), "away_spread_odds": amer(as_.get("odds")),
        "total": line_num(ov.get("line")) or odds.get("overUnder"),
        "over_odds": amer(ov.get("odds")), "under_odds": amer(un.get("odds")),
        "home_ml": amer(hm.get("odds")), "away_ml": amer(am.get("odds")),
    }
    opens = {}
    for k, blk, s in (("home_spread", "pointSpread", "home"), ("total", "total", "over")):
        o = ((odds.get(blk) or {}).get(s) or {}).get("open") or {}
        opens[k] = line_num(o.get("line"))
    out["open"] = opens
    return out


def weather_for(lat, lon, kickoff):
    if os.environ.get("NO_WEATHER"):
        return {"error": "weather skipped"}
    try:
        d0 = kickoff.date().isoformat()
        d1 = (kickoff + timedelta(hours=4)).date().isoformat()
        w = sources.open_meteo(lat, lon, d0, d1)
    except Exception as e:  # forecast too far out or service down
        return {"error": str(e)[:120]}
    h = w.get("hourly") or {}
    times = h.get("time") or []
    if not times:
        return {"error": "no forecast yet"}
    ts = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in times]
    rng = [i for i, t in enumerate(ts) if kickoff - timedelta(minutes=30) <= t <= kickoff + timedelta(hours=3, minutes=30)]
    if not rng:
        return {"error": "kickoff is past the forecast range"}
    pick = lambda k: [h[k][i] for i in rng if h.get(k) and h[k][i] is not None]
    avg = lambda v: round(sum(v) / len(v), 1) if v else None
    return {
        "temp": avg(pick("temperature_2m")), "wind": avg(pick("wind_speed_10m")),
        "gusts": max(pick("wind_gusts_10m") or [0]) or None,
        "precip_prob": max(pick("precipitation_probability") or [0]),
        "precip_in": round(sum(pick("precipitation")), 2), "snow_in": round(sum(pick("snowfall")), 2),
        "codes": sorted(set(pick("weather_code"))),
    }


def weather_points(wx, roof, coef):
    """Points off the total for weather, with the reason."""
    if roof != "outdoor" or not wx or wx.get("error"):
        return 0.0, []
    adj, why = 0.0, []
    wind = wx.get("wind") or 0
    if wind > coef["wind_free"]:
        a = coef["wind"] * (wind - coef["wind_free"])
        adj += a
        why.append((f"Wind {wind:.0f} mph (gusts {wx.get('gusts') or 0:.0f}) hurts passing and kicking", a))
    if wx.get("temp") is not None and wx["temp"] < 25:
        adj += coef["cold"]
        why.append((f"{wx['temp']:.0f}°F at kickoff", coef["cold"]))
    if (wx.get("precip_in") or 0) >= 0.15 or (wx.get("snow_in") or 0) >= 0.5:
        adj += -1.0
        kind = "snow" if (wx.get("snow_in") or 0) >= 0.5 else "rain"
        why.append((f"Steady {kind} in the forecast ({wx.get('precip_prob')}% chance)", -1.0))
    return adj, why


def injuries_for(summary, team_abbr):
    out = []
    for blk in summary.get("injuries") or []:
        t = nv((blk.get("team") or {}).get("abbreviation", ""))
        if t != team_abbr:
            continue
        for i in blk.get("injuries") or []:
            a = i.get("athlete") or {}
            det = i.get("details") or {}
            out.append({"name": a.get("displayName"), "pos": (a.get("position") or {}).get("abbreviation"),
                        "status": i.get("status"), "detail": det.get("type") or det.get("detail") or ""})
    return out


def norm_name(n):
    n = re.sub(r"[^a-z ]", "", (n or "").lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n).strip()


def match_player(players, team, name):
    tp = players[players.team == team]
    key = norm_name(name)
    hit = tp[tp.player_display_name.map(norm_name) == key]
    if not len(hit):
        last = key.split(" ")[-1] if key else ""
        hit = tp[tp.player_display_name.map(lambda n: norm_name(n).split(" ")[-1] == last and norm_name(n)[:1] == key[:1])]
    return hit.player_id.iloc[0] if len(hit) else None


def pct(x):
    return f"{100 * x:.0f}%"


def ordinal(n):
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def side_notes(off, de, S, ranks, qb_id):
    """Plain-English notes for one offense against one defense."""
    notes = []
    D = S.defense
    d = D.loc[de] if de in D.index else None
    q = S.qbs.loc[qb_id] if qb_id is not None and qb_id in S.qbs.index else None
    lg = S.league
    if d is not None and not pd.isna(d.blitz_rate):
        # Blitz rate is a steady team habit; a QB's blitz split is not (see research).
        txt = f"{de} blitzes on {pct(d.blitz_rate)} of dropbacks ({ordinal(d.blitz_rank)} most), a steady habit week to week."
        if q is not None and q.get("epa_blitz") is not None:
            txt += (f" {q['name']}: {q.epa_blitz:+.2f} EPA per dropback when blitzed, {q.epa_no_blitz:+.2f} when not. "
                    "Blitz splits like this haven't held up from season to season, so read it as how he's playing overall.")
        notes.append({"tone": "neutral", "text": txt})
    if d is not None and "pressure_rate" in d and not pd.isna(d.get("pressure_rate")):
        if d.pressure_rank <= 6:
            notes.append({"tone": "bad", "text": f"{de} pressures the QB on {pct(d.pressure_rate)} of dropbacks ({ordinal(d.pressure_rank)} most)."})
        elif d.pressure_rank >= 27:
            notes.append({"tone": "good", "text": f"{de} rarely gets pressure ({pct(d.pressure_rate)} of dropbacks, {ordinal(33 - d.pressure_rank)} least)."})
    cov = S.coverage
    if len(cov) and de in cov.index:
        c = cov.loc[de]
        shell = SHELLS.get(c.shell, c.shell.replace("_", " ").title())
        notes.append({"tone": "neutral", "text": f"Coverage, {S.coverage_season} season: {de} played man on {pct(c.man_rate)} of dropbacks "
                      f"({ordinal(c.man_rank)} most; league {pct(S.league_man)}), most often {shell} ({pct(c.shell_rate)}). "
                      f"{S.coverage_season + 1} coverage data isn't public, and a new coordinator can change this."})
    for r in S.role_changes(off)[:3]:
        up = r["now"] > r["before"]
        notes.append({"tone": "good" if up else "neutral",
                      "text": f"Role change: {r['name']} ({r['pos']}) has played {pct(r['now'])} of snaps over the last 2 games, "
                              f"{'up' if up else 'down'} from {pct(r['before'])} before that."})
    if q is not None and q.get("targets", 0):
        lt = S.league_targets
        bits = []
        if q.get("to_te", 0) - lt.get("TE", 0) >= 0.05:
            bits.append(f"leans on tight ends ({pct(q.to_te)} of targets vs {pct(lt.get('TE', 0))} league-wide)")
        elif lt.get("TE", 0) - q.get("to_te", 0) >= 0.06:
            bits.append(f"rarely throws to tight ends ({pct(q.to_te)})")
        if q.get("to_rb", 0) - lt.get("RB", 0) >= 0.05:
            bits.append(f"checks down to backs a lot ({pct(q.to_rb)})")
        if q.get("middle", 0) - S.league_middle >= 0.05:
            bits.append(f"works the middle of the field, where slot receivers and TEs live ({pct(q.middle)} vs {pct(S.league_middle)})")
        elif S.league_middle - q.get("middle", 0) >= 0.05:
            bits.append(f"lives outside the numbers ({pct(q.middle)} of throws over the middle)")
        if q.get("deep", 0) >= 0.14:
            bits.append(f"pushes it deep ({pct(q.deep)} of targets 20+ air yards)")
        if q.get("play_action") and q.play_action >= 0.28:
            bits.append(f"heavy play-action ({pct(q.play_action)})")
        top = q.get("top_targets") or []
        tops = ", ".join(f"{t['name']} ({t['pos']}) {pct(t['share'])}" for t in top[:4])
        txt = f"{q['name']} " + ("; ".join(bits) + ". " if bits else "spreads it around normally. ") + (f"Top targets: {tops}." if tops else "")
        notes.append({"tone": "neutral", "text": txt})
    if d is not None:
        bits = []
        for pos, label in (("wr", "WRs"), ("te", "TEs"), ("rb", "RBs")):
            if f"{pos}_rank" in d and not pd.isna(d[f"{pos}_rank"]):
                rk = int(d[f"{pos}_rank"])
                if rk <= 5:
                    bits.append(("bad", f"{de} shuts down {label} ({d[f'{pos}_yds']:.0f} yds/game allowed, {ordinal(rk)} fewest)"))
                elif rk >= 28:
                    bits.append(("good", f"{de} gets beat by {label} ({d[f'{pos}_yds']:.0f} yds/game allowed, {ordinal(33 - rk)} most)"))
        for tone, t in bits:
            notes.append({"tone": tone, "text": t})
        pr, rr = ranks["pass_off"].get(off), ranks["pass_def"].get(de)
        ro, rd = ranks["rush_off"].get(off), ranks["rush_def"].get(de)
        if pr and rr:
            notes.append({"tone": "neutral", "text": f"{off} pass offense {ordinal(pr)} vs {de} pass defense {ordinal(rr)}; "
                                                     f"{off} run game {ordinal(ro)} vs {de} run defense {ordinal(rd)} (by EPA, adjusted for opponents)."})
        if d.sack_rank <= 6:
            notes.append({"tone": "bad", "text": f"{de} gets home: sacks on {pct(d.sack_rate)} of dropbacks ({ordinal(d.sack_rank)})."})
    return notes


def team_luck(tg, season):
    """Each team's luck per game this season, in points (positive = lucky), and its rank.
    Shown for context: taking it out didn't make the model more accurate, and
    whether the market misprices it hasn't held up across eras (research.py)."""
    t = tg[tg.season == season].copy()
    if not len(t):
        return {}
    t["fum"] = TURNOVER_PTS * t.fum_luck
    t["int"] = TURNOVER_PTS * t.int_luck
    t["fg"] = 3 * t.fg_luck
    own = t.groupby("team")[["fum", "int", "fg"]].mean()
    # a defense's luck is the opponent's bad luck: count both sides
    opp = t.groupby("opp")[["fum", "int", "fg"]].mean()
    net = own.sub(opp, fill_value=0)
    net["total"] = net.sum(axis=1)
    net["rank"] = net.total.rank(ascending=False, method="min").astype(int)
    return {tm: {k: round(float(v), 1) if k != "rank" else int(v) for k, v in r.items()} for tm, r in net.iterrows()}


def load_params():
    path = os.path.join(ROOT, "data", "model-params.json")
    if not os.path.exists(path):
        import backtest
        backtest.main()
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "slate.json"))
    args = ap.parse_args()

    sb = sources.espn_scoreboard()
    season = sb["season"]["year"]
    week = sb["week"]["number"]
    if args.week and args.week != week:
        sb = sources.espn_scoreboard(season, args.week)
        week = args.week
    params = load_params()
    sd_t, sd_m = params["sd_total"], params["sd_margin"]
    W = params["blend_weights"]

    games = sources.games()
    pbp_now, pbp_prev = sources.pbp_with_ftn(season), sources.pbp_with_ftn(season - 1)
    pbp_all = pd.concat([x for x in (pbp_prev, pbp_now) if x is not None])
    tg = team_games(pbp_all, games)
    R = Ratings(tg, season, week)
    ranks = R.rank_table()
    players = sources.player_weeks(season)
    cov_season = next((y for y in (season, season - 1) if sources.participation(y) is not None), None)
    cov_pbp = pbp_now if cov_season == season else pbp_prev
    S = Season(pbp_now, sources.ftn(season), players, week - 1, snaps=sources.snaps(season),
               coverage=sources.participation(cov_season) if cov_season else None,
               coverage_pbp=cov_pbp[cov_pbp.qb_dropback == 1] if cov_pbp is not None else None,
               coverage_season=cov_season, pfr_def=sources.pfr_defense(season))
    records = trends.team_records(games, season)
    luck = team_luck(tg, season)
    sit = trends.situations(games, season - 1)
    new_coach = trends.new_coaches(games, season)
    with open(os.path.join(ROOT, "data", "trends.json"), "w") as f:
        json.dump({"situations": sit, "persistence": trends.persistence(games, season - 1)}, f, indent=1)
    qb_names = pbp_all.dropna(subset=["passer_player_id"]).groupby("passer_player_id").passer_player_name.last().to_dict()
    sched = games[(games.season == season) & (games.week == week)].set_index(["home_team", "away_team"])
    data_through = int(pbp_now.week.max()) if pbp_now is not None else None

    out_games, legs = [], []
    for ev in sb.get("events", []):
        comp = ev["competitions"][0]
        if ev["status"]["type"].get("completed"):
            continue
        teams = {c["homeAway"]: c for c in comp["competitors"]}
        home, away = nv(teams["home"]["team"]["abbreviation"]), nv(teams["away"]["team"]["abbreviation"])
        kick = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
        kick_et = kick.astimezone(ET)
        day = kick_et.strftime("%A")
        neutral = bool(comp.get("neutralSite"))
        venue = comp.get("venue") or {}
        st = STADIUMS.get(home)
        if st and not neutral:
            vname, lat, lon, roof = st
        else:
            vname = venue.get("fullName", "")
            roof = "dome" if venue.get("indoor") else "outdoor"
            try:
                ll = sources.geocode((venue.get("address") or {}).get("city", ""))
            except Exception:
                ll = None
            ll = ll or ((st[1], st[2]) if st else None)
            lat, lon = ll if ll else (None, None)
        wx = weather_for(lat, lon, kick) if lat is not None else {"error": "unknown venue"}
        L = espn_lines(comp)

        try:
            summ = sources.espn_summary(ev["id"])
        except Exception:
            summ = {}

        row = sched.loc[(home, away)] if (home, away) in sched.index else None
        starters = {
            home: (row.home_qb_id if row is not None and isinstance(row.home_qb_id, str) else R.usual_qb.get(home)),
            away: (row.away_qb_id if row is not None and isinstance(row.away_qb_id, str) else R.usual_qb.get(away)),
        }
        proj = R.project(home, away, neutral, home_qb=starters[home], away_qb=starters[away])
        reasons = {"home": [], "away": []}  # (text, points) per team's projection
        total_why = []
        injuries = {}
        nmu = []
        for side, tm, opp in (("home", home, away), ("away", away, home)):
            qb_id = starters[tm]
            usual = R.usual_qb.get(tm)
            h = 0 if neutral else (1 if side == "home" else -1)
            if usual and qb_id and usual != qb_id and (R.has_qb(usual) or R.has_qb(qb_id)):
                q_new = qb_names.get(qb_id, "a backup")
                q_old = qb_names.get(usual, "the usual starter")
                sw = R.qb_swing(tm, opp, h, qb_id, usual)
                reasons[side].append((f"{tm} is expected to start {q_new} instead of {q_old} (in the ratings already)", 0.0))
                if abs(sw) >= 0.5:
                    reasons[side][-1] = (reasons[side][-1][0].replace("(in the ratings already)", f"(worth {sw:+.1f} pts, in the ratings already)"), 0.0)
            inj = injuries_for(summ, tm)
            keep = []
            for i in inj:
                wgt = STATUS_WEIGHT.get(i["status"], 0)
                pid = match_player(players, tm, i["name"]) if players is not None else None
                if wgt == 0:
                    continue
                if pid is None:
                    if i["status"] in ("Out", "Doubtful", "Questionable"):
                        keep.append({**i, "role": ""})
                    continue
                ts, cs, trank = S.role(tm, pid)
                recent = sorted(players[players.team == tm].game_id.unique())[-2:]
                played_recent = bool(len(players[(players.player_id == pid) & players.game_id.isin(recent)]))
                if i["status"] == "Injured Reserve" and not played_recent:
                    continue  # long-term absences are already in the numbers
                role = ""
                pts = 0.0
                if pid == qb_id:
                    # what the model thinks he's worth over a backup, for this matchup
                    pts = max(0.0, R.qb_swing(tm, opp, h, qb_id, "_backup"))
                    role = (f"Starting QB, worth {pts:.1f} pts over a backup" if R.has_qb(qb_id)
                            else "Starting QB (little history, rated like a backup)")
                elif ts >= 0.2:
                    role, pts = f"{pct(ts)} of targets", 1.0
                elif ts >= 0.13:
                    role, pts = f"{pct(ts)} of targets", 0.5
                elif cs >= 0.45:
                    role, pts = f"{pct(cs)} of carries", 0.5
                elif ts >= 0.07 or cs >= 0.2:
                    role = f"{pct(ts)} of targets" if ts >= cs else f"{pct(cs)} of carries"
                keep.append({**i, "role": role})
                if pts:
                    a = -pts * wgt
                    proj[f"{side}_pts"] += a
                    reasons[side].append((f"{i['name']} ({i['pos']}, {role}) is {i['status']}", a))
                if wgt >= 0.75 and (ts >= 0.13 or cs >= 0.35 or pid == qb_id) and pid != qb_id:
                    split, n_missed = S.without_splits(tm, pid)
                    if split:
                        nmu.append({"team": tm, "out": i["name"], "pos": i["pos"], "status": i["status"],
                                    "games_missed": n_missed, "mates": split})
            injuries[side] = keep
        wx_adj, wx_why = weather_points(wx, roof, params["weather"])
        proj["home_pts"] += wx_adj / 2
        proj["away_pts"] += wx_adj / 2
        proj["total"] = proj["home_pts"] + proj["away_pts"]
        proj["margin"] = proj["home_pts"] - proj["away_pts"]

        base = R.project(home, away, neutral, home_qb=starters[home], away_qb=starters[away])
        total_why.append((f"Team ratings: {away} {base['away_pts']:.1f}, {home} {base['home_pts']:.1f}", base["total"]))
        for side in ("away", "home"):
            total_why += reasons[side]
        total_why += wx_why
        o_t = L["open"].get("total")
        if o_t is not None and L["total"] is not None and abs(L["total"] - o_t) >= 1:
            way = "down" if L["total"] < o_t else "up"
            total_why.append((f"The total opened at {o_t:g} and has moved {way} to {L['total']:g}: the betting market leans "
                              f"{'under' if way == 'down' else 'over'} (news, weather or sharp money)", 0))
        o_s = L["open"].get("home_spread")
        if o_s is not None and L["home_spread"] is not None and abs(L["home_spread"] - o_s) >= 1.5:
            fav = home if L["home_spread"] < o_s else away
            total_why.append((f"The spread has moved toward {fav} since it opened ({home} {o_s:+g} to {L['home_spread']:+g})", 0))
        pace = (R.plays.get(home, 62) + R.plays.get(away, 62)) / 2
        lg_pace = np.mean(list(R.plays.values())) if R.plays else 62
        if abs(pace - lg_pace) >= 2:
            total_why.append((f"Pace: these teams run {pace:.0f} plays a game vs {lg_pace:.0f} league-wide (already in the ratings)", 0))

        notes = {
            "away_off": side_notes(away, home, S, ranks, starters[away]),
            "home_off": side_notes(home, away, S, ranks, starters[home]),
        }

        div = bool(row is not None and row.div_game == 1)
        history = trends.notes_for(L, wx, roof, div, sit, home=home, away=away, hour_et=kick_et.hour, new_coach=new_coach)

        def hist_tag(kind, label):
            """Does a durable situational trend back this bet or argue against it?"""
            # strongest trend first, so a weak one never hides a strong one that disagrees
            for h in sorted(history, key=lambda x: -abs(x["rate"] - 0.5)):
                if not h["lean"]:
                    continue
                if kind == "total" and (h["key"].startswith("wind_") or h["key"].startswith("total_")
                                        or h["key"] in ("cold", "division")):
                    agree = label.startswith("Under") == (h["lean"] == "under")
                    others = [x for x in history if x["lean"] and x is not h and x["stat"] == "over" and x["lean"] != h["lean"]]
                    return {"agree": agree, "text": f"History {'agrees' if agree else 'disagrees'}: "
                            f"{'unders' if h['lean'] == 'under' else 'overs'} {round(100 * (1 - h['rate'] if h['lean'] == 'under' else h['rate']))}% in spots like this"
                            + (" (another trend points the other way)" if others else "")}
                if kind == "spread" and h["key"] == "new_coach":
                    team_nc = next((t for t in (home, away) if t in new_coach), None)
                    agree = label.split(" ")[0] == team_nc
                    return {"agree": agree, "text": f"History {'agrees' if agree else 'disagrees'}: teams after a mid-season coaching change cover {round(100 * h['rate'])}%"}
                if kind == "spread" and h["key"] == "west_early":
                    agree = label.split(" ")[0] == away
                    return {"agree": agree, "text": f"History {'agrees' if agree else 'disagrees'}: West Coast teams cover {round(100 * h['rate'])}% at 1 PM ET games"}
                if kind == "spread" and h["key"].startswith("fav_"):
                    is_fav = line_num(label.split(" ")[-1]) is not None and line_num(label.split(" ")[-1]) < 0
                    agree = is_fav == (h["lean"] == "for")
                    rate = h["rate"] if h["lean"] == "for" else 1 - h["rate"]
                    return {"agree": agree, "text": f"History {'agrees' if agree else 'disagrees'}: "
                            f"{'favorites' if h['lean'] == 'for' else 'underdogs'} of this size cover {round(100 * rate)}%"}
            return None

        # every bet on the game
        g_legs = []
        def add(kind, label, odds, p_model, p_market, why):
            if odds is None or p_market is None:
                return
            w = W["spread" if kind == "moneyline" else kind]
            p = (1 - w) * p_market + w * p_model
            g_legs.append({"game": f"{away} @ {home}", "game_id": ev["id"], "day": day, "kind": kind,
                           "label": label, "odds": odds, "eligible": odds >= MAX_ODDS,
                           "p_market": round(p_market, 4), "p_model": round(p_model, 4), "p": round(p, 4),
                           "agree": p_model >= 0.5, "why": why, "history": hist_tag(kind, label)})
        if L["home_spread"] is not None and L["home_spread_odds"] and L["away_spread_odds"]:
            pm = no_vig(L["home_spread_odds"], L["away_spread_odds"])[0]
            ph = norm_cdf((proj["margin"] + L["home_spread"]) / sd_m)
            mtxt = f"Model margin: {home} {proj['margin']:+.1f}"
            add("spread", f"{home} {L['home_spread']:+g}", L["home_spread_odds"], ph, pm, mtxt)
            add("spread", f"{away} {L['away_spread']:+g}", L["away_spread_odds"], 1 - ph, 1 - pm, mtxt)
        if L["total"] and L["over_odds"] and L["under_odds"]:
            pm = no_vig(L["over_odds"], L["under_odds"])[0]
            po = 1 - norm_cdf((L["total"] - proj["total"]) / sd_t)
            ttxt = f"Model total: {proj['total']:.1f}"
            add("total", f"Over {L['total']:g}", L["over_odds"], po, pm, ttxt)
            add("total", f"Under {L['total']:g}", L["under_odds"], 1 - po, 1 - pm, ttxt)
        if L["home_ml"] and L["away_ml"]:
            pm = no_vig(L["home_ml"], L["away_ml"])[0]
            ph = norm_cdf(proj["margin"] / sd_m)
            add("moneyline", f"{home} ML", L["home_ml"], ph, pm, f"Model win chance: {home} {pct(ph)}")
            add("moneyline", f"{away} ML", L["away_ml"], 1 - ph, 1 - pm, f"Model win chance: {away} {pct(1 - ph)}")
        legs += g_legs

        verdict = None
        if L["total"]:
            diff = proj["total"] - L["total"]
            side = "Over" if diff > 0 else "Under"
            strength = "Strong lean" if abs(diff) >= 5 else "Lean" if abs(diff) >= 2.5 else "No real edge"
            verdict = {"side": side, "diff": round(diff, 1), "strength": strength,
                       "p": round(next((l["p"] for l in g_legs if l["label"].startswith(side)), 0.5), 3)}

        out_games.append({
            "id": ev["id"], "name": f"{away} @ {home}", "home": home, "away": away,
            "home_name": teams["home"]["team"].get("displayName"), "away_name": teams["away"]["team"].get("displayName"),
            "home_record": (teams["home"].get("records") or [{}])[0].get("summary"),
            "away_record": (teams["away"].get("records") or [{}])[0].get("summary"),
            "kickoff": kick.isoformat(), "kickoff_et": kick_et.strftime("%a %b %-d, %-I:%M %p ET"), "day": day,
            "venue": vname, "roof": roof, "weather": wx, "lines": L,
            "projection": {k: round(v, 1) for k, v in proj.items()},
            "qbs": {t: {"id": starters[t], "usual": R.usual_qb.get(t), "name": qb_names.get(starters[t]),
                        "usual_name": qb_names.get(R.usual_qb.get(t))} for t in (home, away)},
            "total_verdict": verdict, "total_why": [{"text": t, "pts": round(p, 1)} for t, p in total_why],
            "injuries": injuries, "next_man_up": nmu, "notes": notes,
            "history": history, "division": div, "luck": {home: luck.get(home), away: luck.get(away)}, "records": {home: records.get(home), away: records.get(away)},
            "ranks": {t: {k: ranks[k].get(t) for k in ranks} for t in (home, away)},
        })

    # player props, if an Odds API key is set
    prop_legs, prop_status = propmod.build(out_games, players, S, week, sd_t)
    legs += prop_legs
    explain.explain(legs, out_games, params)

    legs.sort(key=lambda l: -l["p"])
    slate = {
        "season": season, "week": week, "built": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "data_through_week": data_through, "params": {**params, "config": CONFIG}, "props": prop_status,
        "games": sorted(out_games, key=lambda g: g["kickoff"]), "legs": legs,
        "league": {"blitz_rate": S.league.get("blitz_rate")},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(slate, f, indent=1, default=lambda o: None if pd.isna(o) else float(o))
    if os.path.abspath(args.out) == os.path.join(ROOT, "data", "slate.json"):
        try:
            import record
            record.update(slate)
        except Exception as e:
            print("live record update failed:", e)
    print(f"Week {week}: {len(out_games)} games, {sum(l['eligible'] for l in legs)} qualifying legs, props: {prop_status}")


if __name__ == "__main__":
    main()
