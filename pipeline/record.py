"""Live record: lock in each day's top bets before kickoff, grade them after.

data/picks-log.json
  days[YYYY-MM-DD]: the bets as they stood at that day's first kickoff (each rebuild
  overwrites the day's picks until then, so it's the last look before games start).
    top.hit    top 5 by hit chance (what the app ranks first)
    top.model  top 5 by the model alone
    top.vegas  top 5 by the sportsbook odds alone
    good       every "Good bet"
  Only -150 or better, one bet per market (no stacking alternate lines of one prop).
  legs[id]: the bet, and once its game is final, result win/loss/push/void and the actual number.
  summary: records per method, for the Record page.

Run from build.py on every rebuild; `python pipeline/record.py --backfill` rebuilds the
log from the slates saved in git history.
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import sources
from stadiums import ESPN_TO_NFLVERSE

PATH = os.path.join(sources.ROOT, "data", "picks-log.json")
ET = ZoneInfo("America/New_York")
TOP = 5
METHODS = {"hit": "p", "model": "p_model", "vegas": "p_market"}
STAT_OF = {"Receptions": ("receiving", "REC"), "Rec yds": ("receiving", "YDS"), "Rush yds": ("rushing", "YDS"), "Pass yds": ("passing", "YDS")}


def load():
    if os.path.exists(PATH):
        return json.load(open(PATH))
    return {"days": {}, "legs": {}}


def save(log):
    log["summary"] = summarize(log)
    json.dump(log, open(PATH, "w"), indent=1)


def _date(kickoff):
    return datetime.fromisoformat(kickoff).astimezone(ET).date().isoformat()


def _market(l):
    if l["kind"] == "prop":
        return (l["game_id"], l.get("player"), _prop_stat(l["label"]))
    return (l["game_id"], l["kind"])


def _prop_stat(label):
    for k in STAT_OF:
        if label.endswith(" " + k):
            return k
    return None


def _keep(l):
    return {k: l.get(k) for k in ("game_id", "game", "kind", "label", "odds", "p", "p_model", "p_market", "verdict",
                                  "player", "team", "line", "day")}


def snapshot(slate, log, now=None):
    """Record the current top bets for every day whose first game hasn't kicked off."""
    now = now or datetime.now(timezone.utc)
    games = {g["id"]: g for g in slate.get("games", [])}
    by_day = {}
    for g in games.values():
        by_day.setdefault(_date(g["kickoff"]), []).append(g)
    for day, gs in by_day.items():
        first = min(datetime.fromisoformat(g["kickoff"]) for g in gs)
        if now >= first:
            continue  # frozen: games under way
        ids = {g["id"] for g in gs}
        legs = [l for l in slate["legs"] if l["game_id"] in ids and l.get("eligible")]
        entry = {"date": day, "weekday": gs[0]["day"], "week": slate.get("week"), "season": slate.get("season"),
                 "as_of": slate.get("built"), "first_kickoff": first.isoformat(), "games": len(gs), "top": {}}
        chosen = []
        for m, col in METHODS.items():
            pool = [l for l in legs if l[col] >= 0.5 and not (m == "model" and l.get("role_change"))]
            pool.sort(key=lambda l: -l[col])
            seen, top = set(), []
            for l in pool:
                k = _market(l)
                if k in seen:
                    continue
                seen.add(k)
                top.append(l)
                if len(top) == TOP:
                    break
            entry["top"][m] = [f"{l['game_id']}|{l['label']}" for l in top]
            chosen += top
        good, seen = [], set()
        for l in sorted([l for l in legs if l.get("verdict") == "Good bet"], key=lambda l: -l["p"]):
            k = _market(l)
            if k not in seen:
                seen.add(k)
                good.append(l)
        entry["good"] = [f"{l['game_id']}|{l['label']}" for l in good]
        chosen += good
        old = log["days"].get(day)
        log["days"][day] = entry
        # drop legs only the earlier look had picked, then add the current ones
        if old:
            keep = {i for m in entry["top"].values() for i in m} | set(entry["good"])
            for i in set(sum(old["top"].values(), []) + old.get("good", [])) - keep:
                if not any(i in sum(d["top"].values(), []) + d.get("good", []) for k, d in log["days"].items() if k != day):
                    log["legs"].pop(i, None)
        for l in chosen:
            log["legs"][f"{l['game_id']}|{l['label']}"] = _keep(l)
    return log


# ---------------- grading ----------------
def _team(abbr):
    return ESPN_TO_NFLVERSE.get(abbr, abbr)


def _norm(n):
    n = re.sub(r"[^a-z ]", "", (n or "").lower())
    return re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n).strip()


def final(game_id, cache):
    if game_id not in cache:
        try:
            s = sources.espn_summary(game_id)
        except Exception:
            cache[game_id] = None
            return None
        c = s["header"]["competitions"][0]
        if not c["status"]["type"].get("completed"):
            cache[game_id] = None
            return None
        score = {_team(x["team"]["abbreviation"]): float(x["score"]) for x in c["competitors"]}
        home = next(_team(x["team"]["abbreviation"]) for x in c["competitors"] if x["homeAway"] == "home")
        stats = {}
        for t in (s.get("boxscore") or {}).get("players", []):
            for cat in t["statistics"]:
                for a in cat["athletes"]:
                    stats.setdefault(_norm(a["athlete"]["displayName"]), {})[cat["name"]] = dict(zip(cat["labels"], a["stats"]))
        cache[game_id] = {"score": score, "home": home, "stats": stats}
    return cache[game_id]


def grade_leg(l, f):
    lab = l["label"]
    sc = f["score"]
    teams = list(sc)
    if l["kind"] == "total":
        side, line = lab.split(" ")[0], float(lab.split(" ")[1])
        tot = sum(sc.values())
        res = "push" if tot == line else ("win" if (tot > line) == (side == "Over") else "loss")
        return res, tot
    if l["kind"] == "moneyline":
        t = lab.split(" ")[0]
        o = next(x for x in teams if x != t)
        return ("push" if sc[t] == sc[o] else "win" if sc[t] > sc[o] else "loss"), sc[t] - sc[o]
    if l["kind"] == "spread":
        t, line = lab.split(" ")[0], float(lab.split(" ")[1])
        o = next(x for x in teams if x != t)
        m = sc[t] - sc[o] + line
        return ("push" if m == 0 else "win" if m > 0 else "loss"), sc[t] - sc[o]
    stat = _prop_stat(lab)
    cat, col = STAT_OF[stat]
    m = re.match(r"(.+) (Over|Under) ([\d.]+) ", lab)
    who, side, line = m.group(1), m.group(2), float(m.group(3))
    p = f["stats"].get(_norm(who))
    if p is None:
        return "void", None  # not in the box score: didn't play (books void these)
    v = float(str(p.get(cat, {}).get(col, "0")).replace(",", "")) if cat in p else 0.0
    return ("push" if v == line else "win" if (v > line) == (side == "Over") else "loss"), v


def grade(log):
    cache = {}
    for i, l in log["legs"].items():
        if l.get("result"):
            continue
        f = final(l["game_id"], cache)
        if not f:
            continue
        try:
            l["result"], l["actual"] = grade_leg(l, f)
        except Exception as e:
            print("couldn't grade", i, e)
    return log


# ---------------- summary ----------------
def _rec(ids, legs, col="p"):
    rs = [legs[i] for i in ids if i in legs and legs[i].get("result") in ("win", "loss")]
    w = sum(1 for l in rs if l["result"] == "win")
    pushes = sum(1 for l in ids if l in legs and legs[l].get("result") == "push")
    exp = sum(l[col] for l in rs)
    return {"w": w, "l": len(rs) - w, "push": pushes, "expected": round(exp, 1),
            "rate": round(w / len(rs), 3) if rs else None}


def summarize(log):
    legs, days = log["legs"], sorted(log["days"].values(), key=lambda d: d["date"])
    out = {"methods": {}, "days": []}
    for m in METHODS:
        out["methods"][m] = {
            "top1": _rec([d["top"][m][0] for d in days if d["top"].get(m)], legs, METHODS[m]),
            "top3": _rec([i for d in days for i in d["top"].get(m, [])[:3]], legs, METHODS[m]),
            "top5": _rec([i for d in days for i in d["top"].get(m, [])], legs, METHODS[m]),
        }
    out["good"] = _rec([i for d in days for i in d.get("good", [])], legs)
    by_kind = {}
    for d in days:
        for i in d["top"].get("hit", []):
            if i in legs:
                by_kind.setdefault(legs[i]["kind"], []).append(i)
    out["by_kind"] = {k: _rec(v, legs) for k, v in by_kind.items()}
    for d in days:
        out["days"].append({"date": d["date"], "weekday": d["weekday"], "week": d["week"],
                            **{m: _rec(d["top"].get(m, [])[:3], legs, METHODS[m]) for m in METHODS},
                            "good": _rec(d.get("good", []), legs)})
    return out


def update(slate):
    log = snapshot(slate, load())
    save(grade(log))


def backfill():
    """Replay every saved slate in git history, oldest first, then grade."""
    revs = subprocess.check_output(["git", "log", "--reverse", "--format=%H %cI", "--", "data/slate.json"], cwd=sources.ROOT).decode().split("\n")
    log = {"days": {}, "legs": {}}
    for line in filter(None, revs):
        h, when = line.split(" ")
        try:
            s = json.loads(subprocess.check_output(["git", "show", f"{h}:data/slate.json"], cwd=sources.ROOT))
        except Exception:
            continue
        if not s.get("legs") or "p_model" not in s["legs"][0]:
            continue
        built = s.get("built")
        now = datetime.fromisoformat(built) if built else datetime.fromisoformat(when)
        snapshot(s, log, now)
    save(grade(log))
    print(json.dumps(log["summary"]["methods"], indent=1))


if __name__ == "__main__":
    if "--backfill" in sys.argv:
        backfill()
    else:
        save(grade(load()))
