"""Plain-English case for one bet: a verdict and its reasons, strongest first.

Each reason is {dir: "pro" | "con", text, weight}. Weights run from about 1 to 5
and only order the reasons; they don't change the hit chance.

Reasons only come from things that held up in testing (see research.py):
the market's odds, the model on totals, injuries, weather, trends that held in
both eras, and line movement. Team rankings, blitz and man/zone splits and hot
streaks are left out: they're priced in or didn't predict.
"""

STATUS_WORD = {"Out": "is out", "Injured Reserve": "is on IR", "Suspension": "is suspended",
               "Doubtful": "is doubtful", "Questionable": "is questionable"}


def _pct(p):
    return f"{round(100 * p)}%"


def _side_team(leg, game):
    """The team a side bet (spread/moneyline) is on."""
    t = leg["label"].split(" ")[0]
    return t if t in (game["home"], game["away"]) else None


def _injury_points(leg, game, team):
    """Injuries that matter for this bet. team: the side bet's team, or None for totals."""
    out = []
    for side in ("home", "away"):
        tm = game[side]
        for i in game["injuries"].get(side, []):
            role = i.get("role") or ""
            st = i.get("status")
            if not role or st not in STATUS_WORD:
                continue
            qb = role.startswith("Starting QB")
            share = int(role.split("%")[0]) if role[:1].isdigit() else 0
            if not qb and not ("targets" in role and share >= 13 or "carries" in role and share >= 45):
                continue  # minor roles don't move a game
            big = qb or "targets" in role and share >= 20 or "carries" in role and share >= 45
            sure = st in ("Out", "Injured Reserve", "Suspension", "Doubtful")
            w = (5 if qb else 3 if big else 1.5) * (1 if sure else 0.6)
            who = f"{tm} {'QB ' if qb else ''}{i['name']} {STATUS_WORD[st]}"
            detail = "" if qb else f" ({role})"
            if leg["kind"] == "total":
                # offensive talent missing pulls scoring down
                d = "pro" if leg["label"].startswith("Under") else "con"
                out.append({"dir": d, "weight": w * 0.8, "text": f"{who}{detail}, which could cost {tm} points."})
            elif team:
                d = "con" if tm == team else "pro"
                out.append({"dir": d, "weight": w, "text": f"{who}{detail}." + (" That hurts your side." if d == "con" else " That helps your side.")})
    return out


def game_bet(leg, game, params):
    pts = []
    L, P = game["lines"], game["projection"]
    pm, pmod = leg["p_market"], leg["p_model"]
    # 1. what the odds say
    if pm >= 0.53:
        pts.append({"dir": "pro", "weight": (pm - 0.5) * 40,
                    "text": f"Vegas has it as the likelier side: the odds imply it hits about {_pct(pm)} of the time."})
    elif pm <= 0.47:
        pts.append({"dir": "con", "weight": (0.5 - pm) * 40,
                    "text": f"Vegas has it as the underdog side: the odds imply it hits only about {_pct(pm)} of the time."})
    else:
        pts.append({"dir": "con", "weight": 0.8, "text": f"It's close to a coin flip: the odds imply about {_pct(pm)}."})
    # 2. the model (it's as good as Vegas on totals, much weaker on sides)
    edge = pmod - 0.5
    if leg["kind"] == "total" and abs(edge) >= 0.04:
        d = "pro" if edge > 0 else "con"
        pts.append({"dir": d, "weight": abs(edge) * 30,
                    "text": f"My model projects {P['total']} total points vs the line of {L['total']:g}"
                            + (", which backs this bet." if d == "pro" else ", which goes against it.")})
    elif leg["kind"] in ("spread", "moneyline") and abs(edge) >= 0.1:
        team = _side_team(leg, game)
        m = P["margin"] if team == game["home"] else -P["margin"]
        d = "pro" if edge > 0 else "con"
        res = f"{team} by {m:.1f}" if m > 0 else f"{team} losing by {-m:.1f}"
        pts.append({"dir": d, "weight": abs(edge) * 10,
                    "text": f"My model projects {res}. It's weaker than Vegas on sides, so this is a lean, not a reason on its own."})
    # 3. durable history
    h = leg.get("history")
    if h:
        pts.append({"dir": "pro" if h["agree"] else "con", "weight": 3, "text": h["text"].replace("History agrees: ", "History backs it: ").replace("History disagrees: ", "History is against it: ") + " since 2010."})
    # 4. weather (totals)
    wx = game.get("weather") or {}
    if leg["kind"] == "total" and game["roof"] == "outdoor" and not wx.get("error") and (wx.get("wind") or 0) >= 10:
        d = "pro" if leg["label"].startswith("Under") else "con"
        pts.append({"dir": d, "weight": 2 + ((wx["wind"] or 0) - 10) / 5,
                    "text": f"Wind about {round(wx['wind'])} mph at kickoff"
                            + (f" (gusts to {round(wx['gusts'])})" if wx.get("gusts") else "") + " makes passing and kicking harder."})
    if leg["kind"] == "total" and game["roof"] == "outdoor" and not wx.get("error") and (wx.get("precip_prob") or 0) >= 60:
        d = "pro" if leg["label"].startswith("Under") else "con"
        pts.append({"dir": d, "weight": 1.5, "text": f"{wx['precip_prob']}% chance of {'snow' if (wx.get('snow_in') or 0) > 0.2 else 'rain'} during the game."})
    # 5. line movement
    o = (L.get("open") or {})
    if leg["kind"] == "total" and o.get("total") is not None and L.get("total") is not None and abs(L["total"] - o["total"]) >= 1.5:
        down = L["total"] < o["total"]
        d = "pro" if leg["label"].startswith("Under") == down else "con"
        pts.append({"dir": d, "weight": 2, "text": f"The total has moved from {o['total']:g} to {L['total']:g} since it opened: bettors are leaning {'under' if down else 'over'}."})
    team = _side_team(leg, game)
    if team and o.get("home_spread") is not None and L.get("home_spread") is not None and abs(L["home_spread"] - o["home_spread"]) >= 1.5:
        toward = game["home"] if L["home_spread"] < o["home_spread"] else game["away"]
        d = "pro" if toward == team else "con"
        pts.append({"dir": d, "weight": 2, "text": f"The line has moved toward {toward} since it opened ({game['home']} {o['home_spread']:+g} to {L['home_spread']:+g})."})
    # 6. injuries
    pts += _injury_points(leg, game, team if leg["kind"] != "total" else None)
    return pts


def prop_bet(leg, game):
    pts = []
    pm, pmod = leg["p_market"], leg["p_model"]
    over = " Over " in leg["label"]
    name = leg.get("player", "")
    if pm >= 0.53:
        pts.append({"dir": "pro", "weight": (pm - 0.5) * 40, "text": f"The odds imply it hits about {_pct(pm)} of the time."})
    elif pm <= 0.47:
        pts.append({"dir": "con", "weight": (0.5 - pm) * 40, "text": f"The odds imply it hits only about {_pct(pm)} of the time."})
    else:
        pts.append({"dir": "con", "weight": 0.8, "text": f"It's close to a coin flip: the odds imply about {_pct(pm)}."})
    role = leg.get("role_change")
    if role:
        if role["way"] == "up":
            t = (f"New role: the line ({leg['line']:g}) is far above what he usually does (about {leg['proj']:.1f}), so the books expect a much bigger role"
                 + (f", likely because {role['because']}." if role.get("because") else ".")
                 + " His history doesn't cover that role, so my model sits this one out: the hit chance is the odds alone.")
        else:
            t = (f"Smaller role? The line ({leg['line']:g}) is far below what he usually does (about {leg['proj']:.1f}), so the books expect him limited"
                 " (injury, snap count or a depth-chart change). My model sits this one out: the hit chance is the odds alone.")
        pts.append({"dir": "con", "weight": 1.0, "text": t})
    elif leg.get("proj") is not None:
        d = "pro" if (leg["proj"] > leg["line"]) == over else "con"
        pts.append({"dir": d, "weight": min(4, abs(pmod - 0.5) * 12),
                    "text": f"In a typical game he gets about {leg['proj']:.1f} vs the line of {leg['line']:g}. My props model is untested against real prop lines, so treat this lightly."})
    for side in ("home", "away"):
        for i in game["injuries"].get(side, []):
            if i["name"] == name and i.get("status") in STATUS_WORD:
                pts.append({"dir": "con", "weight": 5 if over else 3,
                            "text": f"{name} {STATUS_WORD[i['status']]}. "
                                    + ("If he gets hurt early or plays limited, the over is dead." if over
                                       else "If he's ruled out, books usually void the bet, which can mess with your parlay.")})
    for n in game.get("next_man_up", []):
        for m in n["mates"]:
            if m["name"] == name:
                if leg.get("stat") == "rushing_yards" and "rushing_yards" in m:
                    up = m["carries"][1] > m["carries"][0]
                    t = f"Without {n['out']}, he's averaged {m['carries'][1]} carries and {m['rushing_yards'][1]} rush yds vs {m['carries'][0]} and {m['rushing_yards'][0]} with him."
                else:
                    up = m["targets"][1] > m["targets"][0]
                    t = f"Without {n['out']}, he's averaged {m['targets'][1]} targets and {m['receiving_yards'][1]} rec yds vs {m['targets'][0]} and {m['receiving_yards'][0]} with him."
                d = "pro" if up == over else "con"
                pts.append({"dir": d, "weight": 2.5, "text": t})
    if leg.get("windy"):
        pts.append({"dir": "con" if over else "pro", "weight": 2.0,
                    "text": "Windy (15+ mph): since 2016, receivers and QBs have beaten their usual yards only about 42% of the time in wind like this."})
    if (leg.get("missed") or 0) >= 1:
        n = leg["missed"]
        pts.append({"dir": "con" if over else "pro", "weight": 2.5 if n >= 2 else 1.2,
                    "text": f"He's back after missing {n} game{'s' if n > 1 else ''}. Since 2016, players returning from "
                            + ("2+ missed games beat their usual number only about 35% of the time (rust, or eased back in)."
                               if n >= 2 else "1 missed game beat their usual number about 43% of the time.")})
    if leg.get("snap_note"):
        d = "pro" if (leg["snap_note"]["now"] > leg["snap_note"]["before"]) == over else "con"
        pts.append({"dir": d, "weight": 1.5, "text": f"His snap share is {_pct(leg['snap_note']['now'])} the last 2 games vs {_pct(leg['snap_note']['before'])} before."})
    return pts


def verdict(leg, pts):
    """Good bet / Fair / Avoid, and the 3 reasons to show."""
    pts = sorted(pts, key=lambda x: -x["weight"])
    cons = sum(x["weight"] for x in pts if x["dir"] == "con")
    pros = sum(x["weight"] for x in pts if x["dir"] == "pro")
    big_con = max([x["weight"] for x in pts if x["dir"] == "con"] or [0])
    # Avoid: worse than a coin flip, a serious red flag (a QB or the player himself hurt), or the case against clearly wins
    if leg["p"] < 0.5 or big_con >= 4 or cons >= pros + 2:
        v = "Avoid"
    # Good: among the likelier bets on the board, with nothing big against it
    elif leg["p"] >= 0.55 and big_con < 3 and pros >= cons:
        v = "Good bet"
    else:
        v = "Fair"
    top = pts[:3]
    # a good-looking bet still shows its biggest worry
    if v != "Avoid" and top and all(x["dir"] == "pro" for x in top):
        worry = next((x for x in pts[3:] if x["dir"] == "con" and x["weight"] >= 1.5), None)
        if worry:
            top = top[:2] + [worry]
    return v, top


def explain(legs, games, params):
    byid = {g["id"]: g for g in games}
    for leg in legs:
        g = byid.get(leg["game_id"])
        if not g:
            continue
        pts = prop_bet(leg, g) if leg["kind"] == "prop" else game_bet(leg, g, params)
        v, top = verdict(leg, pts)
        leg["verdict"] = v
        leg["points"] = [{"dir": x["dir"], "text": x["text"]} for x in top]
