"""Team strength model.

Opponent-adjusted ratings fit by weighted ridge regression on every game so far
(recent games count more, last season counts a little):

  points scored = mu + home + rest/travel + Offense[team] + QB[starter] + Defense[opponent]
  EPA per play  = the same shape

The EPA projection is turned into points with a line fit on the same games, and
the two are blended. The QB term lets a team's offense change when the starter
does. QBs with little history share one "backup" rating.

The settings in CONFIG were picked by pipeline/tune.py on past seasons.
"""
import math

import numpy as np
import pandas as pd

from stadiums import STADIUMS

CONFIG = {
    "half_life": 10,       # weeks until a game counts half as much ("how hot is hot")
    "offseason": 10,       # last season's games are this many extra weeks old
    "ridge": 12.0,         # pull toward average, in games' worth of evidence
    "ridge_qb": 16.0,
    "epa_share": 0.6,      # EPA projection's share of the blend
    "use_qb": True,
    "use_rest": False,   # tested: rest and travel made it worse
    "luck": 0.0,         # share of turnover and field-goal luck taken out of the numbers (tune.py)
}
MIN_QB_DROPBACKS = 150


def miles(a, b):
    sa, sb = STADIUMS.get(a), STADIUMS.get(b)
    if not sa or not sb:
        return 0.0
    la1, lo1, la2, lo2 = map(math.radians, (sa[1], sa[2], sb[1], sb[2]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 3959 * 2 * math.asin(math.sqrt(h))


def team_games(pbp, games):
    """One row per team per game: points, plays, EPA per play, starting QB, rest, travel."""
    p = pbp[(pbp["pass"] == 1) | (pbp["rush"] == 1)]
    p = p[p.posteam.notna() & p.epa.notna()].copy()
    p["pass_epa"] = p.epa.where(p["pass"] == 1)
    p["rush_epa"] = p.epa.where(p["pass"] != 1)
    g = p.groupby(["game_id", "posteam", "defteam"]).agg(
        plays=("epa", "size"), epa=("epa", "mean"), success=("success", "mean"),
        pass_epa=("pass_epa", "mean"), rush_epa=("rush_epa", "mean"),
    ).reset_index()
    db = p[(p.qb_dropback == 1) & p.passer_player_id.notna()]
    qb = db.groupby(["game_id", "posteam"]).passer_player_id.agg(lambda s: s.value_counts().index[0]).rename("qb")
    dbs = db.groupby(["passer_player_id"]).size()
    g = g.merge(_luck(pbp), on=["game_id", "posteam"], how="left")
    for c in ("fum_luck", "int_luck", "fg_luck"):
        g[c] = g[c].fillna(0.0)
    g = g.merge(qb.reset_index(), on=["game_id", "posteam"], how="left")
    gm = games[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score", "location",
                "home_rest", "away_rest"]]
    g = g.merge(gm, on="game_id")
    g = g[g.home_score.notna()]
    is_home = g.posteam == g.home_team
    g["home"] = np.where(g.location == "Neutral", 0.0, np.where(is_home, 1.0, -1.0))
    g["points"] = np.where(is_home, g.home_score, g.away_score)
    g["rest"] = np.where(is_home, g.home_rest - g.away_rest, g.away_rest - g.home_rest).clip(-7, 7)
    m = np.array([miles(a, h) / 1000 for a, h in zip(g.away_team, g.home_team)])
    g["travel"] = np.where(g.home == -1, m, np.where(g.home == 1, -m, 0.0))
    g["dropbacks"] = g.qb.map(dbs)
    return g.rename(columns={"posteam": "team", "defteam": "opp"})


TURNOVER_EPA = 4.0   # a turnover costs about this many expected points
TURNOVER_PTS = 3.5   # and about this many actual points on the scoreboard


def _luck(pbp):
    """Per team-game luck, from the offense's side (positive = got lucky):
    fum_luck: expected lost fumbles minus actual (recoveries are close to coin flips)
    int_luck: expected interceptions (from FTN's interception-worthy throws) minus actual
    fg_luck:  field goals made minus expected for the distances tried"""
    p = pbp[pbp.posteam.notna()]
    fum = p[p.fumble == 1]
    lost_rate = fum.fumble_lost.mean() if len(fum) else 0.5
    g = p.groupby(["game_id", "posteam"]).agg(fum=("fumble", "sum"), lost=("fumble_lost", "sum"))
    g["fum_luck"] = g.fum * lost_rate - g.lost
    pa = p[(p["pass"] == 1) & p.is_interception_worthy.notna()] if "is_interception_worthy" in p else p.iloc[0:0]
    if len(pa):
        worthy = pa.is_interception_worthy.astype(float)
        pick_rate = pa.interception.sum() / max(1, worthy.sum())
        gi = pa.assign(w=worthy).groupby(["game_id", "posteam"]).agg(w=("w", "sum"), i=("interception", "sum"))
        g["int_luck"] = (gi.w * pick_rate - gi.i).reindex(g.index)
    else:
        g["int_luck"] = 0.0
    fg = p[(p.field_goal_attempt == 1) & p.kick_distance.notna()].copy()
    if len(fg):
        fg["made"] = (fg.field_goal_result == "made").astype(float)
        fg["band"] = (fg.kick_distance // 5) * 5
        fg["exp"] = fg.groupby("band").made.transform("mean")
        gf = fg.groupby(["game_id", "posteam"]).agg(m=("made", "sum"), e=("exp", "sum"))
        g["fg_luck"] = (gf.m - gf.e).reindex(g.index)
    else:
        g["fg_luck"] = 0.0
    return g[["fum_luck", "int_luck", "fg_luck"]].reset_index()


def luck_adjusted(df, k):
    """Points and EPA with share k of the luck taken out."""
    to = df.fum_luck + df.int_luck
    pts = df.points - k * (TURNOVER_PTS * to + 3 * df.fg_luck)
    epa = df.epa - k * TURNOVER_EPA * to / df.plays
    return pts, epa


def _weights(df, season, week, cfg):
    age = np.where(df.season == season, week - df.week,
                   (week - 1) + cfg["offseason"] + (18 - df.week) + 18 * (season - 1 - df.season))
    return 0.5 ** (age / cfg["half_life"])


def _ridge(df, y, w, teams, qbs, cfg):
    tix = {t: i for i, t in enumerate(teams)}
    qix = {q: i for i, q in enumerate(qbs)}
    cov = ["home"] + (["rest", "travel"] if cfg["use_rest"] else [])
    n, k, nq, c = len(df), len(teams), len(qbs), len(cov)
    X = np.zeros((n, 1 + c + 2 * k + nq))
    X[:, 0] = 1.0
    for j, col in enumerate(cov):
        X[:, 1 + j] = df[col].values
    o = 1 + c
    X[np.arange(n), o + df.team.map(tix).values] = 1.0
    X[np.arange(n), o + k + df.opp.map(tix).values] = 1.0
    if nq:
        has = df.qb.isin(qix).values
        X[np.arange(n)[has], o + 2 * k + df.qb[has].map(qix).values.astype(int)] = 1.0
    pen = np.concatenate([np.full(1 + c, 1e-6), np.full(2 * k, cfg["ridge"]), np.full(nq, cfg["ridge_qb"])])
    A = X.T @ (X * w[:, None]) + np.diag(pen * w.mean())
    b = np.linalg.solve(A, X.T @ (w * y))
    return {"mu": b[0], **{col: b[1 + j] for j, col in enumerate(cov)},
            "off": {t: b[o + i] for t, i in tix.items()},
            "def": {t: b[o + k + i] for t, i in tix.items()},
            "qb": {q: b[o + 2 * k + i] for q, i in qix.items()}}


class Ratings:
    def __init__(self, tg, season, week, cfg=None):
        """Fit on every game before (season, week)."""
        self.cfg = cfg = {**CONFIG, **(cfg or {})}
        df = tg[(tg.season < season) | ((tg.season == season) & (tg.week < week))]
        df = df[df.season >= season - 1].copy()
        self.n_games = int((df.season == season).sum() / 2)
        w = _weights(df, season, week, cfg)
        teams = sorted(set(df.team) | set(df.opp))
        self.teams = teams
        # QBs with enough dropbacks (in the fitting window) get their own term
        vol = df.groupby("qb").plays.sum() * 0.6
        qbs = sorted(vol[vol >= MIN_QB_DROPBACKS].index) if cfg["use_qb"] else []
        # each team's usual starter over its last 3 games (before backups are pooled)
        last = df.sort_values(["season", "week"]).groupby("team").tail(3)
        self.usual_qb = last.groupby("team").qb.agg(lambda s: s.value_counts().index[0] if s.notna().any() else None).to_dict()
        if cfg["use_qb"]:
            # QBs without their own term are folded into a shared "backup" column
            df["qb"] = df.qb.where(df.qb.isin(qbs), "_backup")
            qbs = qbs + ["_backup"]
        pts, epa = luck_adjusted(df, cfg["luck"]) if cfg["luck"] else (df.points, df.epa)
        self.pts = _ridge(df, pts.values.astype(float), w, teams, qbs, cfg)
        self.epa = _ridge(df, epa.values.astype(float), w, teams, qbs, cfg)
        ok = df.pass_epa.notna().values
        self.pass_epa = _ridge(df[ok], df.pass_epa.values[ok], w[ok], teams, [], {**cfg, "use_rest": False})
        ok = df.rush_epa.notna().values
        self.rush_epa = _ridge(df[ok], df.rush_epa.values[ok], w[ok], teams, [], {**cfg, "use_rest": False})
        A = np.vstack([np.ones(len(df)), df.epa.values]).T
        self.epa_to_pts = np.linalg.lstsq(A * np.sqrt(w)[:, None], df.points.values * np.sqrt(w), rcond=None)[0]
        cur = df[df.season == season]
        self.plays = (cur.groupby("team").plays.mean() if len(cur) else df.groupby("team").plays.mean()).to_dict()

    def has_qb(self, qb):
        return qb in self.pts["qb"] and qb != "_backup"

    def _qb(self, model, qb):
        if not self.cfg["use_qb"]:
            return 0.0
        if qb in model["qb"]:
            return model["qb"][qb]
        return model["qb"].get("_backup", 0.0)

    def _one(self, model, team, opp, home, qb, feats):
        v = model["mu"] + model["home"] * home + model["off"].get(team, 0) + model["def"].get(opp, 0)
        v += self._qb(model, qb)
        if self.cfg["use_rest"] and feats:
            v += model["rest"] * feats["rest"] + model["travel"] * feats["travel"]
        return v

    def points(self, team, opp, home, qb=None, feats=None):
        """Projected points for team against opp. home: 1 home, -1 away, 0 neutral.
        qb: the expected starter (defaults to the team's recent starter)."""
        qb = qb or self.usual_qb.get(team)
        p_pts = self._one(self.pts, team, opp, home, qb, feats)
        e = self._one(self.epa, team, opp, home, qb, feats)
        p_epa = self.epa_to_pts[0] + self.epa_to_pts[1] * e
        return self.cfg["epa_share"] * p_epa + (1 - self.cfg["epa_share"]) * p_pts

    def project(self, home_team, away_team, neutral=False, home_qb=None, away_qb=None, home_rest=7, away_rest=7):
        h = 0 if neutral else 1
        t = 0.0 if neutral else miles(away_team, home_team) / 1000
        r = max(-7, min(7, (home_rest or 7) - (away_rest or 7)))
        ph = self.points(home_team, away_team, h, home_qb, {"rest": r, "travel": -t})
        pa = self.points(away_team, home_team, -h, away_qb, {"rest": -r, "travel": t})
        return {"home_pts": ph, "away_pts": pa, "total": ph + pa, "margin": ph - pa}

    def qb_swing(self, team, opp, home, qb_a, qb_b):
        """Points difference for a team between two starters."""
        return self.points(team, opp, home, qb_a) - self.points(team, opp, home, qb_b)

    def rank_table(self):
        """Ranks 1..32 (1 = best) for offense and defense, overall/pass/rush."""
        def rk(d, best_high=True):
            return pd.Series(d).rank(ascending=not best_high, method="min").astype(int).to_dict()
        off = {t: self.epa["off"][t] + self._qb(self.epa, self.usual_qb.get(t)) for t in self.teams}
        return {
            "off": rk(off), "def": rk(self.epa["def"], best_high=False),
            "pass_off": rk(self.pass_epa["off"]), "pass_def": rk(self.pass_epa["def"], best_high=False),
            "rush_off": rk(self.rush_epa["off"]), "rush_def": rk(self.rush_epa["def"], best_high=False),
        }


# ---------- odds helpers ----------

def implied(american):
    a = float(american)
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def no_vig(a, b):
    pa, pb = implied(a), implied(b)
    return pa / (pa + pb), pb / (pa + pb)


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def over_prob(proj_total, line, sd):
    return 1 - norm_cdf((line - proj_total) / sd)
