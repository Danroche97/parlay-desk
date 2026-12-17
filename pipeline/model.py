"""Team strength model.

Two opponent-adjusted ratings per team, fit by weighted ridge regression on every
game so far (recent games count more, last season counts a little):

  points scored  = mu + home + Offense[team] + Defense[opponent]
  EPA per play   = mu + home + Offense[team] + Defense[opponent]

The EPA rating is turned into points with a line fit on the same games, and the
two projections are blended. EPA (expected points added) is steadier than raw
points, so it gets the larger share.
"""
import numpy as np
import pandas as pd

HALF_LIFE_WEEKS = 8      # a game 8 weeks old counts half as much
OFFSEASON_WEEKS = 10     # last season's games are this many extra weeks old
RIDGE = 3.0              # pulls ratings toward average; worth ~3 games of evidence
EPA_SHARE = 0.6          # share of the EPA projection in the blend


def team_games(pbp, games):
    """One row per team per game: points, plays, EPA per play, pass/rush EPA."""
    p = pbp[(pbp["pass"] == 1) | (pbp["rush"] == 1)]
    p = p[p.posteam.notna() & p.epa.notna()].copy()
    p["pass_epa"] = p.epa.where(p["pass"] == 1)
    p["rush_epa"] = p.epa.where(p["pass"] != 1)
    g = p.groupby(["game_id", "posteam", "defteam"]).agg(
        plays=("epa", "size"), epa=("epa", "mean"),
        pass_epa=("pass_epa", "mean"), rush_epa=("rush_epa", "mean"),
    ).reset_index()
    gm = games[["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score", "location"]]
    g = g.merge(gm, on="game_id")
    g = g[g.home_score.notna()]
    g["home"] = np.where(g.location == "Neutral", 0.0, np.where(g.posteam == g.home_team, 1.0, -1.0))
    g["points"] = np.where(g.posteam == g.home_team, g.home_score, g.away_score)
    return g.rename(columns={"posteam": "team", "defteam": "opp"})


def _weights(df, season, week):
    age = np.where(df.season == season, week - df.week,
                   (week - 1) + OFFSEASON_WEEKS + (18 - df.week) + 18 * (season - 1 - df.season))
    return 0.5 ** (age / HALF_LIFE_WEEKS)


def _ridge(df, y, w, teams):
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(df), len(teams)
    X = np.zeros((n, 2 + 2 * k))
    X[:, 0] = 1.0
    X[:, 1] = df.home.values
    X[np.arange(n), 2 + df.team.map(idx).values] = 1.0
    X[np.arange(n), 2 + k + df.opp.map(idx).values] = 1.0
    W = w
    pen = np.full(2 + 2 * k, RIDGE)
    pen[:2] = 1e-6
    A = X.T @ (X * W[:, None]) + np.diag(pen * W.mean() * 1.0)
    b = np.linalg.solve(A, X.T @ (W * y))
    return {"mu": b[0], "home": b[1],
            "off": {t: b[2 + i] for t, i in idx.items()},
            "def": {t: b[2 + k + i] for t, i in idx.items()}}


class Ratings:
    def __init__(self, tg, season, week):
        """Fit on every game before (season, week)."""
        df = tg[(tg.season < season) | ((tg.season == season) & (tg.week < week))]
        df = df[df.season >= season - 1].copy()
        self.n_games = int((df.season == season).sum() / 2)
        w = _weights(df, season, week)
        teams = sorted(set(df.team) | set(df.opp))
        self.teams = teams
        self.pts = _ridge(df, df.points.values.astype(float), w, teams)
        self.epa = _ridge(df, df.epa.values.astype(float), w, teams)
        self.pass_epa = _ridge(df.dropna(subset=["pass_epa"]), df.dropna(subset=["pass_epa"]).pass_epa.values, w[df.pass_epa.notna().values], teams)
        self.rush_epa = _ridge(df.dropna(subset=["rush_epa"]), df.dropna(subset=["rush_epa"]).rush_epa.values, w[df.rush_epa.notna().values], teams)
        # points per unit of EPA/play, fit on the same games
        A = np.vstack([np.ones(len(df)), df.epa.values]).T
        self.epa_to_pts = np.linalg.lstsq(A * np.sqrt(w)[:, None], df.points.values * np.sqrt(w), rcond=None)[0]
        cur = df[df.season == season]
        self.plays = (cur.groupby("team").plays.mean() if len(cur) else df.groupby("team").plays.mean()).to_dict()

    def _one(self, model, team, opp, home):
        return model["mu"] + model["home"] * home + model["off"].get(team, 0) + model["def"].get(opp, 0)

    def points(self, team, opp, home):
        """Projected points for team against opp. home: 1 home, -1 away, 0 neutral."""
        p_pts = self._one(self.pts, team, opp, home)
        e = self._one(self.epa, team, opp, home)
        p_epa = self.epa_to_pts[0] + self.epa_to_pts[1] * e
        return EPA_SHARE * p_epa + (1 - EPA_SHARE) * p_pts

    def project(self, home_team, away_team, neutral=False):
        h = 0 if neutral else 1
        ph = self.points(home_team, away_team, h)
        pa = self.points(away_team, home_team, -h)
        return {"home_pts": ph, "away_pts": pa, "total": ph + pa, "margin": ph - pa}

    def rank_table(self):
        """Ranks 1..32 (1 = best) for offense and defense, overall/pass/rush."""
        def rk(d, best_high=True):
            s = pd.Series(d).rank(ascending=not best_high, method="min").astype(int)
            return s.to_dict()
        return {
            "off": rk(self.epa["off"]), "def": rk(self.epa["def"], best_high=False),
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
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def cover_prob(proj_margin, line, sd):
    """P(team's margin + line > 0), where proj_margin is the team's projected margin
    and line is its spread (e.g. -3.5). Pushes are split evenly."""
    return norm_cdf((proj_margin + line) / sd)


def over_prob(proj_total, line, sd):
    return 1 - norm_cdf((line - proj_total) / sd)
