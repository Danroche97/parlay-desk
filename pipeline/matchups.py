"""Matchup facts for one season so far: blitz, where each QB throws, what each
defense gives up by position, and how teammates did when a key player was out."""
import numpy as np
import pandas as pd

BLITZ_MIN = 1        # FTN "n_blitzers": defenders rushing beyond the base rush
QB_MIN_DROPBACKS = 80


def _rank(s, ascending):
    return s.rank(ascending=ascending, method="min").astype(int)


class Season:
    def __init__(self, pbp, ftn, players, through_week):
        p = pbp[pbp.week <= through_week].copy()
        self.weeks_played = p.groupby("posteam").game_id.nunique().to_dict()
        if ftn is not None and len(ftn):
            f = ftn[["nflverse_game_id", "nflverse_play_id", "n_blitzers", "n_pass_rushers",
                     "is_play_action", "is_screen_pass", "is_motion"]]
            p = p.merge(f, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
        else:
            p["n_blitzers"] = np.nan
        self.p = p
        self.db = p[(p.qb_dropback == 1) & p.epa.notna() & p.posteam.notna()].copy()
        self.db["blitz"] = np.where(self.db.n_blitzers.notna(), self.db.n_blitzers >= BLITZ_MIN, np.nan)
        pl = players[players.week <= through_week].copy() if players is not None else pd.DataFrame()
        self.players = pl
        self.pos = (pl.drop_duplicates("player_id").set_index("player_id").position.to_dict() if len(pl) else {})
        self._defense()
        self._qbs()

    # ---------- defense ----------
    def _defense(self):
        db = self.db
        known = db[db.blitz.notna()]
        d = pd.DataFrame({
            "blitz_rate": known.groupby("defteam").blitz.mean(),
            "pass_epa": db.groupby("defteam").epa.mean(),
            "sack_rate": db.groupby("defteam").sack.mean(),
            "pressure_rate": db.groupby("defteam").apply(lambda g: ((g.sack == 1) | (g.qb_hit == 1)).mean(), include_groups=False),
        })
        runs = self.p[(self.p.rush == 1) & (self.p.qb_scramble != 1) & self.p.epa.notna()]
        d["rush_epa"] = runs.groupby("defteam").epa.mean()
        # per-game production allowed to each position
        pl = self.players
        if len(pl):
            g = self.weeks_played
            for pos, col in (("WR", "receiving_yards"), ("TE", "receiving_yards"), ("RB", "rushing_yards")):
                allowed = pl[pl.position == pos].groupby("opponent_team")[col].sum()
                d[f"{pos.lower()}_yds"] = allowed / pd.Series(g)
            rb_rec = pl[pl.position == "RB"].groupby("opponent_team").receiving_yards.sum() / pd.Series(g)
            d["rb_yds"] = d["rb_yds"] + rb_rec
        d["blitz_rank"] = _rank(d.blitz_rate, False)          # 1 = blitzes most
        d["pass_rank"] = _rank(d.pass_epa, True)               # 1 = best pass D
        d["rush_rank"] = _rank(d.rush_epa, True)
        d["sack_rank"] = _rank(d.sack_rate, False)
        for pos in ("wr", "te", "rb"):
            if f"{pos}_yds" in d:
                d[f"{pos}_rank"] = _rank(d[f"{pos}_yds"], True)  # 1 = allows the fewest
        self.defense = d
        self.league = {
            "blitz_rate": float(known.blitz.mean()) if len(known) else None,
            "epa_blitz": float(known[known.blitz == 1].epa.mean()) if len(known) else None,
            "epa_no_blitz": float(known[known.blitz == 0].epa.mean()) if len(known) else None,
            "sack_blitz": float(known[known.blitz == 1].sack.mean()) if len(known) else None,
        }

    # ---------- quarterbacks ----------
    def _qbs(self):
        db = self.db[self.db.passer_player_id.notna()]
        rows = {}
        tg = db[db.receiver_player_id.notna()].copy()
        tg["pos"] = tg.receiver_player_id.map(self.pos)
        for qb, g in db.groupby("passer_player_id"):
            if len(g) < QB_MIN_DROPBACKS:
                continue
            b = g[g.blitz == 1]
            nb = g[g.blitz == 0]
            t = tg[tg.passer_player_id == qb]
            r = {
                "name": g.passer_player_name.iloc[-1], "team": g.posteam.iloc[-1], "dropbacks": int(len(g)),
                "epa": float(g.epa.mean()),
                "blitz_n": int(len(b)), "blitz_seen": float(len(b) / max(1, len(b) + len(nb))),
                "epa_blitz": float(b.epa.mean()) if len(b) >= 20 else None,
                "epa_no_blitz": float(nb.epa.mean()) if len(nb) >= 20 else None,
                "sack_blitz": float(b.sack.mean()) if len(b) >= 20 else None,
                "targets": int(len(t)),
            }
            if len(t):
                share = t.pos.value_counts(normalize=True)
                r.update({f"to_{k.lower()}": float(share.get(k, 0)) for k in ("WR", "TE", "RB")})
                r["middle"] = float((t.pass_location == "middle").mean())
                r["deep"] = float((t.air_yards >= 20).mean())
                r["play_action"] = float(g.is_play_action.mean()) if "is_play_action" in g and g.is_play_action.notna().any() else None
                r["screen"] = float(g.is_screen_pass.mean()) if "is_screen_pass" in g and g.is_screen_pass.notna().any() else None
                top = t.groupby(["receiver_player_id", "receiver_player_name"]).agg(
                    tgt=("epa", "size"), epa=("epa", "mean"), middle=("pass_location", lambda s: (s == "middle").mean())
                ).reset_index().sort_values("tgt", ascending=False).head(5)
                r["top_targets"] = [
                    {"name": x.receiver_player_name, "pos": self.pos.get(x.receiver_player_id, ""),
                     "share": round(x.tgt / len(t), 3), "middle": round(float(x.middle), 2)}
                    for x in top.itertuples()]
            rows[qb] = r
        q = pd.DataFrame(rows).T
        if len(q):
            q["blitz_delta"] = q.epa_blitz.astype(float) - q.epa_no_blitz.astype(float)
            ok = q.epa_blitz.notna()
            q.loc[ok, "blitz_rank"] = _rank(q.loc[ok, "epa_blitz"].astype(float), False)
            q["blitz_rank_of"] = int(ok.sum())
        self.qbs = q
        tl = tg.dropna(subset=["pos"])
        self.league_targets = tl.pos.value_counts(normalize=True).to_dict()
        self.league_middle = float((tg.pass_location == "middle").mean())

    def starting_qb(self, team, last_n=3):
        """The QB with the most dropbacks over the team's last few games."""
        g = self.db[self.db.posteam == team]
        if not len(g):
            return None
        recent = sorted(g.game_id.unique())[-last_n:]
        s = g[g.game_id.isin(recent)].passer_player_id.value_counts()
        return s.index[0] if len(s) else None

    # ---------- next man up ----------
    def without_splits(self, team, player_id, min_role=10):
        """Teammates' per-game numbers in games the player missed vs games he played."""
        pl = self.players
        tp = pl[pl.team == team]
        team_games = sorted(tp.game_id.unique())
        played = set(tp[(tp.player_id == player_id) &
                        ((tp.targets.fillna(0) + tp.carries.fillna(0) + tp.attempts.fillna(0)) > 0)].game_id)
        missed = [g for g in team_games if g not in played]
        if not missed or not played:
            return None, len(missed)
        out = []
        mates = tp[(tp.player_id != player_id) & tp.position.isin(["WR", "TE", "RB", "QB"])]
        for pid, g in mates.groupby("player_id"):
            if (g.targets.fillna(0).sum() + g.carries.fillna(0).sum()) < min_role:
                continue
            pos = g.position.iloc[0]
            if pos == "QB":
                continue
            stat = lambda games: g[g.game_id.isin(games)]
            w, wo = stat(played), stat(missed)
            if len(wo) == 0 or len(w) == 0:
                continue
            def per(df, col):
                return float(df[col].fillna(0).sum() / len(df))
            row = {"name": g.player_display_name.iloc[0], "pos": pos,
                   "games_with": len(w), "games_without": len(wo)}
            for col in ("targets", "receptions", "receiving_yards", "carries", "rushing_yards"):
                row[col] = [round(per(w, col), 1), round(per(wo, col), 1)]
            row["bump"] = (row["targets"][1] - row["targets"][0]) + 0.5 * (row["carries"][1] - row["carries"][0])
            out.append(row)
        out.sort(key=lambda r: -r["bump"])
        return out[:4], len(missed)

    def role(self, team, player_id):
        """Share of the team's targets/carries this season, and the player's rank on the team."""
        pl = self.players
        tp = pl[pl.team == team]
        t = tp.groupby("player_id").targets.sum()
        c = tp.groupby("player_id").carries.sum()
        ts = float(t.get(player_id, 0) / max(1, t.sum()))
        cs = float(c.get(player_id, 0) / max(1, c.sum()))
        rank = int((t > t.get(player_id, 0)).sum()) + 1
        return ts, cs, rank
