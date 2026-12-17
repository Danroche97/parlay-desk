"""Downloads, with a small on-disk cache so repeated runs don't refetch.

Free sources only:
- nflverse (GitHub releases): play-by-play, FTN charting (blitzers per play),
  weekly player stats, and games.csv with every game's closing lines.
- ESPN's public site API: this week's schedule, DraftKings lines, injuries.
- Open-Meteo: kickoff-hour forecast.
- The Odds API (optional, needs ODDS_API_KEY): player props.
"""
import io
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".cache")
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
UA = {"User-Agent": "parlay-desk/1.0"}


def fetch(url, timeout=60, retries=3):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 401, 403, 422):
                raise
            last = e
        except Exception as e:  # network hiccup
            last = e
        time.sleep(2 * (i + 1))
    raise last


def fetch_json(url, **kw):
    return json.loads(fetch(url, **kw))


def cached(name, url, max_age_hours=6):
    """Download url to .cache/name unless a fresh copy is there. Returns the path."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_hours * 3600:
        return path
    data = fetch(url, timeout=300)
    with open(path, "wb") as f:
        f.write(data)
    return path


def _try(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


PBP_COLS = [
    "game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team",
    "play_type", "pass", "rush", "epa", "success", "wp", "down", "yards_gained", "air_yards",
    "pass_location", "receiver_player_id", "receiver_player_name", "passer_player_id",
    "passer_player_name", "rusher_player_id", "qb_dropback", "sack", "qb_hit", "interception",
    "complete_pass", "qb_scramble", "roof", "wind", "temp",
    "fumble", "fumble_lost", "field_goal_attempt", "field_goal_result", "kick_distance",
]


def pbp(season):
    path = _try(cached, f"pbp_{season}.csv.gz", f"{NFLVERSE}/pbp/play_by_play_{season}.csv.gz",
                max_age_hours=6 if season >= 2026 else 24 * 30)
    if path is None:
        return None
    df = pd.read_csv(path, usecols=lambda c: c in PBP_COLS, low_memory=False)
    return df[df.season_type == "REG"] if "season_type" in df else df


def ftn(season):
    path = _try(cached, f"ftn_{season}.parquet", f"{NFLVERSE}/ftn_charting/ftn_charting_{season}.parquet")
    return None if path is None else pd.read_parquet(path)


def player_weeks(season):
    path = _try(cached, f"stats_{season}.csv.gz", f"{NFLVERSE}/stats_player/stats_player_week_{season}.csv.gz")
    if path is None:
        return None
    df = pd.read_csv(path, low_memory=False)
    return df[df.season_type == "REG"]


def games():
    path = cached("games.csv", "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv")
    return pd.read_csv(path, low_memory=False)


def espn_scoreboard(season=None, week=None):
    url = f"{ESPN}/scoreboard"
    if season and week:
        url += f"?seasontype=2&week={week}&dates={season}"
    return fetch_json(url)


def espn_summary(event_id):
    return fetch_json(f"{ESPN}/summary?event={event_id}")


def open_meteo(lat, lon, start_date, end_date):
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "hourly": "temperature_2m,precipitation_probability,precipitation,snowfall,wind_speed_10m,wind_gusts_10m,weather_code",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
        "timezone": "GMT", "start_date": start_date, "end_date": end_date,
    })
    return fetch_json(f"https://api.open-meteo.com/v1/forecast?{q}")


def geocode(city):
    q = urllib.parse.urlencode({"name": city, "count": 1})
    res = fetch_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}").get("results") or []
    return (res[0]["latitude"], res[0]["longitude"]) if res else None


def odds_api(path, **params):
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        return None
    params["apiKey"] = key
    return fetch_json(f"https://api.the-odds-api.com/v4/{path}?{urllib.parse.urlencode(params)}")


def snaps(season):
    path = _try(cached, f"snaps_{season}.parquet", f"{NFLVERSE}/snap_counts/snap_counts_{season}.parquet")
    if path is None:
        return None
    df = pd.read_parquet(path)
    return df[df.game_type == "REG"]


def participation(season):
    """Coverage (man/zone, shell) and pressure per play. nflverse has stopped
    publishing this during the season, so the latest is usually last year's."""
    path = _try(cached, f"part_{season}.parquet",
                f"{NFLVERSE}/pbp_participation/pbp_participation_{season}.parquet", max_age_hours=24 * 7)
    return None if path is None else pd.read_parquet(path)


def pfr_defense(season):
    path = _try(cached, f"pfrdef_{season}.parquet", f"{NFLVERSE}/pfr_advstats/advstats_week_def_{season}.parquet")
    return None if path is None else pd.read_parquet(path)


def pbp_with_ftn(season):
    """Play-by-play with FTN's interception-worthy flag, where FTN charted the season."""
    p = pbp(season)
    if p is None:
        return None
    f = ftn(season)
    if f is not None:
        f = f[["nflverse_game_id", "nflverse_play_id", "is_interception_worthy"]]
        p = p.merge(f, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "nflverse_play_id"], how="left")
        p = p.drop(columns=["nflverse_game_id", "nflverse_play_id"])
    else:
        p["is_interception_worthy"] = np.nan
    return p
