"""Home stadium of every team: coordinates for the weather lookup and roof type.

roof: "outdoor", "dome" (fixed roof) or "retractable" (usually closed in bad weather).
Games at another venue (international games, neutral sites) are looked up by the
venue's city instead (see weather.py).
"""

STADIUMS = {
    "ARI": ("State Farm Stadium", 33.5276, -112.2626, "retractable"),
    "ATL": ("Mercedes-Benz Stadium", 33.7554, -84.4008, "retractable"),
    "BAL": ("M&T Bank Stadium", 39.2780, -76.6227, "outdoor"),
    "BUF": ("Highmark Stadium", 42.7738, -78.7870, "outdoor"),
    "CAR": ("Bank of America Stadium", 35.2258, -80.8528, "outdoor"),
    "CHI": ("Soldier Field", 41.8623, -87.6167, "outdoor"),
    "CIN": ("Paycor Stadium", 39.0955, -84.5161, "outdoor"),
    "CLE": ("Huntington Bank Field", 41.5061, -81.6995, "outdoor"),
    "DAL": ("AT&T Stadium", 32.7473, -97.0945, "retractable"),
    "DEN": ("Empower Field at Mile High", 39.7439, -105.0201, "outdoor"),
    "DET": ("Ford Field", 42.3400, -83.0456, "dome"),
    "GB": ("Lambeau Field", 44.5013, -88.0622, "outdoor"),
    "HOU": ("NRG Stadium", 29.6847, -95.4107, "retractable"),
    "IND": ("Lucas Oil Stadium", 39.7601, -86.1639, "retractable"),
    "JAX": ("EverBank Stadium", 30.3239, -81.6373, "outdoor"),
    "KC": ("Arrowhead Stadium", 39.0489, -94.4839, "outdoor"),
    "LA": ("SoFi Stadium", 33.9535, -118.3392, "dome"),
    "LAC": ("SoFi Stadium", 33.9535, -118.3392, "dome"),
    "LV": ("Allegiant Stadium", 36.0909, -115.1833, "dome"),
    "MIA": ("Hard Rock Stadium", 25.9580, -80.2389, "outdoor"),
    "MIN": ("U.S. Bank Stadium", 44.9737, -93.2581, "dome"),
    "NE": ("Gillette Stadium", 42.0909, -71.2643, "outdoor"),
    "NO": ("Caesars Superdome", 29.9511, -90.0812, "dome"),
    "NYG": ("MetLife Stadium", 40.8135, -74.0745, "outdoor"),
    "NYJ": ("MetLife Stadium", 40.8135, -74.0745, "outdoor"),
    "PHI": ("Lincoln Financial Field", 39.9008, -75.1675, "outdoor"),
    "PIT": ("Acrisure Stadium", 40.4468, -80.0158, "outdoor"),
    "SEA": ("Lumen Field", 47.5952, -122.3316, "outdoor"),
    "SF": ("Levi's Stadium", 37.4030, -121.9700, "outdoor"),
    "TB": ("Raymond James Stadium", 27.9759, -82.5033, "outdoor"),
    "TEN": ("Nissan Stadium", 36.1665, -86.7713, "outdoor"),
    "WAS": ("Northwest Stadium", 38.9078, -76.8645, "outdoor"),
}

# ESPN abbreviations that differ from nflverse's.
ESPN_TO_NFLVERSE = {"WSH": "WAS", "LAR": "LA"}


def team(abbr):
    return ESPN_TO_NFLVERSE.get(abbr, abbr)
