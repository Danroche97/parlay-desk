# Parlay Desk

A phone-friendly app for picking **one NFL leg** for a group parlay, under the group's rule: any line at **-150 or better** that books allow in parlays.

It doesn't promise winners. At -150, even the safest leg hits about 58% of the time. It's built to keep you off bad picks: it shows the odds, weather, injuries and matchups behind every bet, and flags anything that argues against it.

## Tabs

- **My leg**: every qualifying bet for the chosen days, ranked by chance of hitting. Each shows its risks: weather, injuries on that side, and whether the model disagrees.
- **Games**: per game: lines, kickoff forecast, the model's score, **over or under and why**, matchup notes for each offense, injuries, and "next man up" splits (e.g. the WR2's targets and yards in games the WR1 missed).
- **Track record**: the model replayed on past weeks against the closing lines, with only what was known before each game.
- **How it works**: sources and assumptions.

## Data (all free)

| What | Source |
| --- | --- |
| Schedule, DraftKings lines, injuries | ESPN public API |
| Play-by-play, EPA, weekly player stats, closing lines for backtests | [nflverse](https://github.com/nflverse/nflverse-data) |
| Blitzers and pass rushers on every play | FTN charting, via nflverse |
| Kickoff-hour weather | [Open-Meteo](https://open-meteo.com) |
| Player props (optional) | [The Odds API](https://the-odds-api.com), free tier |

## How it runs

`.github/workflows/build.yml` runs Tuesday to Saturday mornings, twice on Sunday (before and after inactives) and Monday afternoon. It writes `data/slate.json`, and the app (plain HTML/JS, no build step) reads it. Tuesdays it also refits the model (`data/model-params.json`, `data/track-record.json`).

Run it locally:

```sh
pip install -r requirements.txt
python3 pipeline/backtest.py   # refit + track record
python3 pipeline/build.py      # this week's slate (NO_WEATHER=1 to skip the forecast)
python3 -m http.server         # open http://localhost:8000
```

### Player props

Get a free key at the-odds-api.com, then add it in the repo's Settings → Secrets and variables → Actions as `ODDS_API_KEY`. Props are fetched once on Sunday mornings (about 60 of the 500 monthly credits per week), or by running the Action by hand with "Fetch player props" ticked.

## The model, briefly

- Opponent-adjusted offense and defense ratings for every team from points and EPA per play (weighted ridge regression; recent games count more).
- Weather, injuries and pace on top, each shown as points in the "why" list.
- Probabilities: normal curves with spreads fit on past errors. The final "chance" is the market's no-vig probability blended with the model at the weight the backtest supports (currently 10%). The market is sharper than the model, so the model mostly says what to **avoid**.
