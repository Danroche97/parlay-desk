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

`.github/workflows/build.yml` runs every hour (every 30 minutes Mon/Thu/Sat afternoons, every 20 minutes on Sundays), and on any push that changes the pipeline or model files. Rebuilds are free; only the Saturday/Sunday prop pulls use Odds API credits. `pipeline/changed.py` skips the commit when nothing real changed. It writes `data/slate.json`, and the app (plain HTML/JS, no build step) reads it. Tuesdays it also refits the model (`data/model-params.json`, `data/track-record.json`) and the prop inputs (`pipeline/prop_research.py` → `data/prop-model.json`, `data/prop-research.json`). The backup-QB effect on receivers comes from `pipeline/qb_research.py` (2016 on, run by hand) → `data/qb-research.json`; the O-line and run-defense test is `pipeline/ol_research.py` → `data/ol-research.json`; man vs zone for WR/TE is `pipeline/coverage_research.py` → `data/coverage-research.json` (not used: no carryover); schedule-adjusting the props' defense inputs is `pipeline/sos_research.py` → `data/sos-research.json` (not used: no better than raw). `pipeline/factors_research.py` and `pipeline/ideas_research.py` test rest, byes, travel, division, turf, international, lost seasons, coaching changes, referees, injuries, age, rookies, weather, revenge games and play-calling (`data/factors-research.json`, `data/ideas-research.json`).

Run it locally:

```sh
pip install -r requirements.txt
python3 pipeline/backtest.py   # refit + track record
python3 pipeline/build.py      # this week's slate (NO_WEATHER=1 to skip the forecast)
python3 -m http.server         # open http://localhost:8000
```

### Player props

Get a free key at the-odds-api.com, then add it in the repo's Settings → Secrets and variables → Actions as `ODDS_API_KEY`. Props are fetched on Sunday mornings, and on Saturday mornings in weeks that have Saturday games (late season, when the parlay covers Saturday too). Each pull is about 60 of the 500 monthly credits. You can also pull by hand: run the Action with "Fetch player props" ticked.

## Live record

Every rebuild also runs `pipeline/record.py`. For each game day that hasn't kicked off, it saves the top 5 bets (-150 or better, one per market, 50%+ by that method) ranked three ways: by hit chance, by the model alone and by Vegas alone, plus every "Good bet". The picks freeze at the day's first kickoff. Once a game is final, they're graded from ESPN's box score (push = push; a player who didn't play = void). Everything lands in `data/picks-log.json`, which the Record tab shows. `python pipeline/record.py --backfill` rebuilds the log from the slates saved in git history.

## The model, briefly

- Opponent-adjusted offense and defense ratings for every team, plus a rating for each QB, from points and EPA per play (weighted ridge regression; a game's weight halves every 10 weeks).
- Weather, injuries and line movement on top, each shown in the "why" list. A starting QB's injury costs what the model rates him over a backup.
- Matchup notes: blitz rate, pressure rate, last season's man/zone and coverage shell, defense vs each position, QB target tendencies, snap-count role changes, and "next man up" splits with snap shares.
- Probabilities: normal curves with spreads fit on past errors. The final "chance" blends the market's no-vig probability with the model, at weights fit separately for totals (model is about as good as Vegas: 50%) and sides (Vegas is sharper: 5%).

## Testing ideas

`python3 pipeline/research.py` reruns every test behind the model and writes `data/research.json`, shown under Track record → What we tested. `python3 pipeline/tune.py` searches the model settings. `pipeline/trends.py` scores situations against the closing line since 2010 (wind, cold, roof, division games, spread size) and each team's ATS and over/under record; a situation counts as an edge only if it held in both 2010-17 and 2018-on. So far two do: 10-14 mph wind (unders 56%) and favorites of 7.5-10 (underdogs cover 54%). Box-score luck (fumble recoveries, interceptions vs interception-worthy throws, field goals vs distance) is measured and shown per team, but kept out of the numbers. What failed so far: luck adjustment (made the margin worse), team ATS or over/under streaks, offense/defense rankings vs the total, rest and travel, key-number margins, heavy "hot hand" weighting, and player man/zone or blitz splits (they don't carry over from one season to the next).

## Pick'em

The Pick'em tab recommends one pick per game for the friends' pick'em (underdog wins straight up 3, a cover 2, favorite wins straight up 1, push = loss; one mortal lock a week, double if right, -3 if wrong). Straight-up chances come from the moneyline; spread chances from how real margins fall around the market spread (`pipeline/pickem.py` → `data/pickem-params.json`, fit on 2002-2025 with a held-out check). The league's locked line can be nudged in half points per game; it's saved on the phone.

