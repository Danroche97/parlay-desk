# Parlay Desk

Static PWA (index.html, app.js, styles.css, no build step) plus a Python pipeline in `pipeline/` that writes `data/*.json`. See README.md.

- `python3 pipeline/build.py` builds `data/slate.json`; `python3 pipeline/backtest.py` refits `data/model-params.json` and `data/track-record.json`. Set `NO_WEATHER=1` where Open-Meteo is unreachable.
- Group rule: one leg, -150 or better, parlay-eligible. `MAX_ODDS` in build.py / backtest.py.
- Be honest in the UI: never call a bet a lock, and keep the backtest numbers visible. The market's no-vig probability leads; the model is a nudge and a red flag.
- Every number in a note must come from the data. Don't invent injuries, weather or stats.
- Bump `VERSION` in `sw.js` when app files change. Check screens at phone width in light and dark mode.
- Test an idea before it changes the numbers: add it to `pipeline/research.py` or `pipeline/tune.py`, and keep it only if it predicts better on past games. Rerun research.py after model changes so the "What we tested" page stays current.
