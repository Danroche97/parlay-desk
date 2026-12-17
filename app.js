// Parlay Desk: reads data/slate.json (built by pipeline/build.py) and data/track-record.json.
'use strict';

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const pct = p => `${Math.round(p * 100)}%`;
const odds = o => o == null ? '' : (o > 0 ? `+${o}` : `${o}`);
const sgn = x => (x > 0 ? '+' : '') + x.toFixed(1);

let SLATE = null, RECORD = null;
const state = JSON.parse(localStorage.getItem('pd-filters') || 'null') || {days: ['Sunday', 'Monday'], kind: 'all', hideDisagree: false};
const save = () => localStorage.setItem('pd-filters', JSON.stringify(state));

async function load() {
  const get = u => fetch(u, {cache: 'no-cache'}).then(r => r.ok ? r.json() : null).catch(() => null);
  [SLATE, RECORD] = await Promise.all([get('data/slate.json'), get('data/track-record.json')]);
  if (!SLATE) { $('#view').innerHTML = '<p class="empty">No slate yet. The GitHub Action builds one each morning.</p>'; return; }
  const built = new Date(SLATE.built);
  $('#sub').textContent = `Week ${SLATE.week}, ${SLATE.season} · updated ${built.toLocaleString([], {weekday: 'short', hour: 'numeric', minute: '2-digit'})}`;
  route();
}

function route() {
  const h = location.hash.slice(1) || 'leg';
  const [t, id] = h.split('/');
  document.querySelectorAll('#tabs a').forEach(a => a.classList.toggle('on', a.dataset.t === (t === 'game' ? 'games' : t)));
  if (!SLATE) return;
  const v = $('#view');
  v.innerHTML = t === 'game' ? viewGame(id) : t === 'games' ? viewGames() : t === 'record' ? viewRecord() : t === 'about' ? viewAbout() : viewLeg();
  if (t !== 'game') window.scrollTo(0, 0);
  bind();
}
window.addEventListener('hashchange', route);

const gameById = id => SLATE.games.find(g => g.id === id);

// Things that could sink a leg: weather, injuries on that side, the line moving against it, model disagreeing.
function risks(leg) {
  const g = gameById(leg.game_id);
  const out = [];
  if (!g) return out;
  const w = g.weather || {};
  if (g.roof === 'outdoor' && !w.error) {
    if ((w.wind || 0) >= 15) out.push(['warn', `Wind ${Math.round(w.wind)} mph`]);
    if ((w.precip_prob || 0) >= 60) out.push(['warn', `${w.precip_prob}% chance of ${w.snow_in > 0.2 ? 'snow' : 'rain'}`]);
    if (w.temp != null && w.temp < 25) out.push(['warn', `${Math.round(w.temp)}°F`]);
  }
  const team = leg.kind === 'prop' ? null : leg.label.split(' ')[0];
  const sides = team ? [team === g.home ? 'home' : team === g.away ? 'away' : null].filter(Boolean) : ['home', 'away'];
  for (const s of (leg.kind === 'total' ? ['home', 'away'] : sides)) {
    for (const i of g.injuries[s] || []) {
      if (i.role && (i.status === 'Questionable' || i.status === 'Doubtful' || i.status === 'Out'))
        out.push([i.status === 'Questionable' ? 'warn' : 'bad', `${g[s]} ${i.name} ${i.status}`]);
    }
  }
  if (leg.kind === 'prop') {
    const name = leg.label.split(/ (Over|Under) /)[0];
    for (const s of ['home', 'away']) for (const i of g.injuries[s] || []) if (i.name === name) out.push(['bad', `${i.name} is ${i.status}`]);
  }
  out.push(leg.agree ? ['good', `Model agrees (${pct(leg.p_model)})`] : ['bad', `Model disagrees (${pct(leg.p_model)})`]);
  return out;
}

function legCard(l, hero) {
  const tags = risks(l).map(([c, t]) => `<span class="tag ${c}">${esc(t)}</span>`).join('');
  return `<a class="card leg ${hero ? 'hero' : ''}" href="#game/${l.game_id}">
    ${hero ? '<div class="eyebrow">Likeliest leg on the board</div>' : ''}
    <div class="row"><div class="grow">
      <div class="lbl">${esc(l.label)} <span class="odds">${odds(l.odds)}</span></div>
      <div class="game">${esc(l.game)} · ${esc(l.day)}${l.book ? ' · ' + esc(l.book) : ''}</div>
    </div><div class="pct">${pct(l.p)}<small>chance</small></div></div>
    <div class="bar-p"><i style="width:${(l.p * 100).toFixed(1)}%"></i></div>
    <div>${tags}</div>
    ${hero ? `<p class="small muted">Market says ${pct(l.p_market)} once the bookmaker's cut is removed. ${esc(l.why)}. Tap for the full breakdown.</p>` : ''}
  </a>`;
}

function viewLeg() {
  const days = [...new Set(SLATE.games.map(g => g.day))];
  const kinds = [['all', 'All'], ['moneyline', 'Moneyline'], ['spread', 'Spread'], ['total', 'Over/under'], ['prop', 'Player props']];
  let legs = SLATE.legs.filter(l => l.eligible && state.days.includes(l.day) && (state.kind === 'all' || l.kind === state.kind));
  if (state.hideDisagree) legs = legs.filter(l => l.agree);
  const started = id => new Date(gameById(id)?.kickoff) < new Date();
  legs = legs.filter(l => !started(l.game_id));
  const top = legs[0];
  const propsNote = SLATE.props && SLATE.props.startsWith('off') ? `<p class="small muted">Player props are off. Add an Odds API key to turn them on (see How it works).</p>` : '';
  return `
  <div class="callout">Every bet here is <b>-150 or better</b>. At that price, even the safest leg wins only about 6 times in 10. Use this to dodge bad picks, not to find a lock.</div>
  <div class="chips">${days.map(d => `<button class="chip ${state.days.includes(d) ? 'on' : ''}" data-day="${d}">${d}</button>`).join('')}</div>
  <div class="chips">${kinds.map(([k, t]) => `<button class="chip ${state.kind === k ? 'on' : ''}" data-kind="${k}">${t}</button>`).join('')}
    <button class="chip ${state.hideDisagree ? 'on' : ''}" data-dis="1">Hide if model disagrees</button></div>
  ${propsNote}
  ${top ? legCard(top, true) : '<p class="empty">No qualifying bets for these filters.</p>'}
  ${legs.slice(1, 30).map(l => legCard(l)).join('')}
  <p class="small muted">"Chance" is mostly the market's own odds with the bookmaker's cut removed, nudged a little by my model. In the backtest, the market alone picked winners better than the model did, so the model mainly gets a vote on what to avoid.</p>`;
}

function weatherLine(g) {
  const w = g.weather || {};
  if (g.roof === 'dome') return `🏟️ Dome at ${esc(g.venue)}: weather doesn't matter.`;
  const roofNote = g.roof === 'retractable' ? ' (retractable roof, usually closed in bad weather)' : '';
  if (w.error) return `${esc(g.venue)}${roofNote} · forecast not available yet`;
  const bits = [`${Math.round(w.temp)}°F`, `wind ${Math.round(w.wind)} mph${w.gusts ? ` (gusts ${Math.round(w.gusts)})` : ''}`, `${w.precip_prob ?? 0}% precip`];
  if (w.snow_in > 0.1) bits.push(`${w.snow_in}" snow`); else if (w.precip_in > 0.02) bits.push(`${w.precip_in}" rain`);
  return `${esc(g.venue)}${roofNote} · ${bits.join(' · ')}`;
}

function viewGames() {
  return SLATE.games.map(g => {
    const v = g.total_verdict;
    const L = g.lines;
    return `<a class="card leg" href="#game/${g.id}">
      <div class="row"><div class="grow"><div class="lbl">${esc(g.away)} @ ${esc(g.home)}</div>
      <div class="game">${esc(g.kickoff_et)}</div></div>
      <div class="small" style="text-align:right">${L.home_spread != null ? `${esc(g.home)} ${sgn(L.home_spread).replace('.0', '')}` : ''}<br>O/U ${L.total ?? '—'}</div></div>
      <div class="small muted wx">${weatherLine(g)}</div>
      ${v ? `<span class="tag ${v.strength === 'No real edge' ? 'neutral' : 'warn'}">${esc(v.strength)}: ${v.side} (model ${g.projection.total})</span>` : ''}
    </a>`;
  }).join('');
}

function injuryTable(g, s) {
  const rows = (g.injuries[s] || []);
  if (!rows.length) return `<p class="small muted">${esc(g[s])}: no one of note on the report.</p>`;
  return `<table><tr><th>${esc(g[s])}</th><th>Pos</th><th>Status</th><th>Role</th></tr>${rows.map(i =>
    `<tr><td>${esc(i.name)}</td><td>${esc(i.pos)}</td><td>${esc(i.status)}</td><td class="small">${esc(i.role)}</td></tr>`).join('')}</table>`;
}

function nmuBlock(n) {
  return `<div class="card"><b>${esc(n.team)} without ${esc(n.out)}</b> <span class="small muted">(${esc(n.status)}; missed ${n.games_missed} game${n.games_missed === 1 ? '' : 's'} this year)</span>
    <table><tr><th>Teammate</th><th class="n">Targets</th><th class="n">Rec yds</th><th class="n">Carries</th><th class="n">Rush yds</th></tr>
    ${n.mates.map(m => `<tr><td>${esc(m.name)} <span class="muted small">${esc(m.pos)}</span></td>
      ${['targets', 'receiving_yards', 'carries', 'rushing_yards'].map(k => `<td class="n">${m[k][0]} → <b>${m[k][1]}</b></td>`).join('')}</tr>`).join('')}
    </table><p class="small muted">Per game: with him → without him. Small samples; treat one or two games with care.</p></div>`;
}

function viewGame(id) {
  const g = gameById(id);
  if (!g) return '<p class="empty">Game not found.</p>';
  const L = g.lines, P = g.projection, v = g.total_verdict;
  const legs = SLATE.legs.filter(l => l.game_id === id);
  const lineBox = (t, a, b) => `<div><b>${t}</b>${a}<br>${b}</div>`;
  const notes = arr => (arr || []).map(n => `<div class="note ${n.tone}">${esc(n.text)}</div>`).join('');
  let why = '';
  if (v) {
    const call = v.strength === 'No real edge'
      ? `No real edge. The model has ${P.total}, the line is ${L.total}. Skip the total unless something below changes your mind.`
      : `${v.strength} ${v.side.toUpperCase()} ${L.total}. The model has ${P.total} (${sgn(v.diff)}).`;
    why = `<div class="verdict"><div class="v">Over or under?</div>${esc(call)}
      <div class="small muted">Chance the ${v.side.toLowerCase()} hits: ${pct(v.p)}. In the backtest, totals where the model and line were 5+ apart went the model's way ${RECORD ? recFrac(RECORD.totals_when_disagree['5']) : 'about 58% of the time'}.</div></div>
      <ul class="why">${g.total_why.map(w => `<li><span>${esc(w.text)}</span><span class="pts">${w.pts ? (Math.abs(w.pts) > 20 ? w.pts.toFixed(1) : sgn(w.pts)) : ''}</span></li>`).join('')}
      <li><span><b>Projected total</b></span><span class="pts">${P.total}</span></li></ul>`;
  }
  return `<a class="back" href="#games">← All games</a>
  <h2 style="margin-top:8px">${esc(g.away_name)} (${esc(g.away_record || '')}) at ${esc(g.home_name)} (${esc(g.home_record || '')})</h2>
  <div class="small muted">${esc(g.kickoff_et)}</div>
  <div class="card wx">${weatherLine(g)}</div>
  <div class="lines">
    ${lineBox('Spread', `${esc(g.away)} ${L.away_spread != null ? sgn(L.away_spread).replace('.0', '') : '—'} <span class="muted">${odds(L.away_spread_odds)}</span>`, `${esc(g.home)} ${L.home_spread != null ? sgn(L.home_spread).replace('.0', '') : '—'} <span class="muted">${odds(L.home_spread_odds)}</span>`)}
    ${lineBox('Total', `O ${L.total ?? '—'} <span class="muted">${odds(L.over_odds)}</span>`, `U ${L.total ?? '—'} <span class="muted">${odds(L.under_odds)}</span>`)}
    ${lineBox('Moneyline', `${esc(g.away)} ${odds(L.away_ml)}`, `${esc(g.home)} ${odds(L.home_ml)}`)}
  </div>
  <div class="small muted">${esc(L.book || '')} lines. Model projection: ${esc(g.away)} ${P.away_pts}, ${esc(g.home)} ${P.home_pts}.</div>
  ${why}
  <h3>Every bet on this game</h3>
  <table><tr><th>Bet</th><th class="n">Odds</th><th class="n">Market</th><th class="n">Model</th><th class="n">Chance</th></tr>
  ${legs.map(l => `<tr><td>${esc(l.label)}${l.eligible ? '' : ' <span class="tag neutral">over -150</span>'}</td><td class="n">${odds(l.odds)}</td><td class="n">${pct(l.p_market)}</td><td class="n">${pct(l.p_model)}</td><td class="n"><b>${pct(l.p)}</b></td></tr>`).join('')}
  </table>
  <h3>${esc(g.away)} offense vs ${esc(g.home)} defense</h3>${notes(g.notes.away_off)}
  <h3>${esc(g.home)} offense vs ${esc(g.away)} defense</h3>${notes(g.notes.home_off)}
  <h3>Injuries</h3>${injuryTable(g, 'away')}${injuryTable(g, 'home')}
  ${g.next_man_up.length ? `<h3>Next man up</h3>${g.next_man_up.map(nmuBlock).join('')}` : ''}`;
}

const recFrac = a => a ? `${a[0]} of ${a[1]} (${pct(a[0] / a[1])})` : '—';

function viewRecord() {
  const R = RECORD;
  if (!R) return '<p class="empty">No backtest yet.</p>';
  const p = R.params;
  return `<div class="card"><h3 style="margin-top:0">If you'd used this every week</h3>
    <p>Taking the top leg each week (Sunday/Monday games, -150 or better), replayed with only what was known before each game: <b>${R.weekly_hits} of ${R.weekly_n}</b> hit.
    Taking the likeliest leg by the market's odds alone: <b>${R.market_pick_hits} of ${R.weekly_n}</b>.</p>
    <p class="small muted">${p.games} games from the last two seasons. Refit ${esc(p.fitted)}.</p></div>
  <div class="card"><h3 style="margin-top:0">How sharp is the model?</h3>
    <table>
      <tr><th></th><th class="n">Model</th><th class="n">Vegas line</th></tr>
      <tr><td>Avg miss on the total</td><td class="n">${R.total_mae_model.toFixed(1)} pts</td><td class="n">${R.total_mae_line.toFixed(1)} pts</td></tr>
      <tr><td>Avg miss on the margin</td><td class="n">${R.margin_mae_model.toFixed(1)} pts</td><td class="n">${R.margin_mae_line.toFixed(1)} pts</td></tr>
    </table>
    <p class="small">The line is sharper than the model. That's normal: bookmakers see everything. So the app trusts the market's probability and lets the model nudge it by ${pct(p.blend_weight)}.</p>
    <h3>When the model and the line disagree</h3>
    <table><tr><th>Disagree by</th><th class="n">Totals: model right</th><th class="n">Spreads: model right</th></tr>
    ${['2', '3', '4', '5'].map(k => `<tr><td>${k}+ pts</td><td class="n">${recFrac(R.totals_when_disagree[k])}</td><td class="n">${recFrac(R.spreads_when_disagree[k])}</td></tr>`).join('')}
    </table>
    <p class="small muted">You need 52.4% to break even at -110. Totals with a big disagreement have a small edge; spreads don't, so don't take a side just because the model likes it.</p></div>
  <h2>Week by week</h2>
  <div class="card"><table><tr><th>Week</th><th>Top leg</th><th class="n">Chance</th><th class="n">Result</th></tr>
  ${R.weekly.slice().reverse().map(w => `<tr><td>${w.season} W${w.week}</td><td class="small">${esc(w.pick)}</td><td class="n">${pct(w.p)}</td><td class="n ${w.hit ? 'hit' : 'miss'}">${w.hit ? 'Hit' : 'Miss'}</td></tr>`).join('')}
  </table></div>`;
}

function viewAbout() {
  const p = SLATE.params;
  return `<div class="card"><h3 style="margin-top:0">What goes into it</h3>
  <ul class="small">
    <li><b>Lines:</b> DraftKings spread, total and moneyline from ESPN. "Chance" removes the bookmaker's cut so both sides add to 100%.</li>
    <li><b>Model:</b> every team gets an offense and defense rating, adjusted for who they played, from points and from EPA (expected points added per play). Recent games count more, last season a little. Home field included.</li>
    <li><b>Weather:</b> kickoff-hour forecast from Open-Meteo. From past games: each mph of wind over ${p.weather.wind_free} takes about ${Math.abs(p.weather.wind).toFixed(2)} points off the total; under 25°F takes ${Math.abs(p.weather.cold).toFixed(1)}. Steady rain or snow takes 1.</li>
    <li><b>Injuries:</b> ESPN's report. A starting QB out costs his team ${4} points; a receiver with 20%+ of targets 1; smaller roles 0.5. Doubtful counts 75%, questionable 25%.</li>
    <li><b>Next man up:</b> each teammate's per-game targets, catches, yards and carries in games the injured player missed vs played.</li>
    <li><b>Blitz:</b> FTN charting via nflverse counts blitzers on every dropback. Each QB's EPA when blitzed vs not, and how often each defense blitzes.</li>
    <li><b>QB tendencies:</b> share of targets to WR/TE/RB, over the middle (where slot receivers and TEs work; the free data has no slot alignment, so this is the closest stand-in), and 20+ yards downfield.</li>
    <li><b>Defense by position:</b> yards per game allowed to WRs, TEs and RBs.</li>
    <li><b>Player props</b> (optional): The Odds API. Projection = recent-weighted average, adjusted for what the opponent allows to the position and for teammates being out.</li>
  </ul>
  <p class="small muted">Stats through Week ${SLATE.data_through_week}. Props: ${esc(SLATE.props)}.</p></div>
  <div class="card small"><b>Reality check.</b> An 8-leg parlay where every leg is 58% hits about 1 week in 80. Each leg is a coin flip with a slight lean. The goal is fewer bad legs, not certainty. Bet only what you're fine losing.</div>`;
}

function bind() {
  document.querySelectorAll('[data-day]').forEach(b => b.onclick = () => {
    const d = b.dataset.day;
    state.days = state.days.includes(d) ? state.days.filter(x => x !== d) : [...state.days, d];
    save(); route();
  });
  document.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => { state.kind = b.dataset.kind; save(); route(); });
  document.querySelectorAll('[data-dis]').forEach(b => b.onclick = () => { state.hideDisagree = !state.hideDisagree; save(); route(); });
}

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
load();
