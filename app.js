// Parlay Desk: reads data/slate.json (built by pipeline/build.py) and data/track-record.json.
'use strict';

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const pct = p => `${Math.round(p * 100)}%`;
const odds = o => o == null ? '' : (o > 0 ? `+${o}` : `${o}`);
const sgn = x => (x > 0 ? '+' : '') + x.toFixed(1);

let SLATE = null, LIVE = null, RECORD = null, RESEARCH = null, TRENDS = null, PROPRES = null, PICKEM = null, FACTORS = null, IDEAS = null;
const state = JSON.parse(localStorage.getItem('pd-filters2') || 'null') || {days: ['Saturday', 'Sunday', 'Monday'], kind: 'all', hideAvoid: true};
const save = () => localStorage.setItem('pd-filters2', JSON.stringify(state));

async function load() {
  const get = u => fetch(u, {cache: 'no-cache'}).then(r => r.ok ? r.json() : null).catch(() => null);
  [SLATE, RECORD, RESEARCH, TRENDS, PROPRES, PICKEM] = await Promise.all([get('data/slate.json'), get('data/track-record.json'), get('data/research.json'), get('data/trends.json'), get('data/prop-research.json'), get('data/pickem-params.json')]);
  [FACTORS, IDEAS, LIVE] = await Promise.all([get('data/factors-research.json'), get('data/ideas-research.json'), get('data/picks-log.json')]);
  if (!SLATE) { $('#view').innerHTML = '<p class="empty">No slate yet. The GitHub Action builds one each morning.</p>'; return; }
  // Weeks with Saturday games put them in the parlay: switch Saturday on once per week.
  const wk = `${SLATE.season}-${SLATE.week}`;
  if (SLATE.games.some(g => g.day === 'Saturday') && state.satWeek !== wk) {
    if (!state.days.includes('Saturday')) state.days.push('Saturday');
    state.satWeek = wk; save();
  }
  const built = new Date(SLATE.built);
  $('#sub').textContent = `Week ${SLATE.week}, ${SLATE.season} · updated ${built.toLocaleString([], {weekday: 'short', hour: 'numeric', minute: '2-digit'})}`;
  route();
}

function route() {
  const h = location.hash.slice(1) || 'leg';
  const [t, id] = h.split('/');
  document.querySelectorAll('#tabs a').forEach(a => a.classList.toggle('on', a.dataset.t === (t === 'game' ? 'games' : t === 'bet' ? 'leg' : t)));
  if (!SLATE) return;
  const v = $('#view');
  v.innerHTML = t === 'bet' ? viewBet(id) : t === 'game' ? viewGame(id) : t === 'games' ? viewGames() : t === 'record' ? viewRecord() : t === 'pickem' ? viewPickem() : t === 'about' ? viewAbout() : viewLeg();
  window.scrollTo(0, 0);
  bind();
}
window.addEventListener('hashchange', route);

const gameById = id => SLATE.games.find(g => g.id === id);

const legKey = l => encodeURIComponent(`${l.game_id}|${l.label}`);
const VERDICT = {'Good bet': 'good', 'Fair': 'warn', 'Avoid': 'bad'};
const inTen = p => Math.round(p * 10);
const chanceWords = p => `wins about ${inTen(p)} times in 10`;

// the model's own chance, and how much say it gets in hit chance
const modelSay = l => l.kind === 'total' ? (SLATE.params.blend_weights?.total ?? 0.5) : l.kind === 'prop' ? 0.05 : (SLATE.params.blend_weights?.spread ?? 0.05);
const modelTag = l => {
  if (l.role_change) return '<span class="mdl">Model: sits out</span>';
  const d = l.p_model - l.p_market;
  const cls = Math.abs(d) >= 0.05 ? (d > 0 ? 'up' : 'down') : '';
  return `<span class="mdl ${cls}">Model ${pct(l.p_model)}</span>`;
};

function legCard(l, hero) {
  const first = (l.points || [])[0];
  return `<a class="card leg ${hero ? 'hero' : ''}" href="#bet/${legKey(l)}">
    ${hero ? `<div class="eyebrow">${{model: "The model's favorite", vegas: "Vegas's favorite"}[state.sort] || 'Likeliest bet on the board'}</div>` : ''}
    <div class="row"><div class="grow">
      <div class="lbl">${esc(l.label)} <span class="odds">${odds(l.odds)}</span></div>
      <div class="game">${esc(l.game)} · ${esc(l.day)}</div>
    </div><div class="pct">${pct(l.p)}<small>hit chance</small>${modelTag(l)}</div></div>
    <div class="bar-p"><i style="width:${(l.p * 100).toFixed(1)}%"></i></div>
    <div><span class="tag ${VERDICT[l.verdict] || 'neutral'}">${esc(l.verdict || '')}</span></div>
    ${first ? `<p class="small" style="margin:6px 0 0">${first.dir === 'pro' ? '✓' : '✗'} ${esc(first.text)}</p>` : ''}
  </a>`;
}

function viewBet(key) {
  const k = decodeURIComponent(key);
  const l = SLATE.legs.find(x => `${x.game_id}|${x.label}` === k);
  if (!l) return '<p class="empty">Bet not found. The slate may have updated.</p><a class="back" href="#leg">← Back</a>';
  const g = gameById(l.game_id);
  const pts = (l.points || []).map(p => `<li class="${p.dir}"><span class="ic">${p.dir === 'pro' ? '✓' : '✗'}</span><span>${esc(p.text)}</span></li>`).join('');
  return `<a class="back" href="#leg">← All bets</a>
  <div class="card bet">
    <div class="small muted">${esc(l.game)} · ${esc(g ? g.kickoff_et : l.day)}</div>
    <div class="lbl" style="font-size:20px;font-weight:750;margin:4px 0">${esc(l.label)} <span class="odds">${odds(l.odds)}</span></div>
    <div class="verdict-big ${VERDICT[l.verdict] || ''}">${esc(l.verdict)}</div>
    <div class="row" style="margin-top:10px"><div class="pct" style="text-align:left">${pct(l.p)}<small>hit chance</small></div>
      <div class="grow small">This bet ${chanceWords(l.p)}, by our best estimate.</div></div>
    <div class="opinions">
      <div><b>${pct(l.p_market)}</b><small>Sportsbook odds alone</small></div>
      <div><b>${l.role_change ? '–' : pct(l.p_model)}</b><small>My model alone</small></div>
      <div><b>${pct(modelSay(l))}</b><small>Model's say in hit chance</small></div>
    </div>
    <p class="small muted" style="margin:4px 0 0">${l.role_change ? 'The model sits this one out: the line points to a role his history doesn\'t cover.'
      : Math.abs(l.p_model - l.p_market) >= 0.05 ? `The model ${l.p_model > l.p_market ? 'likes this more' : 'likes this less'} than the books do.${modelSay(l) < 0.2 ? ' It only gets a small say here because it can\'t be proven against real lines, so read it as a second opinion.' : ''}`
      : 'The model and the books roughly agree.'}</p>
    <h3>Why</h3>
    <ul class="points">${pts || '<li>Nothing stands out either way.</li>'}</ul>
  </div>
  <p class="small muted">"Good bet" means it's among the likelier bets on the board with nothing big against it. "Avoid" means it's less likely than not, or something serious (like a key injury) works against it.</p>
  ${g ? `<a class="card leg" href="#game/${g.id}"><b>Full game breakdown →</b><div class="small muted">Lines, weather, matchups, injuries, trends</div></a>` : ''}`;
}

function viewLeg() {
  const days = [...new Set(SLATE.games.map(g => g.day))];
  const kinds = [['all', 'All'], ['moneyline', 'Moneyline'], ['spread', 'Spread'], ['total', 'Over/under'], ['prop', 'Player props']];
  let legs = SLATE.legs.filter(l => l.eligible && state.days.includes(l.day) && (state.kind === 'all' || l.kind === state.kind));
  if (state.hideAvoid) legs = legs.filter(l => l.verdict !== 'Avoid');
  const started = id => new Date(gameById(id)?.kickoff) < new Date();
  legs = legs.filter(l => !started(l.game_id));
  const sorts = [['hit', 'Hit chance'], ['model', 'Model says'], ['vegas', 'Vegas says']];
  const sortBy = state.sort || 'hit';
  const key = l => sortBy === 'model' ? (l.role_change ? l.p_market : l.p_model) : sortBy === 'vegas' ? l.p_market : l.p;
  legs.sort((a, b) => key(b) - key(a));
  const sortNote = {hit: 'Sorted by hit chance: Vegas odds with the model mixed in where it has earned a say.',
    model: 'Sorted by what my model alone thinks. It is bolder than Vegas and less proven: check the Record tab for how its picks are doing.',
    vegas: 'Sorted by the betting odds alone, with the bookmaker\'s cut removed.'}[sortBy];
  const top = legs[0];
  const why = () => {
    const of = SLATE.legs.filter(l => (state.kind === 'all' || l.kind === state.kind) && !started(l.game_id));
    const name = state.kind === 'prop' ? 'player props' : 'bets';
    if (!of.length) return state.kind === 'prop' ? 'No player props right now. They are pulled Sunday mornings (and Saturday mornings in weeks with Saturday games), and drop off once a game starts.' : 'No bets left on this slate.';
    const days = of.filter(l => state.days.includes(l.day));
    if (!days.length) return `No ${name} for ${state.days.join(' or ') || 'the days picked'}.Tap a day above.`;
    const ok = days.filter(l => l.eligible);
    if (!ok.length) return `All ${days.length} ${name} on these days are worse than -150, so they don't qualify.`;
    return `All ${ok.length} qualifying ${name} on these days are rated "Avoid". Tap Hide "Avoid" to see them.`;
  };
  const propsNote = SLATE.props && SLATE.props.startsWith('off') ? `<p class="small muted">Player props are off. Add an Odds API key to turn them on (see How it works).</p>` : '';
  return `
  <div class="callout"><b>Hit chance</b> = how often a bet like this wins. 57% means it wins about 6 times in 10 and loses about 4. Every bet here is <b>-150 or better</b>, and at that price even the best one tops out near 60%. Use this to dodge bad picks, not to find a lock.</div>
  <div class="chips">${days.map(d => `<button class="chip ${state.days.includes(d) ? 'on' : ''}" data-day="${d}">${d}</button>`).join('')}</div>
  <div class="chips">${kinds.map(([k, t]) => `<button class="chip ${state.kind === k ? 'on' : ''}" data-kind="${k}">${t}</button>`).join('')}
    <button class="chip ${state.hideAvoid ? 'on' : ''}" data-dis="1">Hide "Avoid"</button></div>
  <div class="chips"><span class="small muted" style="align-self:center">Sort:</span>${sorts.map(([k, t]) => `<button class="chip ${sortBy === k ? 'on' : ''}" data-sort="${k}">${t}</button>`).join('')}</div>
  <p class="small muted" style="margin-top:0">${sortNote}</p>
  ${propsNote}
  ${top ? legCard(top, true) : `<p class="empty">${why()}</p>`}
  ${legs.slice(1, 30).map(l => legCard(l)).join('')}
  <details class="small muted"><summary>Where hit chance comes from</summary>
    <p>It starts from the betting odds: Vegas's price, with the bookmaker's cut removed, is the best single guess at how often a bet wins. Then my model gets a say where it has earned one in testing: ${weights()}. So on over/unders it's half Vegas, half model; on spreads, moneylines and props it's almost all Vegas.</p></details>`;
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
    <table><tr><th>Teammate</th><th class="n">Snap %</th><th class="n">Targets</th><th class="n">Rec yds</th><th class="n">Carries</th><th class="n">Rush yds</th></tr>
    ${n.mates.map(m => `<tr><td>${esc(m.name)} <span class="muted small">${esc(m.pos)}</span></td>
      <td class="n">${m.snap_pct ? `${m.snap_pct[0]} → <b>${m.snap_pct[1]}</b>` : '—'}</td>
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
      <div class="small muted">Hit chance for the ${v.side.toLowerCase()}: ${pct(v.p)}. In the backtest, totals where the model and line were 4+ apart went the model's way ${RECORD ? recFrac(RECORD.totals_when_disagree['4']) : '—'}.</div></div>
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
  <table><tr><th>Bet</th><th class="n">Odds</th><th class="n">Market</th><th class="n">Model</th><th class="n">Hit chance</th></tr>
  ${legs.map(l => `<tr><td>${esc(l.label)}${l.eligible ? '' : ' <span class="tag neutral">over -150</span>'}</td><td class="n">${odds(l.odds)}</td><td class="n">${pct(l.p_market)}</td><td class="n">${pct(l.p_model)}</td><td class="n"><b>${pct(l.p)}</b></td></tr>`).join('')}
  </table>
  <h3>${esc(g.away)} offense vs ${esc(g.home)} defense</h3>${notes(g.notes.away_off)}
  <h3>${esc(g.home)} offense vs ${esc(g.away)} defense</h3>${notes(g.notes.home_off)}
  ${trendsBlock(g)}
  <h3>Injuries</h3>${injuryTable(g, 'away')}${injuryTable(g, 'home')}
  ${g.next_man_up.length ? `<h3>Next man up</h3>${g.next_man_up.map(nmuBlock).join('')}` : ''}`;
}

const weights = () => { const w = SLATE.params.blend_weights || {}; return `over/unders ${pct(w.total ?? 0)} model, spreads and moneylines ${pct(w.spread ?? 0)}, player props 5%`; };
const wlp = a => a ? `${a[0]}-${a[1]}${a[2] ? '-' + a[2] : ''}` : '—';

function trendsBlock(g) {
  const recs = g.records || {};
  const row = t => { const r = recs[t]; if (!r) return `<tr><td>${esc(t)}</td><td colspan="5" class="muted">no games yet</td></tr>`;
    return `<tr><td><b>${esc(t)}</b></td><td class="n">${wlp(r.ats)}</td><td class="n">${wlp(r.fav)} / ${wlp(r.dog)}</td><td class="n">${r.avg_cover > 0 ? '+' : ''}${r.avg_cover}</td><td class="n">${wlp(r.ou)}</td><td class="n">${r.avg_vs_total > 0 ? '+' : ''}${r.avg_vs_total}</td></tr>`; };
  const dist = t => { const r = recs[t]; if (!r) return '';
    return `<div class="small"><b>${esc(t)}</b> vs the spread: ${Object.entries(r.cover_by).map(([k, v]) => `${esc(k)} ${v}`).join(' · ')}</div>`; };
  const hist = (g.history || []).map(h => `<div class="note ${h.lean ? 'good' : ''}">${h.lean ? '<b>Durable trend.</b> ' : '<span class="muted">No edge here: </span>'}${esc(h.text)}</div>`).join('');
  const lk = t => { const l = (g.luck || {})[t]; if (!l) return '';
    const s = v => (v > 0 ? '+' : '') + v.toFixed(1);
    return `<div class="small"><b>${esc(t)}</b> luck: ${s(l.total)} pts/game (${l.rank === 1 ? 'luckiest' : l.rank === 32 ? 'unluckiest' : '#' + l.rank + ' of 32'}): fumbles ${s(l.fum)}, interceptions ${s(l.int)}, field goals ${s(l.fg)}</div>`; };
  const luckRow = (g.luck && (g.luck[g.home] || g.luck[g.away])) ? `<div style="margin:8px 0">${lk(g.away)}${lk(g.home)}
    <p class="small muted">Turnover and kicking luck vs what's expected (fumble recoveries, dropped or caught interception-worthy throws, field goals by distance), both sides of the ball. For context only: taking it out didn't make the model sharper, and luckier teams covering more has held since 2020 but not in 2015-19.</p></div>` : '';
  return `<h3>Betting trends</h3>${luckRow}
  <table><tr><th>${SLATE.season}</th><th class="n">ATS</th><th class="n">Fav / dog</th><th class="n">Avg cover</th><th class="n">O/U</th><th class="n">vs total</th></tr>
  ${row(g.away)}${row(g.home)}</table>
  <div style="margin:6px 0">${dist(g.away)}${dist(g.home)}</div>
  <p class="small muted">Records are against the closing line. "Avg cover" is how many points a team beat (or missed) the spread by; "vs total" is points over (or under) the total. Shown for context: since 2010, teams covering 65%+ through Week 9 covered ${TRENDS ? pct(TRENDS.persistence.cover.hot_then) : '50%'} the rest of the way.</p>
  ${hist ? `<h3>History says</h3>${hist}` : ''}`;
}

const recFrac = a => a ? `${a[0]} of ${a[1]} (${pct(a[0] / a[1])})` : '—';

// Live record: the top bets locked in before each game day, graded after (data/picks-log.json).
function liveCard() {
  if (!LIVE || !LIVE.summary) return '';
  const S = LIVE.summary, M = {hit: 'Hit chance', model: 'Model alone', vegas: 'Vegas alone'};
  const col = {hit: 'p', model: 'p_model', vegas: 'p_market'};
  const wl = r => r && (r.w + r.l) ? `${r.w}-${r.l}${r.push ? `-${r.push}` : ''}` : '–';
  const cell = r => r && (r.w + r.l) ? `<b>${wl(r)}</b><div class="small muted">${Math.round(100 * r.w / (r.w + r.l))}% · exp. ${r.expected}</div>` : '<span class="muted">–</span>';
  const res = l => !l.result ? '<span class="muted">Pending</span>' : l.result === 'win' ? '<span class="hit">Hit</span>' : l.result === 'loss' ? '<span class="miss">Miss</span>' : `<span class="muted">${l.result === 'push' ? 'Push' : 'Void'}</span>`;
  const actual = l => l.actual == null ? '' : l.kind === 'total' ? ` (${l.actual} pts)` : l.kind === 'prop' ? ` (${l.actual})` : ` (${l.actual ? `${l.actual > 0 ? 'won' : 'lost'} by ${Math.abs(l.actual)}` : 'tied'})`;
  const days = Object.values(LIVE.days).sort((a, b) => b.date.localeCompare(a.date));
  const dayRec = S.days.reduce((o, d) => (o[d.date] = d, o), {});
  return `<div class="card"><h3 style="margin-top:0">Live record</h3>
    <p class="small">Before each game day's first kickoff, the app locks in its top 5 bets (-150 or better, one per market) three ways: by hit chance, by my model alone, and by Vegas alone. After the games they're graded from the box score. Started ${esc(days[days.length - 1]?.date || '')}.</p>
    <div class="scroll"><table><tr><th>Ranked by</th><th class="n">#1 pick</th><th class="n">Top 3</th><th class="n">Top 5</th></tr>
    ${Object.keys(M).map(m => `<tr><td>${M[m]}</td><td class="n">${cell(S.methods[m].top1)}</td><td class="n">${cell(S.methods[m].top3)}</td><td class="n">${cell(S.methods[m].top5)}</td></tr>`).join('')}
    <tr><td>Every "Good bet"</td><td></td><td></td><td class="n">${cell(S.good)}</td></tr></table></div>
    <p class="small muted">Won-lost(-pushed). "exp." is how many that method expected to win, so you can see if it's overconfident: if the model keeps expecting more wins than it gets, trust it less. A push counts as a loss in the parlay. A player who doesn't play is void. A few days tells you almost nothing: give it a season.</p>
    ${days.map(d => `<details><summary><b>${esc(d.weekday)} ${esc(d.date.slice(5))}</b> · Week ${d.week} · ${['hit', 'model', 'vegas'].map(m => `${M[m].split(' ')[0]} ${wl(dayRec[d.date]?.[m])}`).join(' · ')}</summary>
      ${Object.keys(M).map(m => `<div class="small" style="margin:.5em 0 .2em"><b>Top 3 by ${M[m].toLowerCase()}</b></div>
        <table>${(d.top[m] || []).slice(0, 3).map(i => LIVE.legs[i]).filter(Boolean).map(l => `<tr><td class="small">${esc(l.label)} <span class="muted">${l.odds > 0 ? '+' : ''}${l.odds} · ${esc(l.game)}</span></td><td class="n small">${pct(l[col[m]])}</td><td class="n small">${res(l)}<span class="muted">${actual(l)}</span></td></tr>`).join('') || '<tr><td class="small muted">No bet at 50%+</td></tr>'}</table>`).join('')}
      <p class="small muted">Locked in from the slate updated ${new Date(d.as_of).toLocaleString([], {weekday: 'short', hour: 'numeric', minute: '2-digit'})}.</p></details>`).join('')}
  </div>`;
}

function viewRecord() {
  const R = RECORD;
  if (!R) return '<p class="empty">No backtest yet.</p>';
  const p = R.params;
  return `${liveCard()}<div class="card"><h3 style="margin-top:0">If you'd used this every week</h3>
    <p>Taking the top leg each week (Saturday/Sunday/Monday games, -150 or better), replayed with only what was known before each game: <b>${R.weekly_hits} of ${R.weekly_n}</b> hit.
    Taking the likeliest leg by the market's odds alone: <b>${R.market_pick_hits} of ${R.weekly_n}</b>.</p>
    <p class="small muted">${p.games} games from the last two seasons. Refit ${esc(p.fitted)}.</p></div>
  <div class="card"><h3 style="margin-top:0">How sharp is the model?</h3>
    <table>
      <tr><th></th><th class="n">Model</th><th class="n">Vegas line</th></tr>
      <tr><td>Avg miss on the total</td><td class="n">${R.total_mae_model.toFixed(1)} pts</td><td class="n">${R.total_mae_line.toFixed(1)} pts</td></tr>
      <tr><td>Avg miss on the margin</td><td class="n">${R.margin_mae_model.toFixed(1)} pts</td><td class="n">${R.margin_mae_line.toFixed(1)} pts</td></tr>
    </table>
    <p class="small">On totals the model is about as accurate as the line, and blending the two beat either alone, so the model gets half the say. On the margin the line is still sharper, so for spreads and moneylines the model barely votes. Current weights: ${weights()}.</p>
    <h3>When the model and the line disagree</h3>
    <table><tr><th>Disagree by</th><th class="n">Totals: model right</th><th class="n">Spreads: model right</th></tr>
    ${['2', '3', '4', '5'].map(k => `<tr><td>${k}+ pts</td><td class="n">${recFrac(R.totals_when_disagree[k])}</td><td class="n">${recFrac(R.spreads_when_disagree[k])}</td></tr>`).join('')}
    </table>
    <p class="small muted">You need 52.4% to break even at -110. Totals with a big disagreement have gone the model's way; spreads haven't, so don't take a side just because the model likes it. Samples are small: a few dozen games.</p></div>
  ${viewResearch()}
  <h2>Week by week</h2>
  <div class="card"><table><tr><th>Week</th><th>Top leg</th><th class="n">Chance</th><th class="n">Result</th></tr>
  ${R.weekly.slice().reverse().map(w => `<tr><td>${w.season} W${w.week}</td><td class="small">${esc(w.pick)}</td><td class="n">${pct(w.p)}</td><td class="n ${w.hit ? 'hit' : 'miss'}">${w.hit ? 'Hit' : 'Miss'}</td></tr>`).join('')}
  </table></div>`;
}

function viewLuck() {
  const L = RESEARCH && RESEARCH.luck;
  if (!L) return '';
  return `<div class="card"><h3 style="margin-top:0">Box-score luck</h3>
    <p class="small">Fumble recoveries, interceptions vs interception-worthy throws, and field goals vs expected by distance.</p>
    <table><tr><th></th><th class="n">Margin</th><th class="n">Total</th></tr>
    ${L.model.map(r => `<tr><td class="small">${esc(r.name)}</td><td class="n">${r.margin.toFixed(2)}</td><td class="n">${r.total.toFixed(2)}</td></tr>`).join('')}</table>
    <p class="small">Taking luck out made the margin worse and the total no better, so the model leaves it alone. It already leans on per-play efficiency over a long window, which washes most luck out.</p>
    <table><tr><th>Luckier team (2+ pts/game gap) covers</th><th class="n">Rate</th><th class="n">Games</th></tr>
    ${L.cover.map(c => `<tr><td class="small">${esc(c.era)}</td><td class="n">${pct(c.rate)}</td><td class="n">${c.n}</td></tr>`).join('')}</table>
    <p class="small">The usual advice is to fade lucky teams. Here they've covered more since 2020, but not in 2015-19, so it's on the watch list, not in the numbers.</p></div>`;
}

function ideasCard() {
  const F = IDEAS;
  if (!F) return '';
  const g = F.games.map(r => `<tr><td class="small">${esc(r.situation)}<br><span class="muted">${r.bet === 'over' ? 'over' : 'covers'}, ${r.all.n} games</span></td>
    <td class="n">${pct(r.all.rate)}</td><td class="n">${pct(r['2010-17'].rate)}</td><td class="n">${pct(r['2018-25'].rate)}</td>
    <td>${r.edge ? '<span class="tag good">Edge</span>' : '<span class="tag neutral">No</span>'}</td></tr>`).join('');
  const p = F.props.map(r => `<tr><td class="small">${esc(r.group)}<br><span class="muted">${r.all.n || 0} player games</span></td>
    <td class="n">${r.all.over != null ? pct(r.all.over) : '–'}</td>${['2016-19', '2020-23', '2024-26'].map(e => `<td class="n">${r[e].over != null ? pct(r[e].over) : '–'}</td>`).join('')}
    <td>${r.used ? '<span class="tag good">Used</span>' : r.lean ? '<span class="tag warn">Lean</span>' : '<span class="tag neutral">No</span>'}</td></tr>`).join('');
  return `<div class="card"><h3 style="margin-top:0">Coaching changes and referees (game lines)</h3>
    <div class="scroll"><table><tr><th></th><th class="n">Hit</th><th class="n">2010-17</th><th class="n">2018+</th><th></th></tr>${g}</table></div>
    <p class="small muted">Teams after a mid-season head-coach change have covered 55%, steady in both eras, but it's only about 30 changes, so it shows as a light history note. Referee crews' past over rates don't carry over. Coordinator changes aren't in the free data.</p></div>
  <div class="card"><h3 style="margin-top:0">Weather, revenge games, play-calling (player props)</h3>
    <div class="scroll"><table><tr><th></th><th class="n">Over</th><th class="n">16-19</th><th class="n">20-23</th><th class="n">24-26</th><th></th></tr>${p}</table></div>
    <p class="small muted">Wind of 15+ mph is the one that passes: receivers and QBs beat their usual yards only about 42% of the time, so the props model trims receiving and passing yards about 12% when the forecast is that windy. Cold leans the same way but not enough. Revenge games against a former team: nothing. Running backs on favorites do go over (about 54%), but that's the point spread, which the model already uses; how a team calls plays when ahead or behind adds little on top.</p></div>`;
}

function factorsCard() {
  const F = FACTORS;
  if (!F) return '';
  const tag = ok => ok ? '<span class="tag good">Edge</span>' : '<span class="tag neutral">No</span>';
  const g = F.games.map(r => `<tr><td class="small">${esc(r.situation)}<br><span class="muted">${r.bet === 'over' ? 'over' : 'covers'}, ${r.all.n} games</span></td>
    <td class="n">${pct(r.all.rate)}</td><td class="n">${pct(r['2010-17'].rate)}</td><td class="n">${pct(r['2018-25'].rate)}</td><td>${tag(r.edge)}</td></tr>`).join('');
  const p = F.props.map(r => `<tr><td class="small">${esc(r.group)}<br><span class="muted">${r.all.n || 0} player games</span></td>
    <td class="n">${r.all.over != null ? pct(r.all.over) : '–'}</td>${['2016-19', '2020-23', '2024-26'].map(e => `<td class="n">${r[e].over != null ? pct(r[e].over) : '–'}</td>`).join('')}
    <td>${r.used ? '<span class="tag good">Used</span>' : r.lean ? '<span class="tag warn">Lean</span>' : '<span class="tag neutral">No</span>'}</td></tr>`).join('');
  return `<div class="card"><h3 style="margin-top:0">Rest, byes, travel, turf, international, lost seasons (game lines)</h3>
    <div class="scroll"><table><tr><th></th><th class="n">Hit</th><th class="n">2010-17</th><th class="n">2018+</th><th></th></tr>${g}</table></div>
    <p class="small muted">Same rule as above. Short rest, byes, rest edges, division dogs, revenge games, bounce-backs after blowouts, three straight road games, home dogs, Denver's altitude, Thursday and night totals: none clear the bar. The market prices them. Rest and travel also made my game model worse when I tried adding them. International favorites have covered 32 of 48, but that's too few games to trust. Lost-season teams don't fold against the spread: the market already expects them to lose. Turf vs grass doesn't move totals or spreads beyond a point or two of noise.</p></div>
  <div class="card"><h3 style="margin-top:0">Injuries, age, rookies, rest, turf, lost seasons (player props)</h3>
    <div class="scroll"><table><tr><th></th><th class="n">Over</th><th class="n">16-19</th><th class="n">20-23</th><th class="n">24-26</th><th></th></tr>${p}</table></div>
    <p class="small muted">"Over" = how often he beat his usual number (a typical game is 50%), 2016-2026. An effect counts if it's 47% or less (or 53%+) in every era with 300+ games. Players back after missing 2+ games are the one that passes (the 2-3 and 4+ rows, about 35% together), so the props model trims them about 22%. Back from 1 missed game and rookies late in the season (they keep improving) lean, but not enough to use. Age, short weeks, byes, night games, international trips and turf don't matter beyond what his recent games already show (turf adds about 1%, too small to use). Players on lost-season teams don't pack it in: they've matched their usual numbers late in the year.</p></div>`;
}

function viewSituations() {
  const T = TRENDS;
  if (!T) return '';
  const rows = Object.values(T.situations);
  const p = T.persistence;
  const lean = s => s.lean ? `<span class="tag good">${s.stat === 'over' ? (s.lean === 'under' ? 'Under' : 'Over') : s.stat === 'away_cover' ? 'West team' : s.stat === 'newc_cover' ? 'New coach' : (s.lean === 'against' ? 'Underdog' : 'Favorite')}</span>` : '<span class="tag neutral">No edge</span>';
  return `<div class="card"><h3 style="margin-top:0">Situations vs the closing line, since 2010</h3>
    <table><tr><th></th><th class="n">Hit</th><th class="n">2010-17</th><th class="n">2018+</th><th></th></tr>
    ${rows.map(s => `<tr><td class="small">${esc(s.label)}<br><span class="muted">${s.stat === 'over' ? 'over' : s.stat === 'fav_cover' ? 'favorite covers' : s.stat === 'away_cover' ? 'West Coast team covers' : s.stat === 'newc_cover' ? 'new-coach team covers' : 'home covers'}, ${s.n} games</span></td>
      <td class="n">${pct(s.rate)}</td><td class="n">${pct(s.early)}</td><td class="n">${pct(s.recent)}</td><td>${lean(s)}</td></tr>`).join('')}</table>
    <p class="small">An edge needs 53%+ (or 47% or less), 150+ games, and the same lean in both eras. Five pass, out of about 30 situations tried, so expect one or two of those to be luck: <b>moderate wind (10-14 mph) favors the under</b>, <b>favorites of 7.5-10 don't cover enough</b>, <b>West Coast teams cover at 1 PM ET games</b> (the body-clock worry looks overpriced), <b>teams that changed head coaches mid-season cover</b> (only about 30 changes, so lightly), and, barely, <b>totals of 38.5-41.5 lean over</b>. The size of the total otherwise doesn't matter: games with a 55 total score about 55 on average, and go over about half the time. Rankings aren't here because the total already prices them: across 2012-2025, games between top-ranked offenses or defenses didn't go over or under the line more than others.</p></div>
  ${factorsCard()}
  ${ideasCard()}
  <div class="card"><h3 style="margin-top:0">Do team betting streaks continue?</h3>
    <table><tr><th>Through Week 9</th><th class="n">Rest of season</th><th class="n">Games</th></tr>
    <tr><td class="small">Covered 65%+</td><td class="n">covered ${pct(p.cover.hot_then)}</td><td class="n">${p.cover.n_hot}</td></tr>
    <tr><td class="small">Covered 35% or less</td><td class="n">covered ${pct(p.cover.cold_then)}</td><td class="n">${p.cover.n_cold}</td></tr>
    <tr><td class="small">Went over 65%+</td><td class="n">went over ${pct(p.over.hot_then)}</td><td class="n">${p.over.n_hot}</td></tr>
    <tr><td class="small">Went over 35% or less</td><td class="n">went over ${pct(p.over.cold_then)}</td><td class="n">${p.over.n_cold}</td></tr></table>
    <p class="small">No. The line adjusts, and a team's record against it doesn't carry forward.</p></div>`;
}

function viewResearch() {
  const R = RESEARCH;
  if (!R) return '';
  const best = (rows, key) => Math.min(...rows.map(r => r[key]));
  const cell = (v, b) => `<td class="n">${v === b ? `<b>${v.toFixed(2)}</b>` : v.toFixed(2)}</td>`;
  const tm = R.team, bm = best(tm, 'margin'), bt = best(tm, 'total');
  const pr = R.player_recency;
  const verdict = {real: ['good', 'Holds up'], weak: ['warn', 'Weak'], noise: ['bad', 'Noise']};
  const names = {receiving_yards: 'Receiving yards', receptions: 'Receptions', rushing_yards: 'Rushing yards'};
  return `<h2>What we tested</h2>
  <p class="small muted">Every idea is tested on past games before it touches the numbers. Ideas that fail stay out, even good-sounding ones. Last run ${esc(R.run)}.</p>
  <div class="card"><h3 style="margin-top:0">Team model: average miss per game</h3>
    <table><tr><th></th><th class="n">Margin</th><th class="n">Total</th></tr>
    ${tm.map(r => `<tr><td class="small">${esc(r.name)}</td>${cell(r.margin, bm)}${cell(r.total, bt)}</tr>`).join('')}
    <tr><td class="small muted">Vegas closing line</td><td class="n muted">${tm[0].margin_line.toFixed(2)}</td><td class="n muted">${tm[0].total_line.toFixed(2)}</td></tr></table>
    <p class="small">Giving each QB his own rating was the biggest gain: a team's offense now changes when the starter does. Rest and travel made it worse, so they're out.</p></div>
  <div class="card"><h3 style="margin-top:0">Hot and cold streaks</h3>
    <p class="small"><b>Teams:</b> a game's weight halving every N weeks, average miss on the margin.</p>
    <table><tr><th>N weeks</th>${R.team_recency.map(r => `<th class="n">${r.half_life}</th>`).join('')}</tr>
    <tr><td>Margin</td>${R.team_recency.map(r => `<td class="n">${r.margin.toFixed(2)}</td>`).join('')}</tr></table>
    <p class="small"><b>Players:</b> next-game miss when weighting the last few games heavily ("hot hand") vs a steadier average.</p>
    <table><tr><th></th><th class="n">Last ~2</th><th class="n">Last ~3</th><th class="n">Last ~6</th><th class="n">Season</th></tr>
    ${pr.map(r => { const ks = ['hl_1.5', 'hl_3', 'hl_6', 'season'], lo = Math.min(...ks.map(k => r[k])); return `<tr><td class="small">${names[r.stat]}</td>${ks.map(k => cell(r[k], lo)).join('')}</tr>`; }).join('')}</table>
    <p class="small">Streaks barely predict anything. Leaning on the last game or two is the worst option for teams and players alike. The app shows streaks for context but doesn't weight them extra.</p></div>
  <div class="card"><h3 style="margin-top:0">Snap counts</h3>
    <table><tr><th></th><th class="n">Average only</th><th class="n">+ recent snap share</th></tr>
    ${R.snaps.map(r => `<tr><td class="small">${names[r.stat]}</td><td class="n">${r.avg.toFixed(3)}</td><td class="n"><b>${r.with_snaps.toFixed(3)}</b></td></tr>`).join('')}</table>
    <p class="small">A role change (more or fewer snaps the last two games) is a real signal, small but consistent. It's in the player projections.</p></div>
  <div class="card"><h3 style="margin-top:0">Does it hold up from one season (or half-season) to the next?</h3>
    <table><tr><th></th><th class="n">Corr.</th><th></th></tr>
    ${R.stability.map(r => `<tr><td class="small">${esc(r.name)}<br><span class="muted">${esc(r.test)}, ${r.n}</span></td><td class="n">${r.corr.toFixed(2)}</td><td><span class="tag ${verdict[r.verdict][0]}">${verdict[r.verdict][1]}</span></td></tr>`).join('')}</table>
    <p class="small">Correlation near 0 means last year's number tells you nothing about this year's. Team habits (blitz rate, man coverage, pressure) hold up. Player splits ("he struggles vs the blitz", "he feasts on man") don't, so the app shows them for context only.</p></div>
  ${viewLuck()}
  ${viewSituations()}`;
}

const STAT_COLS = [['receiving_yards', 'Rec yds'], ['receptions', 'Catches'], ['rushing_yards', 'Rush yds'], ['passing_yards', 'Pass yds']];

function propsAbout() {
  const R = PROPRES;
  const steps = `<ol class="small">
    <li><b>Lines:</b> over/under prices from DraftKings, FanDuel, BetMGM and Caesars (The Odds API). The best-priced book wins. Pulled Sunday mornings, and Saturday mornings in weeks with Saturday games.</li>
    <li><b>Recent form:</b> his average this season, with each game counting half as much as one 6 games newer. A shorter memory ("he's hot") predicted worse in testing, so streaks are shown but not weighted extra.</li>
    <li><b>Snap counts:</b> half the guess is his production per snap × his snap share over the last 2 games, so a role change shows up right away.</li>
    <li><b>Matchup and usage:</b> a few extra inputs per stat, each kept only if it made the guess better in two seasons it wasn't fit on (table below). They move a typical guess by under 10%.</li>
    <li><b>Backup QB:</b> when a clearly weaker QB starts (worse by 0.15+ EPA per dropback, or one who's barely played), WRs and RBs have gained about 20% fewer yards and made about 14% fewer catches than their form with the starter, in every stretch since 2016 (2016-19, 2020-23, 2024-26). Tight ends didn't drop (backups check down to them), and a backup who's about as good made no steady difference. Games he's already played with the backup count against the drop.</li>
    <li><b>O-line and run defense (rushing yards):</b> run blocking is measured in line yards per run (losses count extra, yards 5-10 half, nothing past 10, since long runs are mostly the back). Tested on every RB game since 2016: a back facing a soft run defense (worst 20%) beat his average about 57% of the time, and one facing a stout one about 42%. A top run-blocking line was already in his average and then some (backs behind the best lines went over only about 45%), so it nudges down. Missing O-line starters (from snap counts) made no steady difference, in any era, so injuries up front aren't counted.</li>
    <li><b>Wind and missed games:</b> receiving and passing yards are trimmed about 12% when the forecast is 15+ mph outdoors, and anyone back after missing 2+ games about 22%. Both held in every stretch since 2016 (see Record).</li>
    <li><b>Teammates out:</b> if a teammate is out and he has played without him, half the guess is his numbers in those games.</li>
    <li><b>New roles:</b> when the line is far from what he usually does (for rushing yards, 75%+ above his typical game and 25+ yards more, or under 55% of it), the books know something his history doesn't, usually a teammate out or a limited snap count. The model sits those out and the hit chance is the odds alone, with a note saying why.</li>
    <li><b>Spread of outcomes:</b> player games swing a lot, and most land below the average (a few big games pull it up). The guess is scaled so its chances match how often props of each kind have really hit.</li>
    <li><b>Hit chance</b> is 95% the sportsbook's (cut removed), 5% this model. There's no free history of real prop lines, so the model can't be tested the way game lines are.</li></ol>`;
  if (!R || !R.tests) return `<div class="card"><h3 style="margin-top:0">Player props: what goes in</h3>${steps}</div>`;
  const used = {};
  (R.chosen || []).forEach(c => c.features.forEach(f => { used[c.stat + '|' + f] = 1; }));
  const feats = [...new Set(R.tests.map(t => t.feature))];
  const cell = (f, st) => {
    const t = R.tests.find(x => x.feature === f && x.stat === st);
    if (!t) return '<td class="muted">–</td>';
    if (used[st + '|' + f]) return '<td class="hit">✓ used</td>';
    const folds = ['A', 'B'].filter(k => t[k]);
    const helps = folds.length && folds.every(k => t[k].gain_pct > 0 && t[k].lean_hit > 0.5);
    return helps ? '<td>small help</td>' : '<td class="muted">no</td>';
  };
  const label = f => esc(R.tests.find(t => t.feature === f).label);
  const best = st => { const c = (R.chosen || []).find(x => x.stat === st && x.fold === 'B'); return c ? `<td class="n">${pct(c.lean_hit)}</td>` : '<td></td>'; };
  return `<div class="card"><h3 style="margin-top:0">Player props: what goes in</h3>${steps}</div>
  <div class="card"><h3 style="margin-top:0">What I tested for props</h3>
  <p class="small">Every player game from week 4 on, 2024 to now (${R.rows.toLocaleString()} player-stat games), replayed with only what was known before kickoff. Each input was fit on earlier seasons and scored on a later one (2025, then 2026). <b>Used</b> = kept because it helped in both. <b>Small help</b> = helped a little alone but added nothing with the others. <b>No</b> = didn't help in both.</p>
  <div class="scroll"><table class="small"><tr><th>Input</th>${STAT_COLS.map(([, t]) => `<th>${t}</th>`).join('')}</tr>
  ${feats.map(f => `<tr><td>${label(f)}</td>${STAT_COLS.map(([s]) => cell(f, s)).join('')}</tr>`).join('')}
  <tr><td><b>Lean right, 2026</b></td>${STAT_COLS.map(([s]) => best(s)).join('')}</tr></table></div>
  <p class="small muted">"Lean right" is how often the real number landed on the side the extra inputs pointed, in the 40% of games where they leaned hardest, against a stand-in line built from his recent form. Real sportsbook lines already price in a lot of this (team totals, volume, injuries), so expect much less against them. That's why it still gets only a 5% say.</p>
  <p class="small muted"><b>Strength of schedule (tested, not used for props):</b> I re-rated every defense input (yards allowed to each position, pass defense, pass rush, run defense and run blocking) against the offenses each defense actually faced, and swapped those into the prop model. It was a wash for receivers and slightly worse for rushing and passing yards, and over 2016-2026 adjusted run-blocking numbers did worse than raw ones in both tests. Schedules even out over the recent-weighted games, and the adjustment adds noise. The game model's team ratings are schedule-adjusted.</p>
  <p class="small muted"><b>Man vs zone (tested, not used):</b> as a group, tight ends gain about 20% fewer yards per route against man than zone (both 2024 and 2025); WRs come out about even. But a player's own man/zone split doesn't carry over (2024 to 2025 correlation 0.02), and neither his split nor the opponent's man rate improved WR or TE projections on 2025 games. Coverage data is public only for 2024-25, so it's shown as information in game notes.</p>
  <p class="small muted">Not in the free data: routes run after 2025 (tested on 2024-25: per-route production didn't help yards, helped catches a little), true slot alignment, cornerback matchups.</p></div>`;
}

function viewAbout() {
  const p = SLATE.params;
  return `<div class="card"><h3 style="margin-top:0">What goes into it</h3>
  <ul class="small">
    <li><b>Lines:</b> DraftKings spread, total and moneyline from ESPN. "Chance" removes the bookmaker's cut so both sides add to 100%.</li>
    <li><b>Model:</b> every team gets an offense and defense rating, adjusted for who they played, from points and from EPA (expected points added per play). Each QB with enough snaps gets his own rating, so a backup starting changes the projection. A game's weight halves every ${SLATE.params.config?.half_life ?? 10} weeks; last season counts a little. Home field included.</li>
    <li><b>Weather:</b> kickoff-hour forecast from Open-Meteo. From past games: each mph of wind over ${p.weather.wind_free} takes about ${Math.abs(p.weather.wind).toFixed(2)} points off the total; under 25°F takes ${Math.abs(p.weather.cold).toFixed(1)}. Steady rain or snow takes 1.</li>
    <li><b>Injuries:</b> ESPN's report. A starting QB costs what the model rates him over a backup. A receiver with 20%+ of targets costs 1 point, smaller roles 0.5 (rough numbers). Doubtful counts 75%, questionable 25%.</li>
    <li><b>Snap counts:</b> each player's share of snaps; big changes over the last two games are flagged as role changes, and feed the props.</li>
    <li><b>Pressure:</b> how often each defense pressures the QB (Pro Football Reference, via nflverse).</li>
    <li><b>Coverage:</b> how often each defense played man and its favorite shell. Only last season's data is public, so it's labeled that way.</li>
    <li><b>Next man up:</b> each teammate's per-game targets, catches, yards and carries in games the injured player missed vs played.</li>
    <li><b>Blitz:</b> FTN charting via nflverse counts blitzers on every dropback: how often each defense blitzes (a steady habit), and each QB's numbers when blitzed (shown, but it doesn't predict well).</li>
    <li><b>QB tendencies:</b> share of targets to WR/TE/RB, over the middle (where slot receivers and TEs work; the free data has no slot alignment, so this is the closest stand-in), and 20+ yards downfield.</li>
    <li><b>Defense by position:</b> yards per game allowed to WRs, TEs and RBs.</li>
    <li><b>Player props:</b> see the next card.</li>
  </ul>
  <p class="small muted">Stats through Week ${SLATE.data_through_week}. Props: ${esc(SLATE.props)}.</p>
  <p class="small muted"><b>How often it updates:</b> game lines, injuries, weather and the model rerun every hour, every 30 minutes on Thursday, Saturday and Monday afternoons, and every 20 minutes on Sundays from 10 AM to 7 PM ET. That's free. Player-prop prices only refresh Saturday and Sunday at 10 AM ET (they cost Odds API credits), but every rerun re-checks those props against the latest injuries and weather. A change to the model goes live within a few minutes. GitHub sometimes runs scheduled jobs late, so the "updated" time up top is the real one.</p></div>
  ${propsAbout()}
  <div class="card small"><b>Reality check.</b> An 8-leg parlay where every leg is 58% hits about 1 week in 80. Each leg is a coin flip with a slight lean. The goal is fewer bad legs, not certainty. Bet only what you're fine losing.</div>`;
}

// ---------- Pick'em ----------
// Scoring: underdog wins straight up 3, either side covers 2 (push = loss), favorite wins straight up 1.
// One mortal lock a week: double points if right, -3 if wrong.
const PK = JSON.parse(localStorage.getItem('pd-pickem') || '{}');  // {gameId: league home spread}
const savePK = () => localStorage.setItem('pd-pickem', JSON.stringify(PK));
const PTS = {dog: 3, ats: 2, fav: 1};
const LOCK_MISS = 3;
const noVig2 = (a, b) => { const i = o => o < 0 ? -o / (-o + 100) : 100 / (o + 100); const x = i(a), y = i(b); return x / (x + y); };

function marginDist(s) {
  // P(home margin = k): normal curve around the market spread, reshaped by how often each margin really happens
  const P = PICKEM, out = [];
  let tot = 0;
  for (let k = -P.kmax; k <= P.kmax; k++) {
    const v = Math.exp(-0.5 * ((k - s) / P.sd) ** 2) * (P.key[Math.abs(k)] ?? 1);
    out.push([k, v]); tot += v;
  }
  return out.map(([k, v]) => [k, v / tot]);
}

function pickOptions(g) {
  const L = g.lines || {};
  if (L.home_spread == null || !PICKEM) return null;
  const mkt = L.home_spread;
  const line = PK[g.id] ?? mkt;  // league's locked home spread
  const d = marginDist(-mkt);
  const pAbove = x => d.filter(([k]) => k > x).reduce((a, [, p]) => a + p, 0);
  const pHomeCover = pAbove(-line), pAwayCover = 1 - pAbove(-line - 1e-9) ;
  const pPush = 1 - pHomeCover - pAwayCover;
  // straight up: the moneyline (cut removed) is the best guess; the curve if there's none
  const pHomeWin = (L.home_ml && L.away_ml) ? noVig2(L.home_ml, L.away_ml) : pAbove(0) / (1 - d.find(([k]) => k === 0)[1]);
  const homeFav = line < 0 || (line === 0 && pHomeWin >= 0.5);
  const fav = homeFav ? g.home : g.away, dog = homeFav ? g.away : g.home;
  const pFav = homeFav ? pHomeWin : 1 - pHomeWin;
  const sp = v => (v > 0 ? '+' : '') + v;
  const opts = [
    {key: 'dog', label: `${dog} to win`, kind: 'Underdog straight up', p: 1 - pFav, pts: PTS.dog},
    {key: 'ats_h', label: `${g.home} ${sp(line)}`, kind: 'Spread', p: pHomeCover, pts: PTS.ats},
    {key: 'ats_a', label: `${g.away} ${sp(-line)}`, kind: 'Spread', p: pAwayCover, pts: PTS.ats},
    {key: 'fav', label: `${fav} to win`, kind: 'Favorite straight up', p: pFav, pts: PTS.fav},
  ].map(o => ({...o, ev: o.p * o.pts, lockEv: 2 * o.pts * o.p - LOCK_MISS * (1 - o.p)}));
  opts.sort((a, b) => b.ev - a.ev);
  const best = opts[0];
  const lock = opts.reduce((a, o) => (o.lockEv - best.ev > a.lockEv - best.ev ? o : a));
  return {line, mkt, pPush, opts, best, lock, lockGain: lock.lockEv - best.ev, started: new Date(g.kickoff) < new Date()};
}

function viewPickem() {
  if (!PICKEM) return '<p class="empty">Pick\'em data hasn\'t loaded yet.</p>';
  const games = SLATE.games.slice().sort((a, b) => a.kickoff.localeCompare(b.kickoff)).map(g => ({g, o: pickOptions(g)})).filter(x => x.o);
  const open = games.filter(x => !x.o.started);
  const noLock = localStorage.getItem('pd-pickem-nolock') === '1';
  const lock = noLock ? null : open.reduce((a, x) => (!a || x.o.lockGain > a.o.lockGain ? x : a), null);
  const total = open.reduce((a, x) => a + x.o.best.ev, 0) + (lock && lock.o.lockGain > 0 ? lock.o.lockGain : 0);
  const sp = v => (v > 0 ? '+' : '') + v;
  const card = ({g, o}) => {
    const isLock = lock && lock.g.id === g.id && lock.o.lockGain > 0;
    const pick = isLock ? o.lock : o.best;
    const edited = PK[g.id] != null && PK[g.id] !== o.mkt;
    return `<div class="card ${isLock ? 'hero' : ''}">
      ${isLock ? '<div class="eyebrow">Mortal lock</div>' : ''}
      <div class="row"><div class="grow"><b>${esc(g.away)} @ ${esc(g.home)}</b> <span class="small muted">${esc(g.kickoff_et)}</span></div>
        ${o.started ? '<span class="tag neutral">Started</span>' : ''}</div>
      <div class="pk-line small">League line: <button class="chip" data-pk="${g.id}" data-step="-0.5">−½</button>
        <b>${esc(g.home)} ${sp(o.line)}</b>
        <button class="chip" data-pk="${g.id}" data-step="0.5">+½</button>
        ${edited ? `<button class="chip" data-pk="${g.id}" data-step="reset">Reset</button> <span class="muted">market ${esc(g.home)} ${sp(o.mkt)}</span>` : '<span class="muted">(market)</span>'}</div>
      <div class="pk-pick">Pick: <b>${esc(pick.label)}</b> <span class="small muted">${pick.kind}${isLock ? ', locked' : ''}</span>
        <span class="pct">${(isLock ? pick.lockEv : pick.ev).toFixed(2)}<small>expected pts</small></span></div>
      <table class="small"><tr><th>Option</th><th>Chance</th><th>Pts</th><th>Expected</th></tr>
      ${o.opts.map(x => `<tr class="${x === pick ? 'on' : ''}"><td>${esc(x.label)}<div class="muted">${x.kind}</div></td><td>${pct(x.p)}</td><td>${x.pts}</td><td>${x.ev.toFixed(2)}</td></tr>`).join('')}</table>
      ${Number.isInteger(o.line) ? `<p class="small muted" style="margin:4px 0 0">Whole-number line: lands exactly on it about ${pct(o.pPush)} of the time, and a push is a loss for both spread picks.</p>` : ''}
    </div>`;
  };
  const lk = lock && lock.o.lockGain > 0 ? lock : null;
  return `<div class="callout"><b>Pick'em helper.</b> Each game shows the pick with the most expected points: chance it hits × what it pays (underdog wins 3, covers 2, favorite wins 1; a push loses). Enter your league's locked line with −½/+½ if it differs from today's market. That's where the edge is: the chances come from the current market.</div>
  <label class="card row" style="gap:10px;align-items:center;cursor:pointer"><input type="checkbox" id="pk-lock" ${noLock ? '' : 'checked'} style="width:20px;height:20px">
    <span><b>Use my mortal lock this week</b><br><span class="small muted">Untick to see every game's best regular pick, with no lock.</span></span></label>
  <div class="card"><b>This week</b>
    <p class="small" style="margin:4px 0">${noLock ? 'No mortal lock: every pick below is the best regular pick for its game.' : lk ? `Mortal lock: <b>${esc(lk.o.lock.label)}</b> (${pct(lk.o.lock.p)} to hit). Locked it's worth ${lk.o.lock.lockEv.toFixed(2)} expected points vs ${lk.o.best.ev.toFixed(2)} as a normal pick. A lock only pays off on a pick that hits 75%+ (favorite to win) or 60%+ (spread), because a miss costs 3.` : 'No pick is safe enough to be worth a lock this week (a miss costs 3).'}</p>
    <p class="small muted" style="margin:4px 0">Expected total for the open games: about ${total.toFixed(1)} points.</p>
    ${open.length ? `<details><summary class="small">All picks, best first</summary><table class="small"><tr><th>Pick</th><th class="n">Chance</th><th class="n">Expected</th></tr>
      ${open.map(x => { const L = lk && lk.g.id === x.g.id, pk = L ? x.o.lock : x.o.best; return {pk, L, ev: L ? pk.lockEv : pk.ev}; }).sort((a, b) => b.ev - a.ev)
        .map(({pk, L, ev}) => `<tr><td>${esc(pk.label)} <span class="muted">${pk.kind}${L ? ', locked' : ''}</span></td><td class="n">${pct(pk.p)}</td><td class="n">${ev.toFixed(2)}</td></tr>`).join('')}</table></details>` : ''}</div>
  ${open.map(card).join('')}
  ${games.filter(x => x.o.started).length ? `<details><summary class="small muted">Games already started</summary>${games.filter(x => x.o.started).map(card).join('')}</details>` : ''}
  <details class="small muted"><summary>How the chances work</summary>
    <p>Straight-up chances come from the moneyline with the bookmaker's cut removed. Spread chances come from how NFL games really finish around the market spread (${PICKEM.fit_games.toLocaleString()} games since 2002): margins bunch on 3 and 7, so a line of 3 or 7 pushes far more often than 2.5 or 6. Checked on 2020-2025 games after fitting on earlier ones: at a line of 3 it predicted ${pct(PICKEM.check_2020_2025.push_at_3.pred)} pushes and ${pct(PICKEM.check_2020_2025.push_at_3.real)} happened. My game model gets almost no say on spreads (it didn't beat the market in testing), so there's no model tilt here.</p></details>`;
}

function bind() {
  const lockBox = document.getElementById('pk-lock');
  if (lockBox) lockBox.onchange = () => { localStorage.setItem('pd-pickem-nolock', lockBox.checked ? '0' : '1'); const y = window.scrollY; route(); window.scrollTo(0, y); };
  document.querySelectorAll('[data-pk]').forEach(b => b.onclick = () => {
    const id = b.dataset.pk, g = gameById(id), mkt = g.lines.home_spread;
    if (b.dataset.step === 'reset') delete PK[id];
    else PK[id] = Math.round(((PK[id] ?? mkt) + Number(b.dataset.step)) * 2) / 2;
    if (PK[id] === mkt) delete PK[id];
    savePK();
    const y = window.scrollY; route(); window.scrollTo(0, y);
  });
  document.querySelectorAll('[data-day]').forEach(b => b.onclick = () => {
    const d = b.dataset.day;
    state.days = state.days.includes(d) ? state.days.filter(x => x !== d) : [...state.days, d];
    save(); route();
  });
  document.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => { state.kind = b.dataset.kind; save(); route(); });
  document.querySelectorAll('[data-sort]').forEach(b => b.onclick = () => { state.sort = b.dataset.sort; save(); route(); });
  document.querySelectorAll('[data-dis]').forEach(b => b.onclick = () => { state.hideAvoid = !state.hideAvoid; save(); route(); });
}

if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
load();
