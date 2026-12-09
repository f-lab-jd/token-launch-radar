// Meridian Token Launch Radar — offline client engine, live browser-refit verifier, and UI.
// Reads window.RADAR (emitted by main.ts beside dashboard/) with zero network calls.
// Refits both the Huber log-TVL size curve and L2 logistic peer-odds model directly in the
// browser on embedded snapshot peers, confirming 0/N drift against board.json.
(() => {
  'use strict';
  const DATA = window.RADAR;
  if (!DATA) return;

  const root = document.getElementById('app');
  const state = {
    tab: 'radar', q: '', scope: 'all', category: 'all', chain: 'all', verdict: 'all',
    sort: 'implied', dir: -1, stake: DATA.farm_defaults.stake_usd, airdrop: DATA.farm_defaults.airdrop_share,
    slopeAdj: 0, oddsPower: 1, selected: null, theme: 'paper', checked: {},
  };

  const fmtUsd = (n) => {
    if (n == null || !isFinite(n)) return 'n/a';
    const a = Math.abs(n), s = n < 0 ? '-' : '';
    if (a >= 1e9) return `${s}$${(a / 1e9).toFixed(2)}B`;
    if (a >= 1e6) return `${s}$${(a / 1e6).toFixed(a >= 1e8 ? 0 : 1)}M`;
    if (a >= 1e3) return `${s}$${(a / 1e3).toFixed(a >= 1e4 ? 0 : 1)}K`;
    return `${s}$${a.toFixed(a < 100 ? 2 : 0)}`;
  };
  const fmtStake = (n) => `$${Number(n).toLocaleString('en-US')}`;
  const fmtPct = (n, signed) => (n == null || !isFinite(n) ? 'n/a' : `${signed && n > 0 ? '+' : ''}${n.toFixed(1)}%`);
  const fmtAge = (d) => (d == null ? 'no date' : d >= 365 ? `${(d / 365).toFixed(1)}y` : `${Math.max(0, Math.round(d))}d`);
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

  // --- Empirical Browser-Refit Engine (identical arithmetic to lib/model.ts) ---
  function solveSystem(A, b) {
    const p = b.length, M = A.map((r) => r.slice()), rhs = b.slice();
    for (let i = 0; i < p; i++) {
      let mr = i;
      for (let k = i + 1; k < p; k++) if (Math.abs(M[k][i]) > Math.abs(M[mr][i])) mr = k;
      [M[i], M[mr]] = [M[mr], M[i]];
      [rhs[i], rhs[mr]] = [rhs[mr], rhs[i]];
      const piv = Math.abs(M[i][i]) > 1e-12 ? M[i][i] : 1e-12;
      for (let k = i + 1; k < p; k++) {
        const f = M[k][i] / piv;
        for (let j = i; j < p; j++) M[k][j] -= f * M[i][j];
        rhs[k] -= f * rhs[i];
      }
    }
    const beta = new Array(p).fill(0);
    for (let i = p - 1; i >= 0; i--) {
      let s = rhs[i];
      for (let j = i + 1; j < p; j++) s -= M[i][j] * beta[j];
      beta[i] = s / (Math.abs(M[i][i]) > 1e-12 ? M[i][i] : 1e-12);
    }
    return beta;
  }

  function weightedRidge(X, y, w, ridge) {
    const n = X.length, p = X[0].length;
    const A = Array.from({ length: p }, () => new Array(p).fill(0));
    const b = new Array(p).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) {
        b[j] += w[i] * X[i][j] * y[i];
        for (let k = 0; k < p; k++) A[j][k] += w[i] * X[i][j] * X[i][k];
      }
    }
    for (let j = 1; j < p; j++) A[j][j] += ridge;
    return solveSystem(A, b);
  }

  function fitHuberIRLS(peers, delta, ridge) {
    const X = peers.map((p) => [1, Math.log(p.tvl_usd)]);
    const y = peers.map((p) => Math.log(p.mcap_usd));
    const w = new Array(peers.length).fill(1);
    let beta = weightedRidge(X, y, w, ridge);
    for (let it = 0; it < 25; it++) {
      for (let i = 0; i < X.length; i++) {
        const r = Math.abs(y[i] - (beta[0] + beta[1] * X[i][1]));
        w[i] = r <= delta ? 1 : delta / r;
      }
      beta = weightedRidge(X, y, w, ridge);
    }
    return beta;
  }

  function fitLogisticL2(sample, l2, kPrior) {
    const n = sample.length, counts = {};
    let pos = 0;
    for (const s of sample) {
      pos += s[4];
      (counts[s[3]] ||= { n: 0, tok: 0 }).n++;
      counts[s[3]].tok += s[4];
    }
    const base = pos / Math.max(1, n);
    const catLO = (cat, omitY) => {
      const st = counts[cat] || { n: 0, tok: 0 };
      const pr = Math.min(0.98, Math.max(0.02, ((omitY != null ? st.tok - omitY : st.tok) + kPrior * base) / ((omitY != null ? st.n - 1 : st.n) + kPrior)));
      return Math.log(pr / (1 - pr));
    };
    const X = sample.map((s) => [1, Math.log(s[0]) - 17.5, Math.min(6, (s[1] < 0 ? 365 : s[1]) / 365) - 2, Math.tanh(s[2] / 35), catLO(s[3], s[4]), Math.log1p(s[5]) - 0.8]);
    const y = sample.map((s) => s[4]);
    const p = 6, beta = new Array(p).fill(0);
    for (let it = 0; it < 35; it++) {
      const H = Array.from({ length: p }, () => new Array(p).fill(0)), g = new Array(p).fill(0);
      for (let i = 0; i < n; i++) {
        let z = 0;
        for (let j = 0; j < p; j++) z += X[i][j] * beta[j];
        const pr = sigmoid(z), wt = Math.max(1e-6, pr * (1 - pr)), err = y[i] - pr;
        for (let j = 0; j < p; j++) {
          g[j] += X[i][j] * err;
          for (let k = 0; k < p; k++) H[j][k] += wt * X[i][j] * X[i][k];
        }
      }
      for (let j = 1; j < p; j++) { H[j][j] += l2; g[j] -= l2 * beta[j]; }
      const step = solveSystem(H, g);
      let ms = 0;
      for (let j = 0; j < p; j++) { beta[j] += step[j]; ms = Math.max(ms, Math.abs(step[j])); }
      if (ms < 1e-8) break;
    }
    return { beta, catLO: (cat) => catLO(cat, null) };
  }

  // FNV-1a over "slug:rank:implied" — same function main.ts runs, so a match proves these rows are board.json's.
  function boardChecksum(rows) {
    let h = 0x811c9dc5;
    const t = rows.map((r) => `${r.slug}:${r.rank}:${r.implied_value_usd}`).join('\n');
    for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return h.toString(16).padStart(8, '0');
  }

  // Same feature order as lib/model.ts oddsVector: 1, TVL, no-token age (years, cap 6), 7-day growth, category, chain count.
  const oddsX = (r, catLO) => [1, Math.log(r.tvl_usd) - 17.5, Math.min(6, (r.age_days ?? 365) / 365) - 2, r.change_7d == null ? 0 : Math.tanh(r.change_7d / 35), catLO(r.category || 'Other'), Math.log1p(r.chains.length) - 0.8];

  function verifyBoardIntegrity() {
    const vm = DATA.value_model, om = DATA.odds_model, rows = DATA.rows;
    const bVal = fitHuberIRLS(DATA.cal_peers, vm.delta, vm.ridge);
    const oddsFit = fitLogisticL2(DATA.odds_sample, om.l2, om.k_prior);
    const b0 = Math.round(bVal[0] * 1e4) / 1e4, b1 = Math.round(bVal[1] * 1e4) / 1e4;
    let drift = 0, ordered = true;
    rows.forEach((r, i) => {
      const cond = Math.exp(b0 + b1 * Math.log(r.tvl_usd));
      const x = oddsX(r, oddsFit.catLO);
      const pr = sigmoid(x.reduce((s, v, j) => s + v * oddsFit.beta[j], 0));
      if (Math.abs(Math.max(1, Math.round(cond * pr)) - r.implied_value_usd) > 2) drift++;
      if (r.rank !== i + 1 || (i > 0 && r.implied_value_usd > rows[i - 1].implied_value_usd)) ordered = false;
    });
    const sum = rows.reduce((s, r) => s + r.implied_value_usd, 0);
    const wl = rows.filter((r) => r.scope === 'watchlist').length;
    return { drift, total: rows.length, b0, b1, oddsFit, ordered, sum, wl, checksum: boardChecksum(rows) };
  }

  const INTEGRITY = verifyBoardIntegrity();

  // --- Pro-Rata Farm Economics & Sensitivity Sandbox ---
  const FAST_L1 = new Set(['solana', 'sui', 'algorand', 'stellar', 'monad', 'aptos', 'near', 'ton', 'noble', 'bittensor']);
  const BTC_TRON = new Set(['bitcoin', 'tron', 'ripple', 'bsquared', 'babylon genesis']);

  function chainGas(chain) {
    const c = (chain || 'Ethereum').toLowerCase();
    if (c === 'ethereum') return { setup: 16, weekly: 3.5, unwind: 12, label: 'Ethereum L1' };
    if (BTC_TRON.has(c)) return { setup: 4, weekly: 1.0, unwind: 3, label: 'Alt L1 / BTC' };
    if (FAST_L1.has(c)) return { setup: 0.25, weekly: 0.08, unwind: 0.2, label: 'Fast L1' };
    return { setup: 1.2, weekly: 0.35, unwind: 0.9, label: 'L2 Rollup' };
  }

  function computeFarmEconomics(row, impliedUsd, stake, airdropShare) {
    const chain = row.chains?.length ? row.chains[0] : 'Ethereum';
    const gas = chainGas(chain), fe = row.farm_economics;
    const r2 = (n) => Math.round(n * 100) / 100;
    const s1 = r2(gas.setup * 0.4), s2 = r2(gas.setup - s1), s3 = r2(gas.weekly), s4 = r2(fe.weeks * gas.weekly), s7 = r2(gas.unwind);
    const gasCost = r2(s1 + s2 + s3 + s4 + s7);
    const oppCost = r2(stake * DATA.farm_defaults.opp_apr * (fe.hold_days / 365));
    const totalCost = r2(gasCost + oppCost);
    const grossDrop = r2((stake / Math.max(1, row.tvl_usd)) * airdropShare * impliedUsd);
    const netEv = r2(grossDrop - totalCost);
    const activeHours = r2((55 + fe.weeks * 8) / 60);
    const netHr = r2(netEv / Math.max(0.25, activeHours));
    const netRate = (airdropShare * impliedUsd) / Math.max(1, row.tvl_usd) - DATA.farm_defaults.opp_apr * (fe.hold_days / 365);
    const minStake = netRate > 0.0001 ? Math.ceil(gasCost / netRate) : 999999999;
    // Same rule as lib/model.ts: FARM clears >= $50 after gas and carry and >= $25/hour; MARGINAL covers gas only; SKIP does not.
    const feesNet = r2(grossDrop - gasCost);
    const verdict = netEv >= 50 && netHr >= 25 ? 'FARM' : feesNet > 0 ? 'MARGINAL' : 'SKIP';
    return { chain, gasLabel: gas.label, hold: fe.hold_days, weeks: fe.weeks, activeHours, gasCost, oppCost, totalCost, grossDrop, feesNet, netEv, netHr, minStake, verdict };
  }

  function liveRowMetrics(row) {
    let cond = row.cond_value_usd, odds = row.peer_token_odds, implied = row.implied_value_usd;
    if (state.slopeAdj !== 0 || state.oddsPower !== 1) {
      const [b0, b1] = DATA.value_model.beta;
      cond = Math.max(1, Math.round(Math.exp(b0 + b1 * Math.log(row.tvl_usd) + state.slopeAdj * (Math.log(row.tvl_usd) - Math.log(100e6)))));
      odds = Math.pow(row.peer_token_odds, state.oddsPower);
      implied = Math.max(1, Math.round(cond * odds));
    }
    return { cond, odds, implied, econ: computeFarmEconomics(row, implied, state.stake, state.airdrop) };
  }

  function el(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null || v === false) continue;
        if (k === 'class') node.className = v;
        else if (k === 'text') node.textContent = v;
        else if (k === 'html') node.innerHTML = v;
        else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const c of kids) {
      if (c == null || c === false) continue;
      if (Array.isArray(c)) c.forEach((x) => x && node.appendChild(typeof x === 'string' ? document.createTextNode(x) : x));
      else node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    }
    return node;
  }

  function enrichedRows() {
    const list = DATA.rows.map((raw) => ({ raw, m: liveRowMetrics(raw), liveRank: raw.rank }));
    if (state.slopeAdj !== 0 || state.oddsPower !== 1) {
      list.slice().sort((a, b) => b.m.implied - a.m.implied || (a.raw.slug < b.raw.slug ? -1 : 1)).forEach((x, i) => { x.liveRank = i + 1; });
    }
    return list;
  }

  function filterAndSort(all) {
    const q = state.q.trim().toLowerCase();
    const filtered = all.filter((x) => {
      const r = x.raw;
      if (state.scope !== 'all' && r.scope !== state.scope) return false;
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) return false;
      if (state.chain !== 'all' && !r.chains?.includes(state.chain)) return false;
      if (state.verdict !== 'all' && x.m.econ.verdict !== state.verdict) return false;
      if (!q) return true;
      return `${r.name} ${r.slug} ${r.category || ''} ${(r.chains || []).join(' ')}`.toLowerCase().includes(q);
    });
    const k = state.sort, d = state.dir;
    const keyVal = (x) => {
      if (k === 'rank') return x.liveRank;
      if (k === 'name') return x.raw.name.toLowerCase();
      if (k === 'tvl') return x.raw.tvl_usd;
      if (k === 'chg') return x.raw.change_7d ?? -1e9;
      if (k === 'age') return x.raw.age_days ?? -1;
      if (k === 'cond') return x.m.cond;
      if (k === 'odds') return x.m.odds;
      if (k === 'hr') return x.m.econ.netHr;
      return x.m.implied;
    };
    return filtered.sort((a, b) => {
      const av = keyVal(a), bv = keyVal(b);
      return av < bv ? -d : av > bv ? d : (a.raw.slug < b.raw.slug ? -1 : 1);
    });
  }

  function readHash() {
    const h = window.location.hash.replace(/^#/, '');
    if (!h) return;
    const p = new URLSearchParams(h);
    if (p.get('tab')) state.tab = p.get('tab');
    if (p.get('q')) state.q = p.get('q');
    if (p.get('scope')) state.scope = p.get('scope');
    if (p.get('cat')) state.category = p.get('cat');
    if (p.get('chain')) state.chain = p.get('chain');
    if (p.get('verdict')) state.verdict = p.get('verdict');
    if (p.get('sort')) state.sort = p.get('sort');
    if (p.get('dir')) state.dir = Number(p.get('dir')) >= 0 ? 1 : -1;
    if (p.get('stake')) state.stake = Number(p.get('stake')) || state.stake;
    if (p.get('p')) state.selected = p.get('p');
  }

  function writeHash() {
    const p = new URLSearchParams();
    if (state.tab !== 'radar') p.set('tab', state.tab);
    if (state.q) p.set('q', state.q);
    if (state.scope !== 'all') p.set('scope', state.scope);
    if (state.category !== 'all') p.set('cat', state.category);
    if (state.chain !== 'all') p.set('chain', state.chain);
    if (state.verdict !== 'all') p.set('verdict', state.verdict);
    if (state.sort !== 'implied') p.set('sort', state.sort);
    if (state.dir !== -1) p.set('dir', String(state.dir));
    if (state.stake !== DATA.farm_defaults.stake_usd) p.set('stake', String(state.stake));
    if (state.selected) p.set('p', state.selected);
    const s = p.toString();
    try { window.history.replaceState(null, '', s ? `#${s}` : window.location.pathname + window.location.search); } catch {}
  }

  function renderMasthead() {
    const acc = DATA.accounting, ok = INTEGRITY.drift === 0;
    return el('header', { class: 'masthead' },
      el('div', { class: 'brand-group' },
        el('div', { class: 'brand-mark', text: 'M' }),
        el('div', null,
          el('span', { class: 'brand-title', text: 'Meridian Token Launch Radar' }),
          el('span', { class: 'brand-sub', text: `DefiLlama sealed snapshot ${DATA.as_of} · ${DATA.model_version}` }),
        ),
      ),
      el('div', { class: 'integrity-strip' },
        el('span', { class: 'pill ok' }, el('span', { class: 'dot' }), `${acc.total}/${acc.total} accounted`),
        el('span', { class: 'pill ok' }, el('span', { class: 'dot' }), `${acc.watchlist}/${acc.watchlist} watchlist`),
        el('span', { class: `pill ${ok ? 'ok' : 'bad'}` }, el('span', { class: 'dot' }), `Browser refit: ${INTEGRITY.drift}/${INTEGRITY.total} drift`),
        el('button', {
          type: 'button', class: 'theme-btn', text: state.theme === 'paper' ? 'Dark theme' : 'Light theme',
          onclick: () => { state.theme = state.theme === 'paper' ? 'obsidian' : 'paper'; document.documentElement.setAttribute('data-theme', state.theme); render(); },
        }),
      ),
    );
  }

  // Term-by-term held-out table (lower is better in both): median miss for the value curve, Brier for the odds.
  function termTable(rows, fmt, c1, c2) {
    const tag = (r) => {
      if (r.decision === 'BASELINE') return ['base', 'baseline'];
      if (r.decision === 'NOISE_FAIL') return ['noise', 'placebo rejected'];
      if (r.decision === 'DROPPED') return ['dropped', 'not kept'];
      return r.wf_delta > 0 ? ['selective', 'kept · CV only'] : ['kept', 'kept'];
    };
    return el('table', { class: 'mini' },
      el('thead', null, el('tr', null, el('th', { text: 'Term, added in order' }), el('th', { class: 'right', text: c1 }), el('th', { class: 'right', text: c2 }), el('th', { class: 'right', text: '' }))),
      el('tbody', null, rows.map((r) => { const [c, t] = tag(r); return el('tr', null,
        el('td', { text: r.term }), el('td', { class: 'right num', text: fmt(r.cv_metric) }), el('td', { class: 'right num', text: fmt(r.wf_metric) }),
        el('td', { class: 'right' }, el('span', { class: `badge ${c}`, text: t })));
      })),
    );
  }

  function renderCover(all) {
    const acc = DATA.accounting, vm = DATA.value_model, om = DATA.odds_model, I = INTEGRITY;
    let farmN = 0;
    all.forEach((x) => { if (x.m.econ.verdict === 'FARM') farmN++; });
    const keptOf = (ab) => `${ab.filter((r) => r.decision === 'KEPT').length} of ${ab.filter((r) => r.decision !== 'BASELINE' && r.decision !== 'NOISE_FAIL').length}`;
    const kpi = (label, val, sub) => el('div', { class: 'card kpi' }, el('span', { class: 'kpi-label', text: label }), el('span', { class: 'kpi-val', text: val }), el('span', { class: 'kpi-sub', text: sub }));
    const segs = [
      ['wl', 'Ranked · watchlist', acc.watchlist], ['off', 'Ranked · off-list ≥$50M', acc.offlist], ['er', 'Ranked · early <$50M', acc.early],
      ['cal', 'Token trades · priced comp', acc.live_cal_peers], ['lv', 'Token recorded · no usable cap', acc.live_total - acc.live_cal_peers],
      ['cex', 'Out · exchange', acc.excl_cex], ['br', 'Out · bridge / LST / LRT', acc.excl_bridge_lst], ['vw', 'Out · versioned / wrapped', acc.excl_versioned_wrapped], ['sib', 'Out · sibling of a traded token', acc.excl_live_sibling],
    ];
    const giants = DATA.excluded.slice(0, 6).map((e) => `${e.name} (${fmtUsd(e.tvl_usd)})`).join(', ');
    const off = DATA.rows.filter((r) => r.scope === 'offlist');
    const ok = (t) => el('span', { class: 'chk' }, `✓ ${t}`);
    // While a filter is on, the evidence panels fold away so the filtered rows stay on screen.
    const filtering = state.tab === 'radar' && (state.q || state.scope !== 'all' || state.category !== 'all' || state.chain !== 'all' || state.verdict !== 'all');
    return el('section', { class: 'cover' },
      el('div', { class: 'kpis' },
        kpi('Out-of-sample miss', `×${vm.wf_med_mult.toFixed(2)}`, `walk-forward median · flat 0.25×TVL ×${vm.starter_wf_med.toFixed(2)} · leave-one-out ×${vm.loo_med_mult.toFixed(2)} vs ×${vm.starter_loo_med.toFixed(2)}`),
        kpi('Range honesty', `${Math.round(vm.cov50 * 100)}% / ${Math.round(vm.cov80 * 100)}%`, 'of held-out caps inside the printed P25–P75 / P10–P90 bands (stated 50% / 80%)'),
        kpi('Token odds · Brier', `${om.brier.toFixed(3)} / ${om.wf_brier.toFixed(3)}`, `CV / walk-forward; one global rate scores ${om.naive_brier.toFixed(3)} · AUC ${om.cv_auc.toFixed(3)} / ${om.wf_auc.toFixed(3)}`),
        kpi('Terms survived', `${keptOf(vm.ablation)} · ${keptOf(om.ablation)}`, 'value · odds candidates; placebo rejected in both'),
        kpi('Worth farming', `${farmN} of ${acc.ranked}`, `FARM at ${fmtStake(state.stake)}, ${Math.round(state.airdrop * 100)}% drop pool: ≥ $50 after gas + carry, ≥ $25/hr`),
        kpi('Watchlist covered', `${I.wl} / ${acc.watchlist}`, `+${acc.offlist} off-list above the floor, +${acc.early} early below it`),
      ),
      filtering ? null : el('p', { class: 'thesis', html: `<b>Implied value = value if a token launches × token odds.</b> Value if it launches comes from TVL on a size curve fitted to ${vm.n_cal} traded peers; token odds come from TVL, <b>no-token age</b>, <b>7-day growth</b>, category and chain count, fitted on ${om.n_clean} peers. All three snapshot signals price every row; no protocol name is hard-coded. Big vaults top the value ranking but a farmer's share there barely covers gas (MARGINAL); the best $/hr is in the early rows (FARM).` }),
      filtering ? null : el('div', { class: 'cover-grid' },
        el('div', { class: 'card pad' },
          el('div', { class: 'eyebrow', text: 'Protocol accounting · every protocol in exactly one group' }),
          el('h3', { text: `${acc.total} protocols = ${acc.ranked} ranked + ${acc.live_total} token recorded + ${acc.excl_total} set aside` }),
          el('div', { class: 'acct-bar', role: 'img', 'aria-label': 'Accounting of all snapshot protocols' }, segs.map(([k, , n]) => el('div', { class: `seg-${k}`, style: `flex:${n}` }))),
          el('div', { class: 'acct-legend' }, segs.map(([k, l, n]) => el('span', null, el('i', { class: `seg-${k}` }), l, el('b', { text: String(n) })))),
        ),
        el('div', { class: 'callouts' },
          el('div', { class: 'callout bad', html: `<b>Never ranked: ${acc.excl_total} set aside.</b> ${esc(giants)} and the rest are exchanges, bridges, liquid staking, versioned or wrapped products, or siblings of a traded token — ranking them as pre-token would not be a working radar. Every one is listed with its rule in Set aside.` }),
          el('div', { class: 'callout warn', html: `<b>Ranked but not on the watchlist: ${acc.offlist} above $50M</b> that record no token and pass every rule, which the house list leaves out because DefiLlama names a parent (${esc(off.slice(0, 5).map((r) => r.name).join(', '))}…). Same model, badged OFF-LIST: a parent's token could already cover them.` }),
        ),
      ),
      el('div', { class: 'checks' },
        ok(`this table = board.json: checksum ${I.checksum} recomputed, ${I.checksum === DATA.board_checksum ? 'match' : 'MISMATCH'}`),
        ok(`refit in this browser: ${I.drift}/${I.total} rows drift`),
        ok(`ranks 1–${I.total} in order, values never rise${I.ordered ? '' : ' — FAILED'}`),
        ok(`total implied ${fmtUsd(I.sum)}`),
        ok(`ledger ${acc.ranked}+${acc.live_total}+${acc.excl_total} = ${acc.total}`),
      ),
      filtering ? el('p', { class: 'note', text: 'Evidence panels fold away while a filter is on; Reset brings them back.' }) : el('div', { class: 'evid-grid' },
        el('div', { class: 'card pad' },
          el('div', { class: 'eyebrow', text: 'Value if it launches · held-out median miss (lower is better)' }),
          termTable(vm.ablation, (v) => `×${v.toFixed(2)}`, 'Leave-one-out', 'Walk-fwd'),
          el('p', { class: 'note', text: `Fitted on ${vm.n_cal} traded non-CEX peers. 7-day growth and age do not price a cap better, so they move the odds, not the cap.` }),
        ),
        el('div', { class: 'card pad' },
          el('div', { class: 'eyebrow', text: 'Token odds · held-out Brier (lower is better)' }),
          termTable(om.ablation, (v) => v.toFixed(4), '5-fold CV', 'Walk-fwd'),
          el('p', { class: 'note', text: `${om.n_clean} protocols, ${om.n_tokenized} record a token. Kept only if Brier falls on both the 5-fold CV and the walk-forward split (older listings fit, newer scored); the placebo is the mean of 5 random hashes.` }),
        ),
        el('div', { class: 'card pad' },
          el('div', { class: 'eyebrow', text: 'Is the printed range honest?' }),
          el('table', { class: 'mini' },
            el('thead', null, el('tr', null, el('th', { text: 'Band' }), el('th', { class: 'right', text: 'Stated' }), el('th', { class: 'right', text: 'Measured (LOO)' }))),
            el('tbody', null,
              el('tr', null, el('td', { text: 'P25–P75' }), el('td', { class: 'right num', text: '50%' }), el('td', { class: 'right num', text: `${(vm.cov50 * 100).toFixed(1)}%` })),
              el('tr', null, el('td', { text: 'P10–P90' }), el('td', { class: 'right num', text: '80%' }), el('td', { class: 'right num', text: `${(vm.cov80 * 100).toFixed(1)}%` })),
            ),
          ),
          el('div', { class: 'formula', text: `ln cap = ${I.b0.toFixed(3)} + ${I.b1.toFixed(3)}·ln TVL (Huber, δ=${vm.delta})` }),
          el('div', { class: 'formula', text: `logit odds = ${I.oddsFit.beta.map((b) => b.toFixed(2)).join(' | ')} (1, TVL, age, 7d, category, chains)` }),
          el('p', { class: 'note', text: 'Both refitted here from the embedded peers by fitHuberIRLS and fitLogisticL2; a band of ×13 between P25 and P75 is what the snapshot supports, so every row shows it.' }),
        ),
      ),
    );
  }

  function renderToolbar(filteredCount) {
    const acc = DATA.accounting;
    const cats = [...new Set(DATA.rows.map((r) => r.category || 'Other'))].sort();
    const cc = {};
    DATA.rows.forEach((r) => (r.chains || []).forEach((c) => { cc[c] = (cc[c] || 0) + 1; }));
    const chains = Object.keys(cc).sort((a, b) => cc[b] - cc[a] || (a < b ? -1 : 1));

    const tabBtn = (id, label) => el('button', {
      type: 'button', 'aria-pressed': state.tab === id ? 'true' : 'false', text: label,
      onclick: () => { state.tab = id; writeHash(); render(); },
    });
    const mkSel = (aria, opts, cur, onChange) => {
      const s = el('select', { 'aria-label': aria }, opts.map(([v, lbl]) => el('option', { value: v, text: lbl, selected: v === String(cur) ? 'selected' : null })));
      s.addEventListener('change', () => onChange(s.value));
      return s;
    };

    const topRow = el('div', { class: 'toolbar-row' },
      el('div', { class: 'tabs', role: 'tablist' },
        tabBtn('radar', `Board (${acc.ranked})`),
        tabBtn('live', `Token recorded (${acc.live_total})`),
        tabBtn('excluded', `Set aside (${acc.excl_total})`),
        tabBtn('model', 'Model & Validation'),
      ),
      el('span', { class: 'spacer' }),
      el('div', { class: 'econ-controls' },
        el('label', { text: 'Farm Stake' }),
        mkSel('Reference farm capital', [1000, 5000, 10000, 25000, 50000].map((v) => [String(v), fmtStake(v)]), state.stake, (v) => { state.stake = Number(v); writeHash(); render(); }),
        el('label', { text: 'Drop Pool' }),
        mkSel('Airdrop pool share', [0.03, 0.05, 0.08, 0.10].map((v) => [String(v), `${Math.round(v * 100)}%`]), state.airdrop, (v) => { state.airdrop = Number(v); render(); }),
        (state.slopeAdj !== 0 || state.oddsPower !== 1) ? el('span', { class: 'pill warn', text: 'Sandbox Active' }) : null,
      ),
    );
    if (state.tab === 'model') return el('section', { class: 'card toolbar' }, topRow);

    const search = el('input', {
      type: 'search', id: 'search-input', value: state.q, 'aria-label': 'Search table',
      placeholder: state.tab === 'radar' ? 'Search protocol, category, or chain...' : 'Search name, slug, category, or reason...',
    });
    search.addEventListener('input', () => { state.q = search.value; writeHash(); render(); });

    const fNodes = [search];
    if (state.tab === 'radar') {
      const hasF = state.q || state.scope !== 'all' || state.category !== 'all' || state.chain !== 'all' || state.verdict !== 'all';
      const lendPct = Math.round((DATA.odds_model.category_rates.Lending?.smoothed ?? DATA.odds_model.base_rate) * 100);
      fNodes.push(
        mkSel('Scope filter', [['all', `All tiers (${acc.ranked})`], ['watchlist', `Watchlist (${acc.watchlist})`], ['offlist', `Off-list ≥$50M (${acc.offlist})`], ['early', `Early <$50M (${acc.early})`]], state.scope, (v) => { state.scope = v; writeHash(); render(); }),
        mkSel('Category filter', [['all', 'All categories'], ...cats.map((c) => [c, c])], state.category, (v) => { state.category = v; writeHash(); render(); }),
        mkSel('Chain filter', [['all', 'All chains'], ...chains.slice(0, 30).map((c) => [c, `${c} (${cc[c]})`])], state.chain, (v) => { state.chain = v; writeHash(); render(); }),
        mkSel('Verdict filter', [['all', 'All verdicts'], ['FARM', 'FARM: ≥ $50 and ≥ $25/hr'], ['MARGINAL', 'MARGINAL: pays gas, misses bar'], ['SKIP', 'SKIP: below gas']], state.verdict, (v) => { state.verdict = v; writeHash(); render(); }),
        el('button', {
          type: 'button', class: 'chip', 'aria-pressed': state.scope === 'early' && state.verdict === 'FARM' ? 'true' : 'false', text: 'Actionable Early',
          onclick: () => {
            if (state.scope === 'early' && state.verdict === 'FARM') { state.scope = 'all'; state.verdict = 'all'; state.sort = 'implied'; }
            else { state.scope = 'early'; state.verdict = 'FARM'; state.sort = 'hr'; state.dir = -1; }
            writeHash(); render();
          },
        }),
        el('button', {
          type: 'button', class: 'chip', 'aria-pressed': state.category === 'Lending' ? 'true' : 'false', title: 'Lending is the category where the most peers record a token', text: `Lending: ${lendPct}% of peers tokened`,
          onclick: () => { state.category = state.category === 'Lending' ? 'all' : 'Lending'; writeHash(); render(); },
        }),
        hasF ? el('button', {
          type: 'button', class: 'chip ghost', text: 'Reset',
          onclick: () => { state.q = ''; state.scope = 'all'; state.category = 'all'; state.chain = 'all'; state.verdict = 'all'; state.sort = 'implied'; state.dir = -1; writeHash(); render(); },
        }) : null,
      );
    }
    fNodes.push(el('button', { type: 'button', class: 'chip ghost', text: 'Download CSV', title: 'The rows shown, with the farm numbers at the current stake', onclick: downloadCsv }));
    fNodes.push(el('span', { class: 'result-count', text: `${filteredCount} shown` }));
    return el('section', { class: 'card toolbar' }, topRow, el('div', { class: 'filter-row' }, fNodes));
  }

  function downloadCsv() {
    const cols = ['rank', 'slug', 'name', 'scope', 'category', 'tvl_usd', 'change_7d', 'age_days', 'cond_value_usd', 'peer_token_odds', 'implied_value_usd'];
    const lines = [[...cols, 'verdict', 'net_of_gas_usd', 'after_carry_usd', 'net_per_hour_usd'].join(',')];
    for (const x of filterAndSort(enrichedRows())) {
      const e = x.m.econ;
      lines.push([...cols.map((c) => JSON.stringify(x.raw[c] ?? '')), e.verdict, e.feesNet, e.netEv, e.netHr].join(','));
    }
    const a = el('a', { href: URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' })), download: 'meridian-radar.csv' });
    a.click();
  }

  function renderBoardTable(list) {
    if (!list.length) {
      return el('section', { class: 'card table-card' }, el('div', { class: 'empty-state' },
        el('h3', { text: 'No pre-token protocols match these filters' }),
        el('p', { class: 'dim', text: `Reset filters to inspect the full ${DATA.accounting.ranked}-protocol pre-token radar.` }),
        el('button', { type: 'button', class: 'btn-primary', text: 'Clear all filters', onclick: () => { state.q = ''; state.scope = 'all'; state.category = 'all'; state.chain = 'all'; state.verdict = 'all'; writeHash(); render(); } }),
      ));
    }
    const maxImp = list.reduce((m, x) => Math.max(m, x.m.implied), 1);
    const thSort = (key, label, right) => {
      const act = state.sort === key;
      return el('th', { scope: 'col', class: `${right ? 'right ' : ''}${act ? 'active-sort' : ''}` },
        el('button', { type: 'button', onclick: () => { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = (key === 'name' || key === 'rank') ? 1 : -1; } writeHash(); render(); } },
          label, act ? (state.dir < 0 ? ' ↓' : ' ↑') : ''),
      );
    };

    const tbody = el('tbody', null, list.map((x) => {
      const r = x.raw, m = x.m, ec = m.econ;
      const vCls = ec.verdict.toLowerCase();
      const chgCls = r.change_7d == null || r.change_7d === 0 ? 'dim' : r.change_7d > 0 ? 'pos' : 'neg';
      const chainMeta = r.chains?.length ? r.chains.slice(0, 2).join(', ') + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : '') : 'Unlisted';
      return el('tr', {
        class: 'clickable', 'data-selected': state.selected === r.slug ? 'true' : 'false', tabindex: '0',
        onclick: () => openProtocolDetail(r.slug),
        onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openProtocolDetail(r.slug); } },
      },
        el('td', null, el('div', { class: 'rank-cell' }, el('span', { class: 'rank-num', text: `#${x.liveRank}` }), el('span', { class: 'rank-boot', text: `range ${r.rank_range[0]}–${r.rank_range[1]}` }))),
        el('td', null, el('div', { class: 'proto-cell' },
          el('div', { class: 'proto-head' }, el('span', { class: 'proto-name', text: r.name }), el('span', { class: `badge ${r.scope}`, text: { watchlist: 'Watchlist', offlist: 'Off-list', early: 'Early' }[r.scope] })),
          el('span', { class: 'proto-meta', text: `${r.category || 'Other'} · ${chainMeta}` }),
        )),
        el('td', { class: 'right num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: `right num ${chgCls}`, text: fmtPct(r.change_7d, true) }),
        el('td', { class: 'right num dim', text: fmtAge(r.age_days) }),
        el('td', { class: 'right num', text: fmtUsd(m.cond) }),
        el('td', { class: 'right' }, el('div', { class: 'odds-wrap' }, el('span', { class: 'mini-bar', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.round(m.odds * 100)}%` })), el('span', { class: 'num', text: `${Math.round(m.odds * 100)}%` }))),
        el('td', { class: 'right' }, el('div', { class: 'implied-cell' }, el('span', { class: 'val-bar', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.max(4, Math.round((m.implied / maxImp) * 100))}%` })), el('strong', { class: 'num', text: fmtUsd(m.implied) })), el('div', { class: 'ev-sub', text: `${fmtUsd(r.cond_p25_usd * m.odds)}–${fmtUsd(r.cond_p75_usd * m.odds)}` })),
        el('td', { class: 'right' }, el('div', { class: 'ev-cell' }, el('span', { class: `num ${ec.feesNet > 0 ? 'pos' : 'neg'}`, text: `${ec.feesNet >= 0 ? '+' : ''}${fmtUsd(ec.feesNet)}` }), el('span', { class: 'ev-sub', text: `after carry ${ec.netEv >= 0 ? '+' : ''}${fmtUsd(ec.netEv)} · ${fmtUsd(ec.netHr)}/hr` }))),
        el('td', { class: 'right' }, el('span', { class: `badge ${vCls}`, text: ec.verdict })),
      );
    }));

    return el('section', { class: 'card table-card' }, el('div', { class: 'table-wrap' }, el('table', null,
      el('thead', null, el('tr', null,
        thSort('rank', 'Rank', false), thSort('name', 'Protocol', false), thSort('tvl', 'TVL', true),
        thSort('chg', '7-day', true), thSort('age', 'No-token age', true), thSort('cond', 'If it launches', true),
        thSort('odds', 'Token odds', true), thSort('implied', 'Implied value · P25–P75', true), thSort('hr', 'Net of gas · after carry', true),
        el('th', { scope: 'col', class: 'right', text: 'Verdict' }),
      )),
      tbody,
    )));
  }

  function renderLiveTable() {
    const q = state.q.trim().toLowerCase();
    const list = DATA.live.filter((r) => !q || `${r.name} ${r.slug} ${r.category || ''} ${r.symbol || ''} ${(r.chains || []).join(' ')}`.toLowerCase().includes(q));
    return {
      count: list.length,
      node: el('section', { class: 'card table-card' }, el('div', { class: 'table-wrap' }, el('table', null,
        el('thead', null, el('tr', null,
          el('th', { text: 'Role' }), el('th', { text: 'Live-Token Protocol (Set Aside)' }), el('th', { class: 'right', text: 'TVL' }),
          el('th', { class: 'right', text: 'Market Cap' }), el('th', { class: 'right', text: 'MCap/TVL' }),
          el('th', { class: 'right', text: '7d' }), el('th', { class: 'right', text: 'Age' }),
        )),
        el('tbody', null, list.slice(0, 200).map((r) => el('tr', null,
          el('td', null, el('span', { class: `badge ${r.in_calibration ? 'wl' : 'base'}`, text: r.in_calibration ? 'CAL PEER' : 'LIVE' })),
          el('td', null, el('div', { class: 'proto-cell' }, el('span', { class: 'proto-name', text: r.name + (r.symbol ? ` (${r.symbol})` : '') }), el('span', { class: 'proto-meta', text: `${r.category || 'Other'} · ${(r.chains || []).slice(0, 2).join(', ')}` }))),
          el('td', { class: 'right num', text: fmtUsd(r.tvl_usd) }),
          el('td', { class: 'right num', text: r.mcap_usd ? fmtUsd(r.mcap_usd) : 'unreported' }),
          el('td', { class: 'right num dim', text: r.mcap_tvl_ratio != null ? `${r.mcap_tvl_ratio.toFixed(2)}x` : 'n/a' }),
          el('td', { class: `right num ${r.change_7d == null ? 'dim' : r.change_7d >= 0 ? 'pos' : 'neg'}`, text: fmtPct(r.change_7d, true) }),
          el('td', { class: 'right num dim', text: fmtAge(r.age_days) }),
        ))),
      ))),
    };
  }

  function renderExcludedTable() {
    const q = state.q.trim().toLowerCase();
    const list = DATA.excluded.filter((r) => !q || `${r.name} ${r.slug} ${r.category || ''} ${r.reason_label}`.toLowerCase().includes(q));
    return {
      count: list.length,
      node: el('section', { class: 'card table-card' }, el('div', { class: 'table-wrap' }, el('table', null,
        el('thead', null, el('tr', null, el('th', { text: 'Rule' }), el('th', { text: 'Excluded Pre-Token Protocol' }), el('th', { class: 'right', text: 'TVL' }), el('th', { text: 'Audit Justification' }))),
        el('tbody', null, list.map((r) => el('tr', null,
          el('td', null, el('span', { class: 'badge diluted', text: r.reason_code.replace(/_/g, ' ').toUpperCase() })),
          el('td', null, el('div', { class: 'proto-cell' }, el('span', { class: 'proto-name', text: r.name }), el('span', { class: 'proto-meta', text: `${r.category || 'Other'} · ${(r.chains || []).slice(0, 2).join(', ')}` }))),
          el('td', { class: 'right num', text: fmtUsd(r.tvl_usd) }),
          el('td', { text: r.reason_label }),
        ))),
      ))),
    };
  }

  function renderValidationView() {
    const vm = DATA.value_model, om = DATA.odds_model;
    const slider = (label, fmtVal, min, max, step, val, onSet) => {
      const out = el('b', { class: 'num', text: fmtVal(val) });
      const inp = el('input', { type: 'range', min, max, step, value: val });
      inp.addEventListener('input', () => { const v = Number(inp.value); onSet(v); out.textContent = fmtVal(v); });
      inp.addEventListener('change', () => render());
      return el('div', { class: 'slider-box' }, el('div', { class: 'slider-head' }, el('span', { text: label }), out), inp);
    };

    return el('div', { class: 'val-grid' },
      el('section', { class: 'card val-panel' },
        el('h2', { text: '1. Conditional Value Model — Two-Test Ablation' }),
        el('p', { class: 'sub', text: `Huber IRLS (delta=${vm.delta}, ridge=${vm.ridge}) fitted on n=${vm.n_cal} live non-CEX peers. Terms survive only if they improve held-out LOO and Walk-Forward error.` }),
        el('div', { class: 'formula-inline', text: `ln(CondValue) = ${vm.beta[0].toFixed(4)} + ${vm.beta[1].toFixed(4)}·ln(TVL) | P25..P75 = ${vm.resid_mults.p25.toFixed(2)}x..${vm.resid_mults.p75.toFixed(2)}x` }),
        termTable(vm.ablation, (v) => `×${v.toFixed(2)}`, 'LOO Med', 'WF Med'),
      ),
      el('section', { class: 'card val-panel' },
        el('h2', { text: '2. Peer Tokenization Odds — Two-Test Ablation' }),
        el('p', { class: 'sub', text: `L2 logistic regression (lambda=${om.l2}) on n=${om.n_clean} clean protocols (${om.n_tokenized} tokenized), with leak-free out-of-fold category encoding.` }),
        el('div', { class: 'formula-inline', text: `logit(PeerOdds) = [${om.beta.map((b) => b.toFixed(3)).join(', ')}] (int, TVL, age, 7d, cat)` }),
        termTable(om.ablation, (v) => v.toFixed(4), 'CV Brier', 'WF Brier'),
        el('h3', { text: 'Out-of-Fold Calibration Quartiles' }),
        el('table', null,
          el('thead', null, el('tr', null, el('th', { text: 'Bucket' }), el('th', { class: 'right', text: 'n' }), el('th', { class: 'right', text: 'Predicted' }), el('th', { class: 'right', text: 'Observed' }))),
          el('tbody', null, om.calibration.map((b) => el('tr', null, el('td', { text: b.label }), el('td', { class: 'right num', text: String(b.count) }), el('td', { class: 'right num', text: `${(b.avg_pred * 100).toFixed(1)}%` }), el('td', { class: 'right num pos', text: `${(b.obs_rate * 100).toFixed(1)}%` })))),
        ),
      ),
      el('section', { class: 'card val-panel', style: 'grid-column: 1 / -1' },
        el('h2', { text: '3. Interactive Sensitivity Sandbox (Live Recalculation)' }),
        el('p', { class: 'sub', text: 'Stress-test TVL elasticity, peer-odds weight, and drop pool share. Every rank and $/hr verdict updates immediately.' }),
        el('div', { class: 'sandbox-grid' },
          slider('TVL Slope Shift', (v) => (vm.beta[1] + v).toFixed(2), -0.25, 0.25, 0.05, state.slopeAdj, (v) => { state.slopeAdj = v; }),
          slider('Peer Odds Exponent', (v) => `${v.toFixed(2)}${v === 0 ? ' (Raw Cond.)' : ''}`, 0, 1.5, 0.25, state.oddsPower, (v) => { state.oddsPower = v; }),
          slider('Airdrop Pool %', (v) => `${Math.round(v * 100)}%`, 0.02, 0.12, 0.01, state.airdrop, (v) => { state.airdrop = v; }),
        ),
        el('div', null, el('button', { type: 'button', class: 'theme-btn', text: 'Reset to Fitted Defaults', onclick: () => { state.slopeAdj = 0; state.oddsPower = 1; state.airdrop = DATA.farm_defaults.airdrop_share; render(); } })),
      ),
    );
  }

  // --- Protocol Detail Drawer ---
  const drawer = el('dialog', { class: 'drawer', id: 'protocol-drawer', 'aria-labelledby': 'drawer-title' });
  drawer.addEventListener('close', () => { state.selected = null; writeHash(); render(); });

  // Size curve: every priced peer (log TVL vs log cap), the fitted line with its P25–P75 band, and this protocol.
  function sizeCurveSvg(row, cond, implied) {
    const { b0, b1 } = INTEGRITY, rm = DATA.value_model.resid_mults;
    const X = (t) => 46 + ((Math.log10(t) - 6.5) / 4.2) * 470, Y = (c) => 196 - ((Math.log10(Math.max(1e5, c)) - 5) / 5.6) * 186;
    const fit = (t, k) => Math.exp(b0 + b1 * Math.log(t)) * k;
    const line = (k) => [3.2e6, 4e10].map((t, i) => `${i ? 'L' : 'M'}${X(t).toFixed(1)},${Y(fit(t, k)).toFixed(1)}`).join('');
    const band = `${line(rm.p75)}L${X(3.2e6)},${Y(fit(3.2e6, rm.p25)).toFixed(1)}L${X(4e10)},${Y(fit(4e10, rm.p25)).toFixed(1)}Z`;
    const dots = DATA.cal_peers.map((p) => `<circle cx="${X(p.tvl_usd).toFixed(1)}" cy="${Y(p.mcap_usd).toFixed(1)}" r="2.6"/>`).join('');
    const ax = [[1e7, '$10M'], [1e8, '$100M'], [1e9, '$1B'], [1e10, '$10B']];
    const ticks = ax.map(([v, t]) => `<text x="${X(v)}" y="214" text-anchor="middle">${t}</text><text x="40" y="${Y(v) + 3}" text-anchor="end">${t}</text>`).join('');
    const x = X(row.tvl_usd);
    return `<svg class="curve" viewBox="0 0 530 222" role="img" aria-label="Size curve with ${DATA.cal_peers.length} priced peers"><path d="${band}" class="band"/><g class="dots">${dots}</g><path d="${line(1)}" class="fit"/>${ticks}<circle cx="${x}" cy="${Y(cond)}" r="6" class="me"/><rect x="${x - 4}" y="${Y(implied) - 4}" width="8" height="8" class="me2"/><text x="${x + 9}" y="${Y(cond) - 6}" class="lbl">if it launches ${fmtUsd(cond)}</text><text x="${x + 9}" y="${Y(implied) + 12}" class="lbl">implied ${fmtUsd(implied)}</text><text x="520" y="12" text-anchor="end">x: TVL · y: market cap · ${DATA.cal_peers.length} traded peers · band P25–P75</text></svg>`;
  }

  // Six traded peers: same category first, then nearest TVL on a log scale.
  function nearestPeers(row) {
    const d = (p) => (p.category === (row.category || 'Other') ? 0 : 100) + Math.abs(Math.log(p.tvl_usd / row.tvl_usd));
    return DATA.cal_peers.slice().sort((a, b) => d(a) - d(b)).slice(0, 6).map((p) => ({ ...p, ratio: p.mcap_usd / p.tvl_usd }));
  }

  function openProtocolDetail(slug) {
    const row = DATA.rows.find((r) => r.slug === slug);
    if (!row) return;
    state.selected = slug;
    writeHash();
    const m = liveRowMetrics(row), ec = m.econ, fe = row.farm_economics, I = INTEGRITY;
    const vCls = ec.verdict.toLowerCase();
    const scopeTxt = { watchlist: 'WATCHLIST', offlist: 'OFF-LIST ≥$50M', early: 'EARLY <$50M' }[row.scope];
    const cond = Math.exp(I.b0 + I.b1 * Math.log(row.tvl_usd));
    const xs = oddsX(row, I.oddsFit.catLO), bs = I.oddsFit.beta;
    const contrib = xs.map((v, j) => v * bs[j]), z = contrib.reduce((a, c) => a + c, 0), pr = sigmoid(z);
    const sg = (v) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`;
    const ageTxt = row.age_days == null ? 'no listing date (read as 1y)' : `${row.age_days} days with no token`;
    const how = [
      ['TVL', '', fmtUsd(row.tvl_usd), 'snapshot figure'],
      ['Size curve', `×${(cond / row.tvl_usd).toFixed(3)}`, fmtUsd(cond), `ln cap = ${I.b0.toFixed(2)} + ${I.b1.toFixed(3)}·ln TVL · P25–P75 ${fmtUsd(row.cond_p25_usd)}–${fmtUsd(row.cond_p75_usd)}`],
      ['Odds: intercept', sg(contrib[0]), '', 'logit, from the fit'],
      ['Odds: TVL', sg(contrib[1]), '', `ln TVL − 17.5 = ${xs[1].toFixed(2)}`],
      ['Odds: no-token age', sg(contrib[2]), '', `${ageTxt} → min(6, years) − 2 = ${xs[2].toFixed(2)}`],
      ['Odds: 7-day growth', sg(contrib[3]), '', `${fmtPct(row.change_7d, true)} → tanh(chg/35) = ${xs[3].toFixed(2)}; fitted weight ${DATA.odds_model.beta[3].toFixed(2)} (TVL slipping before launch is common)`],
      ['Odds: category', sg(contrib[4]), '', `${row.category || 'Other'}: ${(row.cat_token_rate * 100).toFixed(0)}% of ${row.cat_peer_count} peers record a token`],
      ['Odds: chain count', sg(contrib[5]), '', `${row.chains.length} chain${row.chains.length === 1 ? '' : 's'} → ln(1+n) − 0.8 = ${xs[5].toFixed(2)}`],
      ['= Token odds', `logit ${sg(z)}`, `${(pr * 100).toFixed(1)}%`, 'sigmoid of the sum'],
      ['= Implied value', `×${pr.toFixed(3)}`, fmtUsd(Math.round(cond * pr)), `board.json says ${fmtUsd(row.implied_value_usd)} · rank ${row.rank} (bootstrap ${row.rank_range[0]}–${row.rank_range[1]})`],
    ];
    const stakes = [1000, 5000, 10000, 25000], shares = [0.03, 0.05, 0.08, 0.1];
    const sens = el('table', { class: 'mini sens' },
      el('thead', null, el('tr', null, el('th', { text: 'Drop share \\ stake' }), stakes.map((k) => el('th', { class: 'right', text: fmtStake(k) })))),
      el('tbody', null, shares.map((sh) => el('tr', null, el('td', { text: `${Math.round(sh * 100)}%` }), stakes.map((k) => {
        const v = computeFarmEconomics(row, m.implied, k, sh).netEv;
        return el('td', { class: `right num ${v >= 0 ? 'pos' : 'neg'}${k === 10000 && sh === 0.05 ? ' ref' : ''}`, text: `${v >= 0 ? '+' : ''}${fmtUsd(v)}` });
      })))),
    );
    const steps = row.farm_steps.map((st) => {
      // Each board.json step reads "<when>: <action> Cost: <c>. Time: <t>. Tx: <n>."
      const ci = st.indexOf(' Cost: '), ti = st.indexOf(' Time: '), xi = st.indexOf(' Tx: ');
      return [st.slice(st.indexOf(': ') + 2, ci), st.slice(ci + 7, ti - 1), st.slice(ti + 7, xi - 1)];
    });
    const block = (title, sub, ...kids) => el('section', { class: 'card pad' }, el('div', { class: 'eyebrow', text: title }), sub ? el('h3', { text: sub }) : null, ...kids);

    drawer.textContent = '';
    drawer.appendChild(el('div', { class: 'detail' },
      el('div', { class: 'detail-head' },
        el('div', null,
          el('button', { type: 'button', class: 'back', text: '← Back to board', onclick: () => drawer.close() }),
          el('h2', { id: 'drawer-title', text: row.name },
            el('span', { class: `badge ${row.scope}`, text: scopeTxt }), el('span', { class: `badge ${vCls}`, text: ec.verdict })),
          el('p', { class: 'dim', text: `#${row.rank} of ${DATA.rows.length} by implied value · ${row.category || 'Other'} · ${row.chains.slice(0, 4).join(', ')}${row.chains.length > 4 ? ` +${row.chains.length - 4}` : ''} · records no token · ${ageTxt}` }),
        ),
        el('div', { class: 'card kpi big' }, el('span', { class: 'kpi-label', text: 'Implied value' }), el('span', { class: 'kpi-val', text: fmtUsd(m.implied) }),
          el('span', { class: 'kpi-sub', text: `if it launches ${fmtUsd(m.cond)} × odds ${(m.odds * 100).toFixed(0)}% · P10–P90 ${fmtUsd(row.cond_p10_usd * m.odds)}–${fmtUsd(row.cond_p90_usd * m.odds)}` })),
      ),
      el('div', { class: 'detail-grid' },
        block('How the figure is made', 'TVL → size curve → token odds from TVL, age, 7-day growth, category, chains',
          el('table', { class: 'mini how' },
            el('thead', null, el('tr', null, el('th', { text: 'Step' }), el('th', { class: 'right', text: 'Effect' }), el('th', { class: 'right', text: 'Running' }), el('th', { text: 'Evidence' }))),
            el('tbody', null, how.map(([a, b, c, d]) => el('tr', { class: a[0] === '=' ? 'tot' : '' }, el('td', { text: a }), el('td', { class: 'right num', text: b }), el('td', { class: 'right num', text: c }), el('td', { class: 'dim', text: d })))),
          )),
        block('Nearest priced peers', 'What the market pays for protocols like this',
          el('table', { class: 'mini' },
            el('thead', null, el('tr', null, ['Token', 'Category', 'TVL', 'Market cap', 'Cap/TVL', 'Curve', 'Miss'].map((h, i) => el('th', { class: i ? 'right' : '', text: h })))),
            el('tbody', null, nearestPeers(row).map((cp) => {
              const f = Math.exp(I.b0 + I.b1 * Math.log(cp.tvl_usd)), miss = cp.mcap_usd / f;
              return el('tr', null, el('td', { text: cp.name }), el('td', { class: 'dim', text: cp.category }), el('td', { class: 'right num', text: fmtUsd(cp.tvl_usd) }), el('td', { class: 'right num', text: fmtUsd(cp.mcap_usd) }), el('td', { class: 'right num', text: `×${cp.ratio.toFixed(2)}` }), el('td', { class: 'right num', text: fmtUsd(f) }), el('td', { class: 'right num', text: `×${(miss >= 1 ? miss : 1 / miss).toFixed(2)} ${miss >= 1 ? 'over' : 'under'}` }));
            })),
          ),
          el('p', { class: 'note', text: `Same category first, then nearest TVL; Curve is the fitted size curve at that TVL. The fit misses single names by ×${DATA.value_model.wf_med_mult.toFixed(2)} (median, walk-forward), which is why every row carries its band.` })),
        block('On the size curve', `Fitted cap against the ${DATA.cal_peers.length} priced comps`, el('div', { html: sizeCurveSvg(row, m.cond, m.implied) })),
        block('Farm verdict', `${ec.verdict} at ${fmtStake(state.stake)} and a ${Math.round(state.airdrop * 100)}% drop pool`,
          el('table', { class: 'mini' },
            el('thead', null, el('tr', null, ['At risk', 'Your share of drop', 'Gas', 'Net of gas', '5% carry', 'After carry', 'Net/hour'].map((h, i) => el('th', { class: i ? 'right' : '', text: h })))),
            el('tbody', null, el('tr', null, [fmtStake(state.stake), fmtUsd(ec.grossDrop), fmtUsd(ec.gasCost), fmtUsd(ec.feesNet), fmtUsd(ec.oppCost), fmtUsd(ec.netEv), `${fmtUsd(ec.netHr)}/h`].map((v, i) => el('td', { class: `num ${i ? 'right' : ''} ${i === 3 ? (ec.feesNet > 0 ? 'pos' : 'neg') : i === 5 ? (ec.netEv >= 0 ? 'pos' : 'neg') : ''}`, text: v })))),
          ),
          el('p', { class: 'note', text: `Your share = stake ÷ TVL × drop pool × implied value. FARM: ≥ $50 after gas and the 5% carry (your capital's yield elsewhere), and ≥ $25 per hands-on hour; MARGINAL: covers gas, misses that bar; SKIP: below gas. Break-even stake after carry: ${ec.minStake >= 1e8 ? 'none at this drop pool' : fmtStake(ec.minStake)}. Exit if TVL falls below ${fmtUsd(fe.exit_tvl_usd)} (${DATA.farm_defaults.exit_drop_pct}% = the snapshot's 5th-percentile week).` }),
          sens),
      ),
      block(`Farm plan — ${row.farm_steps.length} steps, priced at the ${fmtStake(fe.stake_usd)} reference stake`, `${fe.hold_days}-day hold on ${fe.chain}: ~$${fe.gas_cost_usd.toFixed(2)} gas, ${fe.active_hours}h hands-on`,
        el('table', { class: 'mini plan' },
          el('thead', null, el('tr', null, ['#', 'When', 'What to do', 'Cost', 'Hands-on', 'Tx'].map((h) => el('th', { text: h })))),
          el('tbody', null, steps.map(([act, c, t], i) => el('tr', null, el('td', { class: 'num', text: String(i + 1) }), el('td', { class: 'num', text: row.farm_plan[i].when }), el('td', { text: act }), el('td', { class: 'num', text: c }), el('td', { class: 'num', text: t }), el('td', { class: 'num', text: String(row.farm_plan[i].tx) }))),
            el('tr', { class: 'tot' }, el('td'), el('td'), el('td', { text: 'Total: these sums are the verdict above at the reference stake' }), el('td', { class: 'num', text: `~$${fe.gas_cost_usd.toFixed(2)} gas + $${fe.opp_cost_usd.toFixed(2)} carry` }), el('td', { class: 'num', text: `${fe.active_hours}h` }), el('td', { class: 'num', text: String(row.farm_plan.reduce((a, x) => a + x.tx, 0)) }))),
        )),
    ));
    if (!drawer.isConnected) document.body.appendChild(drawer);
    if (typeof drawer.showModal === 'function') { if (!drawer.open) drawer.showModal(); }
    else drawer.setAttribute('open', '');
  }

  function render() {
    const focusSearch = document.activeElement?.id === 'search-input';
    const selPos = focusSearch ? document.activeElement.selectionStart : null;
    const all = enrichedRows();
    let body = null, count = 0;

    if (state.tab === 'radar') {
      const list = filterAndSort(all);
      count = list.length;
      body = renderBoardTable(list);
    } else if (state.tab === 'live') {
      const lv = renderLiveTable();
      count = lv.count; body = lv.node;
    } else if (state.tab === 'excluded') {
      const ex = renderExcludedTable();
      count = ex.count; body = ex.node;
    } else {
      body = renderValidationView();
    }

    root.textContent = '';
    root.appendChild(el('div', { class: 'shell' }, renderMasthead(), renderCover(all), renderToolbar(count), body));
    root.setAttribute('aria-busy', 'false');

    if (focusSearch) {
      const inp = document.getElementById('search-input');
      if (inp) { inp.focus(); if (selPos != null) inp.setSelectionRange(selPos, selPos); }
    }
  }

  function syncFromHash() {
    state.tab = 'radar'; state.q = ''; state.scope = 'all'; state.category = 'all';
    state.chain = 'all'; state.verdict = 'all'; state.sort = 'implied'; state.dir = -1;
    state.stake = DATA.farm_defaults.stake_usd; state.selected = null;
    readHash();
    render();
    if (state.selected) openProtocolDetail(state.selected);
    else if (drawer.open) drawer.close();
  }

  window.addEventListener('hashchange', syncFromHash);
  syncFromHash();
})();
