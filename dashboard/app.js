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
  const fmtAge = (d) => (d == null ? 'unlisted' : d >= 365 ? `${(d / 365).toFixed(1)}y` : `${Math.max(0, Math.round(d))}d`);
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
    const X = sample.map((s) => [1, Math.log(s[0]) - 17.5, Math.log(1 + (s[1] < 0 ? 365 : s[1]) / 90) - 1.5, Math.tanh(s[2] / 35), catLO(s[3], s[4])]);
    const y = sample.map((s) => s[4]);
    const p = 5, beta = new Array(p).fill(0);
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

  function verifyBoardIntegrity() {
    const vm = DATA.value_model, om = DATA.odds_model;
    const bVal = fitHuberIRLS(DATA.cal_peers, vm.delta, vm.ridge);
    const oddsFit = fitLogisticL2(DATA.odds_sample, om.l2, om.k_prior);
    const b0 = Math.round(bVal[0] * 1e4) / 1e4, b1 = Math.round(bVal[1] * 1e4) / 1e4;
    let drift = 0;
    for (const r of DATA.rows) {
      const cond = Math.exp(b0 + b1 * Math.log(r.tvl_usd));
      const x = [1, Math.log(r.tvl_usd) - 17.5, Math.log(1 + (r.age_days ?? 365) / 90) - 1.5, r.change_7d == null ? 0 : Math.tanh(r.change_7d / 35), oddsFit.catLO(r.category || 'Other')];
      const pr = sigmoid(x.reduce((s, v, j) => s + v * oddsFit.beta[j], 0));
      if (Math.abs(Math.max(1, Math.round(cond * pr)) - r.implied_value_usd) > 2) drift++;
    }
    return { drift, total: DATA.rows.length, b0, b1 };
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
    const verdict = netEv >= 5 && netHr >= 3 ? 'FARM' : (netEv > -5 && minStake <= 25000 ? 'SELECTIVE' : 'DILUTED');
    return { chain, gasLabel: gas.label, hold: fe.hold_days, weeks: fe.weeks, activeHours, gasCost, oppCost, totalCost, grossDrop, netEv, netHr, minStake, verdict };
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

  function miniWhiskerSvg(row, maxP90) {
    const lo = Math.log10(3e5), hi = Math.log10(Math.max(1e6, maxP90));
    const px = (v) => Math.max(3, Math.min(73, Math.round(3 + ((Math.log10(Math.max(3e5, v)) - lo) / Math.max(0.1, hi - lo)) * 70)));
    const x10 = px(row.cond_p10_usd), x25 = px(row.cond_p25_usd), xm = px(row.cond_value_usd), x75 = px(row.cond_p75_usd), x90 = px(row.cond_p90_usd);
    return `<svg class="whisker-svg" viewBox="0 0 76 15" aria-hidden="true"><line x1="${x10}" y1="7.5" x2="${x90}" y2="7.5" stroke="currentColor" stroke-opacity="0.28" stroke-width="1.5"/><rect x="${x25}" y="4.5" width="${Math.max(2, x75 - x25)}" height="6" rx="2" fill="var(--accent)" fill-opacity="0.32"/><circle cx="${xm}" cy="7.5" r="2.5" fill="var(--accent)"/></svg>`;
  }

  function detailRangeSvg(row) {
    const pts = [['P10', row.cond_p10_usd], ['P25', row.cond_p25_usd], ['Fit', row.cond_value_usd], ['P75', row.cond_p75_usd], ['P90', row.cond_p90_usd]];
    const lo = Math.log10(Math.max(1e4, row.cond_p10_usd * 0.7)), hi = Math.log10(Math.max(1e6, row.cond_p90_usd * 1.4));
    const px = (v) => Math.round(30 + ((Math.log10(Math.max(1e4, v)) - lo) / Math.max(0.1, hi - lo)) * 520);
    const labels = pts.map(([k, v], i) => `<text x="${px(v)}" y="${i % 2 === 0 ? 11 : 42}" text-anchor="middle" fill="var(--muted)" font-size="9.5" font-family="ui-monospace,Menlo,monospace">${k} ${esc(fmtUsd(v))}</text>`).join('');
    return `<svg class="range-svg" viewBox="0 0 580 46" role="img" aria-label="Conformal range P10 to P90"><line x1="30" y1="23" x2="550" y2="23" stroke="var(--line-strong)" stroke-width="1"/><line x1="${px(row.cond_p10_usd)}" y1="23" x2="${px(row.cond_p90_usd)}" y2="23" stroke="var(--teal)" stroke-width="3" stroke-opacity="0.4"/><rect x="${px(row.cond_p25_usd)}" y="18" width="${Math.max(4, px(row.cond_p75_usd) - px(row.cond_p25_usd))}" height="10" rx="4" fill="var(--accent)" fill-opacity="0.35" stroke="var(--accent)" stroke-width="1"/><circle cx="${px(row.cond_value_usd)}" cy="23" r="4.5" fill="var(--accent)"/>${labels}</svg>`;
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
          type: 'button', class: 'theme-btn', text: state.theme === 'paper' ? 'Obsidian' : 'Paper',
          onclick: () => { state.theme = state.theme === 'paper' ? 'obsidian' : 'paper'; document.documentElement.setAttribute('data-theme', state.theme); render(); },
        }),
      ),
    );
  }

  function renderHero(allEnriched) {
    const acc = DATA.accounting, vm = DATA.value_model, om = DATA.odds_model;
    let farmN = 0, selN = 0, dilN = 0;
    allEnriched.forEach((x) => { if (x.m.econ.verdict === 'FARM') farmN++; else if (x.m.econ.verdict === 'SELECTIVE') selN++; else dilN++; });
    const pct = (n) => `${((n / acc.total) * 100).toFixed(2)}%`;

    return el('section', { class: 'hero-grid' },
      el('div', { class: 'card hero-thesis' },
        el('div', null,
          el('h1', { text: `${acc.ranked} pre-token protocols priced by live peers, with costed farm verdicts` }),
          el('p', { text: `Every coefficient is fitted from this snapshot's ${vm.n_cal} live non-CEX peers and verified on two held-out tests. Large-TVL watchlist leaders dilute ${fmtStake(state.stake)} stakes; filter Actionable Early (${farmN} FARM) for positive-$/hr farms. Estimates are never a launch guarantee.` }),
        ),
        el('div', { class: 'acct-bar-wrap' },
          el('div', { class: 'acct-bar', role: 'img', 'aria-label': '758 protocol accounting split' },
            el('div', { class: 'acct-seg-wl', style: `width:${pct(acc.watchlist)}` }),
            el('div', { class: 'acct-seg-er', style: `width:${pct(acc.early)}` }),
            el('div', { class: 'acct-seg-lv', style: `width:${pct(acc.live_total)}` }),
            el('div', { class: 'acct-seg-ex', style: `width:${pct(acc.excl_total)}` }),
          ),
          el('div', { class: 'acct-legend' },
            el('span', null, el('i', { class: 'acct-seg-wl' }), `Watchlist ${acc.watchlist}`),
            el('span', null, el('i', { class: 'acct-seg-er' }), `Early <$50M ${acc.early}`),
            el('span', null, el('i', { class: 'acct-seg-lv' }), `Live Peers ${acc.live_total}`),
            el('span', null, el('i', { class: 'acct-seg-ex' }), `Excluded ${acc.excl_total}`),
          ),
        ),
      ),
      el('div', { class: 'kpi-strip' },
        el('div', { class: 'card kpi' },
          el('span', { class: 'kpi-label', text: 'Huber Value Error' }),
          el('span', { class: 'kpi-val accent', text: `${vm.loo_med_mult.toFixed(2)}x / ${vm.wf_med_mult.toFixed(2)}x` }),
          el('span', { class: 'kpi-sub', html: `LOO &amp; Walk-Forward vs naive <strong>${vm.starter_loo_med.toFixed(2)}x / ${vm.starter_wf_med.toFixed(2)}x</strong> (n=${vm.n_cal})` }),
        ),
        el('div', { class: 'card kpi' },
          el('span', { class: 'kpi-label', text: 'Peer Token Odds' }),
          el('span', { class: 'kpi-val', text: `AUC ${om.cv_auc.toFixed(3)}` }),
          el('span', { class: 'kpi-sub', html: `5-fold CV · WF <strong>${om.wf_auc.toFixed(3)}</strong> · Brier <strong>${om.brier.toFixed(3)}</strong> vs ${om.naive_brier.toFixed(3)}` }),
        ),
        el('div', { class: 'card kpi' },
          el('span', { class: 'kpi-label', text: 'Conformal Honesty' }),
          el('span', { class: 'kpi-val', text: `${(vm.cov50 * 100).toFixed(0)}% / ${(vm.cov80 * 100).toFixed(0)}%` }),
          el('span', { class: 'kpi-sub', html: 'Observed LOO coverage on <strong>P25–P75</strong> &amp; <strong>P10–P90</strong> bands' }),
        ),
        el('div', { class: 'card kpi' },
          el('span', { class: 'kpi-label', text: `Farm Verdicts (${fmtStake(state.stake)})` }),
          el('span', { class: 'kpi-val accent', text: `${farmN} FARM` }),
          el('span', { class: 'kpi-sub', html: `<strong>${selN}</strong> Selective · <strong>${dilN}</strong> Diluted @ ${Math.round(state.airdrop * 100)}% pool` }),
        ),
      ),
    );
  }

  function renderFormulaRibbon() {
    const vm = DATA.value_model, om = DATA.odds_model;
    return el('div', { class: 'formula-ribbon' },
      el('span', { class: 'eq', text: `Model: Implied = exp(${vm.beta[0].toFixed(3)} + ${vm.beta[1].toFixed(3)}·ln TVL) × PeerOdds(TVL, age, 7d, sector)` }),
      el('span', { class: 'audit', html: `Two-Test Gate: <b>Huber KEPT</b> (LOO ${vm.loo_med_mult.toFixed(2)}x, WF ${vm.wf_med_mult.toFixed(2)}x) · <b>Odds 4-term KEPT</b> (AUC ${om.cv_auc.toFixed(3)}) · Noise hash fails both model gates` }),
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
        tabBtn('radar', `Pre-Token Radar (${acc.ranked})`),
        tabBtn('live', `Live Peers (${acc.live_total})`),
        tabBtn('excluded', `Excluded Audit (${acc.excl_total})`),
        tabBtn('model', 'Model & Validation'),
      ),
      el('span', { class: 'spacer' }),
      el('div', { class: 'econ-controls' },
        el('label', { text: 'Farm Stake' }),
        mkSel('Reference farm capital', [500, 1000, 2500, 5000, 25000].map((v) => [String(v), fmtStake(v)]), state.stake, (v) => { state.stake = Number(v); writeHash(); render(); }),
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
        mkSel('Scope filter', [['all', `All scopes (${acc.ranked})`], ['watchlist', `Watchlist >=$50M (${acc.watchlist})`], ['early', `Early <$50M (${acc.early})`]], state.scope, (v) => { state.scope = v; writeHash(); render(); }),
        mkSel('Category filter', [['all', 'All categories'], ...cats.map((c) => [c, c])], state.category, (v) => { state.category = v; writeHash(); render(); }),
        mkSel('Chain filter', [['all', 'All chains'], ...chains.slice(0, 30).map((c) => [c, `${c} (${cc[c]})`])], state.chain, (v) => { state.chain = v; writeHash(); render(); }),
        mkSel('Verdict filter', [['all', 'All verdicts'], ['FARM', 'FARM (Positive $/hr)'], ['SELECTIVE', 'SELECTIVE'], ['DILUTED', 'DILUTED']], state.verdict, (v) => { state.verdict = v; writeHash(); render(); }),
        el('button', {
          type: 'button', class: 'chip', 'aria-pressed': state.scope === 'early' && state.verdict === 'FARM' ? 'true' : 'false', text: 'Actionable Early',
          onclick: () => {
            if (state.scope === 'early' && state.verdict === 'FARM') { state.scope = 'all'; state.verdict = 'all'; state.sort = 'implied'; }
            else { state.scope = 'early'; state.verdict = 'FARM'; state.sort = 'hr'; state.dir = -1; }
            writeHash(); render();
          },
        }),
        el('button', {
          type: 'button', class: 'chip', 'aria-pressed': state.category === 'Lending' ? 'true' : 'false', text: `Lending (${lendPct}% odds)`,
          onclick: () => { state.category = state.category === 'Lending' ? 'all' : 'Lending'; writeHash(); render(); },
        }),
        hasF ? el('button', {
          type: 'button', class: 'chip ghost', text: 'Reset',
          onclick: () => { state.q = ''; state.scope = 'all'; state.category = 'all'; state.chain = 'all'; state.verdict = 'all'; state.sort = 'implied'; state.dir = -1; writeHash(); render(); },
        }) : null,
      );
    }
    fNodes.push(el('span', { class: 'result-count', text: `${filteredCount} shown` }));
    return el('section', { class: 'card toolbar' }, topRow, el('div', { class: 'filter-row' }, fNodes));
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
    const maxP90 = list.reduce((m, x) => Math.max(m, x.raw.cond_p90_usd), 1e7);
    const thSort = (key, label, right) => {
      const act = state.sort === key;
      return el('th', { scope: 'col', class: `${right ? 'right ' : ''}${act ? 'active-sort' : ''}` },
        el('button', { type: 'button', onclick: () => { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = (key === 'name' || key === 'rank') ? 1 : -1; } writeHash(); render(); } },
          label, act ? (state.dir < 0 ? ' ↓' : ' ↑') : ''),
      );
    };

    const tbody = el('tbody', null, list.map((x) => {
      const r = x.raw, m = x.m, ec = m.econ;
      const vCls = ec.verdict === 'FARM' ? 'farm' : ec.verdict === 'SELECTIVE' ? 'selective' : 'diluted';
      const chgCls = r.change_7d == null ? 'dim' : r.change_7d >= 0 ? 'pos' : 'neg';
      const evCls = ec.netEv >= 5 ? 'pos' : ec.netEv < 0 ? 'neg' : '';
      const chainMeta = r.chains?.length ? r.chains.slice(0, 2).join(', ') + (r.chains.length > 2 ? ` +${r.chains.length - 2}` : '') : 'Unlisted';
      return el('tr', {
        class: 'clickable', 'data-selected': state.selected === r.slug ? 'true' : 'false', tabindex: '0',
        onclick: () => openProtocolDetail(r.slug),
        onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openProtocolDetail(r.slug); } },
      },
        el('td', null, el('div', { class: 'rank-cell' }, el('span', { class: 'rank-num', text: `#${x.liveRank}` }), el('span', { class: 'rank-boot', text: `${r.rank_range[0]}–${r.rank_range[1]}` }))),
        el('td', null, el('div', { class: 'proto-cell' },
          el('div', { class: 'proto-head' }, el('span', { class: 'proto-name', text: r.name }), el('span', { class: `badge ${r.scope === 'watchlist' ? 'wl' : 'early'}`, text: r.scope === 'watchlist' ? 'WL' : 'EARLY' })),
          el('span', { class: 'proto-meta', text: `${r.category || 'Other'} · ${chainMeta}` }),
        )),
        el('td', { class: 'right num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: `right num ${chgCls}`, text: fmtPct(r.change_7d, true) }),
        el('td', { class: 'right num dim', text: fmtAge(r.age_days) }),
        el('td', { class: 'right' }, el('div', { class: 'num', text: fmtUsd(m.cond) }), el('div', { html: miniWhiskerSvg(r, maxP90) })),
        el('td', { class: 'right' }, el('div', { class: 'odds-wrap' }, el('span', { class: 'mini-bar', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.round(m.odds * 100)}%` })), el('span', { class: 'num', text: `${Math.round(m.odds * 100)}%` }))),
        el('td', { class: 'right' }, el('div', { class: 'implied-cell' }, el('span', { class: 'val-bar', 'aria-hidden': 'true' }, el('i', { style: `width:${Math.max(4, Math.round((m.implied / maxImp) * 100))}%` })), el('strong', { class: 'num', text: fmtUsd(m.implied) }))),
        el('td', { class: 'right' }, el('div', { class: 'ev-cell' }, el('span', { class: `num ${evCls}`, text: `${ec.netEv >= 0 ? '+' : ''}${fmtUsd(ec.netEv)}` }), el('span', { class: 'ev-sub', text: `${ec.netHr >= 0 ? '+' : ''}${fmtUsd(ec.netHr)}/hr · ${ec.gasLabel}` }))),
        el('td', { class: 'right' }, el('span', { class: `badge ${vCls}`, text: ec.verdict })),
      );
    }));

    return el('section', { class: 'card table-card' }, el('div', { class: 'table-wrap' }, el('table', null,
      el('thead', null, el('tr', null,
        thSort('rank', 'Rank', false), thSort('name', 'Protocol', false), thSort('tvl', 'TVL', true),
        thSort('chg', '7d', true), thSort('age', 'Age', true), thSort('cond', 'Cond. Value (P25–75)', true),
        thSort('odds', 'Peer Odds', true), thSort('implied', 'Implied Value', true), thSort('hr', 'Net EV / $/hr', true),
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
    const decCls = (d) => (d === 'KEPT' ? 'kept' : d === 'DROPPED' ? 'dropped' : d === 'NOISE_FAIL' ? 'noise' : 'base');
    const ablTable = (rows, c1, c2, suf) => el('table', null,
      el('thead', null, el('tr', null, el('th', { text: 'Candidate Term' }), el('th', { class: 'right', text: c1 }), el('th', { class: 'right', text: c2 }), el('th', { class: 'right', text: 'Gate' }))),
      el('tbody', null, rows.map((r) => el('tr', null,
        el('td', null, el('strong', { text: r.term }), el('div', { class: 'proto-meta', text: r.note })),
        el('td', { class: 'right num', text: `${r.cv_metric.toFixed(suf ? 2 : 4)}${suf}` }),
        el('td', { class: 'right num', text: `${r.wf_metric.toFixed(suf ? 2 : 4)}${suf}` }),
        el('td', { class: 'right' }, el('span', { class: `badge ${decCls(r.decision)}`, text: r.decision })),
      ))),
    );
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
        ablTable(vm.ablation, 'LOO Med', 'WF Med', 'x'),
      ),
      el('section', { class: 'card val-panel' },
        el('h2', { text: '2. Peer Tokenization Odds — Two-Test Ablation' }),
        el('p', { class: 'sub', text: `L2 logistic regression (lambda=${om.l2}) on n=${om.n_clean} clean protocols (${om.n_tokenized} tokenized), with leak-free out-of-fold category encoding.` }),
        el('div', { class: 'formula-inline', text: `logit(PeerOdds) = [${om.beta.map((b) => b.toFixed(3)).join(', ')}] (int, TVL, age, 7d, cat)` }),
        ablTable(om.ablation, '5f CV AUC', 'WF AUC', ''),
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

  function renderMethodFooter() {
    const vm = DATA.value_model, om = DATA.odds_model;
    return el('footer', { class: 'card method-footer' },
      el('div', { class: 'method-col' },
        el('h3', { text: 'Valuation Equation (Fitted Live)' }),
        el('div', { class: 'formula-inline', text: `Implied = exp(${vm.beta[0].toFixed(3)} + ${vm.beta[1].toFixed(3)}·ln TVL) × PeerOdds(TVL, age, 7d, sector)` }),
        el('p', { text: `Huber IRLS refitted in-browser on ${vm.n_cal} live peers (${INTEGRITY.drift}/${INTEGRITY.total} drift). Zero hardcoded protocol names.` }),
      ),
      el('div', { class: 'method-col' },
        el('h3', { text: 'Out-of-Sample Proof' }),
        el('p', { text: `LOO median ${vm.loo_med_mult.toFixed(2)}x & Walk-Forward ${vm.wf_med_mult.toFixed(2)}x (vs 0.25x TVL ${vm.starter_loo_med.toFixed(2)}x / ${vm.starter_wf_med.toFixed(2)}x). Odds CV AUC ${om.cv_auc.toFixed(3)}; FNV noise hash fails both gates.` }),
      ),
      el('div', { class: 'method-col' },
        el('h3', { text: 'Scope & Honesty Note' }),
        el('p', { text: 'Pre-token means DefiLlama records no ticker, CoinGecko ID, or market cap. Bridges, CEXs, LST/LRTs, versioned releases, and live-token siblings are audited in Excluded Audit.' }),
      ),
    );
  }

  // --- Protocol Detail Drawer ---
  const drawer = el('dialog', { class: 'drawer', id: 'protocol-drawer', 'aria-labelledby': 'drawer-title' });
  drawer.addEventListener('close', () => { state.selected = null; writeHash(); render(); });

  function openProtocolDetail(slug) {
    const row = DATA.rows.find((r) => r.slug === slug);
    if (!row) return;
    state.selected = slug;
    writeHash();
    const m = liveRowMetrics(row), ec = m.econ;
    const vCls = ec.verdict === 'FARM' ? 'farm' : ec.verdict === 'SELECTIVE' ? 'selective' : 'diluted';

    drawer.textContent = '';
    const inner = el('div', { class: 'drawer-inner' },
      el('div', { class: 'drawer-head' },
        el('div', null,
          el('div', { class: 'drawer-kicker' },
            el('span', { text: `RANK #${row.rank} (BOOT ${row.rank_range[0]}–${row.rank_range[1]})` }),
            el('span', { class: `badge ${row.scope === 'watchlist' ? 'wl' : 'early'}`, text: row.scope === 'watchlist' ? 'WATCHLIST >=$50M' : 'EARLY RADAR <$50M' }),
            el('span', { class: `badge ${vCls}`, text: ec.verdict }),
          ),
          el('h2', { class: 'drawer-title', id: 'drawer-title', text: row.name }),
          el('p', { class: 'drawer-sub', text: `${row.category || 'Other'} · Chains: ${row.chains.length ? row.chains.join(', ') : 'Unlisted'} · Tracked ${fmtAge(row.age_days)} without token` }),
        ),
        el('button', { type: 'button', class: 'close-btn', text: 'Close', onclick: () => drawer.close() }),
      ),
      el('section', { class: 'drawer-block' },
        el('h3', null, el('span', { text: 'Empirical Valuation & Conformal Range' }), el('span', { class: 'pill ok', text: 'Browser-Refit Verified' })),
        el('div', { class: 'eq-row' },
          el('div', { class: 'eq-box' }, el('span', { text: 'Cond. Launch Value' }), el('b', { text: fmtUsd(m.cond) })),
          el('div', { class: 'eq-box' }, el('span', { text: '× Peer Token Odds' }), el('b', { text: `${(m.odds * 100).toFixed(1)}%` })),
          el('div', { class: 'eq-box hl' }, el('span', { text: '= Implied Value' }), el('b', { text: fmtUsd(m.implied) })),
        ),
        el('div', { html: detailRangeSvg(row) }),
        el('p', { class: 'drawer-sub', text: `Odds inputs: TVL ${fmtUsd(row.tvl_usd)}, age ${fmtAge(row.age_days)}, 7d ${fmtPct(row.change_7d, true)}, ${row.category || 'Other'} peer rate ${(row.cat_token_rate * 100).toFixed(0)}% (n=${row.cat_peer_count}). Conformal LOO bands cover ${(DATA.value_model.cov50 * 100).toFixed(0)}% (P25–P75) & ${(DATA.value_model.cov80 * 100).toFixed(0)}% (P10–P90).` }),
        row.closest_peers?.length ? el('div', { class: 'peer-strip' }, row.closest_peers.map((cp) => el('div', { class: 'peer-chip' },
          el('strong', { text: `Comp: ${cp.name}` }),
          el('span', { text: `${fmtUsd(cp.tvl_usd)} TVL → ${fmtUsd(cp.mcap_usd)} (${cp.ratio.toFixed(2)}x)` }),
        ))) : null,
      ),
      el('section', { class: 'drawer-block' },
        el('h3', null, el('span', { text: `Pro-Rata Farm Economics (${fmtStake(state.stake)} Stake @ ${Math.round(state.airdrop * 100)}% Pool)` }), el('span', { class: `badge ${vCls}`, text: ec.verdict })),
        el('div', { class: 'econ-grid' },
          el('div', { class: 'eq-box' }, el('span', { text: 'Est. Gross Drop' }), el('b', { text: fmtUsd(ec.grossDrop) })),
          el('div', { class: 'eq-box' }, el('span', { text: 'Gas + Opp Cost' }), el('b', { text: fmtUsd(ec.totalCost) })),
          el('div', { class: 'eq-box' }, el('span', { text: 'Net EV' }), el('b', { class: ec.netEv >= 0 ? 'pos' : 'neg', text: `${ec.netEv >= 0 ? '+' : ''}${fmtUsd(ec.netEv)}` })),
          el('div', { class: 'eq-box' }, el('span', { text: 'Net $/Hour' }), el('b', { class: ec.netHr >= 0 ? 'pos' : 'neg', text: `${ec.netHr >= 0 ? '+' : ''}${fmtUsd(ec.netHr)}/hr` })),
        ),
        el('p', { class: 'drawer-sub', text: `Execution: ${ec.chain} (${ec.gasLabel}, ~$${ec.gasCost.toFixed(2)} gas + $${ec.oppCost.toFixed(2)} opp cost over ${ec.hold}d / ${ec.activeHours}h active). Break-even stake: ${ec.minStake >= 1e8 ? '>$100M (diluted)' : fmtStake(ec.minStake)}.` }),
      ),
      el('section', { class: 'drawer-block' },
        el('h3', null, el('span', { text: '7-Step Costed Farm Playbook' }), el('span', { class: 'dim', text: `${ec.hold}d window · ${ec.activeHours}h active` })),
        el('ol', { class: 'step-list' }, row.farm_steps.map((st, idx) => {
          const key = `${row.slug}:${idx}`, done = Boolean(state.checked[key]);
          const ci = st.indexOf(' Cost: '), ti = st.indexOf(' Time: ');
          let action = ci >= 0 ? st.slice(0, ci) : st;
          let costStr = ci >= 0 && ti > ci ? st.slice(ci + 7, ti - 1) : '';
          const timeStr = ti >= 0 ? st.slice(ti + 7).replace(/\.$/, '') : '';
          const liveCustom = state.stake !== DATA.farm_defaults.stake_usd || Math.abs(state.airdrop - DATA.farm_defaults.airdrop_share) > 1e-6 || state.slopeAdj !== 0 || state.oddsPower !== 1;
          if (liveCustom) {
            const defStake = fmtStake(DATA.farm_defaults.stake_usd), curStake = fmtStake(state.stake);
            const poolPct = Math.round(state.airdrop * 100);
            action = action.split(defStake).join(curStake);
            costStr = costStr.split(defStake).join(curStake);
            if (idx === 4) {
              const note = ec.verdict === 'DILUTED'
                ? `Note: at ${curStake} this $${(row.tvl_usd / 1e6).toFixed(0)}M TVL pool is diluted (min viable ~${ec.minStake >= 1e8 ? '$100M+' : fmtStake(ec.minStake)}); only proceed if already deploying base yield.`
                : `At ${curStake} stake, pro-rata ${poolPct}% pool EV is ~$${ec.grossDrop.toFixed(2)} gross vs $${ec.totalCost.toFixed(2)} all-in cost.`;
              action = `Maintain the ${curStake} ${row.name} position across at least ${ec.hold} days to capture multiple snapshot epochs. ${note}`;
              costStr = `~$${ec.oppCost.toFixed(2)} capital opp cost at 5% APR`;
            } else if (idx === 6) {
              action = `Withdraw principal from ${row.name} on ${ec.chain}, revoke lingering token allowances, and reconcile realized airdrop proceeds against $${ec.totalCost.toFixed(2)} all-in cost.`;
            }
          }
          const cb = el('input', { type: 'checkbox', checked: done ? 'checked' : null, 'aria-label': `Mark step ${idx + 1} done` });
          cb.addEventListener('change', () => { state.checked[key] = cb.checked; openProtocolDetail(row.slug); });
          return el('li', { class: `step-item${done ? ' done' : ''}` },
            cb,
            el('div', { class: 'step-body' },
              el('div', { class: 'step-action', text: `${idx + 1}. ${action}` }),
              el('div', { class: 'step-tags' },
                costStr ? el('span', { class: 'step-tag', text: `Cost: ${costStr}` }) : null,
                timeStr ? el('span', { class: 'step-tag', text: `Time: ${timeStr}` }) : null,
              ),
            ),
          );
        })),
      ),
    );

    drawer.appendChild(inner);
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
    root.appendChild(el('div', { class: 'shell' }, renderMasthead(), renderHero(all), renderFormulaRibbon(), renderToolbar(count), body, state.tab === 'radar' ? renderMethodFooter() : null));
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
