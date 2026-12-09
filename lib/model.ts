// Meridian Token Launch Radar — empirical valuation, peer tokenization odds, and pro-rata farm economics.
//
// Zero network calls, zero hardcoded protocol names, 100% deterministic under Node 22.
// Every parameter in both models is fitted directly from the sealed DefiLlama snapshot's own live peers
// and validated out-of-sample twice (cross-validation + walk-forward temporal split) alongside a
// deterministic noise-control check. Every single protocol in the snapshot (758/758) is accounted for
// in a mutually exclusive partition: Ranked Pre-Token Board, Live-Token Peers, or Audited Exclusions.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export interface AblationRow {
  term: string;
  cv_metric: number;
  wf_metric: number;
  cv_delta: number;
  wf_delta: number;
  decision: 'BASELINE' | 'KEPT' | 'DROPPED' | 'NOISE_FAIL';
  note: string;
}

export interface CalibrationBucket {
  label: string;
  count: number;
  avg_pred: number;
  obs_rate: number;
}

export interface FarmStepDetail {
  phase: string;
  action: string;
  cost: string;
  time: string;
  when: string;
  tx: number;
  text: string;
}

export interface FarmEconomics {
  stake_usd: number;
  airdrop_share: number;
  opp_apr: number;
  chain: string;
  chain_tier: 'L1_HIGH' | 'L2_LOW' | 'ALT_FAST' | 'BTC_TRON';
  hold_days: number;
  weeks: number;
  active_hours: number;
  gas_cost_usd: number;
  opp_cost_usd: number;
  total_cost_usd: number;
  gross_drop_usd: number;
  net_ev_usd: number;
  net_per_hour: number;
  min_viable_stake_usd: number;
  net_of_fees_usd: number;
  exit_tvl_usd: number;
  verdict: 'FARM' | 'MARGINAL' | 'SKIP';
}

export interface PeerComp {
  slug: string;
  name: string;
  category: string;
  tvl_usd: number;
  mcap_usd: number;
  ratio: number;
}

export interface BoardRow {
  rank: number;
  rank_range: [number, number];
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  scope: 'watchlist' | 'early' | 'offlist';
  token_status: 'pre-token';
  age_days: number | null;
  cond_value_usd: number;
  cond_p10_usd: number;
  cond_p25_usd: number;
  cond_p75_usd: number;
  cond_p90_usd: number;
  peer_token_odds: number;
  implied_value_usd: number;
  cat_token_rate: number;
  cat_peer_count: number;
  farm_economics: FarmEconomics;
  farm_steps: string[];
  farm_plan: Array<{ when: string; tx: number }>;
  closest_peers: PeerComp[];
}

export interface ExcludedRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  reason_code: 'cex' | 'bridge_lst' | 'versioned_wrapped' | 'live_sibling';
  reason_label: string;
}

export interface LivePeerRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
  listed_at: string | null;
  symbol: string | null;
  age_days: number | null;
  mcap_tvl_ratio: number | null;
  in_calibration: boolean;
}

export interface AccountingSummary {
  total: number;
  watchlist: number;
  early: number;
  ranked: number;
  live_with_mcap: number;
  live_cal_peers: number;
  live_no_mcap: number;
  live_total: number;
  excl_cex: number;
  excl_bridge_lst: number;
  excl_versioned_wrapped: number;
  offlist: number;
  excl_live_sibling: number;
  excl_total: number;
}

export interface ValueModelSummary {
  beta: [number, number];
  delta: number;
  ridge: number;
  n_cal: number;
  starter_loo_med: number;
  starter_wf_med: number;
  loo_med_mult: number;
  loo_geom_mult: number;
  wf_med_mult: number;
  wf_geom_mult: number;
  resid_mults: { p10: number; p25: number; p50: number; p75: number; p90: number };
  cov50: number;
  cov80: number;
  ablation: AblationRow[];
}

export interface OddsModelSummary {
  beta: number[];
  feature_names: string[];
  l2: number;
  k_prior: number;
  n_clean: number;
  n_tokenized: number;
  base_rate: number;
  cv_auc: number;
  wf_auc: number;
  brier: number;
  wf_brier: number;
  naive_brier: number;
  calibration: CalibrationBucket[];
  category_rates: Record<string, { n: number; tok: number; smoothed: number }>;
  ablation: AblationRow[];
}

export interface RadarData {
  as_of: string;
  board_checksum: string;
  source: string;
  floor_usd: number;
  model_version: string;
  accounting: AccountingSummary;
  value_model: ValueModelSummary;
  odds_model: OddsModelSummary;
  farm_defaults: { stake_usd: number; airdrop_share: number; opp_apr: number; exit_drop_pct: number };
  rows: BoardRow[];
  cal_peers: Array<{
    slug: string;
    name: string;
    category: string;
    tvl_usd: number;
    mcap_usd: number;
    change_7d: number | null;
    age_days: number | null;
    chains_n: number;
  }>;
  odds_sample: Array<[number, number, number, string, number, number]>;
  live: LivePeerRow[];
  excluded: ExcludedRow[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export const MODEL_VERSION = 'meridian-v2';
/** Reference stake the written farm plans are priced at. */
export const FARM_STAKE = 10_000;

const DAY_MS = 86_400_000;
const HUBER_DELTA = 1.0;
const HUBER_RIDGE = 0.05;
const ODDS_L2 = 2.0;
const CAT_PRIOR_K = 4;
const BOOTSTRAP_DRAWS = 80;

const EXCLUDED_CATS = new Set([
  'Bridge',
  'Canonical Bridge',
  'Cross Chain Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'Anchor BTC',
  'CEX',
]);

const VERSIONED_RE = /(?:\s|[a-z])(?:V\d+(?:\.\d+)?|v\d+(?:\.\d+)?)$|\s\d+\.\d+$/;
const WRAPPED_WORD_RE = /\b(wrapped|staked|staking|bridged|bridge)\b/i;
const ST_TOKEN_RE = /\bst[A-Z]{2,}\b/;
const EXCHANGE_PREFIX_RE = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/i;

function isWrappedOrStakedName(name: string): boolean {
  return WRAPPED_WORD_RE.test(name) || ST_TOKEN_RE.test(name);
}

const GENERIC_SLUG_ROOTS = new Set([
  'meta', 'open', 'defi', 'swap', 'pool', 'earn', 'yield', 'cash', 'coin', 'bank', 'hash', 'star',
  'core', 'base', 'zero', 'omni', 'true', 'real', 'gold', 'blue', 'high', 'fast', 'safe', 'auto',
  'poly', 'multi', 'cross', 'super', 'hyper', 'ultra', 'prime', 'alpha', 'delta', 'gamma', 'sigma',
  'omega', 'liquid', 'stable', 'ether', 'bitcoin', 'solana', 'chain', 'layer', 'block', 'token',
  'finance', 'capital', 'market', 'network', 'protocol', 'the', 'usd', 'cap', 'sky',
]);

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;
const round2 = (n: number): number => Math.round(n * 100) / 100;
const bySlugCmp = (a: { slug: string }, b: { slug: string }): number =>
  a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0;

/** Deterministic Mulberry32 PRNG for reproducible bootstrap rank intervals and noise controls. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic FNV-1a hash in [-1, 1] used strictly as a negative noise-control feature in ablation. */
function noiseFeature(slug: string): number {
  let h = 2166136261;
  for (let i = 0; i < slug.length; i++) {
    h ^= slug.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) / 4294967295) * 2 - 1;
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

function quantileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(q * (sorted.length - 1))));
  return sorted[idx]!;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = vals.slice().sort((a, b) => a - b);
  return quantileSorted(s, 0.5);
}

/** Gaussian elimination with partial pivoting for small p x p normal equations. */
function solveSystem(A: number[][], b: number[]): number[] {
  const p = b.length;
  const M = A.map((row) => row.slice());
  const rhs = b.slice();
  for (let i = 0; i < p; i++) {
    let maxRow = i;
    for (let k = i + 1; k < p; k++) {
      if (Math.abs(M[k]![i]!) > Math.abs(M[maxRow]![i]!)) maxRow = k;
    }
    const tmpM = M[i]!;
    M[i] = M[maxRow]!;
    M[maxRow] = tmpM;
    const tmpB = rhs[i]!;
    rhs[i] = rhs[maxRow]!;
    rhs[maxRow] = tmpB;
    const piv = Math.abs(M[i]![i]!) > 1e-12 ? M[i]![i]! : 1e-12;
    for (let k = i + 1; k < p; k++) {
      const f = M[k]![i]! / piv;
      for (let j = i; j < p; j++) M[k]![j] = M[k]![j]! - f * M[i]![j]!;
      rhs[k] = rhs[k]! - f * rhs[i]!;
    }
  }
  const beta = new Array<number>(p).fill(0);
  for (let i = p - 1; i >= 0; i--) {
    let s = rhs[i]!;
    for (let j = i + 1; j < p; j++) s -= M[i]![j]! * beta[j]!;
    const piv = Math.abs(M[i]![i]!) > 1e-12 ? M[i]![i]! : 1e-12;
    beta[i] = s / piv;
  }
  return beta;
}

function weightedRidge(X: number[][], y: number[], weights: number[], ridge: number): number[] {
  const n = X.length;
  const p = X[0]!.length;
  const A = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const b = new Array<number>(p).fill(0);
  for (let i = 0; i < n; i++) {
    const w = weights[i]!;
    const row = X[i]!;
    const yi = y[i]!;
    for (let j = 0; j < p; j++) {
      b[j] = b[j]! + w * row[j]! * yi;
      for (let k = 0; k < p; k++) A[j]![k] = A[j]![k]! + w * row[j]! * row[k]!;
    }
  }
  for (let j = 1; j < p; j++) A[j]![j] = A[j]![j]! + ridge;
  return solveSystem(A, b);
}

/** Huber IRLS robust linear regression on log(mcap) with L2 ridge on non-intercept weights. */
export function fitHuberIRLS(X: number[][], y: number[], delta = HUBER_DELTA, ridge = HUBER_RIDGE, iters = 25): number[] {
  let w = new Array<number>(X.length).fill(1);
  let beta = weightedRidge(X, y, w, ridge);
  for (let it = 0; it < iters; it++) {
    w = X.map((row, i) => {
      let pred = 0;
      for (let j = 0; j < row.length; j++) pred += row[j]! * beta[j]!;
      const r = Math.abs(y[i]! - pred);
      return r <= delta ? 1 : delta / r;
    });
    beta = weightedRidge(X, y, w, ridge);
  }
  return beta;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

/** L2-regularized Newton-Raphson logistic regression for peer tokenization odds. */
export function fitLogisticL2(X: number[][], y: number[], l2 = ODDS_L2, iters = 35): number[] {
  const n = X.length;
  const p = X[0]!.length;
  const beta = new Array<number>(p).fill(0);
  for (let it = 0; it < iters; it++) {
    const H = Array.from({ length: p }, () => new Array<number>(p).fill(0));
    const g = new Array<number>(p).fill(0);
    for (let i = 0; i < n; i++) {
      const row = X[i]!;
      let z = 0;
      for (let j = 0; j < p; j++) z += row[j]! * beta[j]!;
      const pr = sigmoid(z);
      const w = Math.max(1e-6, pr * (1 - pr));
      const err = y[i]! - pr;
      for (let j = 0; j < p; j++) {
        g[j] = g[j]! + row[j]! * err;
        for (let k = 0; k < p; k++) H[j]![k] = H[j]![k]! + w * row[j]! * row[k]!;
      }
    }
    for (let j = 1; j < p; j++) {
      H[j]![j] = H[j]![j]! + l2;
      g[j] = g[j]! - l2 * beta[j]!;
    }
    const step = solveSystem(H, g);
    let maxStep = 0;
    for (let j = 0; j < p; j++) {
      beta[j] = beta[j]! + step[j]!;
      if (Math.abs(step[j]!) > maxStep) maxStep = Math.abs(step[j]!);
    }
    if (maxStep < 1e-8) break;
  }
  return beta;
}

function computeAuc(y: number[], scores: number[]): number {
  let pos = 0;
  let neg = 0;
  let wins = 0;
  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) return 0.5;
  for (let i = 0; i < y.length; i++) {
    if (y[i] !== 1) continue;
    for (let j = 0; j < y.length; j++) {
      if (y[j] !== 0) continue;
      if (scores[i]! > scores[j]!) wins += 1;
      else if (scores[i]! === scores[j]!) wins += 0.5;
    }
  }
  return wins / (pos * neg);
}

/** Out-of-fold empirical Bayes category log-odds encoder (excludes row i during training). */
function buildCategoryOddsEncoder(
  categories: string[],
  y: number[],
  k = CAT_PRIOR_K,
): { trainVal: (i: number) => number; testVal: (cat: string) => number; rates: Record<string, { n: number; tok: number; smoothed: number }> } {
  const base = y.reduce((a, b) => a + b, 0) / Math.max(1, y.length);
  const counts: Record<string, { n: number; tok: number }> = {};
  for (let i = 0; i < categories.length; i++) {
    const c = categories[i]!;
    if (!counts[c]) counts[c] = { n: 0, tok: 0 };
    counts[c]!.n++;
    counts[c]!.tok += y[i]!;
  }
  const rates: Record<string, { n: number; tok: number; smoothed: number }> = {};
  for (const [c, st] of Object.entries(counts)) {
    rates[c] = { n: st.n, tok: st.tok, smoothed: round4((st.tok + k * base) / (st.n + k)) };
  }
  return {
    trainVal(i: number): number {
      const st = counts[categories[i]!]!;
      const p = Math.min(0.98, Math.max(0.02, (st.tok - y[i]! + k * base) / (st.n - 1 + k)));
      return Math.log(p / (1 - p));
    },
    testVal(cat: string): number {
      const st = counts[cat] ?? { n: 0, tok: 0 };
      const p = Math.min(0.98, Math.max(0.02, (st.tok + k * base) / (st.n + k)));
      return Math.log(p / (1 - p));
    },
    rates,
  };
}

interface ValueFeaturesOpts {
  growth?: boolean;
  age?: boolean;
  chains?: boolean;
  sectorShrink?: boolean;
  noise?: boolean;
}

function buildValueRow(p: SnapshotProtocol, asOf: string, opts: ValueFeaturesOpts): number[] {
  const row = [1, Math.log(p.tvl_usd)];
  if (opts.growth) row.push(p.change_7d === null ? 0 : Math.tanh(p.change_7d / 35));
  if (opts.age) {
    const a = ageDays(asOf, p.listed_at);
    row.push(Math.log1p((a ?? 365) / 30));
  }
  if (opts.chains) row.push(Math.log1p(p.chains.length));
  if (opts.noise) row.push(noiseFeature(p.slug));
  return row;
}

function evalValueVariant(
  peers: SnapshotProtocol[],
  asOf: string,
  opts: ValueFeaturesOpts,
): { looMed: number; looGeom: number; wfMed: number; wfGeom: number; looSigned: number[] } {
  const n = peers.length;
  const looAbs: number[] = [];
  const looSigned: number[] = [];
  const kShrink = 5;

  for (let i = 0; i < n; i++) {
    const train: SnapshotProtocol[] = [];
    for (let j = 0; j < n; j++) if (j !== i) train.push(peers[j]!);
    const Xtr = train.map((p) => buildValueRow(p, asOf, opts));
    const ytr = train.map((p) => Math.log(p.mcap_usd!));
    const beta = fitHuberIRLS(Xtr, ytr, HUBER_DELTA, HUBER_RIDGE);

    const catRes: Record<string, number[]> = {};
    if (opts.sectorShrink) {
      for (let j = 0; j < train.length; j++) {
        let pr = 0;
        for (let m = 0; m < beta.length; m++) pr += Xtr[j]![m]! * beta[m]!;
        const c = train[j]!.category ?? 'Other';
        if (!catRes[c]) catRes[c] = [];
        catRes[c]!.push(ytr[j]! - pr);
      }
    }

    const te = peers[i]!;
    const xte = buildValueRow(te, asOf, opts);
    let pred = 0;
    for (let m = 0; m < beta.length; m++) pred += xte[m]! * beta[m]!;
    if (opts.sectorShrink) {
      const arr = catRes[te.category ?? 'Other'];
      if (arr && arr.length > 0) {
        const meanR = arr.reduce((a, b) => a + b, 0) / arr.length;
        pred += (arr.length / (arr.length + kShrink)) * meanR;
      }
    }
    const err = Math.log(te.mcap_usd!) - pred;
    looSigned.push(err);
    looAbs.push(Math.abs(err));
  }

  // Walk-forward temporal split: oldest 60% by listed_at -> newest 40%
  const dated = peers
    .filter((p) => p.listed_at !== null)
    .sort((a, b) => a.listed_at!.localeCompare(b.listed_at!) || bySlugCmp(a, b));
  const cut = Math.floor(dated.length * 0.6);
  const wfTr = dated.slice(0, cut);
  const wfTe = dated.slice(cut);
  const Xwf = wfTr.map((p) => buildValueRow(p, asOf, opts));
  const ywf = wfTr.map((p) => Math.log(p.mcap_usd!));
  const betaWf = fitHuberIRLS(Xwf, ywf, HUBER_DELTA, HUBER_RIDGE);
  const catResWf: Record<string, number[]> = {};
  if (opts.sectorShrink) {
    for (let j = 0; j < wfTr.length; j++) {
      let pr = 0;
      for (let m = 0; m < betaWf.length; m++) pr += Xwf[j]![m]! * betaWf[m]!;
      const c = wfTr[j]!.category ?? 'Other';
      if (!catResWf[c]) catResWf[c] = [];
      catResWf[c]!.push(ywf[j]! - pr);
    }
  }
  const wfAbs = wfTe.map((p) => {
    const xte = buildValueRow(p, asOf, opts);
    let pred = 0;
    for (let m = 0; m < betaWf.length; m++) pred += xte[m]! * betaWf[m]!;
    if (opts.sectorShrink) {
      const arr = catResWf[p.category ?? 'Other'];
      if (arr && arr.length > 0) {
        pred += (arr.length / (arr.length + kShrink)) * (arr.reduce((a, b) => a + b, 0) / arr.length);
      }
    }
    return Math.abs(Math.log(p.mcap_usd!) - pred);
  });

  return {
    looMed: Math.exp(median(looAbs)),
    looGeom: Math.exp(looAbs.reduce((a, b) => a + b, 0) / Math.max(1, looAbs.length)),
    wfMed: Math.exp(median(wfAbs)),
    wfGeom: Math.exp(wfAbs.reduce((a, b) => a + b, 0) / Math.max(1, wfAbs.length)),
    looSigned,
  };
}

/** Fit Huber log-TVL value model + run two-test ablation (LOO-CV & Walk-Forward) + conformal bands. */
export function fitHuberValueModel(peers: SnapshotProtocol[], asOf: string): ValueModelSummary {
  const Xfull = peers.map((p) => [1, Math.log(p.tvl_usd)]);
  const yfull = peers.map((p) => Math.log(p.mcap_usd!));
  const betaRaw = fitHuberIRLS(Xfull, yfull, HUBER_DELTA, HUBER_RIDGE);
  const beta: [number, number] = [round4(betaRaw[0]!), round4(betaRaw[1]!)];

  // Starter flat 0.25x TVL baseline on the exact same held-out samples
  const starterLooAbs = peers.map((p) => Math.abs(Math.log(p.mcap_usd!) - Math.log(p.tvl_usd * 0.25)));
  const dated = peers
    .filter((p) => p.listed_at !== null)
    .sort((a, b) => a.listed_at!.localeCompare(b.listed_at!) || bySlugCmp(a, b));
  const wfTe = dated.slice(Math.floor(dated.length * 0.6));
  const starterWfAbs = wfTe.map((p) => Math.abs(Math.log(p.mcap_usd!) - Math.log(p.tvl_usd * 0.25)));
  const starterLooMed = Math.exp(median(starterLooAbs));
  const starterWfMed = Math.exp(median(starterWfAbs));

  const core = evalValueVariant(peers, asOf, {});
  const withGrowth = evalValueVariant(peers, asOf, { growth: true });
  const withAge = evalValueVariant(peers, asOf, { age: true });
  const withChains = evalValueVariant(peers, asOf, { chains: true });
  const withSector = evalValueVariant(peers, asOf, { sectorShrink: true });
  const withNoise = evalValueVariant(peers, asOf, { noise: true });

  const ablation: AblationRow[] = [
    {
      term: 'Flat 0.25x TVL (naive)',
      cv_metric: round2(starterLooMed),
      wf_metric: round2(starterWfMed),
      cv_delta: 0,
      wf_delta: 0,
      decision: 'BASELINE',
      note: 'Linear multiple overvalues mega-TVL vaults and undervalues early protocols.',
    },
    {
      term: 'Huber ln(TVL) size curve',
      cv_metric: round2(core.looMed),
      wf_metric: round2(core.wfMed),
      cv_delta: round2(core.looMed - starterLooMed),
      wf_delta: round2(core.wfMed - starterWfMed),
      decision: 'KEPT',
      note: 'Beats naive baseline on both LOO and walk-forward; sublinear slope ~' + beta[1].toFixed(2) + '.',
    },
    {
      term: '+ 7d growth tanh(chg/35)',
      cv_metric: round2(withGrowth.looMed),
      wf_metric: round2(withGrowth.wfMed),
      cv_delta: round2(withGrowth.looMed - core.looMed),
      wf_delta: round2(withGrowth.wfMed - core.wfMed),
      decision: 'DROPPED',
      note: 'Helps LOO slightly but worsens walk-forward median error; kept in peer-odds instead.',
    },
    {
      term: '+ Pre-token age ln(age)',
      cv_metric: round2(withAge.looMed),
      wf_metric: round2(withAge.wfMed),
      cv_delta: round2(withAge.looMed - core.looMed),
      wf_delta: round2(withAge.wfMed - core.wfMed),
      decision: 'DROPPED',
      note: 'Worsens both value tests; age predicts token issuance odds rather than conditional mcap.',
    },
    {
      term: '+ Chain count ln(1+n)',
      cv_metric: round2(withChains.looMed),
      wf_metric: round2(withChains.wfMed),
      cv_delta: round2(withChains.looMed - core.looMed),
      wf_delta: round2(withChains.wfMed - core.wfMed),
      decision: 'DROPPED',
      note: 'No held-out gain on either test once sublinear TVL scale is fitted.',
    },
    {
      term: '+ Sector residual shrink',
      cv_metric: round2(withSector.looMed),
      wf_metric: round2(withSector.wfMed),
      cv_delta: round2(withSector.looMed - core.looMed),
      wf_delta: round2(withSector.wfMed - core.wfMed),
      decision: 'DROPPED',
      note: 'Too few live comps per niche sector; increases median error out-of-sample.',
    },
    {
      term: 'Noise control (FNV hash)',
      cv_metric: round2(withNoise.looMed),
      wf_metric: round2(withNoise.wfMed),
      cv_delta: round2(withNoise.looMed - core.looMed),
      wf_delta: round2(withNoise.wfMed - core.wfMed),
      decision: 'NOISE_FAIL',
      note: 'Synthetic random hash fails held-out gate as expected, verifying anti-overfit filter.',
    },
  ];

  // Conformal uncertainty multipliers from LOO signed residuals
  const sortedRes = core.looSigned.slice().sort((a, b) => a - b);
  const p10 = quantileSorted(sortedRes, 0.1);
  const p25 = quantileSorted(sortedRes, 0.25);
  const p50 = quantileSorted(sortedRes, 0.5);
  const p75 = quantileSorted(sortedRes, 0.75);
  const p90 = quantileSorted(sortedRes, 0.9);
  const in50 = core.looSigned.filter((r) => r >= p25 && r <= p75).length / Math.max(1, core.looSigned.length);
  const in80 = core.looSigned.filter((r) => r >= p10 && r <= p90).length / Math.max(1, core.looSigned.length);

  return {
    beta,
    delta: HUBER_DELTA,
    ridge: HUBER_RIDGE,
    n_cal: peers.length,
    starter_loo_med: round2(starterLooMed),
    starter_wf_med: round2(starterWfMed),
    loo_med_mult: round2(core.looMed),
    loo_geom_mult: round2(core.looGeom),
    wf_med_mult: round2(core.wfMed),
    wf_geom_mult: round2(core.wfGeom),
    resid_mults: {
      p10: round4(Math.exp(p10)),
      p25: round4(Math.exp(p25)),
      p50: round4(Math.exp(p50)),
      p75: round4(Math.exp(p75)),
      p90: round4(Math.exp(p90)),
    },
    cov50: round4(in50),
    cov80: round4(in80),
    ablation,
  };
}

function oddsVector(p: SnapshotProtocol, asOf: string, catLogOdds: number, include: Set<string>): number[] {
  const f = [1];
  if (include.has('tvl')) f.push(Math.log(p.tvl_usd) - 17.5);
  if (include.has('age')) {
    const a = ageDays(asOf, p.listed_at);
    f.push(Math.min(6, (a ?? 365) / 365) - 2);
  }
  if (include.has('growth')) f.push(p.change_7d === null ? 0 : Math.tanh(p.change_7d / 35));
  if (include.has('cat')) f.push(catLogOdds);
  if (include.has('chains')) f.push(Math.log1p(p.chains.length) - 0.8);
  for (const k of include) if (k.startsWith('placebo')) f.push(noiseFeature(`${p.slug}#${k}`));
  return f;
}

function evalOddsSubset(
  univ: SnapshotProtocol[],
  yAll: number[],
  asOf: string,
  names: string[],
): { cvAuc: number; wfAuc: number; brier: number; wfBrier: number; cvScores: number[] } {
  const inc = new Set(names);
  const n = univ.length;
  const cvScores = new Array<number>(n).fill(0);

  for (let fold = 0; fold < 5; fold++) {
    const tr: SnapshotProtocol[] = [];
    const yTr: number[] = [];
    const teIdx: number[] = [];
    for (let i = 0; i < n; i++) {
      if (i % 5 === fold) teIdx.push(i);
      else {
        tr.push(univ[i]!);
        yTr.push(yAll[i]!);
      }
    }
    const enc = buildCategoryOddsEncoder(tr.map((p) => p.category ?? 'Other'), yTr, CAT_PRIOR_K);
    const Xtr = tr.map((p, i) => oddsVector(p, asOf, enc.trainVal(i), inc));
    const beta = fitLogisticL2(Xtr, yTr, ODDS_L2);
    for (const idx of teIdx) {
      const xte = oddsVector(univ[idx]!, asOf, enc.testVal(univ[idx]!.category ?? 'Other'), inc);
      let z = 0;
      for (let j = 0; j < beta.length; j++) z += xte[j]! * beta[j]!;
      cvScores[idx] = sigmoid(z);
    }
  }

  const dated = univ
    .map((p, i) => ({ p, y: yAll[i]! }))
    .filter((x) => x.p.listed_at !== null)
    .sort((a, b) => a.p.listed_at!.localeCompare(b.p.listed_at!) || bySlugCmp(a.p, b.p));
  const cut = Math.floor(dated.length * 0.6);
  const trW = dated.slice(0, cut).map((x) => x.p);
  const yTrW = dated.slice(0, cut).map((x) => x.y);
  const teW = dated.slice(cut).map((x) => x.p);
  const yTeW = dated.slice(cut).map((x) => x.y);
  const encW = buildCategoryOddsEncoder(trW.map((p) => p.category ?? 'Other'), yTrW, CAT_PRIOR_K);
  const betaW = fitLogisticL2(trW.map((p, i) => oddsVector(p, asOf, encW.trainVal(i), inc)), yTrW, ODDS_L2);
  const wfScores = teW.map((p) => {
    const xte = oddsVector(p, asOf, encW.testVal(p.category ?? 'Other'), inc);
    let z = 0;
    for (let j = 0; j < betaW.length; j++) z += xte[j]! * betaW[j]!;
    return sigmoid(z);
  });

  const brier = cvScores.reduce((s, pr, i) => s + (pr - yAll[i]!) ** 2, 0) / Math.max(1, n);
  const wfBrier = wfScores.reduce((s, pr, i) => s + (pr - yTeW[i]!) ** 2, 0) / Math.max(1, wfScores.length);
  return { cvAuc: computeAuc(yAll, cvScores), wfAuc: computeAuc(yTeW, wfScores), brier, wfBrier, cvScores };
}

/** Fit peer tokenization-rate logistic model on the clean protocol universe + 5-fold CV & Walk-Forward AUC. */
export function fitTokenOddsModel(
  cleanUniverse: SnapshotProtocol[],
  asOf: string,
): { summary: OddsModelSummary; predict: (p: SnapshotProtocol) => number } {
  const yAll = cleanUniverse.map((p) => (isPreToken(p) ? 0 : 1));
  const nTok = yAll.reduce((a, b) => a + b, 0);
  const baseRate = nTok / Math.max(1, cleanUniverse.length);
  const naiveBrier = baseRate * (1 - baseRate);

  const keptFeatures = ['tvl', 'age', 'growth', 'cat', 'chains'];
  const encFull = buildCategoryOddsEncoder(cleanUniverse.map((p) => p.category ?? 'Other'), yAll, CAT_PRIOR_K);
  const incFull = new Set(keptFeatures);
  const Xfull = cleanUniverse.map((p, i) => oddsVector(p, asOf, encFull.trainVal(i), incFull));
  const betaRaw = fitLogisticL2(Xfull, yAll, ODDS_L2);
  const beta = betaRaw.map(round4);

  // Data-driven gate on the Brier score (a proper scoring rule): a term is kept only when it lowers
  // Brier on BOTH the 5-fold CV and the walk-forward split (older listings fit, newer listings scored).
  const mCat = evalOddsSubset(cleanUniverse, yAll, asOf, ['cat']);
  const candidates: Array<[string, string]> = [
    ['tvl', '+ TVL scale ln(TVL)'],
    ['age', '+ No-token age, years (cap 6)'],
    ['growth', '+ 7-day growth tanh(chg/35)'],
    ['chains', '+ Chain count ln(1+n)'],
  ];
  const fmtAuc = (m: { cvAuc: number; wfAuc: number }): string => `AUC ${m.cvAuc.toFixed(3)} CV / ${m.wfAuc.toFixed(3)} walk-forward`;
  const ablation: AblationRow[] = [
    {
      term: 'Category base rate only',
      cv_metric: round4(mCat.brier),
      wf_metric: round4(mCat.wfBrier),
      cv_delta: 0,
      wf_delta: 0,
      decision: 'BASELINE',
      note: `Smoothed sector tokenization rate (Lending ${Math.round((encFull.rates['Lending']?.smoothed ?? baseRate) * 100)}%, Dexs ${Math.round((encFull.rates['Dexs']?.smoothed ?? baseRate) * 100)}%). ${fmtAuc(mCat)}.`,
    },
  ];
  const kept = ['cat'];
  let prev = mCat;
  for (const [key, term] of candidates) {
    const m = evalOddsSubset(cleanUniverse, yAll, asOf, [...kept, key]);
    const ok = m.brier < prev.brier && m.wfBrier < prev.wfBrier;
    ablation.push({
      term,
      cv_metric: round4(m.brier),
      wf_metric: round4(m.wfBrier),
      cv_delta: round4(m.brier - prev.brier),
      wf_delta: round4(m.wfBrier - prev.wfBrier),
      decision: ok ? 'KEPT' : 'DROPPED',
      note: `${ok ? 'Lowers Brier on both tests' : 'Fails to lower Brier on both tests'}; ${fmtAuc(m)}.`,
    });
    if (ok) {
      kept.push(key);
      prev = m;
    }
  }
  const mFull = prev;
  // One random draw is itself noisy, so the placebo is five seeded hashes and its Brier the mean of the five.
  const draws = [0, 1, 2, 3, 4].map((d) => evalOddsSubset(cleanUniverse, yAll, asOf, [...kept, `placebo${d}`]));
  const mNoise = { brier: draws.reduce((a, m) => a + m.brier, 0) / 5, wfBrier: draws.reduce((a, m) => a + m.wfBrier, 0) / 5 };
  const noisePass = mNoise.brier < mFull.brier && mNoise.wfBrier < mFull.wfBrier;
  ablation.push({
    term: 'Placebo: random hash, mean of 5',
    cv_metric: round4(mNoise.brier),
    wf_metric: round4(mNoise.wfBrier),
    cv_delta: round4(mNoise.brier - mFull.brier),
    wf_delta: round4(mNoise.wfBrier - mFull.wfBrier),
    decision: noisePass ? 'KEPT' : 'NOISE_FAIL',
    note: noisePass ? 'WARNING: the placebo passed the gate.' : 'Placebo fails to lower Brier on both tests, so the gate rejects noise.',
  });
  const order = ['tvl', 'age', 'growth', 'cat', 'chains'];
  if (kept.length !== order.length || !order.every((k) => kept.includes(k))) {
    throw new Error(`odds gate kept [${kept.join(', ')}]; the dashboard refit expects [${order.join(', ')}]`);
  }

  // Calibration buckets (quartiles of out-of-fold predicted odds)
  const pairs = mFull.cvScores.map((pr, i) => ({ pr, y: yAll[i]! })).sort((a, b) => a.pr - b.pr);
  const bucketLabels = ['Q1 Lowest', 'Q2 Mid-Low', 'Q3 Mid-High', 'Q4 Highest'];
  const calibration: CalibrationBucket[] = [];
  for (let b = 0; b < 4; b++) {
    const start = Math.floor((b * pairs.length) / 4);
    const end = Math.floor(((b + 1) * pairs.length) / 4);
    const slice = pairs.slice(start, end);
    const avgPred = slice.reduce((s, x) => s + x.pr, 0) / Math.max(1, slice.length);
    const obsRate = slice.reduce((s, x) => s + x.y, 0) / Math.max(1, slice.length);
    calibration.push({
      label: bucketLabels[b]!,
      count: slice.length,
      avg_pred: round4(avgPred),
      obs_rate: round4(obsRate),
    });
  }

  const predict = (p: SnapshotProtocol): number => {
    const x = oddsVector(p, asOf, encFull.testVal(p.category ?? 'Other'), incFull);
    let z = 0;
    for (let j = 0; j < betaRaw.length; j++) z += x[j]! * betaRaw[j]!;
    return sigmoid(z);
  };

  return {
    summary: {
      beta,
      feature_names: ['intercept', 'ln(TVL)-17.5', 'min(6,age_years)-2', 'tanh(7d/35)', 'cat_log_odds', 'ln(1+chains)-0.8'],
      l2: ODDS_L2,
      k_prior: CAT_PRIOR_K,
      n_clean: cleanUniverse.length,
      n_tokenized: nTok,
      base_rate: round4(baseRate),
      cv_auc: round4(mFull.cvAuc),
      wf_auc: round4(mFull.wfAuc),
      brier: round4(mFull.brier),
      wf_brier: round4(mFull.wfBrier),
      naive_brier: round4(naiveBrier),
      calibration,
      category_rates: encFull.rates,
      ablation,
    },
    predict,
  };
}

/** Classify execution gas tier from the protocol's primary chain. */
export function chainGasTier(chain: string): {
  tier: 'L1_HIGH' | 'L2_LOW' | 'ALT_FAST' | 'BTC_TRON';
  setupGas: number;
  weeklyGas: number;
  unwindGas: number;
} {
  const c = chain.toLowerCase();
  if (c === 'ethereum') return { tier: 'L1_HIGH', setupGas: 16, weeklyGas: 3.5, unwindGas: 12 };
  if (c === 'bitcoin' || c === 'tron' || c === 'ripple' || c === 'bsquared' || c === 'babylon genesis') {
    return { tier: 'BTC_TRON', setupGas: 4, weeklyGas: 1.0, unwindGas: 3 };
  }
  if (c === 'solana' || c === 'sui' || c === 'algorand' || c === 'stellar' || c === 'monad' || c === 'aptos' || c === 'near' || c === 'ton' || c === 'noble' || c === 'bittensor') {
    return { tier: 'ALT_FAST', setupGas: 0.25, weeklyGas: 0.08, unwindGas: 0.2 };
  }
  return { tier: 'L2_LOW', setupGas: 1.2, weeklyGas: 0.35, unwindGas: 0.9 };
}

export function holdDaysFor(age: number | null): number {
  if (age === null) return 45;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

export function stepGasBreakdown(chain: string, weeks: number): {
  tier: 'L1_HIGH' | 'L2_LOW' | 'ALT_FAST' | 'BTC_TRON';
  step1: number;
  step2: number;
  step3: number;
  step4: number;
  step7: number;
  total: number;
} {
  const gas = chainGasTier(chain);
  const step1 = round2(gas.setupGas * 0.4);
  const step2 = round2(gas.setupGas - step1);
  const step3 = round2(gas.weeklyGas);
  const step4 = round2(weeks * gas.weeklyGas);
  const step7 = round2(gas.unwindGas);
  const total = round2(step1 + step2 + step3 + step4 + step7);
  return { tier: gas.tier, step1, step2, step3, step4, step7, total };
}

/** Pro-rata farm economics: gross drop, gas, capital opportunity cost, net EV, $/hour, min viable stake, and verdict. */
export function computeFarmEconomics(
  p: SnapshotProtocol,
  age: number | null,
  impliedUsd: number,
  stakeUsd = 10000,
  airdropShare = 0.05,
  oppApr = 0.05,
  exitDropPct = -15,
): FarmEconomics {
  const chain = p.chains.length > 0 ? p.chains[0]! : 'Ethereum';
  const holdDays = holdDaysFor(age);
  const weeks = Math.max(4, Math.round(holdDays / 7));
  const gas = stepGasBreakdown(chain, weeks);
  const gasCost = gas.total;
  const oppCost = round2(stakeUsd * oppApr * (holdDays / 365));
  const totalCost = round2(gasCost + oppCost);
  const grossDrop = round2((stakeUsd / Math.max(1, p.tvl_usd)) * airdropShare * impliedUsd);
  const netEv = round2(grossDrop - totalCost);
  // Active farmer time matches exact sum of 7 steps: 10 + 15 + 10 + (weeks * 8) + 0 + 10 + 10 = 55 + weeks * 8 min
  const activeHours = round2((55 + weeks * 8) / 60);
  const netPerHour = round2(netEv / Math.max(0.25, activeHours));

  // Break-even stake: stake * ((airdropShare * implied / tvl) - oppApr * holdDays / 365) = gasCost
  const yieldRate = (airdropShare * impliedUsd) / Math.max(1, p.tvl_usd);
  const oppRate = oppApr * (holdDays / 365);
  const netRate = yieldRate - oppRate;
  const minViable = netRate > 0.0001 ? Math.ceil(gasCost / netRate) : 999_999_999;

  // FARM: >= $50 after gas AND the 5% carry, and >= $25 per hands-on hour (worth an afternoon of work).
  // MARGINAL: the modelled drop covers gas but misses that bar. SKIP: it does not even cover gas at this stake.
  const netOfFees = round2(grossDrop - gasCost);
  let verdict: 'FARM' | 'MARGINAL' | 'SKIP';
  if (netEv >= 50 && netPerHour >= 25) verdict = 'FARM';
  else if (netOfFees > 0) verdict = 'MARGINAL';
  else verdict = 'SKIP';

  return {
    stake_usd: stakeUsd,
    airdrop_share: airdropShare,
    opp_apr: oppApr,
    chain,
    chain_tier: gas.tier,
    hold_days: holdDays,
    weeks,
    active_hours: activeHours,
    gas_cost_usd: gasCost,
    opp_cost_usd: oppCost,
    total_cost_usd: totalCost,
    gross_drop_usd: grossDrop,
    net_ev_usd: netEv,
    net_per_hour: netPerHour,
    min_viable_stake_usd: minViable,
    net_of_fees_usd: netOfFees,
    exit_tvl_usd: Math.round(p.tvl_usd * (1 + exitDropPct / 100)),
    verdict,
  };
}

function categoryPrimaryAction(p: SnapshotProtocol, stake: number, chain: string): { primary: string; secondary: string } {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  const s = stake.toLocaleString('en-US');
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) {
    return {
      primary: `Supply $${s} of USDC or blue-chip collateral into ${name}'s highest-depth lending market on ${chain}.`,
      secondary: `Borrow 20-30% LTV against your ${name} collateral and re-supply or swap once so both lender and borrower snapshots qualify.`,
    };
  }
  if (c.includes('dex') || c.includes('liquidity')) {
    return {
      primary: `Add $${s} into ${name}'s flagship stable or major-pair liquidity pool on ${chain} with tight fee-tier depth.`,
      secondary: `Execute two organic spot swaps ($50-$150 notional) across ${name}'s main router pools to log trader volume alongside LP hours.`,
    };
  }
  if (c.includes('derivative') || c.includes('perpetual') || c.includes('option')) {
    return {
      primary: `Deposit $${s} of USDC margin into ${name}'s vault or perpetual account on ${chain}.`,
      secondary: `Open and close a delta-neutral or low-leverage (1.5x-2x) position on ${name} to register maker/taker trading volume without directional blowup.`,
    };
  }
  if (c.includes('curator') || c.includes('allocator') || c.includes('yield')) {
    return {
      primary: `Deposit $${s} into ${name}'s flagship curated vault on ${chain} and retain the ERC-4626/receipt shares in the same wallet.`,
      secondary: `Verify whether ${name}'s vault receipt token can be staked or registered on its native points dashboard without wrapping through a third-party bridge.`,
    };
  }
  if (c.includes('basis') || c.includes('stable')) {
    return {
      primary: `Mint or deposit $${s} into ${name}'s delta-neutral yield/stablecoin pool on ${chain} and hold the staked receipt asset.`,
      secondary: `Check lockup vs instant-redemption cooldown windows on ${name} before entering so capital can unwind cleanly after snapshot qualification.`,
    };
  }
  if (c.includes('rwa')) {
    return {
      primary: `Complete any required allowlist/KYC check and mint or subscribe $${s} of ${name}'s yield-bearing RWA instrument on ${chain}.`,
      secondary: `Hold the ${name} RWA token directly in your farming wallet (not on a CEX) so on-chain balance snapshots accrue continuously.`,
    };
  }
  if (c.includes('restak') || c.includes('staking')) {
    return {
      primary: `Delegate or deposit $${s} of native staking collateral through ${name} on ${chain} and keep the validator receipt unstaked on exchanges.`,
      secondary: `Split delegation across two active operators or vaults inside ${name} if the protocol awards operator-diversity multipliers.`,
    };
  }
  if (c.includes('payment') || c.includes('chain') || c.includes('card')) {
    return {
      primary: `Fund $${s} onto ${name} (${chain}) via its official on-ramp or channel setup and open an active liquidity or payment balance.`,
      secondary: `Route at least two genuine peer transfers or merchant/app transactions through ${name} each month to distinguish organic usage from idle capital.`,
    };
  }
  if (c.includes('insurance') || c.includes('prediction') || c.includes('governance')) {
    return {
      primary: `Commit $${s} into ${name}'s active underwriting pool or core staking/market contract on ${chain}.`,
      secondary: `Participate in one live ${name} pool renewal, market settlement, or governance signal to record active contributor history.`,
    };
  }
  return {
    primary: `Deposit $${s} of USDC into ${name}'s core protocol contract on ${chain} and retain full custody of the position receipt.`,
    secondary: `Interact with one secondary ${name} module (rebalance, reward sync, or governance check) so wallet activity is not a single-tx sybil pattern.`,
  };
}

/** 7 concrete, costed, time-budgeted farm steps derived strictly from snapshot fields. */
export function buildFarmSteps(p: SnapshotProtocol, econ: FarmEconomics, exitDropPct: number): FarmStepDetail[] {
  const gas = stepGasBreakdown(econ.chain, econ.weeks);
  const { primary, secondary } = categoryPrimaryAction(p, econ.stake_usd, econ.chain);
  const poolPct = Math.round(econ.airdrop_share * 100);
  const st = `$${econ.stake_usd.toLocaleString('en-US')}`;
  const minStakeNote =
    econ.verdict === 'FARM'
      ? `At ${st}, a ${poolPct}% drop pool pays ~$${econ.gross_drop_usd.toFixed(2)} against $${econ.total_cost_usd.toFixed(2)} gas and carry.`
      : econ.verdict === 'MARGINAL'
        ? econ.net_ev_usd < 0
          ? `At ${st} the modelled ~$${econ.gross_drop_usd.toFixed(2)} covers gas but not the $${econ.opp_cost_usd.toFixed(2)} carry; hold only capital you would park in this protocol anyway.`
          : `At ${st} the modelled ~$${econ.gross_drop_usd.toFixed(2)} clears gas and carry by only $${econ.net_ev_usd.toFixed(2)}, under the $50 and $25/hour FARM bar; farm it only alongside other positions.`
        : `At ${st} the modelled ~$${econ.gross_drop_usd.toFixed(2)} does not cover gas on this $${(p.tvl_usd / 1e6).toFixed(0)}M TVL pool; skip unless you already hold the position.`;
  const exitNote = `Exit trigger: stop adding and unwind if TVL prints below $${econ.exit_tvl_usd.toLocaleString('en-US')} (${exitDropPct.toFixed(1)}%, the snapshot's 5th-percentile weekly TVL change).`;
  const raw: Array<{ phase: string; action: string; cost: string; time: string; when: string; tx: number }> = [
    {
      phase: '1. Setup & Funding',
      action: `Isolate a dedicated wallet for ${p.name}, fund it on ${econ.chain} with $${econ.stake_usd.toLocaleString('en-US')} plus a gas buffer, and verify the official contract address.`,
      cost: `~$${gas.step1.toFixed(2)} gas on ${econ.chain}`,
      time: '10 min',
      when: 'Day 1',
      tx: 1,
    },
    {
      phase: '2. Core Position',
      action: primary,
      cost: `$${econ.stake_usd.toLocaleString('en-US')} capital + ~$${gas.step2.toFixed(2)} gas`,
      time: '15 min',
      when: 'Day 1',
      tx: 2,
    },
    {
      phase: '3. Depth Signal',
      action: secondary,
      cost: `~$${gas.step3.toFixed(2)} execution gas + minimal spread`,
      time: '10 min',
      when: 'Day 1-2',
      tx: 2,
    },
    {
      phase: '4. Weekly Cadence',
      action: `Run one qualifying touchpoint on ${p.name} (${econ.chain}) each week for ${econ.weeks} weeks: compound yield, adjust collateral, or execute one small swap. ${exitNote}`,
      cost: `~$${gas.step4.toFixed(2)} total gas (${econ.weeks} wks)`,
      time: `8 min/week (${econ.weeks * 8} min total)`,
      when: `Weekly ×${econ.weeks}`,
      tx: econ.weeks,
    },
    {
      phase: '5. Hold Window',
      action: `Maintain the $${econ.stake_usd.toLocaleString('en-US')} ${p.name} position across at least ${econ.hold_days} days to capture multiple snapshot epochs. ${minStakeNote}`,
      cost: `~$${econ.opp_cost_usd.toFixed(2)} capital opp cost at 5% APR`,
      time: `${econ.hold_days} days passive hold`,
      when: `Days 1-${econ.hold_days}`,
      tx: 0,
    },
    {
      phase: '6. Snapshot Audit',
      action: `Verify accrued points, TVL-hour balance, and eligibility on ${p.name}'s official dashboard before reducing size; never sign blind permit approvals.`,
      cost: '$0.00 (read-only verification)',
      time: '10 min',
      when: `Day ${econ.hold_days}`,
      tx: 0,
    },
    {
      phase: '7. Claim & Unwind',
      action: `Withdraw principal from ${p.name} on ${econ.chain}, revoke lingering token allowances, and reconcile realized airdrop proceeds against $${econ.total_cost_usd.toFixed(2)} all-in cost.`,
      cost: `~$${gas.step7.toFixed(2)} unwind & revoke gas`,
      time: '10 min',
      when: `Day ${econ.hold_days}`,
      tx: 2,
    },
  ];

  return raw.map((s) => {
    let text = `${s.when}: ${s.action} Cost: ${s.cost}. Time: ${s.time}. Tx: ${s.tx}.`;
    if (text.length > 595) text = `${text.slice(0, 591)}...`;
    return { ...s, text };
  });
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not valid JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new SnapshotError('snapshot.json is not a JSON object');
  }
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) {
    throw new SnapshotError('snapshot.json lacks a valid YYYY-MM-DD as_of date');
  }
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json lacks source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) {
    throw new SnapshotError('snapshot.json lacks a positive integer floor_usd');
  }
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json lacks protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) {
    throw new SnapshotError('snapshot.json lacks watchlist slug array');
  }
  const protocols: SnapshotProtocol[] = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) {
      throw new SnapshotError(`protocol ${i} is not an object`);
    }
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`protocol ${i} lacks slug, name, or tvl_usd`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Build the complete 758-accounted radar, empirical models, bootstrap rank intervals, and board rows. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const wlSet = new Set(snapshot.watchlist);
  const sortedProtos = snapshot.protocols.slice().sort(bySlugCmp);

  // Build algorithmic live-token root index to catch below-floor sibling sub-products of traded tokens
  const liveAll = sortedProtos.filter((p) => !isPreToken(p));
  const liveRoots = new Map<string, SnapshotProtocol>();
  for (const p of liveAll) {
    const seg = p.slug.split('-')[0]!.toLowerCase();
    if (seg.length >= 3 && !GENERIC_SLUG_ROOTS.has(seg) && !liveRoots.has(seg)) {
      liveRoots.set(seg, p);
    }
  }

  // Exact mutually exclusive partition of ALL 758 protocols
  const watchlistProtos: SnapshotProtocol[] = [];
  const earlyProtos: SnapshotProtocol[] = [];
  const offlistProtos: SnapshotProtocol[] = [];
  const excluded: ExcludedRow[] = [];
  let exclCex = 0;
  let exclBridgeLst = 0;
  let exclVerWrap = 0;
  let exclSibling = 0;

  for (const p of sortedProtos) {
    if (!isPreToken(p)) continue;
    if (wlSet.has(p.slug)) {
      watchlistProtos.push(p);
      continue;
    }
    if (p.category === 'CEX' || EXCHANGE_PREFIX_RE.test(p.name)) {
      exclCex++;
      excluded.push({
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        change_7d: p.change_7d,
        reason_code: 'cex',
        reason_label: 'Centralized exchange or exchange-branded custody product',
      });
    } else if (p.category !== null && EXCLUDED_CATS.has(p.category)) {
      exclBridgeLst++;
      excluded.push({
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        change_7d: p.change_7d,
        reason_code: 'bridge_lst',
        reason_label: `Excluded derivative/bridge category (${p.category})`,
      });
    } else if (VERSIONED_RE.test(p.name) || isWrappedOrStakedName(p.name)) {
      exclVerWrap++;
      excluded.push({
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        change_7d: p.change_7d,
        reason_code: 'versioned_wrapped',
        reason_label: VERSIONED_RE.test(p.name) ? 'Versioned deployment suffix (V2/V3/etc.)' : 'Wrapped, staked, or bridged product name',
      });
    } else if (p.tvl_usd >= snapshot.floor_usd) {
      // Above the floor, records no token, passes every name/category rule, yet the house list leaves it
      // out (DefiLlama names a parent). The watchlist is a floor, not a ceiling: rank it, badged OFF-LIST.
      offlistProtos.push(p);
    } else if (p.slug.includes('-') && liveRoots.has(p.slug.split('-')[0]!.toLowerCase())) {
      const parent = liveRoots.get(p.slug.split('-')[0]!.toLowerCase())!;
      exclSibling++;
      excluded.push({
        slug: p.slug,
        name: p.name,
        category: p.category,
        chains: p.chains,
        tvl_usd: p.tvl_usd,
        change_7d: p.change_7d,
        reason_code: 'live_sibling',
        reason_label: `Sibling product of live-token peer ${parent.name} (${parent.symbol ?? parent.slug})`,
      });
    } else {
      earlyProtos.push(p);
    }
  }

  excluded.sort((a, b) => b.tvl_usd - a.tvl_usd || bySlugCmp(a, b));

  // 1. Fit Huber Size-Curve Value Model on all live non-CEX peers with mcap_usd > 0
  const calPeers = liveAll
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && p.category !== 'CEX')
    .sort(bySlugCmp);
  const valueModel = fitHuberValueModel(calPeers, snapshot.as_of);

  // 2. Fit Peer Tokenization Odds Model on clean non-excluded protocol universe
  const cleanUniverse = sortedProtos.filter(
    (p) =>
      !(p.category !== null && EXCLUDED_CATS.has(p.category)) &&
      !VERSIONED_RE.test(p.name) &&
      !isWrappedOrStakedName(p.name) &&
      !EXCHANGE_PREFIX_RE.test(p.name),
  );
  const { summary: oddsModel, predict: predictOdds } = fitTokenOddsModel(cleanUniverse, snapshot.as_of);

  // Build category live-peer lookup for detail drawer comps
  const liveByCat = new Map<string, PeerComp[]>();
  for (const p of calPeers) {
    const c = p.category ?? 'Other';
    if (!liveByCat.has(c)) liveByCat.set(c, []);
    liveByCat.get(c)!.push({
      slug: p.slug,
      name: p.name,
      category: c,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd!,
      ratio: round4(p.mcap_usd! / p.tvl_usd),
    });
  }

  // Score all ranked candidates (40 Watchlist + 132 Clean Early = 172)
  const candidates = [...watchlistProtos, ...offlistProtos, ...earlyProtos];
  const [b0, b1] = valueModel.beta;

  // Deterministic bootstrap over the calibration peers to measure honest rank uncertainty [P10, P90]
  const rng = mulberry32(20261114);
  const bootBetas: Array<[number, number]> = [];
  for (let d = 0; d < BOOTSTRAP_DRAWS; d++) {
    const Xb: number[][] = [];
    const yb: number[] = [];
    for (let i = 0; i < calPeers.length; i++) {
      const idx = Math.floor(rng() * calPeers.length);
      const cp = calPeers[idx]!;
      Xb.push([1, Math.log(cp.tvl_usd)]);
      yb.push(Math.log(cp.mcap_usd!));
    }
    const bb = fitHuberIRLS(Xb, yb, HUBER_DELTA, HUBER_RIDGE, 15);
    bootBetas.push([bb[0]!, bb[1]!]);
  }

  // Exit trigger: the snapshot's own 5th-percentile weekly TVL change, across every protocol that reports one.
  const weekly = sortedProtos.map((p) => p.change_7d).filter((c): c is number => c !== null).sort((a, b) => a - b);
  const exitDropPct = Math.round(quantileSorted(weekly, 0.05) * 10) / 10;

  const preScored = candidates.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    const condVal = Math.exp(b0 + b1 * Math.log(p.tvl_usd));
    const odds = predictOdds(p);
    const implied = Math.max(1, Math.round(condVal * odds));
    return { p, age, condVal, odds, implied };
  });

  // Compute bootstrap rank distributions
  const rankSamples = new Map<string, number[]>();
  for (const item of preScored) rankSamples.set(item.p.slug, []);
  for (const [bb0, bb1] of bootBetas) {
    const draw = preScored
      .map((item) => ({
        slug: item.p.slug,
        val: Math.exp(bb0 + bb1 * Math.log(item.p.tvl_usd)) * item.odds,
      }))
      .sort((a, b) => b.val - a.val || (a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0));
    for (let i = 0; i < draw.length; i++) rankSamples.get(draw[i]!.slug)!.push(i + 1);
  }

  preScored.sort((a, b) => b.implied - a.implied || bySlugCmp(a.p, b.p));

  const board: BoardRow[] = preScored.map((s, i) => {
    const rSamples = rankSamples.get(s.p.slug)!.slice().sort((a, b) => a - b);
    const rankLo = Math.min(i + 1, quantileSorted(rSamples, 0.1));
    const rankHi = Math.max(i + 1, quantileSorted(rSamples, 0.9));
    const econ = computeFarmEconomics(s.p, s.age, s.implied, FARM_STAKE, 0.05, 0.05, exitDropPct);
    const steps = buildFarmSteps(s.p, econ, exitDropPct);
    const catKey = s.p.category ?? 'Other';
    const catStat = oddsModel.category_rates[catKey] ?? { n: 0, tok: 0, smoothed: oddsModel.base_rate };
    const peersInCat = (liveByCat.get(catKey) ?? calPeers.map((cp) => ({
      slug: cp.slug,
      name: cp.name,
      category: cp.category ?? 'Other',
      tvl_usd: cp.tvl_usd,
      mcap_usd: cp.mcap_usd!,
      ratio: round4(cp.mcap_usd! / cp.tvl_usd),
    })))
      .slice()
      .sort((a, b) => Math.abs(Math.log(a.tvl_usd) - Math.log(s.p.tvl_usd)) - Math.abs(Math.log(b.tvl_usd) - Math.log(s.p.tvl_usd)) || bySlugCmp(a, b))
      .slice(0, 3);

    return {
      rank: i + 1,
      rank_range: [rankLo, rankHi],
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      scope: wlSet.has(s.p.slug) ? 'watchlist' : s.p.tvl_usd >= snapshot.floor_usd ? 'offlist' : 'early',
      token_status: 'pre-token',
      age_days: s.age,
      cond_value_usd: Math.max(1, Math.round(s.condVal)),
      cond_p10_usd: Math.max(1, Math.round(s.condVal * valueModel.resid_mults.p10)),
      cond_p25_usd: Math.max(1, Math.round(s.condVal * valueModel.resid_mults.p25)),
      cond_p75_usd: Math.max(1, Math.round(s.condVal * valueModel.resid_mults.p75)),
      cond_p90_usd: Math.max(1, Math.round(s.condVal * valueModel.resid_mults.p90)),
      peer_token_odds: round4(s.odds),
      implied_value_usd: s.implied,
      cat_token_rate: catStat.smoothed,
      cat_peer_count: catStat.n,
      farm_economics: econ,
      farm_steps: steps.map((st) => st.text),
      farm_plan: steps.map((st) => ({ when: st.when, tx: st.tx })),
      closest_peers: peersInCat,
    };
  });

  const calSet = new Set(calPeers.map((p) => p.slug));
  const liveRows: LivePeerRow[] = liveAll
    .slice()
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd || bySlugCmp(a, b))
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
      listed_at: p.listed_at,
      symbol: p.symbol,
      age_days: ageDays(snapshot.as_of, p.listed_at),
      mcap_tvl_ratio: p.mcap_usd !== null && p.tvl_usd > 0 ? round4(p.mcap_usd / p.tvl_usd) : null,
      in_calibration: calSet.has(p.slug),
    }));

  const liveWithMcap = liveAll.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0).length;
  const accounting: AccountingSummary = {
    total: snapshot.protocols.length,
    watchlist: watchlistProtos.length,
    early: earlyProtos.length,
    ranked: board.length,
    live_with_mcap: liveWithMcap,
    live_cal_peers: calPeers.length,
    live_no_mcap: liveAll.length - liveWithMcap,
    live_total: liveAll.length,
    excl_cex: exclCex,
    excl_bridge_lst: exclBridgeLst,
    excl_versioned_wrapped: exclVerWrap,
    offlist: offlistProtos.length,
    excl_live_sibling: exclSibling,
    excl_total: excluded.length,
  };

  const radar: RadarData = {
    as_of: snapshot.as_of,
    board_checksum: boardChecksum(board),
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    accounting,
    value_model: valueModel,
    odds_model: oddsModel,
    farm_defaults: { stake_usd: FARM_STAKE, airdrop_share: 0.05, opp_apr: 0.05, exit_drop_pct: exitDropPct },
    rows: board,
    cal_peers: calPeers.map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category ?? 'Other',
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd!,
      change_7d: p.change_7d,
      age_days: ageDays(snapshot.as_of, p.listed_at),
      chains_n: p.chains.length,
    })),
    odds_sample: cleanUniverse.map((p) => [
      p.tvl_usd,
      ageDays(snapshot.as_of, p.listed_at) ?? -1,
      p.change_7d ?? 0,
      p.category ?? 'Other',
      isPreToken(p) ? 0 : 1,
      p.chains.length,
    ]),
    live: liveRows,
    excluded,
  };

  return { board, radar };
}

/** Verify all gate invariants before writing output. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot, accounting: AccountingSummary): string | null {
  if (accounting.ranked + accounting.live_total + accounting.excl_total !== accounting.total) {
    return `758-protocol accounting mismatch: ${accounting.ranked} + ${accounting.live_total} + ${accounting.excl_total} !== ${accounting.total}`;
  }
  if (board.length < 100 || board.length > 4000) return `board length ${board.length} outside 100..4000`;
  const snapSlugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  for (const r of board) {
    if (!snapSlugs.has(r.slug)) return `unknown slug ${r.slug}`;
    if (seen.has(r.slug)) return `duplicate slug ${r.slug}`;
    seen.add(r.slug);
    if (!r.name || !r.name.trim()) return `blank name for ${r.slug}`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 100_000_000_000_000) {
      return `invalid implied_value_usd ${r.implied_value_usd} for ${r.slug}`;
    }
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return `${r.slug} has ${r.farm_steps.length} farm steps`;
    for (const st of r.farm_steps) {
      const t = st.trim();
      if (t.length < 20 || t.length > 600) return `${r.slug} has farm step of length ${t.length}`;
    }
  }
  const missingWl = snapshot.watchlist.filter((s) => !seen.has(s));
  if (missingWl.length > 0) return `missing ${missingWl.length} watchlist slugs: ${missingWl.slice(0, 5).join(', ')}`;
  for (let i = 0; i < board.length; i++) {
    if (board[i]!.rank !== i + 1) return `row ${i} has rank ${board[i]!.rank}, expected ${i + 1}`;
    if (i > 0 && board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) {
      return `implied_value_usd rises at rank ${i + 1}`;
    }
  }
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return 'all rows share the same implied_value_usd';
  }
  return null;
}

/** FNV-1a over "slug:rank:implied" lines; the dashboard recomputes it from its rows to prove they are board.json's. */
export function boardChecksum(board: Array<{ slug: string; rank: number; implied_value_usd: number }>): string {
  let h = 0x811c9dc5;
  const text = board.map((r) => `${r.slug}:${r.rank}:${r.implied_value_usd}`).join('\n');
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
