# token-launch-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/f-lab-jd/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/f-lab-jd/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

**Meridian Token Launch Radar** (`meridian-v2`) is a zero-dependency Node 22 program and offline financial dashboard built for make.fun's *Build the best token launch radar* (`token-radar-01`) bounty. It accounts for every single protocol in the sealed DefiLlama snapshot (`758/758`), ranks `188` protocols that record no token (`40` watchlist + `19` off-list above the floor + `129` early), fits an empirical Huber size-curve valuation model and an L2-regularized peer tokenization-odds model directly from live peers, validates every candidate term on two held-out tests (LOO-CV and Walk-Forward temporal split) alongside a synthetic noise control, refits both models live in the browser (`0/188` drift) and recomputes the board's checksum, and computes pro-rata farm economics (net of gas, net after carry, net $/hour, break-even stake, an exit trigger and 7 dated, costed farm steps with transaction counts) for every ranked protocol.

## Key Capabilities

- **Full 758-Protocol Accounting**: `40` watchlist + `19` off-list protocols above the `$50M` floor (record no token, pass every name/category rule, left off the house list because DefiLlama names a parent; badged OFF-LIST) + `129` cleaned early protocols (`<$50M`) = `188` ranked rows, plus `416` token-recorded peers and `154` audited set-asides (CEX, bridges, LST/LRT/restaked BTC, versioned or wrapped names, siblings of a traded token): `188 + 416 + 154 = 758`.
- **Two-Test Empirically Fitted Models**:
  - **Conditional Launch Value**: Huber IRLS (`delta=1.0`, `ridge=0.05`) on `n=119` live non-CEX peers with positive market cap. Cuts LOO median multiplicative error from `4.96x` (flat `0.25x TVL`) to `3.54x`, and Walk-Forward median error from `4.17x` to `2.34x`, with LOO-calibrated conformal bands (`50.4%` empirical coverage on `P25–P75`, `80.7%` on `P10–P90`).
  - **Peer Tokenization Odds**: L2 logistic regression (`lambda=2.0`) on `n=430` clean protocols using TVL, no-token age in years (capped at 6), 7-day growth, leak-free out-of-fold category token rate and chain count. Each term is kept only if it lowers the Brier score on both the 5-fold CV and the walk-forward split; all four survive, and a placebo (mean of 5 random hashes) is rejected (`Brier 0.203` CV / `0.215` walk-forward vs base rate `0.247`; `AUC 0.741` / `0.681`).
  - **Bootstrap Rank Uncertainty**: 80 deterministic seeded resamples of live comps produce honest `[P10, P90]` rank ranges for every row.
- **Browser-Refit Integrity Verification**: `dashboard/app.js` refits both models directly on the embedded peer dataset in `data.js` and verifies `0/188` drift against `board.json`, and recomputes the FNV-1a checksum main.ts writes over every `slug:rank:implied` line.
- **Pro-Rata Farm Economics & 7-Step Playbooks**: Chain-tiered gas estimation, capital opportunity cost (`5% APR`), a `$10,000` reference stake (adjustable `$1,000–$50,000`) and airdrop pool share (`3%–10%`), `FARM` (≥ $50 after gas and the carry, and ≥ $25 per hands-on hour) / `MARGINAL` (covers gas, misses that bar) / `SKIP` verdicts, an exit trigger at the snapshot's 5th-percentile weekly TVL change (`-17.1%`), and 7 steps per protocol, each with a day, cost, hands-on time and transaction count.
- **Evidence-first cover**: accounting bar for all 758 protocols, the largest set-aside names, a live check strip (checksum, drift, rank order, ledger), and term-by-term held-out tables for both models, placebo included.
- **Detail view per protocol**: how the figure is made (size curve, then each logit contribution of TVL, no-token age, 7-day growth, category and chain count), the protocol on the fitted size curve among 119 priced peers, six nearest priced peers with the curve's miss, farm verdict with a drop-share × stake sensitivity grid, and the plan as a table (when, what, cost, hands-on time, transactions) with totals.
- **100% Offline Static Dashboard**: Under `64 KiB` total source (nothing cut in `dossier.json`), zero external network requests, Editorial Paper & Obsidian dark theme toggle, multi-facet filtering, sorting, interactive sensitivity sandbox, and full-page protocol detail view.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input /path/to/snapshot.json
```

Open `out/dashboard/index.html` directly in any browser (`file://`, no server or network required).

## Outputs

- `out/board.json` — ranked pre-token board (`188` rows, `40/40` watchlist covered) with full model metadata and ablation audit
- `out/data.js` — offline dashboard dataset consumed by `dashboard/index.html`
- `out/dashboard/` — self-contained static HTML/CSS/JS (`< 64 KiB`, zero network references)
- `out/screenshots/` — three `1440x1440` JPEG captures (board cover, early protocol detail, filtered actionable-early view), re-shot with `sh scripts/shoot.sh` (headless Chrome)
- `out/dossier.json` — canonical dossier generated via `vendor/makefun-board.ts`

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
