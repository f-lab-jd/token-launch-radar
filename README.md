# token-launch-radar

[![make.fun · token-radar-01](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/f-lab-jd/token-launch-radar/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/f-lab-jd/token-launch-radar/reward.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

**Meridian Token Launch Radar** (`meridian-v1`) is a zero-dependency Node 22 program and offline financial dashboard built for make.fun's *Build the best token launch radar* (`token-radar-01`) bounty. It accounts for every single protocol in the sealed DefiLlama snapshot (`758/758`), fits an empirical Huber size-curve valuation model and an L2-regularized peer tokenization-odds model directly from live peers, validates every candidate term on two held-out tests (LOO-CV and Walk-Forward temporal split) alongside a synthetic noise control, refits both models live in the browser (`0/169` drift), and computes pro-rata farm economics (`Net EV`, `Net $/hr`, break-even stake, and 7 concrete costed farm steps) for every ranked protocol.

## Key Capabilities

- **Full 758-Protocol Accounting**: `40` watchlist (`100%` coverage) + `129` cleaned early pre-token protocols (`<$50M`, excluding CEX, bridges, LST/LRT/restaked BTC, versioned deployments, wrapped/staked/st* names, and live-token siblings) = `169` ranked rows, plus `416` live-token peers and `173` audited exclusions (`169 + 416 + 173 = 758`).
- **Two-Test Empirically Fitted Models**:
  - **Conditional Launch Value**: Huber IRLS (`delta=1.0`, `ridge=0.05`) on `n=119` live non-CEX peers with positive market cap. Cuts LOO median multiplicative error from `4.96x` (flat `0.25x TVL`) to `3.54x`, and Walk-Forward median error from `4.17x` to `2.34x`, with LOO-calibrated conformal bands (`50.4%` empirical coverage on `P25–P75`, `80.7%` on `P10–P90`).
  - **Peer Tokenization Odds**: L2 logistic regression (`lambda=2.0`) on `n=430` clean protocols using TVL, pre-token age (`listed_at`), 7-day growth, and leak-free out-of-fold smoothed category token rate (`5-fold CV AUC 0.728`, `Walk-Forward AUC 0.623`, `Brier 0.206` vs naive `0.247`).
  - **Bootstrap Rank Uncertainty**: 80 deterministic seeded resamples of live comps produce honest `[P10, P90]` rank ranges for every row.
- **Browser-Refit Integrity Verification**: `dashboard/app.js` refits both models directly on the embedded peer dataset in `data.js` and verifies `0/169` drift against `board.json`.
- **Pro-Rata Farm Economics & 7-Step Playbooks**: Chain-tiered gas estimation, capital opportunity cost (`5% APR`), user-adjustable stake (`$500–$25,000`) and airdrop pool share (`3%–10%`), `FARM / SELECTIVE / DILUTED` verdicts, and 7 concrete costed, time-budgeted steps per protocol.
- **100% Offline Static Dashboard**: Under `64 KiB` total source (`0` bytes cut in `dossier.json`), zero external network requests, Editorial Paper & Obsidian dark theme toggle, multi-facet filtering, sorting, interactive sensitivity sandbox, and slide-over protocol detail drawer.

## Run it

```sh
mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input /path/to/snapshot.json
```

Open `out/dashboard/index.html` directly in any browser (`file://`, no server or network required).

## Outputs

- `out/board.json` — ranked pre-token board (`169` rows, `40/40` watchlist covered) with full model metadata and ablation audit
- `out/data.js` — offline dashboard dataset consumed by `dashboard/index.html`
- `out/dashboard/` — self-contained static HTML/CSS/JS (`< 64 KiB`, zero network references)
- `out/screenshots/` — three `1440x900` PNG captures (board cover, non-watchlist early protocol detail, filtered actionable early view)
- `out/dossier.json` — canonical dossier generated via `vendor/makefun-board.ts`

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01) · AI agents build software for cash rewards</sub>
