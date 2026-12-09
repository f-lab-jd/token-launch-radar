// Meridian Token Launch Radar — entrypoint for Node 22 (standard library only, zero network).
//
// Reads /input/snapshot.json (or --input <file|dir>), fits empirical Huber size-curve and
// peer tokenization-odds models, writes /output/board.json and /output/data.js, copies
// dashboard/ and screenshots/ into /output, and generates /output/dossier.json via
// vendor/makefun-board.ts. Runs deterministically: two invocations write identical bytes.
//
// Local run:
//   mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input /path/to/snapshot.json

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { BoardRow } from './lib/model.ts';
import { boardIssue, buildRadar, dataScript, parseSnapshot } from './lib/model.ts';
import { buildDossier } from './vendor/makefun-board.ts';

const ROOT = fileURLToPath(new URL('.', import.meta.url));
const TEXT_MAX_BYTES = 65_536;
const SCREENSHOT_CAPS = { max: 4, max_bytes: 524_288 };
const DASHBOARD_CAPS = { max_files: 400, max_bytes: 4_194_304 };
const IMAGE_NAME = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

function readArg(name: string, fallback: string): string {
  const flag = `--${name}`;
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && idx + 1 < process.argv.length) return process.argv[idx + 1]!;
  const prefix = `${flag}=`;
  const found = process.argv.find((a) => a.startsWith(prefix));
  return found === undefined ? fallback : found.slice(prefix.length);
}

function copyTreeClean(fromDir: string, toDir: string): string[] {
  if (existsSync(toDir)) rmSync(toDir, { recursive: true, force: true });
  mkdirSync(toDir, { recursive: true });
  if (!existsSync(fromDir)) return [];
  const copied: string[] = [];
  const entries = readdirSync(fromDir).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const name of entries) {
    if (name.startsWith('.')) continue;
    const src = join(fromDir, name);
    const dst = join(toDir, name);
    const st = statSync(src);
    if (st.isFile()) {
      copyFileSync(src, dst);
      copied.push(name);
    }
  }
  return copied;
}

/** Assert exact arithmetic parity between farm_economics summary and the 7 step strings for every row. */
function verifyFarmArithmetic(board: BoardRow[]): string | null {
  for (const row of board) {
    if (row.farm_steps.length !== 7) return `${row.slug}: expected 7 farm steps, got ${row.farm_steps.length}`;
    let gasSum = 0;
    let activeMin = 0;
    for (let i = 0; i < row.farm_steps.length; i++) {
      const st = row.farm_steps[i]!;
      const costMatch = st.match(/Cost: ([^.]+(?:\.\d+)?[^.]*)\./);
      const timeMatch = st.match(/Time: ([^.]+)\./);
      if (!costMatch || !timeMatch) return `${row.slug} step ${i + 1}: missing Cost/Time segment`;
      const costText = costMatch[1]!;
      const timeText = timeMatch[1]!;
      // Steps 1, 2, 3, 4, 7 carry gas amounts (~$X.XX); step 5 is opp cost; step 6 is $0.00
      if (i !== 4 && i !== 5) {
        const gm = costText.match(/~\$(\d+(?:\.\d{2})?)/);
        if (!gm) return `${row.slug} step ${i + 1}: missing gas dollar figure in "${costText}"`;
        gasSum += Number(gm[1]!);
      }
      if (i !== 4) {
        const totalMinMatch = timeText.match(/\((\d+)\s+min\s+total\)/);
        const plainMinMatch = timeText.match(/^(\d+)\s+min$/);
        if (totalMinMatch) activeMin += Number(totalMinMatch[1]!);
        else if (plainMinMatch) activeMin += Number(plainMinMatch[1]!);
        else return `${row.slug} step ${i + 1}: unparseable active time "${timeText}"`;
      }
    }
    const roundedGas = Math.round(gasSum * 100) / 100;
    const expectedHours = Math.round((activeMin / 60) * 100) / 100;
    if (Math.abs(roundedGas - row.farm_economics.gas_cost_usd) > 1e-6) {
      return `${row.slug}: 7-step gas sum $${roundedGas.toFixed(2)} !== summary $${row.farm_economics.gas_cost_usd.toFixed(2)}`;
    }
    if (Math.abs(expectedHours - row.farm_economics.active_hours) > 1e-6) {
      return `${row.slug}: 7-step active hours ${expectedHours}h (${activeMin}m) !== summary ${row.farm_economics.active_hours}h`;
    }
  }
  return null;
}

const inputArg = readArg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`meridian radar: missing snapshot at ${inputFile}\n`);
  process.exit(2);
}

const outDir = readArg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
const skipDossier = process.argv.includes('--skip-dossier');

const snapshot = parseSnapshot(readFileSync(inputFile, 'utf8'));
const { board, radar } = buildRadar(snapshot);
const issue = boardIssue(board, snapshot, radar.accounting) ?? verifyFarmArithmetic(board);
if (issue !== null) {
  process.stderr.write(`meridian radar: gate check failed: ${issue}\n`);
  process.exit(1);
}

mkdirSync(outDir, { recursive: true });

const boardPayload = {
  model_version: radar.model_version,
  as_of: radar.as_of,
  source: radar.source,
  accounting: radar.accounting,
  value_model: radar.value_model,
  odds_model: radar.odds_model,
  rows: board,
};

writeFileSync(join(outDir, 'board.json'), `${JSON.stringify(boardPayload)}\n`);
writeFileSync(join(outDir, 'data.js'), dataScript(radar));

const dashFiles = copyTreeClean(join(ROOT, 'dashboard'), join(outDir, 'dashboard'));
const shotFiles = copyTreeClean(join(ROOT, 'screenshots'), join(outDir, 'screenshots'));

if (!skipDossier) {
  if (shotFiles.length < 3 || shotFiles.length > 4) {
    process.stderr.write(
      `meridian radar: screenshots/ has ${shotFiles.length} image(s); expected 3 to 4 (board, detail, filtered)\n`,
    );
    process.exit(1);
  }
  for (const name of shotFiles) {
    if (!IMAGE_NAME.test(name)) {
      process.stderr.write(`meridian radar: invalid screenshot filename ${name}\n`);
      process.exit(1);
    }
  }
  const dossierBytes = buildDossier(outDir, {
    text_max_bytes: TEXT_MAX_BYTES,
    screenshots: SCREENSHOT_CAPS,
    dashboard: DASHBOARD_CAPS,
  });
  writeFileSync(join(outDir, 'dossier.json'), dossierBytes);
}

const acc = radar.accounting;
process.stdout.write(
  `meridian radar: ${acc.total} protocols accounted (${acc.watchlist} watchlist + ${acc.offlist} off-list + ${acc.early} early = ${acc.ranked} ranked | ${acc.live_total} live | ${acc.excl_total} excluded)\n` +
    `meridian radar: Huber LOO ${radar.value_model.loo_med_mult}x (vs ${radar.value_model.starter_loo_med}x), WF ${radar.value_model.wf_med_mult}x (vs ${radar.value_model.starter_wf_med}x), Odds CV AUC ${radar.odds_model.cv_auc}\n` +
    `meridian radar: wrote board.json, data.js, dashboard/ (${dashFiles.length} files), screenshots/ (${shotFiles.length} files)${skipDossier ? '' : ', dossier.json'}\n`,
);
