import { access, cp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { constants } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const siteDir = path.join(repoRoot, '.site-dist');
const dashboardDist = path.join(repoRoot, 'frontend', 'dist');
const dashboardTarget = path.join(siteDir, 'dashboard');

async function requireFile(file) {
  try {
    await access(file, constants.R_OK);
  } catch {
    throw new Error(`Required build input is missing: ${path.relative(repoRoot, file).split(path.sep).join('/')}`);
  }
}

await requireFile(path.join(siteDir, 'index.html'));
await requireFile(path.join(dashboardDist, 'index.html'));
await requireFile(path.join(dashboardDist, 'data', 'benchmark_data.json'));

await rm(dashboardTarget, { recursive: true, force: true });
await mkdir(dashboardTarget, { recursive: true });
await cp(dashboardDist, dashboardTarget, { recursive: true });

// Keep the canonical generated file human-readable in frontend/public, while
// removing indentation from the deployed copy. This preserves every field and
// provenance record but reduces dashboard transfer/decompression and parse work.
const deployedBenchmarkData = path.join(
  dashboardTarget,
  'data',
  'benchmark_data.json',
);
const benchmarkPayload = JSON.parse(
  await readFile(deployedBenchmarkData, 'utf8'),
);
await writeFile(
  deployedBenchmarkData,
  JSON.stringify(benchmarkPayload),
  'utf8',
);

await writeFile(path.join(siteDir, '.nojekyll'), '', 'utf8');

console.log('Assembled VitePress and dashboard output in .site-dist');
