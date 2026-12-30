import { createHash } from 'node:crypto';
import { readdir, readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const siteDir = path.join(repoRoot, '.site-dist');

async function filesBelow(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const absolute = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...(await filesBelow(absolute)));
    else if (entry.isFile()) files.push(absolute);
    else throw new Error(`Unexpected non-file deployment entry: ${path.relative(siteDir, absolute)}`);
  }
  return files;
}

const entries = (await filesBelow(siteDir))
  .map(file => ({
    file,
    relative: path.relative(siteDir, file).replaceAll(path.sep, '/'),
  }))
  .sort((a, b) => (a.relative < b.relative ? -1 : a.relative > b.relative ? 1 : 0));

const digest = createHash('sha256');
for (const { file, relative } of entries) {
  const bytes = await readFile(file);
  const fileDigest = createHash('sha256').update(bytes).digest('hex');
  digest.update(`${Buffer.byteLength(relative, 'utf8')}:${relative}:${bytes.byteLength}:${fileDigest}\n`);
}
console.log(digest.digest('hex'));
