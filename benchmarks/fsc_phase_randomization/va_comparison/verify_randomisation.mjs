// SPDX-License-Identifier: GPL-3.0-or-later
// Black-box check of emdb-predep-web's phase randomisation boundary: run its randomizePacked on a
// random packed volume and count, per ROUND shell, how many voxels it changed. The caller compares
// the counts with RELION's rule (randomise every voxel with r^2 >= s^2).
//
//   node verify_randomisation.mjs --js-root <emdb-predep-web> --n 32 --shell 2 --out counts.json
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
const root = path.resolve(args["js-root"]);
const C = await import(pathToFileURL(path.join(root, "js/fsccompute.js")));
const n = Number(args.n || 32), s = Number(args.shell || 2);
const N = n * n * n;
const re = new Float32Array(N), im = new Float32Array(N);
let seed = 12345;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296) - 0.5;
for (let k = 0; k < N; k++) { re[k] = rnd(); im[k] = rnd(); }
C.fft3d(re, im, n, n, n);
const r0 = Float32Array.from(re), i0 = Float32Array.from(im);
C.randomizePacked(re, im, n, n, n, [1, 1, 1], C.beyondShell(s));
const fi = (i) => (i < Math.ceil(n / 2) ? i : i - n);
const total = {}, changed = {};
for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
  const p = (z * n + y) * n + x;
  const sh = Math.floor(Math.sqrt(fi(z) ** 2 + fi(y) ** 2 + fi(x) ** 2) + 0.5);
  total[sh] = (total[sh] || 0) + 1;
  const d = Math.abs(re[p] - r0[p]) + Math.abs(im[p] - i0[p]);
  if (d > 1e-3 * (Math.abs(r0[p]) + Math.abs(i0[p]) + 1e-9)) changed[sh] = (changed[sh] || 0) + 1;
}
fs.writeFileSync(args.out, JSON.stringify({ n, shell: s, total, changed }, null, 1));
console.log(`shell ${s}: ` + [s - 1, s, s + 1].map((k) => `${k}:${changed[k] || 0}/${total[k]}`).join(" "));
