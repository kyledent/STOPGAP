// SPDX-License-Identifier: GPL-3.0-or-later
// Half-map FSC through the browser implementation (emdb-predep-web js/fsccompute.js + js/fsc.js),
// run in Node 20+. The JS repo is not vendored: pass its checkout with --js-root.
//
//   node ours_fsc.mjs --js-root <emdb-predep-web> --half1 a.mrc --half2 b.mrc \
//        [--mask m.mrc] [--claimed 20] [--dip-draws 10] --out ours.json
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
for (const k of ["js-root", "half1", "half2", "out"]) if (!args[k]) { console.error(`missing --${k}`); process.exit(2); }

const root = path.resolve(args["js-root"]);
const { halfmapFsc } = await import(pathToFileURL(path.join(root, "js/fsccompute.js")));
const { halfmapFindings, shapeMetrics } = await import(pathToFileURL(path.join(root, "js/fsc.js")));

const f = (p) => new File([fs.readFileSync(p)], path.basename(p));
const opts = { half1: f(args.half1), half2: f(args.half2), mask: args.mask ? f(args.mask) : null };
if (args["dip-draws"]) opts.draws = Number(args["dip-draws"]);      // dip-band null draws (>= 0356991)
const res = await halfmapFsc(opts);
const claimed = args.claimed ? Number(args.claimed) : null;
const r = halfmapFindings(res, claimed);
const out = {
  inputs: { half1: path.basename(args.half1), half2: path.basename(args.half2), mask: args.mask ? path.basename(args.mask) : null },
  freq: res.freq, spacing: res.spacing, randShell: res.randShell, mask: res.mask,
  summary: r.summary, label: r.label, nyquist: r.nyquist, findings: r.findings, curves: r.curves,
  unmasked_shape: shapeMetrics(res.curves.unmasked),
};
fs.writeFileSync(args.out, JSON.stringify(out, null, 1));
const s = r.summary;
console.log(`ours (${r.label}): 0.143 at ${s && s.res_0143 ? s.res_0143.toFixed(2) + " Å" : "none"}; ${r.findings.length} findings`);
