// SPDX-License-Identifier: GPL-3.0-or-later
// Spherical mask radius search through the browser implementation (emdb-predep-web >= 3df872c:
// maskSearch in js/fsccompute.js, maskSearchRows in js/fsc.js), run in Node 20+.
//
//   node mask_search.mjs --js-root <emdb-predep-web> --half1 a.mrc --half2 b.mrc \
//        [--radii 43,57,72] [--edge 6] [--center box|density] [--claimed 20] --out search.json
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
for (const k of ["js-root", "half1", "half2", "out"]) if (!args[k]) { console.error(`missing --${k}`); process.exit(2); }
const root = path.resolve(args["js-root"]);
const { maskSearch } = await import(pathToFileURL(path.join(root, "js/fsccompute.js")));
const { maskSearchRows } = await import(pathToFileURL(path.join(root, "js/fsc.js")));
const f = (p) => new File([fs.readFileSync(p)], path.basename(p));
const radii = args.radii ? args.radii.split(",").map(Number) : null;
const res = await maskSearch({ half1: f(args.half1), half2: f(args.half2) },
  { radii, edge: args.edge ? Number(args.edge) : 6, center: args.center || "box" });
const table = maskSearchRows(res, args.claimed ? Number(args.claimed) : null);
fs.writeFileSync(args.out, JSON.stringify({ center: res.center, edge: res.edge, randShell: res.randShell,
  freq: res.freq, unmasked: table.unmasked, rows: table.rows.map(({ mask, ...r }) => ({ ...r, fraction_inside: mask?.fraction_inside })) }, null, 1));
console.log(`mask search (${args.center || "box"}): ${table.rows.length} radii`);
