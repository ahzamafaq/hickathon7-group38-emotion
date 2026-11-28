/* Node test for the group38 website (no browser needed): node docs/test_site.js
 * 1. every element id used by app.js exists in index.html;
 * 2. every data file parses and has the fields the charts read;
 * 3. every chart builder runs on the real data for every toggle combination and returns well-formed traces;
 * 4. the specification-curve shares computed in the page equal the summary file in figures/data. */
'use strict';
const fs = require('fs');
const path = require('path');
const DOCS = __dirname;
const A = require(path.join(DOCS, 'app.js'));
let fails = 0, checks = 0;
function ok(cond, msg) { checks++; if (!cond) { fails++; console.log('FAIL', msg); } }
function load(key) { return JSON.parse(fs.readFileSync(path.join(DOCS, A.FILES[key]), 'utf8')); }

// 1. ids
const html = fs.readFileSync(path.join(DOCS, 'index.html'), 'utf8');
const js = fs.readFileSync(path.join(DOCS, 'app.js'), 'utf8');
const ids = new Set();
for (const m of js.matchAll(/(?:el|draw|fail)\('([a-z0-9-]+)'/g)) ids.add(m[1]);
for (const m of js.matchAll(/\[('[a-z0-9-]+'(?:, '[a-z0-9-]+')*)\]/g)) m[1].split(', ').forEach(s => { const v = s.replace(/'/g, ''); if (/^(f\d|ex)-/.test(v)) ids.add(v); });
for (const id of ids) ok(html.includes('id="' + id + '"'), 'index.html is missing id ' + id);
for (const m of js.matchAll(/data-status="' \+ key/g)) { /* status spans checked below */ }
for (const key of ['year', 'asm', 'gel', 'spec', 'gaps', 'react', 'llm', 'explorer']) ok(html.includes('data-status="' + key + '"'), 'missing status span ' + key);
console.log('ids checked:', ids.size);

// 2. data files and fields
const need = {
  year: ['source', 'version', 'outcome', 'year', 'n', 'z_adj'],
  slopes: ['source', 'version', 'outcome', 'window', 'model', 'slope_sd', 'sd_lo', 'sd_hi'],
  gel: ['source', 'version', 'outcome', 'window', 'sample', 'sd', 'raw_slope', 'adjusted_slope', 'explained_by_topic', 'explained_by_length', 'explained_by_coverage', 'explained_by_format era'],
  specsum: ['source', 'outcome', 'n_specs', 'share_pos_sig', 'share_neg_sig', 'median_slope_sd', 'n_specs_t0t1', 'share_pos_sig_t0t1', 'share_neg_sig_t0t1'],
  asm: ['year', 'n', 'z_raw', 'version', 'outcome'],
  tslopes: ['source', 'theme', 'theme_label', 'version', 'outcome', 'n', 'slope_sd', 'sd_lo', 'sd_hi'],
  spec: ['source', 'version', 'outcome', 'window', 'sample', 'controls', 'slope_sd', 'sd_lo', 'sd_hi'],
  gaps: ['source', 'tagging', 'theme', 'theme_label', 'version', 'outcome', 'gap_sd', 'sd_lo', 'sd_hi'],
  react: ['source', 'version', 'by', 'outcome', 'quintile', 'n', 'rate', 'lo', 'hi'],
  llm: ['source', 'measure', 'half', 'n_rows', 'value', 'lo', 'hi', 'counterfactual', 'cf_lo', 'cf_hi'],
  explorer: ['source', 'tagging', 'theme', 'theme_label', 'year', 'n', 'T0_A_z', 'T0_V_z', 'T1_A_z', 'T1_V_z']
};
const D = {};
for (const k of Object.keys(need)) {
  D[k] = load(k);
  ok(Array.isArray(D[k].rows) && D[k].rows.length > 0, k + ': rows missing');
  ok(typeof D[k].status === 'string' && D[k].status.includes('FULL DATA'), k + ': status is not FULL DATA');
  for (const f of need[k]) ok(D[k].rows.every(r => f in r), k + ': field ' + f + ' missing in some rows');
}

// 3. builders
function checkFig(fig, label, minPoints) {
  ok(fig && Array.isArray(fig.data) && fig.data.length > 0, label + ': no traces');
  ok(fig.layout && fig.layout.title && fig.layout.title.text, label + ': no title');
  let pts = 0;
  for (const t of fig.data) {
    if (t.type === 'heatmap') {
      ok(t.z.length === t.y.length, label + ': heatmap rows');
      t.z.forEach(row => { ok(row.length === t.x.length, label + ': heatmap cols'); row.forEach(v => { if (v !== null) { ok(Number.isFinite(v), label + ': non-finite z'); pts++; } }); });
    } else {
      const xs = t.x, ys = t.y;
      ok(xs.length === ys.length, label + ': x/y length mismatch in ' + t.name);
      ys.forEach(v => { if (v !== null) { ok(Number.isFinite(v) || typeof v === 'string', label + ': bad value'); pts++; } });
      xs.forEach(v => { if (v !== null && typeof v === 'number') ok(Number.isFinite(v), label + ': bad x'); });
      for (const eb of [t.error_x, t.error_y]) if (eb && eb.array) { ok(eb.array.length === ys.length || eb.array.length === xs.length, label + ': error bar length'); }
    }
  }
  ok(pts >= (minPoints || 1), label + ': only ' + pts + ' points');
}
const OUTS = ['A', 'V'], VERS = ['T1', 'T0'], TAGS = ['loose', 'strict'];
for (const o of OUTS) for (const v of VERS) {
  checkFig(A.buildYear(D.year.rows, D.slopes.rows, o, v), 'year ' + o + v, 100);
  const y = A.buildYear(D.year.rows, D.slopes.rows, o, v);
  y.data.forEach(t => ok(/\[[+\u2212-]?\d/.test(t.name) || /\[/.test(t.name), 'year legend lacks slope for ' + t.name));
  checkFig(A.buildGel(D.gel.rows, o, v), 'gel ' + o + v, 20);
  for (const t of TAGS) checkFig(A.buildGaps(D.gaps.rows, o, v, t), 'gaps ' + o + v + t, 50);
}
for (const v of VERS) checkFig(A.buildReact(D.react.rows, v), 'react ' + v, 10);
for (const o of OUTS) { const f = A.buildAsm(D.asm.rows, o); checkFig(f, 'asm ' + o, 50); ok(f.data.length === 3 && f.data.every(t => t.x.length === 18), 'asm ' + o + ': 3 scores x 18 years'); }
// website, finding 2: raw yearly T0 arousal 2022 = +0.17, 2023 = +0.16 (z on the Assemblee's own scale)
{ const t0 = A.buildAsm(D.asm.rows, 'A').data[0]; const y = (yr) => t0.y[t0.x.indexOf(yr)];
  ok(Math.abs(y(2022) - 0.17) < 0.005 && Math.abs(y(2023) - 0.16) < 0.005, 'asm 2022/2023 values ' + y(2022) + ' ' + y(2023)); }
for (const s of ['us_congress', 'assemblee', 'senat']) checkFig(A.buildLLM(D.llm.rows, s), 'llm ' + s, 15);
for (const p of A.PARL) for (const o of OUTS) for (const t2 of [false, true]) checkFig(A.buildSpec(D.spec.rows, p, o, t2), 'spec ' + p + o + t2, 100);

const themes = A.exThemes(D.explorer.rows), years = A.exYears(D.explorer.rows);
ok(themes.length === 12, 'explorer: expected 12 themes, got ' + themes.length);
ok(years[0] === 1988 && years[years.length - 1] === 2026, 'explorer: years ' + years[0] + '-' + years[years.length - 1]);
let exN = 0;
for (const o of OUTS) for (const v of VERS) for (const tg of TAGS) {
  for (const th of themes) { checkFig(A.buildExLine(D.explorer.rows, th.id, o, v, tg, 2016, th.label), 'exline ' + th.id + o + v + tg, 30); exN++; }
  for (const p of A.PARL) { checkFig(A.buildExHeat(D.explorer.rows, p, o, v, tg, themes), 'exheat ' + p + o + v + tg, 50); exN++; }
  for (const yr of years) { checkFig(A.buildExBar(D.explorer.rows, yr, o, v, tg, themes), 'exbar ' + yr + o + v + tg, 1); exN++; }
}
console.log('explorer figures built:', exN);
// theme-slope badges: every theme but 'all' has a row for each of the five parliaments, for every score and measure
for (const th of themes) for (const o of OUTS) for (const v of VERS) {
  const s = A.themeSlopes(D.tslopes.rows, th.id, o, v);
  ok(th.id === 'all' ? s.length === 0 : s.length === 5, 'theme slopes ' + th.id + o + v + ': ' + s.length);
  s.forEach(x => ok(Number.isFinite(x.slope) && x.lo <= x.slope && x.slope <= x.hi, 'theme slope CI ' + th.id + x.source));
}
// website, finding 5: T1 arousal, Digital (10) in the Commons +0.208 [+0.167, +0.250]; CI above 0 in 35 of 44 cells of the four parliaments
{ const uk = A.themeSlopes(D.tslopes.rows, '10', 'A', 'T1').filter(x => x.source === 'uk_commons')[0];
  ok(uk && uk.slope.toFixed(3) === '0.208' && uk.lo.toFixed(3) === '0.167' && uk.hi.toFixed(3) === '0.250', 'Digital UK slope');
  let cells = 0, above = 0;
  for (const th of themes) if (th.id !== 'all') A.themeSlopes(D.tslopes.rows, th.id, 'A', 'T1').forEach(x => { if (x.source !== 'italy') { cells++; if (x.above) above++; } });
  ok(cells === 44 && above === 35, 'within-topic cells ' + above + ' of ' + cells); }

// 4. spec shares vs the summary file (all specifications)
for (const r of D.specsum.rows) {
  const sh = A.specShares(D.spec.rows.filter(x => x.source === r.source && x.outcome === r.outcome));
  ok(sh.n === r.n_specs, 'spec n ' + r.source + r.outcome + ': ' + sh.n + ' vs ' + r.n_specs);
  ok(Math.abs(sh.pos - r.share_pos_sig) < 1e-6 && Math.abs(sh.neg - r.share_neg_sig) < 1e-6, 'spec shares ' + r.source + r.outcome);
  ok(Math.abs(sh.median - r.median_slope_sd) < 1e-5, 'spec median ' + r.source + r.outcome + ': ' + sh.median + ' vs ' + r.median_slope_sd);
}
// the page's Task-2-only shares equal the T0+T1 summary columns (the badges read those)
for (const r of D.specsum.rows) {
  const sh = A.buildSpec(D.spec.rows, r.source, r.outcome, true).shares;
  ok(sh.n === r.n_specs_t0t1 && Math.abs(sh.pos - r.share_pos_sig_t0t1) < 1e-6 && Math.abs(sh.neg - r.share_neg_sig_t0t1) < 1e-6, 't0t1 summary ' + r.source + r.outcome);
}
// Task-2-only arousal shares as printed on the website and in the paper (specification curve)
const t2 = { uk_commons: [100, 0], senat: [63, 0], us_congress: [55, 0], assemblee: [50, 0], italy: [0, 20] };
for (const p of Object.keys(t2)) {
  const sh = A.buildSpec(D.spec.rows, p, 'A', true).shares;
  ok(Math.round(100 * sh.pos) === t2[p][0] && Math.round(100 * sh.neg) === t2[p][1], 'task-2 shares ' + p + ': ' + (100 * sh.pos).toFixed(1) + ' / ' + (100 * sh.neg).toFixed(1));
}
console.log(checks + ' checks, ' + fails + ' failures');
process.exit(fails ? 1 : 0);
