/* Hi!ckathon #7, Group 38: website charts (Plotly 2.35.2, no build step).
 * Data: docs/data/*.json, copied from figures/data/ by docs/build_web_data.py (nothing recomputed).
 * Pure "build" functions turn a table into Plotly traces + layout; they are exported for the Node test
 * (docs/test_site.js) and used by the page. */
(function (root) {
  'use strict';

  var PARL = ['assemblee', 'senat', 'uk_commons', 'us_congress', 'italy'];
  var NAME = { assemblee: 'Assemblée (FR)', senat: 'Sénat (FR)', uk_commons: 'Commons (UK)', us_congress: 'Congress (US)', italy: 'Italy (IT)*' };
  // Same colours as our PNG figures, the paper and the video; dash + marker keep it readable in black and white.
  var STYLE = {
    assemblee: { color: '#0072B2', dash: 'solid', symbol: 'circle', pattern: '' },
    senat: { color: '#009E73', dash: 'dash', symbol: 'square', pattern: '/' },
    uk_commons: { color: '#D55E00', dash: 'dot', symbol: 'diamond', pattern: '.' },
    us_congress: { color: '#CC79A7', dash: 'dashdot', symbol: 'triangle-up', pattern: 'x' },
    italy: { color: '#8C6D1F', dash: 'longdash', symbol: 'x', pattern: '+' }
  };
  var DASHCSS = { solid: '', dash: '8,4', dot: '2,3', dashdot: '8,3,2,3', longdash: '14,4' };
  var M4 = 'M4 +length+topic+coverage+format era';
  var THEME_ORDER = ['all', '01', '02', '03', '04', '05', '06', '07', '08', '09', '10', 'untagged'];
  var MIN_N = 100;
  var FILES = {
    year: 'data/F1_full_year_means.json', slopes: 'data/F1_full_slopes.json', gel: 'data/F2_full_gelbach.json',
    specsum: 'data/F7_spec_curve_summary.json', spec: 'data/F7_spec_curve_web.json', gaps: 'data/F4_full_theme_gaps.json',
    react: 'data/F3_full_reaction_quintiles.json', llm: 'data/F8_llm_style_marker_share.json',
    explorer: 'data/F4_full_theme_year_parliament.json', tslopes: 'data/F4_full_theme_slopes.json',
    asm: 'data/F9_full_assemblee_years.json', chamber: 'data/F1b_share_emotional.json'
  };
  var OUT_LABEL = { A: 'arousal', V: 'valence' };

  function fmt(x, d) { if (x === null || x === undefined || !isFinite(x)) return 'n/a'; var s = x.toFixed(d === undefined ? 3 : d); return (x >= 0 ? '+' : '') + s; }
  function pct(x) { return Math.round(100 * x) + ' %'; }
  function base(title, h) {
    return { title: { text: title, font: { size: 14 } }, margin: { l: 56, r: 12, t: 46, b: 46 }, height: h || 360,
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { family: 'system-ui,sans-serif', size: 12 },
      legend: { orientation: 'h', y: -0.2, font: { size: 11 } }, hovermode: 'closest' };
  }
  function median(a) { var b = a.slice().sort(function (x, y) { return x - y; }); var m = b.length >> 1; return b.length ? (b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2) : NaN; }

  /* ---------- Finding 1: adjusted yearly means + M4 slope in the legend ---------- */
  function buildYear(rows, slopeRows, out, ver) {
    var sl = {};
    slopeRows.forEach(function (r) { if (r.version === ver && r.outcome === out && r.window === 'full span' && r.model === M4) sl[r.source] = r; });
    var data = PARL.map(function (p) {
      var pts = rows.filter(function (r) { return r.source === p && r.version === ver && r.outcome === out && r.n >= 200; })
        .sort(function (a, b) { return a.year - b.year; });
      var s = sl[p], st = STYLE[p];
      return { x: pts.map(function (r) { return r.year; }), y: pts.map(function (r) { return r.z_adj; }),
        customdata: pts.map(function (r) { return r.n; }), mode: 'lines+markers', type: 'scatter',
        name: NAME[p] + (s ? '  ' + fmt(s.slope_sd) + ' [' + fmt(s.sd_lo) + ', ' + fmt(s.sd_hi) + ']' : ''),
        opacity: p === 'italy' ? 0.6 : 1,
        line: { color: st.color, dash: st.dash, width: p === 'italy' ? 1.5 : 2.5 },
        marker: { symbol: st.symbol, size: 5, color: st.color },
        hovertemplate: NAME[p] + '<br>%{x}: %{y:.3f} SD<br>n = %{customdata}<extra></extra>' };
    });
    var l = base(OUT_LABEL[out] + ' (' + ver + ') by year, adjusted', 420);
    l.yaxis = { title: { text: 'SD of own parliament' }, zeroline: true }; l.xaxis = {};
    l.legend = { orientation: 'h', y: -0.1, yanchor: 'top', font: { size: 10.5 } }; l.margin.b = 110;
    return { data: data, layout: l };
  }

  /* ---------- Finding 2: Assemblée raw yearly means, three scores, no era terms (F9) ---------- */
  var ASM_VER = [['T0', 'T0 (lexicon means)', 'solid', 'circle'], ['T1', 'T1 (our lexicon score)', 'dash', 'square'],
    ['T4c x', 'T4c (stage directions removed)', 'dot', 'diamond']];
  function buildAsm(rows, out) {
    var c = STYLE.assemblee.color;
    var data = ASM_VER.map(function (v) {
      var pts = rows.filter(function (r) { return r.version === v[0] && r.outcome === out; }).sort(function (a, b) { return a.year - b.year; });
      return { type: 'scatter', mode: 'lines+markers', name: v[1], x: pts.map(function (r) { return r.year; }), y: pts.map(function (r) { return r.z_raw; }),
        customdata: pts.map(function (r) { return r.n; }), line: { color: c, dash: v[2], width: v[0] === 'T0' ? 2.5 : 1.8 },
        marker: { symbol: v[3], size: 5, color: c }, hovertemplate: v[1] + '<br>%{x}: %{y:.3f} SD<br>n = %{customdata}<extra></extra>' };
    });
    var l = base('Assemblée: ' + OUT_LABEL[out] + ' by year, no format correction', 380);
    l.yaxis = { title: { text: 'SD of the Assemblée' }, zeroline: true }; l.xaxis = { range: [2006.5, 2024.5], tickangle: 0, nticks: 7 };
    l.shapes = [2013, 2021.5].map(function (x) { return { type: 'line', x0: x, x1: x, y0: 0, y1: 1, yref: 'paper', line: { color: '#000', width: 1, dash: 'dot' } }; });
    l.annotations = [{ x: 2013, y: 1, yref: 'paper', text: '2013 format change', showarrow: false, xanchor: 'left', yanchor: 'top', font: { size: 10 } },
      { x: 2021.5, y: 0.08, yref: 'paper', text: '2022 legislature', showarrow: false, xanchor: 'right', yanchor: 'bottom', font: { size: 10 } }];
    l.legend = { orientation: 'h', y: -0.14, yanchor: 'top', font: { size: 10.5 } }; l.margin.b = 100;
    return { data: data, layout: l };
  }

  /* ---------- Finding 3: Gelbach decomposition (score units / sd = SD per decade) ---------- */
  var GEL_PARTS = [
    ['raw_slope', 'raw slope', '#7a7a7a', ''], ['adjusted_slope', 'after controls', '#3a7bd5', ''],
    ['explained_by_topic', 'explained by topic', '#b8b8b8', '/'], ['explained_by_length', 'explained by length', '#d9d9d9', '.'],
    ['explained_by_coverage', 'explained by lexicon coverage', '#a0a0a0', '+'], ['explained_by_format era', 'explained by format era', '#5f5f5f', 'x']
  ];
  function buildGel(rows, out, ver) {
    var sel = {};
    rows.forEach(function (r) { if (r.version === ver && r.outcome === out && r.window === 'full span' && r.sample === 'substantive') sel[r.source] = r; });
    var parls = PARL.filter(function (p) { return sel[p]; });
    var data = GEL_PARTS.map(function (g) {
      var k = g[0];
      var xs = parls.map(function (p) { var r = sel[p]; return r[k] === null || r[k] === undefined ? null : r[k] / r.sd; });
      var plus = parls.map(function (p) { var r = sel[p]; return r[k + '_hi'] === null || r[k + '_hi'] === undefined ? null : (r[k + '_hi'] - r[k]) / r.sd; });
      var minus = parls.map(function (p) { var r = sel[p]; return r[k + '_lo'] === null || r[k + '_lo'] === undefined ? null : (r[k] - r[k + '_lo']) / r.sd; });
      return { type: 'bar', orientation: 'h', name: g[1], y: parls.map(function (p) { return NAME[p]; }), x: xs,
        error_x: { type: 'data', symmetric: false, array: plus, arrayminus: minus, thickness: 1, width: 2, color: '#555' },
        marker: { color: g[2], line: { color: '#222', width: 0.6 }, pattern: { fillmode: 'overlay', shape: g[3], fgcolor: '#222', size: 5, solidity: 0.3 } },
        hovertemplate: '%{y}<br>' + g[1] + ': %{x:.3f} SD per decade<extra></extra>' };
    });
    var l = base(OUT_LABEL[out] + ' (' + ver + '): how much of the trend is explained<br><span style="font-size:12px">SD per decade, 95 % CI</span>', 500);
    l.margin.t = 62;
    l.barmode = 'group'; l.yaxis = { autorange: 'reversed', automargin: true }; l.xaxis = { zeroline: true };
    l.legend = { orientation: 'h', y: -0.08, yanchor: 'top', font: { size: 10.5 } }; l.margin.b = 120; l.margin.l = 10;
    return { data: data, layout: l };
  }

  /* ---------- Finding 4: specification curve ---------- */
  function specShares(rows) {
    var n = rows.length, pos = 0, neg = 0;
    rows.forEach(function (r) { if (r.sd_lo > 0) pos++; else if (r.sd_hi < 0) neg++; });
    return { n: n, pos: n ? pos / n : NaN, neg: n ? neg / n : NaN, median: median(rows.map(function (r) { return r.slope_sd; })) };
  }
  function buildSpec(rows, src, out, task2only) {
    var sel = rows.filter(function (r) { return r.source === src && r.outcome === out && (!task2only || r.version === 'T0' || r.version === 'T1'); })
      .sort(function (a, b) { return a.slope_sd - b.slope_sd; });
    var sh = specShares(sel);
    var groups = [['CI above 0', function (r) { return r.sd_lo > 0; }, '#E07B00'], ['CI includes 0', function (r) { return !(r.sd_lo > 0) && !(r.sd_hi < 0); }, '#9a9a9a'], ['CI below 0', function (r) { return r.sd_hi < 0; }, '#2b6cb0']];
    var data = groups.map(function (g) {
      var xs = [], ys = [], up = [], dn = [], txt = [];
      sel.forEach(function (r, i) { if (g[1](r)) { xs.push(i + 1); ys.push(r.slope_sd); up.push(r.sd_hi - r.slope_sd); dn.push(r.slope_sd - r.sd_lo); txt.push(r.version + ' | ' + r.controls + ' | ' + r.sample + ' | ' + r.window); } });
      return { type: 'scatter', mode: 'markers', name: g[0], x: xs, y: ys, text: txt,
        marker: { color: g[2], size: 4 }, error_y: { type: 'data', symmetric: false, array: up, arrayminus: dn, thickness: 0.6, width: 0, color: g[2] },
        hovertemplate: '%{y:.3f} SD per decade<br>%{text}<extra></extra>' };
    });
    var l = base(NAME[src] + ', ' + OUT_LABEL[out] + '<br><span style="font-size:12px">' + sh.n + ' specifications: ' + pct(sh.pos) + ' CI > 0, ' + pct(sh.neg) + ' CI < 0, median ' + fmt(sh.median) + ' SD per decade</span>', 400);
    l.margin.t = 62;
    l.xaxis = { zeroline: false, showticklabels: false }; l.yaxis = { title: { text: 'slope, SD per decade' }, zeroline: true, zerolinewidth: 1.5 };
    l.margin.b = 60; l.legend = { orientation: 'h', y: -0.04, yanchor: 'top', font: { size: 10.5 } };
    return { data: data, layout: l, shares: sh };
  }

  /* ---------- Finding 5: topic gaps heat map ---------- */
  function themeLabels(rows) { var m = {}; rows.forEach(function (r) { m[r.theme] = r.theme_label; }); return m; }
  function buildGaps(rows, out, ver, tag) {
    var sel = rows.filter(function (r) { return r.outcome === out && r.version === ver && r.tagging === tag; });
    var labs = themeLabels(sel);
    var themes = Object.keys(labs).sort();
    var parls = PARL.filter(function (p) { return sel.some(function (r) { return r.source === p; }); });
    var cell = {}; sel.forEach(function (r) { cell[r.theme + '|' + r.source] = r; });
    var z = [], txt = [];
    themes.forEach(function (t) {
      var zr = [], tr = [];
      parls.forEach(function (p) { var r = cell[t + '|' + p]; zr.push(r ? r.gap_sd : null);
        tr.push(r ? fmt(r.gap_sd, 2) + ((r.sd_lo <= 0 && r.sd_hi >= 0) ? ' ns' : '') : ''); });
      z.push(zr); txt.push(tr);
    });
    var data = [{ type: 'heatmap', z: z, x: parls.map(function (p) { return NAME[p]; }), y: themes.map(function (t) { return labs[t]; }),
      text: txt, texttemplate: '%{text}', textfont: { size: 10 }, colorscale: 'RdBu', zmid: 0,
      colorbar: { thickness: 10, title: { text: 'SD' } }, hovertemplate: '%{y}<br>%{x}: %{text} SD<extra></extra>' }];
    var l = base(OUT_LABEL[out] + ' (' + ver + '): theme vs other speeches', 470);
    l.yaxis = { autorange: 'reversed', automargin: true }; l.xaxis = { automargin: true, tickangle: -20 }; l.margin.l = 10;
    return { data: data, layout: l };
  }

  /* ---------- Finding 6: reaction by arousal quintile ---------- */
  var QLAB = { 1: 'Q1 calmest', 2: 'Q2', 3: 'Q3', 4: 'Q4', 5: 'Q5 most aroused' };
  function buildReact(rows, ver) {
    var parls = ['assemblee', 'senat'];
    var data = parls.map(function (p) {
      var sel = rows.filter(function (r) { return r.source === p && r.version === ver && r.by === 'A' && r.outcome === 'next_short_excl'; })
        .sort(function (a, b) { return a.quintile - b.quintile; });
      var st = STYLE[p];
      return { type: 'bar', name: NAME[p], x: sel.map(function (r) { return QLAB[r.quintile]; }), y: sel.map(function (r) { return 100 * r.rate; }),
        customdata: sel.map(function (r) { return r.n; }),
        error_y: { type: 'data', symmetric: false, array: sel.map(function (r) { return 100 * (r.hi - r.rate); }), arrayminus: sel.map(function (r) { return 100 * (r.rate - r.lo); }), thickness: 1, color: '#333' },
        marker: { color: st.color, line: { color: '#000', width: 0.6 }, pattern: { fillmode: 'overlay', shape: st.pattern, fgcolor: '#000', size: 5, solidity: 0.25 } },
        hovertemplate: NAME[p] + ', arousal %{x}<br>%{y:.1f} % followed by a "!" interjection<br>n = %{customdata}<extra></extra>' };
    });
    var l = base('Next row is a short "!" interjection, by arousal quintile (' + ver + ')', 360);
    l.barmode = 'group'; l.yaxis = { title: { text: '% of speeches' }, rangemode: 'tozero' };
    l.xaxis = {};
    l.legend = { orientation: 'h', y: -0.12, yanchor: 'top' }; l.margin.b = 90;
    return { data: data, layout: l };
  }

  /* ---------- Finding 7: LLM-style language ---------- */
  function buildLLM(rows, src) {
    var sel = rows.filter(function (r) { return r.source === src && r.measure === 'share (length-standardised)'; })
      .sort(function (a, b) { return a.half < b.half ? -1 : a.half > b.half ? 1 : 0; });
    var cf = sel.filter(function (r) { return r.counterfactual !== null && r.counterfactual !== undefined; });
    var x = sel.map(function (r) { return r.half; });
    var data = [
      { type: 'scatter', mode: 'lines', x: cf.map(function (r) { return r.half; }), y: cf.map(function (r) { return 100 * r.cf_hi; }), line: { width: 0 }, hoverinfo: 'skip', showlegend: false },
      { type: 'scatter', mode: 'lines', x: cf.map(function (r) { return r.half; }), y: cf.map(function (r) { return 100 * r.cf_lo; }), fill: 'tonexty', fillcolor: 'rgba(150,150,150,0.28)', line: { width: 0 }, name: 'projected 2017-22 trend, 95 % band', hoverinfo: 'skip' },
      { type: 'scatter', mode: 'lines', x: cf.map(function (r) { return r.half; }), y: cf.map(function (r) { return 100 * r.counterfactual; }), line: { color: '#555', dash: 'dash', width: 1.5 }, name: 'projected trend', hovertemplate: '%{x}: projected %{y:.1f} %<extra></extra>' },
      { type: 'scatter', mode: 'lines+markers', x: x, y: sel.map(function (r) { return 100 * r.value; }), name: NAME[src] + ', observed',
        customdata: sel.map(function (r) { return r.n_rows; }),
        error_y: { type: 'data', symmetric: false, array: sel.map(function (r) { return 100 * (r.hi - r.value); }), arrayminus: sel.map(function (r) { return 100 * (r.value - r.lo); }), thickness: 1, color: STYLE[src].color },
        line: { color: STYLE[src].color, width: 2.5, dash: STYLE[src].dash }, marker: { symbol: STYLE[src].symbol, size: 6, color: STYLE[src].color },
        hovertemplate: '%{x}: %{y:.1f} %<br>n = %{customdata}<extra></extra>' }
    ];
    var l = base(NAME[src] + ': speeches with an LLM-style marker word', 380);
    l.yaxis = { title: { text: '% of substantive speeches' }, rangemode: 'tozero' }; l.xaxis = { tickangle: -45 };
    l.shapes = [{ type: 'line', x0: '2022H2', x1: '2022H2', y0: 0, y1: 1, yref: 'paper', line: { color: '#000', width: 1, dash: 'dot' } }];
    l.annotations = [{ x: '2022H2', y: 1, yref: 'paper', text: 'ChatGPT (Nov 2022)', showarrow: false, xanchor: 'left', yanchor: 'top', font: { size: 10 } }];
    l.legend = { orientation: 'h', y: -0.22, yanchor: 'top', font: { size: 10.5 } }; l.margin.b = 120;
    return { data: data, layout: l };
  }

  /* ---------- Explorer: theme x year x parliament ---------- */
  function exKey(ver, out) { return ver + '_' + out + '_z'; }
  // 'all' does not depend on the tagging, and 'untagged' is only computed for loose tags: both always read the loose rows.
  function tagFor(theme, tag) { return theme === 'all' || theme === 'untagged' ? 'loose' : tag; }
  function exThemes(rows) {
    var labs = themeLabels(rows);
    return THEME_ORDER.filter(function (t) { return labs[t] !== undefined; }).map(function (t) {
      return { id: t, label: t === 'all' ? 'All substantive speeches' : t === 'untagged' ? 'Untagged (no theme, loose tags)' : labs[t] };
    });
  }
  function exYears(rows) { var s = {}; rows.forEach(function (r) { s[r.year] = 1; }); return Object.keys(s).map(Number).sort(function (a, b) { return a - b; }); }
  function buildExLine(rows, theme, out, ver, tag, year, themeLabel) {
    var k = exKey(ver, out);
    var data = PARL.map(function (p) {
      var pts = rows.filter(function (r) { return r.source === p && r.theme === theme && r.tagging === tagFor(theme, tag); }).sort(function (a, b) { return a.year - b.year; });
      var st = STYLE[p];
      return { type: 'scatter', mode: 'lines+markers', name: NAME[p], x: pts.map(function (r) { return r.year; }), y: pts.map(function (r) { return r[k]; }),
        customdata: pts.map(function (r) { return r.n; }), opacity: p === 'italy' ? 0.7 : 1,
        line: { color: st.color, dash: st.dash, width: 2.2 },
        marker: { symbol: st.symbol, size: 6, color: st.color, opacity: pts.map(function (r) { return r.n < MIN_N ? 0.25 : 1; }) },
        hovertemplate: NAME[p] + '<br>%{x}: %{y:.3f} SD<br>n = %{customdata}<extra></extra>' };
    });
    var l = base(themeLabel + ': ' + OUT_LABEL[out] + ' (' + ver + ') by year', 380);
    l.showlegend = false; l.yaxis = { title: { text: 'SD of own parliament' }, zeroline: true }; l.xaxis = { title: { text: 'year' } };
    l.shapes = [{ type: 'line', x0: year, x1: year, y0: 0, y1: 1, yref: 'paper', line: { color: '#000', width: 1, dash: 'dot' } }];
    return { data: data, layout: l };
  }
  function buildExHeat(rows, parl, out, ver, tag, themes) {
    var k = exKey(ver, out);
    var sel = rows.filter(function (r) { return r.source === parl && r.tagging === tagFor(r.theme, tag); });
    var years = exYears(sel);
    var cell = {}; sel.forEach(function (r) { cell[r.theme + '|' + r.year] = r; });
    var z = themes.map(function (t) { return years.map(function (y) { var r = cell[t.id + '|' + y]; return r && r.n >= MIN_N ? r[k] : null; }); });
    var n = themes.map(function (t) { return years.map(function (y) { var r = cell[t.id + '|' + y]; return r ? r.n : 0; }); });
    var data = [{ type: 'heatmap', z: z, x: years, y: themes.map(function (t) { return t.label; }), customdata: n, colorscale: 'RdBu', zmid: 0,
      hoverongaps: false, colorbar: { thickness: 10, title: { text: 'SD' } }, hovertemplate: '%{y}<br>%{x}: %{z:.3f} SD<br>n = %{customdata}<extra></extra>' }];
    var l = base(NAME[parl] + ': every theme by year', 440);
    l.yaxis = { autorange: 'reversed', automargin: true }; l.xaxis = { title: { text: 'year' } }; l.margin.l = 10;
    return { data: data, layout: l };
  }
  function buildExBar(rows, year, out, ver, tag, themes) {
    var k = exKey(ver, out);
    var data = PARL.map(function (p) {
      var cell = {}; rows.forEach(function (r) { if (r.source === p && r.tagging === tagFor(r.theme, tag) && r.year === year) cell[r.theme] = r; });
      var st = STYLE[p];
      return { type: 'bar', orientation: 'h', name: NAME[p], y: themes.map(function (t) { return t.label; }),
        x: themes.map(function (t) { return cell[t.id] ? cell[t.id][k] : null; }),
        customdata: themes.map(function (t) { return cell[t.id] ? cell[t.id].n : 0; }),
        marker: { color: st.color, opacity: themes.map(function (t) { return cell[t.id] && cell[t.id].n >= MIN_N ? 1 : 0.25; }),
          line: { color: '#000', width: 0.5 }, pattern: { fillmode: 'overlay', shape: st.pattern, fgcolor: '#000', size: 4, solidity: 0.25 } },
        hovertemplate: NAME[p] + '<br>%{y}: %{x:.3f} SD<br>n = %{customdata}<extra></extra>' };
    });
    var l = base('All themes in ' + year + ' (' + OUT_LABEL[out] + ', ' + ver + ')', 520);
    l.barmode = 'group'; l.yaxis = { autorange: 'reversed', automargin: true }; l.xaxis = { title: { text: 'SD of own parliament' }, zeroline: true };
    l.showlegend = false; l.margin.l = 10; l.margin.b = 56; // the explorer's own legend sits above the charts
    return { data: data, layout: l };
  }

  // Within-theme trend per parliament (F4_full_theme_slopes: loose tags, length + coverage + format era, CI by year).
  // The explorer's 'untagged' is theme '00' in that table; 'all' has no within-theme slope.
  function themeSlopes(rows, theme, out, ver) {
    if (theme === 'all') return [];
    var id = theme === 'untagged' ? '00' : theme;
    return PARL.map(function (p) {
      var r = rows.filter(function (x) { return x.source === p && x.theme === id && x.outcome === out && x.version === ver; })[0];
      return r ? { source: p, slope: r.slope_sd, lo: r.sd_lo, hi: r.sd_hi, n: r.n, above: r.sd_lo > 0, below: r.sd_hi < 0 } : null;
    }).filter(function (x) { return x; });
  }


  /* ---------- The chamber: 100 seats per parliament, lit = share of high-intensity speeches that year ---------- */
  // F1b_share_emotional: share of substantive speeches above the parliament's own base-period 75th percentile.
  // T0 arousal is the row that gives the UK numbers quoted in FINDINGS (25.9 % in 1988, 38.5 % in 2019).
  var CH_SCORE = 'T0 arousal';
  var CH_ORDER = ['uk_commons', 'assemblee', 'senat', 'us_congress', 'italy'];
  var CH_ID = { uk_commons: 'uk', assemblee: 'an', senat: 'se', us_congress: 'us', italy: 'it' };
  var CH_KIND = { uk_commons: 'benches', assemblee: 'hemi', senat: 'hemi', us_congress: 'house', italy: 'hemi' };
  var CH_NAME = { uk_commons: 'UK Commons', assemblee: 'Assemblée nationale', senat: 'Sénat', us_congress: 'US Congress', italy: 'Italy (Camera)' };
  function chamberRow(rows, src, year) {
    return rows.filter(function (r) { return r.source === src && r.score === CH_SCORE && r.year === year; })[0] || null;
  }
  function chamberSeats(rows, src, year) {
    var r = chamberRow(rows, src, year);
    return r ? { lit: Math.round(100 * r.share), share: r.share, lo: r.lo, hi: r.hi, n: r.n, base: r.base_years } : null;
  }
  function chamberYears(rows) {
    var ys = rows.filter(function (r) { return r.score === CH_SCORE; }).map(function (r) { return r.year; });
    var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), out = [];
    for (var y = lo; y <= hi; y++) out.push(y);
    return out;
  }
  function chamberSpan(rows, src) {
    var ys = rows.filter(function (r) { return r.source === src && r.score === CH_SCORE; }).map(function (r) { return r.year; });
    return [Math.min.apply(null, ys), Math.max.apply(null, ys)];
  }
  // Seat positions in a 240 x 140 box, in the order they light up. Hemicycles: 5 rows (12+16+20+24+28 = 100),
  // radial aisles (4 for the French and Italian chambers, 1 central aisle for the US House), filled left to right.
  // Commons: two facing blocks of benches (5 rows x 10 seats each side), filled from the Speaker's end.
  function seatLayout(kind) {
    var seats = [];
    if (kind === 'benches') {
      for (var k = 0; k < 10; k++) for (var row = 0; row < 5; row++) {
        var x = 52 + k * 18.6;
        seats.push({ x: x, y: 86 + row * 11, k: k, row: row, side: 0 });   // government benches (below the floor)
        seats.push({ x: x, y: 54 - row * 11, k: k, row: row, side: 1 });   // opposition benches (above the floor)
      }
      seats.sort(function (a, b) { return a.k - b.k || a.row - b.row || a.side - b.side; });
      return seats.map(function (s) { return { x: +s.x.toFixed(2), y: s.y }; });
    }
    var radii = [46, 62, 78, 94, 110], counts = [12, 16, 20, 24, 28], cx = 120, cy = 126;
    var gaps = kind === 'house' ? 1 : 4, g = kind === 'house' ? 0.11 : 0.07, eff = Math.PI - gaps * g, wedge = eff / (gaps + 1);
    radii.forEach(function (rad, i) {
      for (var j = 0; j < counts[i]; j++) {
        var t = (j + 0.5) / counts[i] * eff, w = Math.min(gaps, Math.floor(t / wedge)), ang = Math.PI - (t + w * g);
        seats.push({ x: +(cx + rad * Math.cos(ang)).toFixed(2), y: +(cy - rad * Math.sin(ang)).toFixed(2), ang: ang, rad: rad });
      }
    });
    seats.sort(function (a, b) { return b.ang - a.ang || a.rad - b.rad; });
    return seats.map(function (s) { return { x: s.x, y: s.y }; });
  }
  function chamberSVG(kind) {
    var deco = kind === 'benches'
      ? [0, 1, 2, 3, 4].map(function (r) { return '<rect class="bench" x="42" y="' + (81 + r * 11) + '" width="186" height="10"/><rect class="bench" x="42" y="' + (49 - r * 11) + '" width="186" height="10"/>'; }).join('') +
        '<rect class="dais" x="8" y="62" width="14" height="16"/><rect class="table" x="90" y="65" width="100" height="10"/>'
      : (kind === 'house' ? '<rect class="dais" x="96" y="128" width="48" height="9"/>' : '<rect class="dais" x="104" y="128" width="32" height="8"/>');
    var seats = seatLayout(kind).map(function (s, i) { return '<circle class="seat" data-i="' + (i + 1) + '" cx="' + s.x + '" cy="' + s.y + '" r="4.4"/>'; }).join('');
    return '<svg viewBox="0 0 240 140" role="img" focusable="false">' + deco + seats + '</svg>';
  }

  var API = { PARL: PARL, NAME: NAME, STYLE: STYLE, FILES: FILES, buildYear: buildYear, buildAsm: buildAsm, buildGel: buildGel,
    buildSpec: buildSpec, specShares: specShares, buildGaps: buildGaps, buildReact: buildReact, buildLLM: buildLLM, exThemes: exThemes,
    exYears: exYears, buildExLine: buildExLine, buildExHeat: buildExHeat, buildExBar: buildExBar, themeSlopes: themeSlopes,
    CH_SCORE: CH_SCORE, CH_ORDER: CH_ORDER, CH_ID: CH_ID, CH_KIND: CH_KIND, chamberRow: chamberRow, chamberSeats: chamberSeats,
    chamberYears: chamberYears, chamberSpan: chamberSpan, seatLayout: seatLayout, chamberSVG: chamberSVG };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  root.HK38 = API;

  /* ---------- Page wiring (browser only) ---------- */
  if (typeof document === 'undefined' || !document.getElementById) return;
  var CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };
  var cache = {};
  function el(id) { return document.getElementById(id); }
  function fail(id, msg) { var e = el(id); if (e) { e.textContent = msg; e.style.display = 'block'; } }
  function load(key) {
    if (!cache[key]) cache[key] = fetch(FILES[key]).then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status + ' for ' + FILES[key]); return r.json(); });
    return cache[key];
  }
  // The status line comes from the data file; T1 is called "our" score on the page.
  function status(key, d) { var s = document.querySelector('[data-status="' + key + '"]'); if (s && d && d.status) s.textContent = 'Data: ' + d.status.replace(/T1 = \w+'s /, 'T1 = our '); }
  // Chart text, grid and marker lines follow the page theme (light or dark), read from the CSS variables.
  function themed(l) {
    var cs = root.getComputedStyle ? root.getComputedStyle(document.documentElement) : null;
    var fg = (cs && cs.getPropertyValue('--fg').trim()) || '#1b1b1f', grid = (cs && cs.getPropertyValue('--line').trim()) || '#dddddd';
    l.font = Object.assign({}, l.font, { color: fg });
    if (l.title && l.title.font) l.title.font.color = fg;
    ['xaxis', 'yaxis'].forEach(function (a) { l[a] = Object.assign({ gridcolor: grid, zerolinecolor: fg, linecolor: grid }, l[a] || {}); });
    (l.shapes || []).forEach(function (sh) { if (sh.line && sh.line.color === '#000') sh.line.color = fg; });
    (l.annotations || []).forEach(function (an) { an.font = Object.assign({}, an.font, { color: fg }); });
    return l;
  }
  function draw(id, fig) {
    var e = el(id);
    if (fig.layout.height) e.style.height = fig.layout.height + 'px'; // the box must be as tall as the chart, or it overlaps the next one
    Plotly.react(e, fig.data, themed(fig.layout), CFG);
  }
  function on(ids, fn) { ids.forEach(function (i) { var e = el(i); e.addEventListener(e.type === 'range' ? 'input' : 'change', fn); }); }
  function guard(errId, fn) { return function () { try { fn(); } catch (e) { fail(errId, 'Chart error: ' + e.message); if (root.console) console.error(e); } }; }


  /* ---------- The chamber (plain SVG, no chart library) ---------- */
  load('chamber').then(function (d) {
    status('chamber', d);
    var rows = d.rows, years = chamberYears(rows), slider = el('ch-year'), btn = el('ch-play'), timer = null;
    CH_ORDER.forEach(function (p) { el('ch-svg-' + CH_ID[p]).innerHTML = chamberSVG(CH_KIND[p]); });
    slider.min = years[0]; slider.max = years[years.length - 1]; slider.step = 1;
    var pc = function (x) { return (100 * x).toFixed(1); };
    var show = function () {
      var year = +slider.value;
      el('ch-yearlabel').textContent = year;
      CH_ORDER.forEach(function (p) {
        var id = CH_ID[p], c = chamberSeats(rows, p, year), box = el('ch-svg-' + id), svg = box.querySelector('svg');
        var seats = svg.querySelectorAll('.seat');
        for (var i = 0; i < seats.length; i++) seats[i].classList.toggle('on', !!c && i < c.lit);
        box.classList.toggle('nodata', !c);
        if (c) {
          el('ch-num-' + id).innerHTML = '<b>' + c.lit + '</b> of 100 speeches high-intensity in ' + year;
          el('ch-meta-' + id).innerHTML = 'share ' + pc(c.share) + ' % [' + pc(c.lo) + ', ' + pc(c.hi) + '], <span class="nowrap">n = ' + c.n.toLocaleString('en') + ';</span> <span class="nowrap">base years ' + c.base + '</span>';
          svg.setAttribute('aria-label', CH_NAME[p] + ', ' + year + ': ' + c.lit + ' of 100 speeches high-intensity (share ' + pc(c.share) + ' %)');
        } else {
          var sp = chamberSpan(rows, p);
          el('ch-num-' + id).textContent = 'No data for ' + year;
          el('ch-meta-' + id).textContent = 'data cover ' + sp[0] + ' to ' + sp[1];
          svg.setAttribute('aria-label', CH_NAME[p] + ', ' + year + ': no data');
        }
      });
    };
    var stop = function () { if (timer) { clearInterval(timer); timer = null; } btn.textContent = 'Play ' + years[0] + ' to ' + years[years.length - 1]; btn.setAttribute('aria-pressed', 'false'); };
    btn.addEventListener('click', function () {
      if (timer) { stop(); return; }
      if (+slider.value >= years[years.length - 1]) slider.value = years[0];
      btn.textContent = 'Pause'; btn.setAttribute('aria-pressed', 'true');
      show();
      timer = setInterval(function () {
        if (+slider.value >= years[years.length - 1]) { stop(); return; }
        slider.value = +slider.value + 1; show();
      }, 600);
    });
    slider.addEventListener('input', function () { stop(); show(); });
    slider.value = 2019; stop(); show();
  }).catch(function (e) { fail('ch-err', 'Could not load the data: ' + e.message + '.'); });

  if (typeof Plotly === 'undefined') {
    ['f1-err', 'f9-err', 'f2-err', 'f3-err', 'f4-err', 'f5-err', 'f6-err', 'ex-err'].forEach(function (i) { fail(i, 'The chart library could not be loaded (it needs internet). Reload the page.'); });
    return;
  }
  var FILE_HINT = ' If you opened the file directly, serve the folder instead: python3 -m http.server --directory docs';

  Promise.all([load('year'), load('slopes')]).then(function (d) {
    status('year', d[0]);
    var f = guard('f1-err', function () { draw('f1-plot', buildYear(d[0].rows, d[1].rows, el('f1-out').value, el('f1-ver').value)); });
    on(['f1-out', 'f1-ver'], f); f();
  }).catch(function (e) { fail('f1-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  load('asm').then(function (d) {
    status('asm', d);
    var f = guard('f9-err', function () { draw('f9-plot', buildAsm(d.rows, el('f9-out').value)); });
    on(['f9-out'], f); f();
  }).catch(function (e) { fail('f9-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  load('gel').then(function (d) {
    status('gel', d);
    var f = guard('f2-err', function () { draw('f2-plot', buildGel(d.rows, el('f2-out').value, el('f2-ver').value)); });
    on(['f2-out', 'f2-ver'], f); f();
  }).catch(function (e) { fail('f2-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  Promise.all([load('spec'), load('specsum')]).then(function (d) {
    status('spec', d[0]);
    // Badges: arousal, the specifications with the two Task 2 scores (T0, T1), as in the paper.
    el('f3-badges').innerHTML = PARL.map(function (p) {
      var r = d[1].rows.filter(function (x) { return x.source === p && x.outcome === 'A'; })[0];
      return r ? '<span class="badge">' + NAME[p] + ': <b>' + pct(r.share_pos_sig_t0t1) + '</b> of ' + r.n_specs_t0t1 + ' with CI above 0</span>' : '';
    }).join('');
    PARL.forEach(function (p) { el('f3-src').add(new Option(NAME[p], p)); });
    el('f3-src').value = 'uk_commons';
    var f = guard('f3-err', function () { draw('f3-plot', buildSpec(d[0].rows, el('f3-src').value, el('f3-out').value, el('f3-t2').checked)); });
    on(['f3-src', 'f3-out', 'f3-t2'], f); f();
  }).catch(function (e) { fail('f3-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  load('gaps').then(function (d) {
    status('gaps', d);
    var f = guard('f4-err', function () { draw('f4-plot', buildGaps(d.rows, el('f4-out').value, el('f4-ver').value, el('f4-tag').value)); });
    on(['f4-out', 'f4-ver', 'f4-tag'], f); f();
  }).catch(function (e) { fail('f4-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  load('react').then(function (d) {
    status('react', d);
    var f = guard('f5-err', function () { draw('f5-plot', buildReact(d.rows, el('f5-ver').value)); });
    on(['f5-ver'], f); f();
  }).catch(function (e) { fail('f5-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  load('llm').then(function (d) {
    status('llm', d);
    var f = guard('f6-err', function () { draw('f6-plot', buildLLM(d.rows, el('f6-src').value)); });
    on(['f6-src'], f); f();
  }).catch(function (e) { fail('f6-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });

  Promise.all([load('explorer'), load('tslopes')]).then(function (dd) {
    var d = dd[0], ts = dd[1].rows;
    status('explorer', d);
    var rows = d.rows, themes = exThemes(rows), years = exYears(rows);
    themes.forEach(function (t) { el('ex-theme').add(new Option(t.label, t.id)); });
    el('ex-theme').value = '09';
    PARL.forEach(function (p) { el('ex-parl').add(new Option(NAME[p], p)); });
    el('ex-parl').value = 'uk_commons';
    var yr = el('ex-year'); yr.min = years[0]; yr.max = years[years.length - 1]; yr.step = 1; yr.value = 2016;
    el('ex-legend').innerHTML = PARL.map(function (p) { var s = STYLE[p];
      return '<span><svg viewBox="0 0 34 12" aria-hidden="true"><line x1="1" y1="6" x2="33" y2="6" stroke="' + s.color + '" stroke-width="3" stroke-dasharray="' + DASHCSS[s.dash] + '"/></svg>' + NAME[p] + '</span>'; }).join('');
    var label = function () { var t = el('ex-theme'); return t.options[t.selectedIndex].text; };
    var slopes = function () {
      var th = el('ex-theme').value, out = el('ex-out').value, ver = el('ex-ver').value;
      var s = themeSlopes(ts, th, out, ver);
      el('ex-slopes').innerHTML = s.length ? 'Trend within "' + label() + '", ' + OUT_LABEL[out] + ' (' + ver + '), SD per decade: ' + s.map(function (x) {
        var v = fmt(x.slope) + ' [' + fmt(x.lo) + ', ' + fmt(x.hi) + ']';
        return '<span class="badge">' + NAME[x.source] + ': ' + (x.above ? '<b>' + v + '</b>' : v) + ', n = ' + x.n.toLocaleString('en') + '</span>';
      }).join('') : 'Pick a theme to see each parliament\'s trend within it.';
    };
    var lineAndBar = guard('ex-err', function () {
      var out = el('ex-out').value, ver = el('ex-ver').value, tag = el('ex-tag').value, year = +el('ex-year').value;
      el('ex-yearlabel').textContent = year;
      slopes();
      draw('ex-line', buildExLine(rows, el('ex-theme').value, out, ver, tag, year, label()));
      draw('ex-bar', buildExBar(rows, year, out, ver, tag, themes));
    });
    var heat = guard('ex-err', function () { draw('ex-heat', buildExHeat(rows, el('ex-parl').value, el('ex-out').value, el('ex-ver').value, el('ex-tag').value, themes)); });
    on(['ex-theme', 'ex-year'], lineAndBar);
    on(['ex-parl'], heat);
    on(['ex-out', 'ex-ver', 'ex-tag'], function () { lineAndBar(); heat(); });
    lineAndBar(); heat();
  }).catch(function (e) { fail('ex-err', 'Could not load the data: ' + e.message + '.' + FILE_HINT); });
})(typeof window !== 'undefined' ? window : this);
