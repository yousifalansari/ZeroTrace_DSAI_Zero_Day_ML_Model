// Trifold research poster (121 x 91 cm; panels 30 | 61 | 30 cm) for the DSAI 310 final project.
// Every number comes from numbers.json (exported from results/final by export_numbers.py).
// Run from poster/:  node build_poster.js   ->  ZeroTrace_Poster.pptx
const fs = require("fs");
const path = require("path");
const sharp = require("sharp");
const pptxgen = require("pptxgenjs");

const N = JSON.parse(fs.readFileSync(path.join(__dirname, "numbers.json"), "utf8"));
const n = (k) => { if (!(k in N)) throw new Error("missing number " + k); return N[k]; };

// ---------------------------------------------------------------- design tokens
const BLUE = "16478E", RED = "D02030", INK = "1C2330", MUTED = "4A5568", BG = "F3F5F9", TINT = "E7EDF6", WHITE = "FFFFFF";
const FONT = "Calibri";
const SZ = { body: 23, table: 19, caption: 17, ref: 16, bar: 34, tileNum: 50, tileLab: 18 };
const cm = (v) => v / 2.54;
const W = 121, H = 91;
const PANELS = { L: [1.3, 28.7], C: [31.3, 89.7], R: [92.3, 119.7] };   // 1.3 cm clear of each fold
const TOP = 12.6, BOTTOM = 89.6, GAP = 0.9;

let pres, slide;
function newDeck() {
  pres = new pptxgen();
  pres.defineLayout({ name: "TRIFOLD", width: cm(W), height: cm(H) });
  pres.layout = "TRIFOLD";
  pres.title = "Detecting Previously Unseen Network Attacks - DSAI 310 Poster";
  pres.author = "Yousif Alansari, Ahmed Hazeem, Sayed Ahmed";
  slide = pres.addSlide();
  slide.background = { color: BG };
}
let EXTRA = { L: 0, C: 0, R: 0 };          // extra space before each section bar (second pass)
let SECTIONS = { L: 0, C: 0, R: 0 };

// ---------------------------------------------------------------- text measurement (approximate, Calibri)
const CHAR_EM = 0.415;                                   // average glyph width in em for mixed text
function textLen(runs) { return runs.reduce((a, r) => a + r.text.length, 0); }
function lines(runs, widthCm, pt) {
  const perLine = Math.max(1, Math.floor(widthCm / ((pt / 72) * 2.54 * CHAR_EM)));
  // greedy word wrap
  const words = runs.map((r) => r.text).join("").split(/\s+/);
  let count = 1, cur = 0;
  for (const w of words) {
    if (cur + w.length + (cur ? 1 : 0) > perLine) { count++; cur = w.length; } else { cur += w.length + (cur ? 1 : 0); }
  }
  return count;
}
const lineH = (pt, spacing = 1.14) => (pt / 72) * 2.54 * spacing;

// rich text: "plain **bold** plain" -> runs
function rich(s, base = {}) {
  const out = [];
  s.split(/(\*\*[^*]+\*\*)/).forEach((part) => {
    if (!part) return;
    if (part.startsWith("**")) out.push({ text: part.slice(2, -2), options: { ...base, bold: true } });
    else out.push({ text: part, options: { ...base } });
  });
  return out;
}

// ---------------------------------------------------------------- column cursors
let cols = {};
function resetCols() {
  cols = {};
  for (const [k, [x0, x1]] of Object.entries(PANELS)) cols[k] = { key: k, x: x0, w: x1 - x0, y: TOP };
}
function sub(col, frac0, frac1, gap = 1.0) {     // sub-column inside a column, sharing its current y
  const w = col.w - gap;
  return { x: col.x + frac0 * w + (frac0 > 0 ? gap : 0), w: (frac1 - frac0) * w, y: col.y };
}

// ---------------------------------------------------------------- building blocks
function sectionBar(col, num, title) {
  if (col.y > TOP + 0.01) col.y += EXTRA[col.key];
  SECTIONS[col.key] += 1;
  const h = 2.0;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cm(col.x), y: cm(col.y), w: cm(col.w), h: cm(h),
    fill: { color: RED }, line: { color: RED }, rectRadius: 0.12, objectName: `bar-${num}` });
  slide.addText([{ text: `${num}  `, options: { bold: true } }, { text: title, options: { bold: true } }], {
    x: cm(col.x), y: cm(col.y), w: cm(col.w), h: cm(h), fontFace: FONT, fontSize: SZ.bar, color: WHITE,
    align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `bar-text-${num}` });
  col.y += h + 0.45;
}

function para(col, s, opt = {}) {
  const pt = opt.size || SZ.body;
  const runs = rich(s, { color: opt.color || INK, italic: !!opt.italic });
  const h = lines(runs, col.w - 0.2, pt) * lineH(pt) + 0.25;
  slide.addText(runs, { x: cm(col.x), y: cm(col.y), w: cm(col.w), h: cm(h), fontFace: FONT, fontSize: pt,
    align: opt.align || "left", valign: "top", margin: [0, 2, 0, 2], isTextBox: true, paraSpaceAfter: 0 });
  col.y += h + (opt.after ?? 0.35);
}

function bullets(col, items, opt = {}) {
  const pt = opt.size || SZ.body;
  const indentCm = 0.85;
  let h = 0; const runs = [];
  items.forEach((s, i) => {
    const r = rich(s, { color: INK });
    h += lines(r, col.w - indentCm - 0.2, pt) * lineH(pt) + 0.22;
    r.forEach((x, j) => {
      if (j === 0) x.options = { ...x.options, bullet: opt.numbered ? { type: "number", indent: indentCm * 28.35 } :
        { characterCode: "25A0", indent: indentCm * 28.35 }, paraSpaceAfter: 5 };
      if (j === r.length - 1 && i < items.length - 1) x.options.breakLine = true;
    });
    runs.push(...r);
  });
  slide.addText(runs, { x: cm(col.x), y: cm(col.y), w: cm(col.w), h: cm(h + 0.1), fontFace: FONT, fontSize: pt,
    color: INK, valign: "top", margin: [0, 2, 0, 2], isTextBox: true });
  col.y += h + (opt.after ?? 0.4);
}

function callout(col, s) {
  const pt = 26, pad = 0.6;
  const runs = rich(s, { color: WHITE, italic: true });
  const h = lines(runs, col.w - 2 * pad, pt) * lineH(pt) + 2 * pad;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cm(col.x), y: cm(col.y), w: cm(col.w), h: cm(h),
    fill: { color: BLUE }, line: { color: BLUE }, rectRadius: 0.15 });
  slide.addText(runs, { x: cm(col.x + pad), y: cm(col.y), w: cm(col.w - 2 * pad), h: cm(h), fontFace: FONT,
    fontSize: pt, valign: "middle", align: "left", margin: 0, isTextBox: true });
  col.y += h + 0.6;
}

function tiles(col, items, perRow, opt = {}) {
  const gap = 0.6, th = opt.h || 4.1;
  const tw = (col.w - gap * (perRow - 1)) / perRow;
  items.forEach((t, i) => {
    const r = Math.floor(i / perRow), c = i % perRow;
    const x = col.x + c * (tw + gap), y = col.y + r * (th + gap);
    const dark = t.dark !== false;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cm(x), y: cm(y), w: cm(tw), h: cm(th),
      fill: { color: dark ? BLUE : WHITE }, line: { color: BLUE, width: 2 }, rectRadius: 0.12 });
    slide.addText([{ text: t.num, options: { bold: true, fontSize: opt.numSize || SZ.tileNum, color: dark ? WHITE : RED, breakLine: true } },
                   { text: t.label, options: { fontSize: opt.labSize || SZ.tileLab, color: dark ? WHITE : INK } }], {
      x: cm(x + 0.25), y: cm(y), w: cm(tw - 0.5), h: cm(th), fontFace: FONT, align: "center", valign: "middle",
      margin: 0, isTextBox: true });
  });
  col.y += Math.ceil(items.length / perRow) * (th + gap) - gap + 0.75;
}

function table(col, header, rows, colFrac, opt = {}) {
  const pt = opt.size || SZ.table, pad = 0.18;
  const colW = colFrac.map((f) => f * col.w);
  const rowHeights = [header, ...rows].map((row, ri) => {
    const l = Math.max(...row.map((cell, ci) => lines([{ text: String(cell) }], colW[ci] - 2 * pad - 0.15, pt * (ri === 0 ? 1.04 : 1))));
    return l * lineH(pt, 1.05) + 2 * pad + 0.12;
  });
  const data = [header.map((h, ci) => ({ text: h, options: { bold: true, color: WHITE, fill: { color: BLUE },
    align: (opt.align && opt.align[ci]) || "left" } }))];
  rows.forEach((row, ri) => data.push(row.map((cell, ci) => ({ text: String(cell), options: {
    bold: ci === 0 && opt.boldFirst !== false, color: INK, fill: { color: ri % 2 ? TINT : WHITE },
    align: (opt.align && opt.align[ci]) || "left" } }))));
  slide.addTable(data, { x: cm(col.x), y: cm(col.y), w: cm(col.w), colW: colW.map(cm), rowH: rowHeights.map(cm),
    fontFace: FONT, fontSize: pt, valign: "middle", margin: cm(pad) * 72,
    border: { type: "solid", pt: 0.75, color: "C9D3E3" } });
  col.y += rowHeights.reduce((a, b) => a + b, 0) + (opt.after ?? 0.6);
}

async function image(col, file, opt = {}) {
  const meta = await sharp(file).metadata();
  const w = opt.w || col.w, h = w * meta.height / meta.width;
  const x = col.x + (col.w - w) / 2;
  slide.addImage({ path: file, x: cm(x), y: cm(col.y), w: cm(w), h: cm(h), altText: opt.alt || "" });
  col.y += h + 0.3;
  if (opt.caption) para(col, `**Fig. ${opt.fig}.** ${opt.caption}`, { size: SZ.caption, italic: true, color: MUTED, after: 0.5 });
  return h;
}

function headerBand(col, h) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: cm(col.x), y: cm(1.3), w: cm(col.w), h: cm(h),
    fill: { color: BLUE }, line: { color: BLUE }, rectRadius: 0.1 });
}

const F = (f) => path.join(__dirname, "figures", f);
const A = (f) => path.join(__dirname, "assets", f);
const space = (col, v = GAP) => { col.y += v; };

// ================================================================ build
async function build() {
  newDeck(); resetCols(); SECTIONS = { L: 0, C: 0, R: 0 };
  const HB = 10.3;   // header band height
  // ---------- headers (one per panel so nothing crosses a fold)
  const L = cols.L, C = cols.C, R = cols.R;
  headerBand(L, HB); headerBand(C, HB); headerBand(R, HB);
  {
    const meta = await sharp(A("aubh_logo_footer.png")).metadata();
    const lw = L.w - 3.0, lh = lw * meta.height / meta.width;
    slide.addImage({ path: A("aubh_logo_footer.png"), x: cm(L.x + 1.5), y: cm(1.3 + (HB - lh) / 2), w: cm(lw), h: cm(lh),
      altText: "American University of Bahrain logo" });
  }
  slide.addText([
    { text: "Detecting Previously Unseen Network Attacks:", options: { bold: true, fontSize: 64, breakLine: true } },
    { text: "A Category-Held-Out Evaluation of ML Detectors on UNSW-NB15", options: { bold: true, fontSize: 52, breakLine: true } },
    { text: " ", options: { fontSize: 12, breakLine: true } },
    { text: "Yousif Alansari (F2400202)  ·  Ahmed Hazeem (F2400204)  ·  Sayed Ahmed (F2400231)", options: { fontSize: 32, breakLine: true } },
    { text: "DSAI 310: Introduction to Data Science  ·  Dr. Maqbool Khan  ·  Fall 2026", options: { fontSize: 26 } },
  ], { x: cm(C.x + 0.8), y: cm(1.3), w: cm(C.w - 1.6), h: cm(HB), fontFace: FONT, color: WHITE, align: "center",
    valign: "middle", margin: 0, isTextBox: true, objectName: "title" });
  slide.addText([
    { text: "DSAI 310 Final Project", options: { bold: true, fontSize: 34, breakLine: true } },
    { text: "From Data to Decisions:", options: { fontSize: 26, breakLine: true } },
    { text: "Intelligent Systems for", options: { fontSize: 26, breakLine: true } },
    { text: "Real-World Challenges", options: { fontSize: 26, breakLine: true } },
    { text: " ", options: { fontSize: 10, breakLine: true } },
    { text: "College of Engineering and Computing", options: { fontSize: 22, italic: true } },
  ], { x: cm(R.x + 0.8), y: cm(1.3), w: cm(R.w - 1.6), h: cm(HB), fontFace: FONT, color: WHITE, align: "center",
    valign: "middle", margin: 0, isTextBox: true });

  // ================= LEFT PANEL
  sectionBar(L, 1, "Motivation and Problem");
  bullets(L, [
    "ML intrusion detectors report **98%+ accuracy** on UNSW-NB15 [4], [6], but only in **closed-set** tests: every attack family was also in training.",
    "Real attackers bring **new attack families**. Missing them gives false confidence; flagging too much normal traffic buries analysts in **false alarms**.",
    "We measure both: does a detector still flag a family it **never saw**, and at what **false-alarm cost**?",
  ]);
  space(L, 0.3);
  sectionBar(L, 2, "Research Question and Objectives");
  callout(L, "Can a supervised detector trained on known attack families flag an unseen family as malicious, and how far does it fall from the conventional test?");
  bullets(L, [
    "Leave each of the **9 attack categories** out of training in turn (LOACO)",
    "Compare a **Logistic Regression baseline** with **Random Forest** and **XGBoost**",
    "Compare per-category **recall (seen vs. held out)** together with the **false-positive rate**",
    "Explain **where and why** held-out attacks are missed",
  ], { numbered: true, after: 0.25 });
  para(L, "**Scope:** binary normal-vs-attack detection on the official UNSW-NB15 partitions. A benchmark proxy for novelty, **not** a deployed zero-day detector.", { size: 21, color: MUTED });
  space(L, 0.2);
  sectionBar(L, 3, "Related Work");
  table(L, ["Study", "Setting", "Key finding"], [
    ["Ahmad et al. [4]", "Closed set, RF", "98.67% binary accuracy"],
    ["Ajagbe et al. [5]", "Closed set, LR/RF/XGB", "RF, XGBoost best; LR AUC 0.70"],
    ["Moualla et al. [6]", "Closed set, official split", "98.43% multi-class accuracy"],
    ["Sarhan et al. [2]", "One family held out (RF, MLP)", "Most detected; Fuzzers only 15–20%"],
    ["Uddin et al. [3]", "1–7 families removed (RF)", "Accuracy falls 95.1% → 54.4%"],
    ["This work", "Official split, 9 holdouts, 3 models, 10 seeds", "Per-category recall + FPR + audits"],
  ], [0.26, 0.37, 0.37], { size: 19 });
  para(L, "**Gap:** no study compares, on the official partitions, each family's held-out recall with its seen recall **and** the false-alarm rate, for LR, RF and XGBoost.", { size: 21 });
  space(L, 0.2);
  sectionBar(L, 4, "Dataset and Exploration");
  para(L, `**UNSW-NB15** [1] (UNSW Canberra cyber range): official partitions with **${n("NumTrainRows")}** training and **${n("NumTestRows")}** test flows; **42 flow features** (39 numeric, 3 categorical). Target **label** (normal / attack); **attack_cat** (9 families) only builds holdouts.`, { size: 22 });
  tiles(L, [
    { num: n("NumTrainDupPct"), label: "training rows are duplicates" },
    { num: n("NumTestSeenPct"), label: "test rows also in training" },
    { num: n("NumConflictRaw"), label: "rows with conflicting labels" },
    { num: "0", label: "missing values" },
  ], 4, { h: 4.3, numSize: 38, labSize: 15.5 });
  await image(L, F("fig05_sttl_shift.png"), { w: L.w * 0.82, fig: 1, caption: `Source TTL = 254 marks ${n("NumSttlTrainAttack")} of training attacks, but also ${n("NumSttlTestNormal")} of normal test flows (vs ${n("NumSttlTrainNormal")} in training).`, alt: "sttl shares by partition" });
  sectionBar(L, 5, "Data Preparation and Features");
  bullets(L, [
    `**Clean training data:** −${n("NumTrainDup")} duplicates, −${n("NumConflictRemoved")} conflicting rows → **${n("NumTrainClean")}** rows; test set untouched`,
    "**Drop** is_ftp_login (mis-coded; r = 1.00 with ct_ftp_cmd)",
    "**Engineer 4 features:** byte ratio, packet ratio, bytes per packet, no-response flag",
    `**Prune** |r| > 0.95 pairs; **log1p** features with skew > 1; **standardise**`,
    "**One-hot** proto / service / state; values seen < 100 times → “infrequent”",
  ], { numbered: true, size: 22, after: 0.2 });
  para(L, "Steps 2–5 are fit **inside each training fold only**, so the test set never leaks into preprocessing.", { size: 21, color: MUTED });

  // ================= CENTER PANEL
  sectionBar(C, 6, "Methodology and Experimental Setup");
  await image(C, F("fig01_workflow.png"), { w: C.w * 0.8, fig: 2, caption: "End-to-end workflow. All preprocessing, tuning and threshold choices use training data only; the official test labels are used only for final scoring.", alt: "Workflow diagram" });
  {
    const a = sub(C, 0, 0.47), b = sub(C, 0.47, 1);
    table(a, ["Model", "Role", "Tuned by 3-fold CV (F1)"], [
      ["Logistic Regression", "Baseline (linear)", "C ∈ {0.1, 1, 10}; balanced weights"],
      ["Random Forest", "Non-linear", "100 trees; depth ∈ {none, 18}"],
      ["XGBoost", "Non-linear (boosting)", "150 trees; depth ∈ {4, 6}; class-weighted"],
    ], [0.3, 0.27, 0.43], { size: 19 });
    bullets(b, [
      "**E1 reference:** train on all categories → test on the full official test set",
      "**E2 LOACO:** train without category C → test on 37,000 normal + all C flows (9 runs per model)",
      "**Metrics:** recall, FPR, precision, F1, ROC-AUC, AP; 95% Wilson intervals",
      `**${n("NumSeeds")} seeds × 3 models × 10 runs = ${n("NumFitsMain")} tuned runs**; McNemar + bootstrap tests`,
    ], { size: 22, after: 0.2 });
    C.y = Math.max(a.y, b.y);
  }
  space(C, 0.3);
  sectionBar(C, 7, "Results: Seen vs. Unseen Attack Families");
  {
    const a = sub(C, 0, 0.775), b = sub(C, 0.775, 1);
    const y0 = a.y;
    await image(a, F("fig10_e2_recall_by_category.png"), { fig: 3, caption: `Held-out (E2) recall per category over ${n("NumSeeds")} seeds (bars: mean; whiskers: min–max) vs recall for the same category when seen in training (E1, black ticks).`, alt: "E2 recall by category" });
    const th = (a.y - y0 - 0.6 * 3 - 0.75) / 4;
    tiles(b, [
      { num: `${n("NumLRERecall")}–${n("NumXGBERecall")}`, label: "E1 attack recall, all three models" },
      { num: "8 of 9", label: "families still detected when unseen (recall ≥ 0.90)", dark: false },
      { num: `${n("NumXGBFuzzersRecall")}–${n("NumLRFuzzersRecall")}`, label: "held-out Fuzzers recall (0.90–0.92 when seen)" },
      { num: `≤ ${n("NumXGBMaxCatSd")}`, label: `largest per-category SD over ${n("NumSeeds")} seeds`, dark: false },
    ], 1, { h: th, numSize: 48, labSize: 18 });
    C.y = Math.max(a.y, b.y);
  }
  {
    const a = sub(C, 0, 0.5), b = sub(C, 0.5, 1);
    table(a, ["E1 (test set)", "Recall", "FPR", "F1", "AUC", "False alarms"], [
      ["Logistic Regression", n("NumLRERecall"), n("NumLREFpr"), n("NumLREFone"), n("NumLREAuc"), n("NumLREFp")],
      ["Random Forest", n("NumRFERecall"), n("NumRFEFpr"), n("NumRFEFone"), n("NumRFEAuc"), n("NumRFEFp")],
      ["XGBoost", n("NumXGBERecall"), n("NumXGBEFpr"), n("NumXGBEFone"), n("NumXGBEAuc"), n("NumXGBEFp")],
    ], [0.31, 0.12, 0.11, 0.11, 0.12, 0.23], { size: 19, align: ["left", "right", "right", "right", "right", "right"] });
    para(a, "False alarms counted on the 37,000 normal test flows; threshold 0.5; seed 42.", { size: 17, italic: true, color: MUTED });
    bullets(b, [
      `**XGBoost is best on E1** (F1 ${n("NumDFEXGBRF")} over RF; McNemar p ${n("NumPEXGBRF")})`,
      `**The ranking flips on unseen Fuzzers:** LR ${n("NumLRFuzzersRecall")} > RF ${n("NumRFFuzzersRecall")} > XGBoost ${n("NumXGBFuzzersRecall")}`,
      `Mean held-out recall **${n("NumLRSeedEtwo")} / ${n("NumRFSeedEtwo")} / ${n("NumXGBSeedEtwo")}**; the gap to E1 (${n("NumRFSeedGap")}–${n("NumLRSeedGap")}) comes mostly from Fuzzers`,
      `Not explained by duplicates: XGBoost recall **${n("NumXGBExactUnseenRecall")}** on held-out flows with no exact twin in training`,
    ], { size: 22, after: 0.2 });
    C.y = Math.max(a.y, b.y);
  }
  space(C, 0.3);
  sectionBar(C, 8, "False Alarms and Operating Thresholds");
  {
    const a = sub(C, 0, 0.42), b = sub(C, 0.42, 1);
    await image(a, F("p_threshold_roc.png"), { fig: 4, caption: "E1 ROC curves with each model's operating point at t = 0.5 and at a threshold chosen on training-only validation data.", alt: "ROC with operating points" });
    bullets(b, [
      `At t = 0.5, **${n("NumXGBEFp")}–${n("NumLREFp")}** of 37,000 normal test flows are flagged (FPR ${n("NumXGBEFpr")}–${n("NumLREFpr")})`,
      `**${n("NumLRFpShareSttl")}–${n("NumXGBFpShareSttl")} of false alarms** are normal flows with sttl = 254, a group twice as common in test as in training; removing TTL does not lower FPR`,
      `A threshold set on training-only validation (FPR ≤ 1%) cuts XGBoost to **FPR ${n("NumXGBThrFpr")} (${n("NumXGBThrFp")} alarms)** at recall ${n("NumXGBThrRecall")}`,
      `**The cost falls on unseen attacks:** mean held-out recall ${n("NumXGBThrEtwoDefRecall")} → ${n("NumXGBThrEtwoLowRecall")}; Fuzzers → ${n("NumXGBThrFuzzRecall")}`,
      "At a 1% attack base rate, **fewer than 4%** of default-threshold alerts would be real attacks",
    ], { size: 22, after: 0.35 });
    const R2 = (tag, rt, label) => [label, n(`P${tag}${rt}T`), n(`P${tag}${rt}Recall`), n(`P${tag}${rt}Fpr`),
      n(`P${tag}${rt}Fp`), n(`P${tag}${rt}E2`), n(`P${tag}${rt}Fuzz`)];
    table(b, ["Model · threshold rule", "t", "Recall", "FPR", "False alarms", "Unseen recall", "Fuzzers"], [
      R2("LR", "Def", "LR · 0.5"), R2("LR", "Low", "LR · val. FPR ≤ 1%"),
      R2("RF", "Def", "RF · 0.5"), R2("RF", "Low", "RF · val. FPR ≤ 1%"),
      R2("XGB", "Def", "XGBoost · 0.5"), R2("XGB", "Low", "XGBoost · val. FPR ≤ 1%"),
    ], [0.27, 0.08, 0.1, 0.09, 0.15, 0.17, 0.14], { size: 17,
      align: ["left", "right", "right", "right", "right", "right", "right"], after: 0.2 });
    para(b, "Models refit on 80% of training; thresholds chosen on the other 20%. Unseen recall = mean over the 9 held-out runs.", { size: 16, italic: true, color: MUTED });
    C.y = Math.max(a.y, b.y);
  }

  // ================= RIGHT PANEL
  sectionBar(R, 9, "Why Fuzzers Is Missed");
  await image(R, F("p_fuzzers_2x2.png"), { w: R.w * 0.66, fig: 5, caption: "XGBoost with Fuzzers held out: missed vs detected Fuzzers flows vs normal test traffic.", alt: "Fuzzers missed vs detected" });
  bullets(R, [
    `Missed Fuzzers are **two-way sessions**: ${n("NumFzMissedReply")} get a server reply (detected ${n("NumFzDetectedReply")}, normal ${n("NumFzNormalReply")})`,
    `**${n("NumXGBFuzzNnNormal")}** have a **normal** flow as nearest training neighbour (other families ≤ ${n("NumOtherNnNormalMax")}); XGBoost misses ${n("NumXGBFuzzMissNnNormal")} of them`,
    "TTL does not separate them: ~100% of both groups have sttl = 254",
  ], { size: 22, after: 0.2 });
  para(R, "→ These flows look like normal traffic in the features; no classifier recovers them.", { size: 20, italic: true, color: BLUE });
  sectionBar(R, 10, "Robustness Checks");
  table(R, ["Check", "Finding"], [
    [`${n("NumSeeds")} seeds (${n("NumFitsMain")} tuned runs)`, `Per-category SD ≤ ${n("NumXGBMaxCatSd")}; conclusions unchanged`],
    ["Exact / near duplicates removed", `XGB held-out recall ${n("NumXGBAbFullEtwoMean")} → ${n("NumXGBExactUnseenRecall")} / ${n("NumXGBNdHalfMeanRecall")}`],
    ["TTL and proto removed", `RF/XGB E1 FPR within 0.004; LR held-out Generic → ${n("NumLRAbNoTtlGeneric")}`],
    ["No engineered features", "Every metric within 0.011"],
    ["Isolation Forest (normal-only)", `FPR ${n("NumIfNinetynineFpr")} but recall ${n("NumIfNinetynineRecall")}; Fuzzers ${n("NumIfNinetynineFuzzRecall")}`],
    ["Speed (1 CPU thread)", `Train ${n("NumLRFitS")}–${n("NumRFFitS")} s; predict ${n("NumLRUsPerFlow")}–${n("NumRFUsPerFlow")} µs per flow`],
  ], [0.42, 0.58], { size: 17.5 });
  sectionBar(R, 11, "Ethical Considerations");
  bullets(R, [
    "**Data and privacy:** public, cited testbed dataset; flow statistics only, no payloads or personal data",
    "**Bias:** rare families have wide intervals (Worms n = 44); normal hosts with attack-like TTL draw most alarms",
    "**Errors:** a miss lets an intrusion continue; false alarms cause alert fatigue; never auto-block",
    "**Mitigations:** test set never used for tuning; training-only thresholds; audits; public code",
  ], { size: 20, after: 0.2 });
  sectionBar(R, 12, "Conclusions and Future Work");
  bullets(R, [
    "**Trust** supervised detectors for unseen attacks that **behave like known ones** (8 of 9 families)",
    "**Do not rely on them** for attacks that imitate normal sessions (Fuzzers): add session-level checks, signatures or analyst review",
    "**Set thresholds for your alert budget** and choose models on held-out recall + FPR, not E1 accuracy",
  ], { size: 20, after: 0.2 });
  para(R, "**Limitations:** one benchmark; label-based holdout; train–test shift. **Future work:** session-level features, score fusion, a second dataset with a temporal split, calibrated thresholds.", { size: 18, color: MUTED });
  sectionBar(R, 13, "Team Contributions");
  {
    const qrW = 5.4;
    const a = { x: R.x, w: R.w - qrW - 0.6, y: R.y };
    table(a, ["Member", "Contribution"], [
      ["Yousif Alansari F2400202", "Project lead and scope; research design (E1/E2 LOACO); data audit, cleaning and leakage-free pipeline; experiment framework and 300-run study; threshold, ablation, overlap and error analyses; reproducibility; figures, report, poster"],
      ["Sayed Ahmed F2400231", "Literature review and related work; Isolation Forest baseline and significance tests; ethics and conclusions; IEEE references"],
      ["Ahmed Hazeem F2400204", "Introduction and problem statement; objectives; methodology write-up; meeting log and proofreading"],
    ], [0.28, 0.72], { size: 16 });
    slide.addImage({ path: A("qr_repo.png"), x: cm(R.x + R.w - qrW), y: cm(R.y + 0.2), w: cm(qrW), h: cm(qrW), altText: "QR code to the GitHub repository" });
    slide.addText([{ text: "Scan", options: { bold: true, color: RED } }, { text: " for code, data and report", options: { color: INK } }], {
      x: cm(R.x + R.w - qrW - 0.4), y: cm(R.y + qrW + 0.3), w: cm(qrW + 0.8), h: cm(1.5), fontFace: FONT, fontSize: 15,
      align: "center", valign: "top", margin: 0, isTextBox: true });
    R.y = Math.max(a.y, R.y + qrW + 2.3);
  }
  sectionBar(R, 14, "References and Acknowledgements");
  para(R, "**Acknowledgements:** Dr. Maqbool Khan; College of Engineering and Computing, AUBH; UNSW Canberra Cyber Range Lab (dataset).", { size: SZ.ref, after: 0.15 });
  para(R, "[1] N. Moustafa and J. Slay, “UNSW-NB15: A comprehensive data set for network intrusion detection systems,” MilCIS, 2015.  [2] M. Sarhan et al., “From zero-shot machine learning to zero-day attack detection,” Int. J. Inf. Secur., 2023.  [3] M. A. Uddin et al., “usfAD based effective unknown attack detection focused IDS framework,” Sci. Rep., 2024.  [4] M. Ahmad et al., “Intrusion detection in IoT using supervised ML ... UNSW-NB15,” EURASIP JWCN, 2021.  [5] S. A. Ajagbe et al., “Intrusion detection: A comparison study of ML models using unbalanced dataset,” SN Comput. Sci., 2024.  [6] S. Moualla et al., “Improving the performance of ML-based NIDS on the UNSW-NB15 dataset,” Comput. Intell. Neurosci., 2021.", { size: SZ.ref, after: 0 });

  return Object.fromEntries(Object.entries(cols).map(([k, c]) => [k, c.y]));
}

async function save() {
  // pptxgenjs writes an extra <a:pPr> between runs of one paragraph when only the first run carries a bullet;
  // that element is invalid there and makes viewers drop the bullet, so remove it.
  const JSZip = require("jszip");
  const buf = await pres.write({ outputType: "nodebuffer" });
  const zip = await JSZip.loadAsync(buf);
  let xml = await zip.file("ppt/slides/slide1.xml").async("string");
  const before = xml.length;
  xml = xml.replace(/(<\/a:r>)<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g, "$1");
  zip.file("ppt/slides/slide1.xml", xml);
  const clean = new JSZip();                        // copy file entries only (no folder entries in the package)
  for (const [name, f] of Object.entries(zip.files)) {
    if (!f.dir) clean.file(name, await f.async("nodebuffer"), { createFolders: false });
  }
  const outBuf = await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" });
  if (outBuf.length < 100000) throw new Error("output unexpectedly small: " + outBuf.length);
  fs.writeFileSync(path.join(__dirname, "ZeroTrace_Poster.pptx"), outBuf);
  console.log(`wrote ZeroTrace_Poster.pptx (removed ${(before - xml.length)} bytes of stray paragraph properties)`);
}

(async () => {
  const ends = await build();                                   // pass 1: measure
  for (const k of Object.keys(ends)) {
    const slack = BOTTOM - ends[k];
    EXTRA[k] = SECTIONS[k] > 1 ? Math.max(0, slack / (SECTIONS[k] - 1)) : 0;   // spread leftover space; never overlap
  }
  const final = await build();                                  // pass 2: draw with even spacing
  for (const [k, y] of Object.entries(final)) console.log(`${k} panel ends at y = ${y.toFixed(1)} cm (limit ${BOTTOM}); section spacing ${EXTRA[k] >= 0 ? "+" : ""}${EXTRA[k].toFixed(2)} cm`);
  await save();
})();
