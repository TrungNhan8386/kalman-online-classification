// Single-slide A2 portrait poster of Team 4, built only from poster/content.md
// (Tài + Khang, issue #6) and the figures/tables merged on main.
// Usage (from the repo root): NODE_PATH=<dir with pptxgenjs> PPTX_SKILL=<dir with scripts/apply_theme.js> node poster/build_poster.js poster/4.pptx
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));

const REPO = path.resolve(__dirname, "..");
const FIG = (f) => path.join(REPO, "results", "figures", f);
const OUT = process.argv[2] || "4.pptx";
const RUN = (id) => `https://forge.coreweave.com/wandb/nhan-ng-hcmus/kalman-online-classification/runs/${id}`;

const THEME = {
  name: "Kalman Poster", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2A33", lt1: "FFFFFF", dk2: "0B2F5B", lt2: "EEF3F9", accent1: "0B2F5B", accent2: "F2A541",
            accent3: "1565A7", accent4: "C8553D", accent5: "7F9CC0", accent6: "5B6770", hlink: "1565A7", folHlink: "1565A7" },
};
const HEX = { teal: "1565A7", amber: "F2A541", green: "1565A7", red: "C8553D", grid: "C8D5E6", muted: "5B6770",
              ink: "1B2A33", tint: "EEF3F9", cream: "FDF3E3", mint: "DCEAF8", rose: "FBEDEA", white: "FFFFFF" };

const pres = new pptxgen();
pres.defineLayout({ name: "A2P", width: 16.54, height: 23.39 });
pres.layout = "A2P";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Nhóm 4 — Poster: Một γ cho tất cả?";
pres.author = "Nhóm 4";
const C = pres.SchemeColor;
const s = pres.addSlide();
s.background = { color: HEX.white };

const W = 16.54, M = 0.55, CW = W - 2 * M;

// ---------- mini markup: **bold**, *italic*, [label](url), _{sub}, _x, ^{sup} ----------
function sub(str, base) {
  const out = [];
  for (const p of str.split(/(_\{[^}]*\}|\^\{[^}]*\}|_[A-Za-z0-9])/)) {
    if (!p) continue;
    if (p.startsWith("_{")) out.push({ text: p.slice(2, -1), options: { ...base, subscript: true } });
    else if (p.startsWith("^{")) out.push({ text: p.slice(2, -1), options: { ...base, superscript: true } });
    else if (p.length === 2 && p[0] === "_") out.push({ text: p[1], options: { ...base, subscript: true } });
    else out.push({ text: p, options: { ...base } });
  }
  return out;
}
function parse(str, base = {}) {
  const out = [];
  for (const a of str.split(/(\[[^\]]+\]\([^)]+\))/)) {
    if (!a) continue;
    const lk = a.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
    if (lk) { out.push(...sub(lk[1], { ...base, color: C.hyperlink, hyperlink: { url: lk[2] } })); continue; }
    for (const b of a.split(/(\*\*[^*]+\*\*)/)) {
      if (!b) continue;
      if (b.startsWith("**")) { out.push(...sub(b.slice(2, -2), { ...base, bold: true })); continue; }
      for (const c of b.split(/(\*[^*]+\*)/)) {
        if (!c) continue;
        if (c.startsWith("*") && c.length > 2) out.push(...sub(c.slice(1, -1), { ...base, italic: true }));
        else out.push(...sub(c, base));
      }
    }
  }
  return out;
}
// paras: array of strings or {t, o} (o = run/paragraph options for that paragraph)
function runs(paras, base = {}) {
  const out = [];
  paras.forEach((p, i) => {
    const t = typeof p === "string" ? p : p.t;
    const o = typeof p === "string" ? {} : p.o || {};
    const { bullet, paraSpaceAfter, paraSpaceBefore, indentLevel, ...runOpts } = o;
    const r = parse(t, { ...base, ...runOpts });
    Object.assign(r[0].options, Object.fromEntries(Object.entries({ bullet, paraSpaceAfter, paraSpaceBefore, indentLevel }).filter(([, v]) => v !== undefined)));
    if (i < paras.length - 1) r[r.length - 1].options.breakLine = true;
    out.push(...r);
  });
  return out;
}
const text = (paras, opts) =>
  s.addText(runs(Array.isArray(paras) ? paras : [paras], { fontSize: opts.fontSize || 13, color: opts.color || C.text1 }),
            { isTextBox: true, margin: 0, valign: "top", fontFace: "Calibri", ...opts });
const box = (x, y, w, h, fill, name, line) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill },
    line: line ? { color: line, width: 1.25 } : { color: fill }, objectName: name });
const B = (t, extra = {}) => ({ t, o: { bullet: { indent: 14 }, paraSpaceAfter: 3, ...extra } });

// ---------- header ----------
s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 2.35, fill: { color: HEX.teal }, line: { color: HEX.teal }, objectName: "header" });
text("Một γ cho tất cả? Kiểm chứng giả định quên của Kalman Filter cho phân loại online không dừng",
     { x: M, y: 0.28, w: CW, h: 1.25, fontSize: 36, bold: true, fontFace: "Cambria", color: C.background1, valign: "middle", objectName: "title" });
text([
  { t: "Phê bình và thực nghiệm trên paper của Titsias et al., ICLR 2024 [1] · **Nhóm 4:** Trần Phước Tài · Nguyễn Đặng Hoàng Khang · Nguyễn Trần Trung Nhân", o: { fontSize: 17 } },
  { t: "Nhập môn Học máy, ĐH KHTN – ĐHQG-HCM · Code: github.com/TrungNhan8386/kalman-online-classification · W&B: nhan-ng-hcmus/kalman-online-classification", o: { fontSize: 15, color: "F6D49A" } },
], { x: M, y: 1.58, w: CW, h: 0.65, color: C.background1, objectName: "subtitle" });

// ---------- method ----------
const y0 = 2.62, topH = 4.35, mW = 9.45;
box(M, y0, mW, topH, HEX.tint, "method-card");
text("Phương pháp [1] trong một khung", { x: M + 0.25, y: y0 + 0.15, w: mW - 0.5, h: 0.4, fontSize: 19, bold: true, fontFace: "Cambria", color: C.accent1 });
const steps = ["φ(x_n)", "Predict", "p(y_n | y_{1:n−1})", "Nhận y_n · Update", "Học γ"];
const bw = 1.55, gap = 0.335, bx0 = M + 0.25, by = y0 + 0.68, bh = 0.62;
steps.forEach((st, i) => {
  const x = bx0 + i * (bw + gap);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: by, w: bw, h: bh, rectRadius: 0.08,
    fill: { color: i === 4 ? HEX.amber : HEX.teal }, line: { color: i === 4 ? HEX.amber : HEX.teal }, objectName: "flow-box" + i });
  s.addText(runs([st], { fontSize: 13, bold: true, color: i === 4 ? C.text1 : C.background1 }),
            { x, y: by, w: bw, h: bh, margin: 0.03, align: "center", valign: "middle", fontFace: "Calibri", isTextBox: true, objectName: "flow-text" + i });
  if (i < 4) s.addShape(pres.shapes.LINE, { x: x + bw + 0.04, y: by + bh / 2, w: gap - 0.08, h: 0,
    line: { color: HEX.teal, width: 2, endArrowType: "triangle" }, objectName: "flow-arrow" + i });
});
// loop back: last box -> first box ("bước sau")
const lx1 = bx0 + 4 * (bw + gap) + bw / 2, lx0 = bx0 + bw / 2, ly = by + bh + 0.22;
s.addShape(pres.shapes.LINE, { x: lx1, y: by + bh, w: 0, h: 0.22, line: { color: HEX.muted, width: 1.5 }, objectName: "loop1" });
s.addShape(pres.shapes.LINE, { x: lx0, y: ly, w: lx1 - lx0, h: 0, line: { color: HEX.muted, width: 1.5 }, objectName: "loop2" });
s.addShape(pres.shapes.LINE, { x: lx0, y: by + bh + 0.02, w: 0, h: 0.2, flipV: true, line: { color: HEX.muted, width: 1.5, endArrowType: "triangle" }, objectName: "loop3" });
s.addText("bước n + 1", { x: (lx0 + lx1) / 2 - 0.8, y: ly - 0.01, w: 1.6, h: 0.25, fontSize: 11, italic: true, color: C.accent6,
  align: "center", fill: { color: HEX.tint }, margin: 0, isTextBox: true, fontFace: "Calibri", objectName: "loop-label" });

const colW = (mW - 0.75) / 2;
text([
  B("**Mô hình.** Lớp cuối tuyến tính W ∈ ℝ^{m×K} trên đặc trưng cố định φ(x) ∈ ℝ^{m}; trọng số trôi theo w_n = γ w_{n−1} + √(1−γ²) ε_n, ε_n ~ N(0, σ_w² I)."),
  B("**Predict.** M⁻ = γM, A⁻ = γ²A + (1−γ²)σ_w² I: γ < 1 “quên” bằng cách kéo posterior về prior."),
], { x: M + 0.25, y: y0 + 1.72, w: colW, h: 1.85, fontSize: 14 });
text([
  B("**Update.** Lọc Kalman, likelihood Gauss cho nhãn one-hot; A dùng chung cho K lớp nên O(Km + m²) mỗi mẫu."),
  B("**Học γ.** γ = exp(−δ/2), δ ≥ 0; mỗi bước δ ← max(0, δ + ρ ∂log p(y_n | y_{1:n−1})/∂δ), gradient ước lượng Monte Carlo."),
], { x: M + 0.5 + colW, y: y0 + 1.72, w: colW, h: 1.85, fontSize: 14 });
box(M + 0.25, y0 + topH - 0.78, mW - 0.5, 0.6, HEX.cream, "key-callout");
text("**Điểm mấu chốt:** γ là **một số vô hướng** áp cho **mọi** trọng số (→ W1), và được học bằng **SGD một mẫu có chiếu δ ≥ 0** (→ W2).",
     { x: M + 0.4, y: y0 + topH - 0.78, w: mW - 0.8, h: 0.6, fontSize: 13.5, valign: "middle" });

// ---------- strengths ----------
const sx = M + mW + 0.3, sW = W - M - sx;
text("Điểm mạnh", { x: sx, y: y0 + 0.02, w: sW, h: 0.4, fontSize: 19, bold: true, fontFace: "Cambria", color: C.accent1 });
const strengths = [
  ["15×", "Rẻ hơn lọc đầy đủ",
   "Kalman cập nhật thẳng A, O(Km + m²) mỗi mẫu; Bayesian Forgetting [2] phải nghịch đảo, cỡ O(m³). Đo thực tế: 0.53 so với 5.87 ms ở m = 512 (11×), 14.8 so với 224.4 ms ở m = 2048 (15×). W&B: [Kalman](" + RUN("w3-v1-kalmanfixed") + ") · [Bayesian Forgetting](" + RUN("w3-v1-bayesforget") + ")"],
  ["−0.909 → 0.435", "Học được tốc độ quên",
   "Log mật độ dự đoán trên chuỗi có 7 change-point: γ = 1 trôi chậm theo trung bình toàn cục; γ học được giảm γ² mạnh tại cả 7 điểm đổi, không cần dò γ bằng tay. W&B: [γ học được](" + RUN("t3lsfign") + ") · [γ = 1](" + RUN("x1s9tyb2") + ")"],
  ["38.3% vs 12.6%", "Thắng rõ khi dữ liệu không dừng",
   "Split-CIFAR100: γ = 1 (12.6%) < γ = 0.999 (29.7%) < γ học được (38.3%), khớp paper (3 seed). Lưu ý: siêu tham số chọn theo accuracy; chọn theo log-prob chỉ được 20.2% (W4). W&B: [γ học được](" + RUN("j2mlt24t") + ") · [γ = 1](" + RUN("izervqcd") + ")"],
];
const cH = (topH - 0.5 - 2 * 0.15) / 3;
strengths.forEach(([big, head, body], i) => {
  const y = y0 + 0.5 + i * (cH + 0.15);
  box(sx, y, sW, cH, HEX.white, "strength" + i, HEX.grid);
  s.addText(parse(`**${big}**   `, { fontSize: 20, color: C.accent3, fontFace: "Cambria" })
              .concat(parse(head, { fontSize: 14.5, bold: true, color: C.accent1 })),
            { x: sx + 0.18, y: y + 0.08, w: sW - 0.36, h: 0.4, margin: 0, valign: "middle", fontFace: "Calibri", isTextBox: true, objectName: "strength-head" + i });
  text(body, { x: sx + 0.18, y: y + 0.5, w: sW - 0.36, h: cH - 0.58, fontSize: 11.5, color: C.text1 });
});

// ---------- weakness rows ----------
const rowTop = y0 + topH + 0.32, footY = 22.02, rowGap = 0.3;
const rowH = (footY - 0.25 - rowTop - rowGap) / 2;
const thW = 4.95, evX = M + thW + 0.45, evW = W - M - evX, dH = 1.42;

function band(y, tag, title) {
  box(M, y, CW, 0.58, HEX.teal, "band-" + tag);
  text([{ t: `**${tag}**   ${title}`, o: {} }], { x: M + 0.25, y, w: CW - 0.5, h: 0.58, fontSize: 21, fontFace: "Cambria", color: C.background1, valign: "middle", objectName: "band-text-" + tag });
}
function theoryCard(y, h, tag, paras, fs = 12.5) {
  box(M, y, thW, h, HEX.tint, "theory-" + tag);
  text("Lý thuyết", { x: M + 0.2, y: y + 0.12, w: thW - 0.4, h: 0.35, fontSize: 16, bold: true, fontFace: "Cambria", color: C.accent1 });
  text(paras, { x: M + 0.2, y: y + 0.52, w: thW - 0.4, h: h - 0.62, fontSize: fs });
  // "wired" arrow theory -> evidence
  s.addShape(pres.shapes.LINE, { x: M + thW + 0.05, y: y + h / 2, w: 0.35, h: 0,
    line: { color: HEX.red, width: 3, endArrowType: "triangle" }, objectName: "wire-" + tag });
}
function evidenceHead(x, y, w, t) {
  text(t, { x, y, w, h: 0.35, fontSize: 16, bold: true, fontFace: "Cambria", color: C.accent4 });
}
function table(rows, x, y, w, colW, opts = {}) {
  const fs = opts.fontSize || 12;
  const data = rows.map((r, ri) => r.map((c) => {
    const hl = opts.highlight === ri;
    const lines = String(c).split("\n");
    const cellRuns = lines.flatMap((ln, li) => {
      const r = parse(ln, { fontSize: li ? fs - 1 : fs, bold: ri === 0 || undefined, color: ri === 0 ? C.background1 : li ? C.accent6 : C.text1 });
      if (li < lines.length - 1) r[r.length - 1].options.breakLine = true;
      return r;
    });
    return { text: cellRuns,
             options: { fill: { color: ri === 0 ? HEX.teal : hl ? HEX.cream : HEX.white }, align: "center", valign: "middle" } };
  }));
  s.addTable(data, { x, y, w, colW, rowH: opts.rowH || 0.27, fontFace: "Calibri", fontSize: fs, margin: [0.02, 0.04, 0.02, 0.04],
                     border: { type: "solid", color: HEX.grid, pt: 0.75 }, objectName: opts.name });
}
function dStrip(y, tag, title, cols) {
  box(M, y, CW, dH, HEX.mint, "dev-" + tag);
  text(`**Hướng phát triển ${tag}** · ${title}`, { x: M + 0.25, y: y + 0.1, w: CW - 0.5, h: 0.33, fontSize: 15.5, fontFace: "Cambria", color: C.accent3 });
  const cw = (CW - 0.5 - 2 * 0.3) / cols.length;
  cols.forEach((c, i) => text(c, { x: M + 0.25 + i * (cw + 0.3), y: y + 0.48, w: cw, h: dH - 0.55, fontSize: 11.5 }));
}

// ===== W1 =====
let ry = rowTop;
band(ry, "W1", "Một γ chung cho mọi trọng số: quên phần đổi thì quên luôn phần không đổi");
let by1 = ry + 0.72, bodyH = rowH - 0.72 - dH - 0.15;
theoryCard(by1, bodyH, "W1", [
  { t: "**Giả định.** Mọi trọng số cùng một hệ số quên γ: w_n = γ w_{n−1} + √(1−γ²) ε_n, ε_n ~ N(0, σ_w² I), nghĩa là mọi tọa độ quên cùng tốc độ.", o: { paraSpaceAfter: 5 } },
  { t: "**Lập luận.** Sau predict, phương sai của tọa độ j hồi về prior theo A⁻ = γ²A + (1−γ²)σ_w², nên bộ nhớ hiệu dụng của **mọi** tọa độ cỡ 1/(1−γ²) mẫu. Tọa độ trôi cần cửa sổ ngắn, tọa độ ổn định cần cửa sổ dài; một γ chung phải chọn: quá nhỏ thì xóa thông tin phần ổn định, quá lớn thì chậm bám phần trôi.", o: { paraSpaceAfter: 5 } },
  "**Dự đoán kiểm chứng được.**",
  B("f = 0% và 100% (không xung đột): γ chung tốt nhất bằng γ theo khối."),
  B("f trung gian: γ chung tệ hơn γ theo khối, cách biệt lớn nhất khi f nhỏ nhưng khác 0."),
  B("CIFAR-100: lớp không đổi mất accuracy khi γ giảm, lớp mới cần γ < 1."),
], 12);
const eW = (evW - 0.35) / 2, eX2 = evX + eW + 0.35;
evidenceHead(evX, by1 + 0.02, eW, "Bằng chứng 1 · Hồi quy tuyến tính");
text("**Chỉ f% trọng số đổi.** m = 20, 6 000 mẫu, f% tọa độ rút lại mỗi 500 bước, phần còn lại giữ nguyên; mô hình đúng (σ², σ_w² khớp dữ liệu) nên chỉ cách quên khác nhau. γ, ρ dò trên seed riêng, báo cáo 5 seed khác.",
     { x: evX, y: by1 + 0.42, w: eW, h: 0.82, fontSize: 12 });
table([
  ["f (tọa độ trôi)", "γ chung, dò lưới", "γ theo khối (oracle)", "Tỉ lệ"],
  ["0%", "0.0043", "0.0043", "1.00×"],
  ["**10%**", "**0.0383**", "**0.0150**", "**2.55×**"],
  ["25%", "0.0539", "0.0280", "1.92×"],
  ["50%", "0.0772", "0.0533", "1.45×"],
  ["100%", "0.1164", "0.1164", "1.00×"],
], evX, by1 + 1.28, eW, [1.2, 1.35, 1.45, eW - 4.0], { highlight: 2, name: "w1-table1" });
text(`excess MSE, trung bình 5 seed · W&B (f = 10%): [γ chung](${RUN("w1syn-v1-sharedgrid-f010")}) · [γ theo khối](${RUN("w1syn-v1-blockoracle-f010")})`,
     { x: evX, y: by1 + 2.95, w: eW, h: 0.25, fontSize: 10.5, color: C.accent6 });
{ const h = bodyH - 3.2, w = h * 2.75; s.addImage({ path: FIG("w1_synthetic.png"), x: evX + (eW - w) / 2, y: by1 + 3.2, w, h, objectName: "fig-w1-synthetic" }); }

evidenceHead(eX2, by1 + 0.02, eW, "Bằng chứng 2 · CIFAR-100");
text("**50 lớp cố định + 50 lớp mới.** Feature ResNet-18 ngẫu nhiên cố định; 50 lớp (nhãn chẵn) có mặt đều suốt stream, 50 lớp còn lại đến theo 5 task; mọi biến thể chung siêu tham số, 3 seed.",
     { x: eX2, y: by1 + 0.42, w: eW, h: 0.82, fontSize: 12 });
table([
  ["online accuracy", "γ = 1", "γ = 0.9999", "γ học được (paper)"],
  ["50 lớp cố định", "**8.1%**", "1.9%", "1.3%"],
  ["50 lớp mới", "16.7%", "**36.9%**", "32.0%"],
], eX2, by1 + 1.28, eW, [1.3, 0.9, 1.05, eW - 3.25], { name: "w1-table2", fontSize: 11.5, rowH: 0.3 });
text(`3 seed · W&B (seed 0): [γ = 1](${RUN("w1cifar-v1-g1p0-s0")}) · [γ = 0.9999](${RUN("w1cifar-v1-g0p9999-s0")}) · [γ học được](${RUN("w1cifar-v1-learned-s0")})`,
     { x: eX2, y: by1 + 2.3, w: eW, h: 0.25, fontSize: 10.5, color: C.accent6 });
{ const h = Math.min(bodyH - 2.65, eW / 1.75), w = h * 1.75; s.addImage({ path: FIG("w1_cifar.png"), x: eX2 + (eW - w) / 2, y: by1 + 2.65, w, h, objectName: "fig-w1-cifar" }); }
box(M + 0.15, by1 + bodyH - 1.12, thW - 0.3, 1.0, HEX.rose, "w1-takeaway");
text({ t: "Khi chỉ 10% trọng số đổi, một γ chung có sai số gấp **2.5 lần** cách quên theo khối. Lớp mới cần γ < 1, nhưng chính γ đó kéo 50 lớp không hề đổi về gần mức đoán ngẫu nhiên (1%): một γ chung không phục vụ được cả hai.", o: { italic: true } },
     { x: M + 0.28, y: by1 + bodyH - 1.12, w: thW - 0.56, h: 1.0, fontSize: 11.5, valign: "middle" });

dStrip(by1 + bodyH + 0.15, "D1", "γ theo tọa độ", [
  "**Ý tưởng.** Thay γ vô hướng bằng Γ = diag(γ_1, …, γ_m): M⁻ = ΓM, A⁻ = ΓAΓ + σ_w²(I − Γ²). Prior N(0, σ_w² I) vẫn bất biến; mỗi γ_j = exp(−δ_j/2) học bằng cùng gradient của log p, chi phí vẫn O(m²).",
  `**Kết quả.** Ở f = 10%, γ theo tọa độ học được giảm excess MSE từ 0.0372 (γ chung học được, như paper) xuống **0.0297 (−20%)**; các γ_j tự tách: tọa độ ổn định giữ γ ≈ 1, tọa độ trôi giảm. W&B: [D1](${RUN("w1syn-v1-coordlearned-f010")}) · [paper](${RUN("w1syn-v1-sharedlearned-f010")})`,
  "**Giới hạn.** Còn cách xa oracle (0.0150): m tham số học bằng gradient một mẫu thì nhiễu hơn; ở f ≥ 75% lợi ích mất hẳn. Hướng tiếp: γ theo nhóm (theo lớp hoặc theo khối đặc trưng) để giảm số tham số.",
]);

// ===== W2 =====
ry = rowTop + rowH + rowGap;
band(ry, "W2", "γ học được không quay về 1 trên dữ liệu không đổi");
by1 = ry + 0.72;
theoryCard(by1, bodyH, "W2", [
  { t: "**Giả định.** γ = exp(−δ/2) học bằng **một bước SGD trên một mẫu** của log p(y_n | y_{1:n−1}), cắt δ ≥ 0, σ² cố định (paper: 1/K). Paper cho rằng xấu nhất γ quay về 1 [1].", o: { paraSpaceAfter: 5 } },
  "**Lập luận.** Với hồi quy, gọi u = φ^{T}m, a = φ^{T}Aφ, b = σ_w²‖φ‖², r = y − γu, v = γ²a + (1−γ²)b + σ². Gradient một mẫu:",
  { t: "g = r·u/v + γ(a − b)(r²/v² − 1/v)", o: { fontFace: "Cambria", italic: true, align: "center", color: C.accent1, fontSize: 13.5 } },
  { t: "Mô hình đúng thì E[g] = 0 tại γ = 1. Nhưng g có nhiễu và δ ← max(0, δ − (γ/2)ρg) chặn một phía tại 0: bước ngẫu nhiên có chắn phản xạ nên **E[δ] > 0, tức γ < 1 cả khi dữ liệu không đổi**. σ² đặt thấp hơn thật đẩy δ lên thêm; σ² đặt cao chỉ đẩy γ về 1 (không đối xứng).", o: { paraSpaceAfter: 5 } },
  "**Dự đoán.** Dữ liệu không đổi: γ cuối < 1, excess MSE lớn hơn γ = 1; tệ hơn khi ρ tăng hoặc σ² giảm; σ² cao gấp vài lần gần như không hại.",
], 12);
evidenceHead(evX, by1 + 0.02, eW, "Bằng chứng 1 · Hồi quy, dữ liệu không đổi");
text("m = 20, 5 000 mẫu, σ² thật = 0.25 (mô hình đúng khi σ² mô hình = 1×); 5 seed, excess MSE ở 20% cuối luồng (so với nhãn không nhiễu).",
     { x: evX, y: by1 + 0.42, w: eW, h: 0.62, fontSize: 12 });
table([
  ["σ² mô hình", "γ = 1", "γ học được, ρ = 0.01", "ρ = 0.1", "ρ = 1"],
  ["**1× (đúng)**", "0.0012", "0.125\nγ = 0.993", "**0.337**\nγ = 0.958", "0.813\nγ = 0.657"],
  ["0.25×", "0.0012", "0.367\nγ = 0.957", "0.589\nγ = 0.879", "0.973\nγ = 0.336"],
  ["4×", "0.0012", "0.012\nγ = 1.000", "0.041\nγ = 0.999", "0.181\nγ = 0.986"],
], evX, by1 + 1.08, eW, [0.95, 0.75, 1.35, 0.9, eW - 3.95], { highlight: 1, fontSize: 12, rowH: [0.34, 0.46, 0.46, 0.46], name: "w2-table1" });
text(`W&B (σ² đúng, ρ = 0.1): [γ học được](${RUN("w2syn-v1-stationary-learned-r0p1-m1p0")}) · [γ = 1](${RUN("w2syn-v1-stationary-gamma1-m1p0")})`,
     { x: evX, y: by1 + 2.92, w: eW, h: 0.25, fontSize: 10.5, color: C.accent6 });
box(evX, by1 + 3.3, eW, bodyH - 3.3, HEX.rose, "w2-takeaway");
text({ t: "Trên dữ liệu không hề đổi, ngay cả khi σ² đúng, γ học được vẫn dừng dưới 1 và sai số lớn hơn γ = 1 từ **100 đến 700 lần**; σ² đặt thấp thì tệ hơn, σ² đặt cao thì gần như không hại.", o: { italic: true } },
     { x: evX + 0.2, y: by1 + 3.3, w: eW - 0.4, h: bodyH - 3.3, fontSize: 14.5, valign: "middle" });

evidenceHead(eX2, by1 + 0.02, eW, "Bằng chứng 2 · CIFAR-100 không đổi, quét σ²");
text("γ = 1 so với γ học được, σ² ∈ {0.003, 0.01, 0.03, 0.1, 0.3}, 3 seed. γ = 1 thắng ở **mọi** σ²: tốt nhất của γ học được là 7.91% (σ² = 0.1), vẫn dưới 11.95% của γ = 1; ở σ² = 0.003 là 4.40% so với 14.31%, dù γ cuối chỉ 0.992.",
     { x: eX2, y: by1 + 0.42, w: eW, h: 1.05, fontSize: 12 });
const fh = bodyH - 1.85, fw = fh * (900 / 630);
s.addImage({ path: FIG("w2_cifar_sigma.png"), x: eX2 + (eW - fw) / 2, y: by1 + 1.5, w: fw, h: fh, objectName: "fig-w2-cifar" });
text(`accuracy online trung bình, 3 seed · W&B (seed 0, σ² = 0.1): [γ = 1](${RUN("w2cifar-v1-s0p1-gamma1-seed0")}) · [γ học được](${RUN("w2cifar-v1-s0p1-learned-seed0")})`,
     { x: eX2, y: by1 + bodyH - 0.3, w: eW, h: 0.25, fontSize: 10.5, color: C.accent6 });

dStrip(by1 + bodyH + 0.15, "D2", "sửa tính quên (cùng thí nghiệm, 5 seed)", [
  "**(a) Học thêm σ² online: không tác dụng.** Dù σ² khởi tạo 0.1× đến 4×, γ cuối vẫn chỉ 0.85–0.93 và excess MSE 0.45–0.66; σ² học được hội tụ về ≈ 0.13 (thật 0.25). Có thể γ và σ² cùng nới phương sai dự đoán nên bù trừ nhau (giả thuyết).",
  "**(b) Trộn hai bộ lọc γ = 1 và γ học được** theo p(y_n | y_{1:n−1}). σ² ≥ 0.5× thật: trả về đúng γ = 1 (0.0012). σ² ≤ 0.25×: đi theo γ học được (0.59–0.70) vì log mật độ dự đoán tốt hơn (−1.34 so với −1.55): tiêu chí log mật độ không thấy lỗi này.",
  "**Vẫn thích nghi khi dữ liệu đổi.** Drift đột ngột mỗi 1 000 mẫu: excess MSE toàn luồng 0.347 (bộ trộn, share = 0.01) so với 0.867 (γ = 1) và 0.388 (γ học được); 100 mẫu sau mỗi lần đổi 0.639 so với 0.626.",
]);

// ---------- footer ----------
text([
  { t: "**Hạn chế khác (README, mục “Phê bình và thực nghiệm chứng minh”):** **W3 chi phí:** Kalman chậm hơn SGD tuyến tính 2–13× mỗi mẫu và cần m² số cho A (34 MiB ở m = 2048) · **W4 tiêu chí chọn siêu tham số:** chọn theo log-prob được 20.2%, theo accuracy được 38.3% trên Split-CIFAR100.", o: { fontSize: 12, paraSpaceAfter: 4 } },
], { x: M, y: footY, w: CW, h: 0.45 });
const refs = [
  "[1] M. K. Titsias, A. Galashov, A. Rannen-Triki, R. Pascanu, Y. W. Teh, and J. Bornschein, “Kalman filter for online classification of non-stationary data,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2024.",
  "[2] R. Kurle, B. Cseke, A. Klushyn, P. van der Smagt, and S. Günnemann, “Continual learning with Bayesian neural networks for non-stationary data,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2020.",
  "[3] A. Krizhevsky, “Learning multiple layers of features from tiny images,” Univ. Toronto, Tech. Rep., 2009.",
  "[4] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.",
];
text([refs[0], refs[1]], { x: M, y: footY + 0.52, w: CW / 2 - 0.15, h: 0.8, fontSize: 10, color: C.accent6 });
text([refs[2], refs[3]], { x: M + CW / 2 + 0.15, y: footY + 0.52, w: CW / 2 - 0.15, h: 0.8, fontSize: 10, color: C.accent6 });

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
