// Builds docs/PROJECT_STATUS.docx from status.json.  Run: node docs/status/build_status.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, Footer, PageNumber,
} = require("docx");

const data = JSON.parse(fs.readFileSync(path.join(__dirname, "status.json"), "utf8"));
const overall = Math.round(
  data.areas.reduce((s, a) => s + a.weight * a.done, 0) / data.areas.reduce((s, a) => s + a.weight, 0)
);
const backend = data.areas.filter((a) => a.name !== "Frontend (web interface)" && a.name !== "Documentation, CI and packaging");
const backendPct = Math.round(backend.reduce((s, a) => s + a.weight * a.done, 0) / backend.reduce((s, a) => s + a.weight, 0));

const F = "Arial", INK = "1F2937", MUTED = "6B7280", ACCENT = "1D4ED8", LINE = "D1D5DB", HEAD = "E8EEF9";
const W = 9360; // content width, US Letter with 1" margins
const border = { style: BorderStyle.SINGLE, size: 4, color: LINE };
const borders = { top: border, bottom: border, left: border, right: border };
const margins = { top: 70, bottom: 70, left: 110, right: 110 };

const t = (text, o = {}) => new TextRun({ text, font: F, size: 21, color: INK, ...o });
const p = (children, o = {}) => new Paragraph({ spacing: { after: 100 }, ...o, children: Array.isArray(children) ? children : [t(children)] });
const cell = (children, width, o = {}) =>
  new TableCell({ borders, margins, width: { size: width, type: WidthType.DXA }, ...o,
    children: Array.isArray(children) ? children : [p(children, { spacing: { after: 0 } })] });
const head = (text, width) => cell([p([t(text, { bold: true, size: 20 })], { spacing: { after: 0 } })], width, { shading: { fill: HEAD, type: ShadingType.CLEAR, color: "auto" } });
const bar = (pct) => "█".repeat(Math.round(pct / 10)) + "░".repeat(10 - Math.round(pct / 10));
const bullets = (items) => items.map((x) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 60 }, children: [t(x)] }));
const h1 = (x) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: x, font: F })] });

// progress table
const cw = [3050, 1000, 1800, 3510];
const progressRows = [
  new TableRow({ tableHeader: true, children: [head("Part of the project", cw[0]), head("Done", cw[1]), head("Progress", cw[2]), head("What exists", cw[3])] }),
  ...data.areas.map((a) => new TableRow({ cantSplit: true, children: [
    cell(a.name, cw[0]),
    cell([p([t(`${a.done}%`, { bold: true })], { spacing: { after: 0 } })], cw[1]),
    cell([p([t(bar(a.done), { color: ACCENT, size: 18 })], { spacing: { after: 0 } })], cw[2]),
    cell(a.doneText, cw[3]),
  ] })),
];

const rw = [3400, 2200, 1960, 1800];
const resultRows = [
  new TableRow({ tableHeader: true, children: data.results.head.map((h, i) => head(h, rw[i])) }),
  ...data.results.rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, rw[i])) })),
];

const detail = data.areas.flatMap((a) => [
  new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: `${a.name}: ${a.done}%`, font: F })] }),
  p([t("Done: ", { bold: true }), t(a.doneText)]),
  p([t("Still to do: ", { bold: true }), t(a.todo)]),
]);

const doc = new Document({
  creator: "Project status",
  title: "RAG Knowledge Assistant - Project status",
  styles: {
    default: { document: { run: { font: F, size: 21, color: INK } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: F, size: 44, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 80 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: F, size: 30, bold: true, color: ACCENT }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: F, size: 23, bold: true, color: INK }, paragraph: { spacing: { before: 180, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1200, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "RAG Knowledge Assistant - project status - page ", font: F, size: 16, color: MUTED }), new TextRun({ children: [PageNumber.CURRENT], font: F, size: 16, color: MUTED })] })] }) },
    children: [
      new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "RAG Knowledge Assistant", font: F })] }),
      p([t("Project status report", { size: 26, color: MUTED })]),
      p([t(`As of ${data.asOf}. Working branch: ${data.branch}.`, { color: MUTED, size: 19 })], { spacing: { after: 200 } }),

      h1("Where we are"),
      new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [3120, 3120, 3120], rows: [new TableRow({ children: [
        [`${overall}%`, "whole project"], [`${backendPct}%`, "backend (everything except frontend and packaging)"], ["0%", "frontend"],
      ].map(([big, small]) => cell([
        p([t(big, { size: 52, bold: true, color: ACCENT })], { alignment: AlignmentType.CENTER, spacing: { after: 0 } }),
        p([t(small, { size: 18, color: MUTED })], { alignment: AlignmentType.CENTER, spacing: { after: 0 } }),
      ], 3120)) })] }),
      p([t("")], { spacing: { after: 60 } }),
      p(`The percentages are my own weighted estimate of the work needed for a finished demo, not a measurement. The frontend carries the biggest weight (18%) and has not been started, which is why the whole project is behind the backend. ${data.tests}`),

      h1("Progress by part"),
      new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: cw, rows: progressRows }),

      h1("Measured results so far"),
      p(data.results.title + "."),
      new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: rw, rows: resultRows }),
      p([t(data.results.note, { color: MUTED, size: 19 })], { spacing: { before: 100 } }),

      h1("What is next"),
      ...bullets(data.next),

      h1("Risks and honest caveats"),
      ...bullets(data.risks),

      h1("Detail by part"),
      ...detail,

      h1("Change log"),
      ...data.log.flatMap(([d, x]) => [p([t(d + ": ", { bold: true }), t(x)])]),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "..", "PROJECT_STATUS.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out, "overall", overall, "backend", backendPct);
});
