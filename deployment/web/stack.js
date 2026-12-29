import { EMOTIONS } from "./emotions.js";

/* The lettering: seven words locked into one block. Row height follows the
   score, and each word is condensed or widened to fill the column. */

const WIDTHS = [50, 100, 150];
const WEIGHTS = [260, 900];
const GUTTER = 58; // room for the percentage

export function createStack(root, { onHover }) {
  const rows = EMOTIONS.map(({ name, hex }, i) => {
    const row = document.createElement("div");
    row.className = "word";
    row.style.setProperty("--hue", hex);
    const word = document.createElement("b");
    word.textContent = name;
    const score = document.createElement("span");
    row.append(word, score);
    row.addEventListener("pointerenter", () => onHover(i));
    row.addEventListener("pointerleave", () => onHover(-1));
    root.append(row);
    return { row, word, score, ems: null, last: "" };
  });
  let width = 0, height = 0;
  let cap = 0.72, drop = 0; // capital height, and how far capitals sit off centre, in em

  function measure() {
    width = root.clientWidth;
    height = root.clientHeight;
    const pen = document.createElement("canvas").getContext("2d");
    pen.font = `700 100px ${getComputedStyle(rows[0].word).fontFamily}`;
    const m = pen.measureText("H");
    cap = m.actualBoundingBoxAscent / 100;
    drop = cap / 2 - (m.fontBoundingBoxAscent - m.fontBoundingBoxDescent) / 200;
    for (const r of rows) {
      // Real glyph widths, across the width axis at the lightest and heaviest weight.
      const probe = r.word.cloneNode(true);
      probe.style.cssText = "position:absolute;visibility:hidden;font-size:100px";
      r.row.append(probe);
      r.ems = WEIGHTS.map((weight) => WIDTHS.map((w) => {
        probe.style.fontWeight = weight;
        probe.style.fontStretch = `${w}%`;
        return probe.offsetWidth / 100;
      }));
      probe.remove();
      r.last = "";
    }
  }
  new ResizeObserver(measure).observe(root);
  document.fonts?.ready.then(measure);
  document.fonts?.addEventListener?.("loadingdone", measure);

  return {
    draw(weights, lit, showScores) {
      if (!width || !height) return;
      const gap = Math.max(5, height * 0.014);
      const free = height - gap * 6;
      const least = Math.min(17, free / 9);
      const total = weights.reduce((a, b) => a + b, 0) || 1;
      const peak = Math.max(...weights) / total;
      let y = 0;
      rows.forEach((r, i) => {
        const share = weights[i] / total;
        const h = least + (free - 7 * least) * share;
        let size = h / cap;
        const room = (width - GUTTER) / size;
        const heavy = Math.min(1, share / peak);
        const [a, b, c] = WIDTHS.map((_, n) => r.ems[0][n] + (r.ems[1][n] - r.ems[0][n]) * heavy);
        const wide = room <= b ? 50 + 50 * (room - a) / (b - a) : 100 + 50 * (room - b) / (c - b);
        const stretch = Math.max(50, Math.min(150, wide));
        // Too tall even when fully condensed: set it smaller, then stretch it up.
        const tall = room < a ? Math.min(2.2, a / room) : 1;
        if (room < a) size *= room / a;
        const weight = Math.round(WEIGHTS[0] + (WEIGHTS[1] - WEIGHTS[0]) * heavy);
        const key = `${y.toFixed(1)}|${h.toFixed(1)}|${stretch.toFixed(0)}|${lit.toFixed(2)}`;
        if (key !== r.last) {
          r.last = key;
          r.row.style.transform = `translateY(${y.toFixed(1)}px)`;
          r.row.style.height = `${h.toFixed(1)}px`;
          r.row.style.opacity = (0.25 + 0.75 * lit).toFixed(2);
          r.word.style.fontSize = `${size.toFixed(1)}px`;
          r.word.style.fontStretch = `${stretch.toFixed(0)}%`;
          r.word.style.fontWeight = weight;
          r.word.style.transform = `scaleY(${tall.toFixed(3)}) translateY(${drop.toFixed(3)}em)`;
        }
        const text = showScores ? `${Math.round(share * 100)}%` : "";
        if (r.score.textContent !== text) r.score.textContent = text;
        y += h + gap;
      });
    },
  };
}
