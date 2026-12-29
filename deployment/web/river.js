import { EMOTIONS } from "./emotions.js";

/* The timeline: all seven scores as one stream. Its thickness at any moment is
   the loudness of the voice, and it narrows to a thread in silence. */

const ease = (x) => x * x * (3 - 2 * x);

export function createRiver(canvas) {
  const context = canvas.getContext("2d");
  const layer = document.createElement("canvas"); // full-colour river, redrawn only when data changes
  const ink = layer.getContext("2d");
  let segments = [], duration = 1, envelope = null, grown = [], dirty = true;

  const loudness = (t) => {
    if (!envelope) return 0.7;
    const x = (t / envelope.duration) * (envelope.values.length - 1);
    const i = Math.max(0, Math.min(envelope.values.length - 2, Math.floor(x)));
    return envelope.values[i] + (envelope.values[i + 1] - envelope.values[i]) * Math.min(1, Math.max(0, x - i));
  };

  // Scores blended across sentence boundaries, plus how much speech there is at t.
  function sample(t) {
    const mix = new Array(7).fill(0);
    let sum = 0, presence = 0;
    segments.forEach((s, i) => {
      if (!s.scores) return;
      const fade = Math.min(0.3, (s.end - s.start) / 2);
      const k = ease(Math.max(0, Math.min(1, (t - s.start + fade) / (2 * fade)))) *
                ease(Math.max(0, Math.min(1, (s.end + fade - t) / (2 * fade))));
      if (k <= 0) return;
      for (let e = 0; e < 7; e++) mix[e] += s.scores[e] * k;
      sum += k;
      presence = Math.max(presence, k * grown[i]);
    });
    return { mix: sum ? mix.map((m) => m / sum) : mix, presence };
  }

  function paint(w, h) {
    layer.width = w;
    layer.height = h;
    const step = Math.max(2, Math.round(w / 700));
    const tops = EMOTIONS.map(() => []), bottoms = EMOTIONS.map(() => []);
    for (let x = 0; x <= w + step; x += step) {
      const t = (x / w) * duration;
      const { mix, presence } = sample(t);
      const thick = h * 0.92 * presence * (0.22 + 0.78 * loudness(t));
      let y = h / 2 - thick / 2;
      for (let e = 0; e < 7; e++) {
        tops[e].push([x, y]);
        y += thick * mix[e];
        bottoms[e].push([x, y]);
      }
    }
    EMOTIONS.forEach(({ hex }, e) => {
      ink.beginPath();
      tops[e].forEach(([x, y], i) => (i ? ink.lineTo(x, y) : ink.moveTo(x, y)));
      bottoms[e].reverse().forEach(([x, y]) => ink.lineTo(x, y));
      ink.closePath();
      ink.fillStyle = ink.strokeStyle = hex;
      ink.fill();
    });
  }

  return {
    load(data, seconds) {
      segments = data;
      duration = seconds;
      envelope = null;
      grown = data.map(() => 0);
      dirty = true;
    },
    voice(value) { envelope = value; dirty = true; },
    draw(t, hovered, dt) {
      const ratio = Math.min(2, devicePixelRatio || 1);
      const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
      if (!w || !h) return;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        dirty = true;
      }
      segments.forEach((s, i) => {
        if (s.scores && grown[i] < 1) {
          grown[i] = Math.min(1, grown[i] + dt * 2.2);
          dirty = true;
        }
      });
      if (dirty) {
        paint(w, h);
        dirty = false;
      }
      context.clearRect(0, 0, w, h);
      context.fillStyle = "rgb(255 255 255 / .3)";
      context.fillRect(0, h / 2 - ratio / 2, w, ratio);
      const x = Math.min(1, t / duration) * w;
      context.globalAlpha = 0.42;
      context.drawImage(layer, 0, 0);
      context.globalAlpha = 1;
      if (x > 0) {
        context.save();
        context.beginPath();
        context.rect(0, 0, x, h);
        context.clip();
        context.clearRect(0, 0, x, h);
        context.fillStyle = "rgb(255 255 255 / .3)";
        context.fillRect(0, h / 2 - ratio / 2, x, ratio);
        context.drawImage(layer, 0, 0);
        context.restore();
      }
      if (hovered) {
        const from = (hovered.start / duration) * w, to = (hovered.end / duration) * w;
        context.fillStyle = "rgb(255 255 255 / .16)";
        context.fillRect(from, 0, to - from, h);
      }
      context.fillStyle = "#fff";
      context.fillRect(Math.min(w - 3 * ratio, Math.max(0, x - 1.5 * ratio)), 0, 3 * ratio, h);
    },
  };
}

/** Loudness over time from the clip itself, or null if the browser can't decode it. */
export async function readVoice(blob) {
  if (blob.size > 60 * 2 ** 20) return null;
  try {
    const offline = new OfflineAudioContext(1, 1, 16000);
    const audio = await offline.decodeAudioData(await blob.arrayBuffer());
    const data = audio.getChannelData(0);
    const count = Math.min(900, Math.max(60, Math.round(audio.duration * 14)));
    const size = Math.floor(data.length / count);
    const raw = Array.from({ length: count }, (_, i) => {
      let sum = 0;
      for (let j = i * size; j < (i + 1) * size; j++) sum += data[j] * data[j];
      return Math.sqrt(sum / size);
    });
    const loud = [...raw].sort((a, b) => a - b)[Math.floor(count * 0.96)] || 1;
    const values = raw.map((_, i) => {
      const near = raw.slice(Math.max(0, i - 2), i + 3);
      return Math.min(1, (near.reduce((a, b) => a + b, 0) / near.length / loud) ** 0.7);
    });
    return { values, duration: audio.duration };
  } catch {
    return null;
  }
}
