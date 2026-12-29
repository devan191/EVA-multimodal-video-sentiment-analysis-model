import { EMOTIONS, hexOf } from "./emotions.js";
import { createRoom } from "./room.js";
import { createStack } from "./stack.js";
import { createRiver, readVoice } from "./river.js";

const RECORD_SECONDS = 20;
const PLAY = "M7 4l13 8-13 8z";
const PAUSE = "M6 4h4.500v16H6zM13.500 4H18v16h-4.500z";

const $ = (id) => document.getElementById(id);
const player = $("player");
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const percent = (p) => `${Math.round(p * 100)}%`;
const top = (scores) => Object.entries(scores).reduce((a, b) => (b[1] > a[1] ? b : a));
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

let segments = [];
let duration = 0;
let run = 0; // increases with every clip, so late results from an old one are ignored
let request = null;
let objectUrl = null;
let touched = false; // the viewer has already pressed play or scrubbed
let hoverWord = -1;
let hoverTime = -1;
let limits = { max_seconds: 120, max_bytes: 100 * 1024 * 1024 };

const room = createRoom($("room"));
const stack = createStack($("stack"), { onHover: (i) => { hoverWord = i; } });
const river = createRiver($("flow"));

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

/* Every frame: ease the shown scores toward this moment's scores */

const EVEN = new Array(7).fill(1 / 7);
const shown = [...EVEN];
let lit = 0.6, level = 0.4, phase = 20, previous = performance.now(), current = -2;

const segmentAt = (t) => segments.findIndex((s) => t >= s.start && t < s.end);

function lastScored(t) {
  for (let i = segments.length - 1; i >= 0; i--) {
    if (segments[i].start <= t && segments[i].scores) return segments[i].scores;
  }
  return null;
}

function target(now) {
  if (hoverWord >= 0 && document.body.dataset.state === "idle") {
    return EMOTIONS.map((_, i) => (i === hoverWord ? 0.7 : 0.05));
  }
  const waiting = document.body.dataset.state !== "idle" && !segments.some((s) => s.scores);
  if (waiting) return EVEN; // equal sizes, so nothing looks like a result yet
  if (!segments.length) {
    // Nothing analyzed yet: a slow swell through all seven colours.
    const drift = calm.matches ? 0 : now / 2600;
    return EMOTIONS.map((_, i) => Math.exp(1.5 * Math.sin(drift + i * 2.4)));
  }
  const t = player.currentTime;
  return segments[segmentAt(t)]?.scores || lastScored(t) || segments.find((s) => s.scores).scores;
}

function frame(now) {
  const dt = Math.min(0.1, (now - previous) / 1000);
  previous = now;
  const goal = target(now);
  const sum = goal.reduce((a, b) => a + b, 0) || 1;
  const pull = calm.matches ? 1 : 1 - Math.exp(-dt * 6);
  for (let i = 0; i < 7; i++) shown[i] += (goal[i] / sum - shown[i]) * pull;

  const t = player.currentTime || 0;
  const idle = document.body.dataset.state === "idle";
  const speaking = idle || segmentAt(t) >= 0;
  const scored = idle || segments.some((s) => s.scores);
  lit += ((scored ? (speaking ? 1 : 0.55) : 0.15) - lit) * pull;
  level += ((idle ? 0.35 : player.paused ? 0.3 : river.loudness(t)) - level) * (1 - Math.exp(-dt * 9));

  const blend = (key) => EMOTIONS.reduce((total, e, i) => total + e[key] * shown[i], 0);
  if (!calm.matches) phase += dt * blend("speed") * 2.4;
  room.draw({ screen: $("screen"), weights: shown, phase, turbulence: blend("turbulence"), level, power: 0.2 + lit * (0.45 + level * 0.6) });
  stack.draw(shown, lit, !idle && scored);
  if (segments.length) {
    river.draw(t, hoverTime < 0 ? -1 : hoverTime / duration, dt);
    showMoment(t);
  }
  requestAnimationFrame(frame);
}

function showMoment(t) {
  $("clock").textContent = `${clock(t)} / ${clock(duration)}`;
  $("river").setAttribute("aria-valuenow", t.toFixed(1));
  const i = segmentAt(t);
  const key = i < 0 ? -1 : segments[i].scores ? i : i + 0.5;
  if (key === current) return;
  current = key;
  for (const [n, li] of [...$("lines").children].entries()) li.classList.toggle("now", n === i);
  const caption = $("caption");
  if (i < 0) {
    caption.classList.add("rest"); // keep the last line, greyed, during a pause
    return;
  }
  caption.classList.remove("rest");
  caption.textContent = segments[i].text;
  $("river").setAttribute("aria-valuetext", `${clock(t)}, ${segments[i].text}`);
  const { emotions, sentiments } = segments[i];
  if (!emotions) return $("mood").replaceChildren();
  const [sentiment, p] = top(sentiments);
  const [emotion, confidence] = top(emotions);
  $("mood").replaceChildren(
    el("strong", { textContent: `${sentiment[0].toUpperCase()}${sentiment.slice(1)} sentiment, ${percent(p)}` }),
    confidence < 0.5 ? `Leaning ${emotion}, not certain` : confidence < 0.75 ? `Probably ${emotion}` : `Confident it is ${emotion}`);
}

/* Transcript below the first screen */

function renderLines() {
  $("lines").replaceChildren(...segments.map((segment) => {
    const button = el("button", { type: "button" },
      el("time", { textContent: clock(segment.start) }),
      el("span", { className: "said", textContent: segment.text }),
      el("span", { className: "mix" }),
      el("span", { className: "top-emotion" }));
    button.addEventListener("click", () => {
      seek(segment.start);
      play();
      window.scrollTo({ top: 0 });
    });
    return el("li", {}, button);
  }));
  segments.forEach((s, i) => s.emotions && renderScores(i));
  $("transcript").hidden = false;
}

function renderScores(i) {
  const segment = segments[i];
  segment.scores = EMOTIONS.map((e) => segment.emotions[e.name]);
  const li = $("lines").children[i];
  const [emotion, p] = top(segment.emotions);
  const label = li.querySelector(".top-emotion");
  label.style.setProperty("--hue", hexOf[emotion]);
  label.textContent = `${emotion} ${percent(p)}`;
  const mix = li.querySelector(".mix");
  mix.title = Object.entries(segment.emotions).sort((a, b) => b[1] - a[1]).map(([n, v]) => `${n} ${percent(v)}`).join(", ");
  mix.replaceChildren(...EMOTIONS.map((e, n) => {
    const part = el("i");
    part.style.cssText = `--hue:${e.hex};flex:${segment.scores[n]}`;
    return part;
  }));
}

function renderSummary() {
  // Weight by time, so one long line counts for more than a quick "okay".
  const share = {};
  let total = 0;
  for (const s of segments) {
    const [emotion] = top(s.emotions);
    share[emotion] = (share[emotion] || 0) + s.end - s.start;
    total += s.end - s.start;
  }
  const [first, second] = Object.entries(share).sort((a, b) => b[1] - a[1]);
  const start = first[0][0].toUpperCase() + first[0].slice(1);
  $("summary").textContent = second
    ? `Mostly ${first[0]}, for ${percent(first[1] / total)} of the talking, then ${second[0]} for ${percent(second[1] / total)}.`
    : `${start} all the way through.`;
}

/* Playback */

const play = () => player.play().catch(() => {});

function seek(seconds) {
  touched = true;
  player.currentTime = Math.max(0, Math.min(duration - 0.05, seconds + 0.01));
}

function togglePlay() {
  touched = true;
  if (player.paused) play();
  else player.pause();
}

function showPlayState() {
  $("playicon").setAttribute("d", player.paused ? PLAY : PAUSE);
  $("play").setAttribute("aria-label", player.paused ? "Play" : "Pause");
}
player.addEventListener("play", showPlayState);
player.addEventListener("pause", showPlayState);
player.addEventListener("click", () => player.srcObject || togglePlay());
player.addEventListener("loadedmetadata", () => {
  if (player.videoWidth) {
    document.documentElement.style.setProperty("--ratio", player.videoWidth / player.videoHeight);
  }
});
$("play").addEventListener("click", togglePlay);

function timeFrom(event) {
  const box = $("river").getBoundingClientRect();
  return Math.max(0, Math.min(1, (event.clientX - box.left) / box.width)) * duration;
}

function showPeek(event) {
  hoverTime = timeFrom(event);
  const segment = segments[segmentAt(hoverTime)];
  const peek = $("peek");
  peek.hidden = !segment;
  if (!segment) return;
  peek.replaceChildren(segment.text);
  if (segment.emotions) {
    const [emotion, p] = top(segment.emotions);
    peek.style.setProperty("--hue", hexOf[emotion]);
    peek.append(el("b", { textContent: `${emotion} ${percent(p)}` }));
  }
  const wide = $("river").clientWidth;
  const x = (hoverTime / duration) * wide;
  peek.style.left = `${Math.max(0, Math.min(wide - peek.offsetWidth, x - peek.offsetWidth / 2))}px`;
}

$("river").addEventListener("pointerdown", (event) => {
  $("river").setPointerCapture(event.pointerId);
  seek(timeFrom(event));
});
$("river").addEventListener("pointermove", (event) => {
  showPeek(event);
  if (event.buttons) seek(timeFrom(event));
});
$("river").addEventListener("pointerleave", () => {
  hoverTime = -1;
  $("peek").hidden = true;
});
$("river").addEventListener("keydown", (event) => {
  const moves = { ArrowLeft: -2, ArrowDown: -2, ArrowRight: 2, ArrowUp: 2, Home: -Infinity, End: Infinity };
  if (event.key in moves) seek(player.currentTime + moves[event.key]);
  else if (event.key === " " || event.key === "Enter") togglePlay();
  else return;
  event.preventDefault();
});

/* Analysis */

function reset() {
  run++;
  request?.abort();
  segments = [];
  duration = 0;
  current = -2;
  touched = false;
  document.body.dataset.state = "idle";
  document.documentElement.style.removeProperty("--ratio");
  $("lines").replaceChildren();
  $("summary").textContent = "";
  $("caption").textContent = "";
  $("mood").replaceChildren();
  for (const id of ["transcript", "river", "play", "clock", "again", "peek"]) $(id).hidden = true;
  $("intro").hidden = false;
  player.pause();
  player.hidden = true;
  player.removeAttribute("src");
  player.load();
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  setStatus("");
}

function showVideo(src) {
  document.body.dataset.state = "clip";
  $("intro").hidden = true;
  $("again").hidden = false;
  player.srcObject = null;
  player.muted = false;
  player.classList.remove("mirror");
  player.src = src;
  player.hidden = false;
}

function showResults(found, seconds) {
  segments = found;
  // Recordings report no length of their own until they have been played.
  duration = Math.max(seconds, Number.isFinite(player.duration) ? player.duration : 0);
  current = -2;
  river.load(segments, duration);
  $("river").setAttribute("aria-valuemax", duration.toFixed(1));
  for (const id of ["river", "play", "clock"]) $(id).hidden = false;
  renderLines();
}

function listen(blob, id) {
  readVoice(blob).then((voice) => { if (voice && id === run) river.voice(voice); });
}

const STAGES = {
  loading: "Waking up the model. This takes about a minute after a quiet spell.",
  listening: "Transcribing the speech",
};

function handle(event, blob) {
  if (event.type === "queued") setStatus("Another clip is being analyzed. Yours is next.");
  if (event.type === "status") setStatus(STAGES[event.stage]);
  if (event.type === "transcript") {
    showResults(event.segments, event.duration);
    listen(blob, run);
    setStatus(`Reading the emotion in ${plural(segments.length, "line")}`);
  }
  if (event.type === "segment") {
    Object.assign(segments[event.index], { emotions: event.emotions, sentiments: event.sentiments });
    renderScores(event.index);
    setStatus(`Read ${event.index + 1} of ${plural(segments.length, "line")}`);
  }
  if (event.type === "done") {
    renderSummary();
    setStatus(`Read ${plural(segments.length, "line")} in ${Math.max(1, Math.round(event.seconds))} s. Drag along the river to move through the clip.`);
    if (!touched && !calm.matches) play();
  }
  if (event.type === "error") throw new Error(event.message);
}

async function analyze(file) {
  reset();
  if (file.size > limits.max_bytes) {
    setStatus(`This file is over ${Math.round(limits.max_bytes / 2 ** 20)} MB. Trim or compress it and try again.`, true);
    return;
  }
  const id = run;
  objectUrl = URL.createObjectURL(file);
  showVideo(objectUrl);
  setStatus("Uploading the clip");
  request = new AbortController();
  try {
    const body = new FormData();
    body.append("video", file, file.name || "recording.webm");
    const response = await fetch("api/analyze", { method: "POST", body, signal: request.signal });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(typeof problem.detail === "string" ? problem.detail : "The server could not take this clip. Try again in a minute.");
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let finished = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (id !== run) return;
      if (done) break;
      buffer += value;
      const rows = buffer.split("\n");
      buffer = rows.pop();
      for (const row of rows) {
        if (!row) continue;
        const event = JSON.parse(row);
        handle(event, file);
        finished ||= event.type === "done";
      }
    }
    if (!finished) throw new Error("The connection dropped before the analysis finished. Try again.");
  } catch (error) {
    if (id !== run) return;
    const offline = error instanceof TypeError;
    setStatus(offline ? "The server could not be reached. Check your connection and try again." : error.message, true);
  }
}

/* Recording */

async function record() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: true });
  } catch {
    setStatus("EVA needs your camera and microphone to record. Allow both in the browser, or choose a video instead.", true);
    return;
  }
  reset();
  document.body.dataset.state = "clip";
  $("intro").hidden = true;
  player.srcObject = stream;
  player.muted = true;
  player.classList.add("mirror");
  player.hidden = false;
  play();
  $("recording").hidden = false;

  const chunks = [];
  const recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => chunks.push(e.data);
  let left = RECORD_SECONDS;
  const show = () => { $("countdown").textContent = `Recording, ${left} s left`; };
  show();
  const stop = () => recorder.state === "recording" && recorder.stop();
  const timer = setInterval(() => {
    left--;
    show();
    if (left <= 0) stop();
  }, 1000);
  $("stop").onclick = stop;
  recorder.onstop = () => {
    clearInterval(timer);
    stream.getTracks().forEach((track) => track.stop());
    $("recording").hidden = true;
    const type = recorder.mimeType || "video/webm";
    analyze(new File(chunks, type.includes("mp4") ? "recording.mp4" : "recording.webm", { type }));
  };
  recorder.start(1000);
}

/* Samples: saved results, so they open instantly */

function openSample(sample) {
  reset();
  const src = `samples/${sample.video}`;
  const id = run;
  showVideo(src);
  showResults(sample.segments.map((s) => ({ ...s })), sample.duration);
  renderSummary();
  setStatus("Saved result for a sample clip. Drag along the river to move through it.");
  fetch(src).then((r) => r.blob()).then((blob) => listen(blob, id)).catch(() => {});
  play();
}

async function loadSamples() {
  const samples = await fetch("api/samples").then((r) => r.json()).catch(() => []);
  if (!samples.length) return;
  $("samples").replaceChildren(el("span", { textContent: "No clip handy?" }));
  for (const sample of samples) {
    const button = el("button", { type: "button", className: "quiet", textContent: `Watch "${sample.title}"` });
    button.addEventListener("click", () => openSample(sample));
    $("samples").append(button);
  }
  $("samples").hidden = false;
}

/* Wiring */

$("choose").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
  const [file] = $("file").files;
  $("file").value = "";
  if (file) analyze(file);
});
$("again").addEventListener("click", reset);
$("record").addEventListener("click", record);
$("record").hidden = !(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);

// Listen on the whole window: a near miss should not navigate away to the file.
window.addEventListener("dragover", (e) => {
  e.preventDefault();
  document.body.classList.add("over");
});
window.addEventListener("dragleave", (e) => {
  if (!e.relatedTarget) document.body.classList.remove("over");
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("over");
  const [file] = e.dataTransfer.files;
  if (file && $("recording").hidden) analyze(file);
});

fetch("api/health").then((r) => r.json()).then((health) => {
  limits = health;
  const minutes = health.max_seconds / 60;
  $("limits").textContent = `Or drop one anywhere. Up to ${minutes === 1 ? "1 minute" : `${minutes} minutes`}, in English.`;
}).catch(() => {});
loadSamples();
requestAnimationFrame(frame);
