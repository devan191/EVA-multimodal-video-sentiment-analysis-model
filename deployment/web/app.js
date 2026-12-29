import { EMOTIONS } from "./emotions.js";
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
const exact = (s) => {
  const tenths = Math.round(s * 10);
  return `${Math.floor(tenths / 600)}:${((tenths % 600) / 10).toFixed(1).padStart(4, "0")}`;
};
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

let segments = [];
let duration = 0;
let run = 0; // increases with every clip, so late results from an old one are ignored
let request = null;
let objectUrl = null;
let touched = false; // the viewer has already pressed play or scrubbed
let hovered = null; // sentence under the pointer on the timeline
let limits = { max_seconds: 120, max_bytes: 100 * 1024 * 1024 };

const stack = createStack($("stack"));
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
const OPENING = [0.23, 0.07, 0.1, 0.21, 0.06, 0.2, 0.13]; // start screen: one still arrangement
const shown = [...OPENING];
let lit = 1, previous = performance.now(), current = "";

const segmentAt = (t) => segments.findIndex((s) => t >= s.start && t < s.end);

function lastScored(t) {
  for (let i = segments.length - 1; i >= 0; i--) {
    if (segments[i].start <= t && segments[i].scores) return segments[i].scores;
  }
  return null;
}

function target() {
  if (document.body.dataset.state === "idle") return OPENING;
  if (!segments.some((s) => s.scores)) return EVEN; // equal sizes, so nothing looks like a result yet
  const t = player.currentTime;
  return segments[segmentAt(t)]?.scores || lastScored(t) || segments.find((s) => s.scores).scores;
}

function frame(now) {
  const dt = Math.min(0.1, (now - previous) / 1000);
  previous = now;
  const goal = target();
  const sum = goal.reduce((a, b) => a + b, 0) || 1;
  const pull = calm.matches ? 1 : 1 - Math.exp(-dt * 6);
  for (let i = 0; i < 7; i++) {
    const left = goal[i] / sum - shown[i];
    shown[i] += Math.abs(left) < 0.002 ? left : left * pull; // land, rather than creep the last pixel
  }

  const t = player.currentTime || 0;
  const idle = document.body.dataset.state === "idle";
  const speaking = idle || segmentAt(t) >= 0;
  const scored = idle || segments.some((s) => s.scores);
  lit += ((scored ? (speaking ? 1 : 0.55) : 0.15) - lit) * pull;
  stack.draw(shown, lit, !idle && scored);
  if (segments.length) {
    river.draw(t, hovered, dt);
    showMoment(t);
  }
  requestAnimationFrame(frame);
}

// The caption's box never changes size, so the video doesn't either. Long sentences get smaller text.
function fitCaption() {
  const box = $("caption");
  box.style.fontSize = "";
  let size = parseFloat(getComputedStyle(box).fontSize);
  while (box.scrollHeight > box.clientHeight + 1 && size > 14) box.style.fontSize = `${--size}px`;
}
new ResizeObserver(fitCaption).observe($("caption"));

// The sentence at t or, in a pause, the one just spoken.
function spokenAt(t) {
  let found = 0;
  segments.forEach((s, i) => { if (s.start <= t) found = i; });
  return found;
}

function showMoment(t) {
  $("clock").textContent = `${clock(t)} / ${clock(duration)}`;
  $("river").setAttribute("aria-valuenow", t.toFixed(1));
  const i = spokenAt(t);
  const pause = segmentAt(t) < 0;
  const segment = segments[i];
  const key = `${i}/${pause}/${Boolean(segment.scores)}`;
  if (key === current) return;
  current = key;
  [...$("lines").children].forEach((row, n) => row.classList.toggle("now", n === i));
  $("caption").textContent = segment.text;
  fitCaption();
  $("caption").classList.toggle("rest", pause);
  $("when").textContent = `${exact(segment.start)} to ${exact(segment.end)}, sentence ${i + 1} of ${segments.length}`;
  $("back").disabled = i === 0;
  $("next").disabled = i === segments.length - 1;
  $("river").setAttribute("aria-valuetext", `${clock(t)}, ${segment.text}`);
  const { emotions, sentiments } = segment;
  if (!emotions) return $("mood").replaceChildren();
  const [sentiment, p] = top(sentiments);
  const [emotion, confidence] = top(emotions);
  $("mood").replaceChildren(
    el("strong", { textContent: `${sentiment[0].toUpperCase()}${sentiment.slice(1)} sentiment, ${percent(p)}` }),
    confidence < 0.5 ? `Leaning ${emotion}, not certain` : confidence < 0.75 ? `Probably ${emotion}` : `Confident it is ${emotion}`);
}

/* Table below the first screen: every score at every timestamp */

function renderLines() {
  $("lines").replaceChildren(...segments.map((segment, i) => {
    const jump = el("button", { type: "button", textContent: segment.text });
    const row = el("tr", {}, el("td", { textContent: exact(segment.start) }), el("td", {}, jump),
      ...EMOTIONS.map((e) => {
        const cell = el("td", { className: "score" }, el("small", { textContent: e.name }), el("span"));
        cell.style.setProperty("--hue", e.hex);
        return cell;
      }));
    row.addEventListener("click", () => {
      goTo(i);
      play();
      window.scrollTo({ top: 0 });
    });
    return row;
  }));
  segments.forEach((s, i) => s.emotions && renderScores(i));
  $("transcript").hidden = false;
}

function renderScores(i) {
  const segment = segments[i];
  segment.scores = EMOTIONS.map((e) => segment.emotions[e.name]);
  const best = Math.max(...segment.scores);
  $("lines").children[i].querySelectorAll(".score").forEach((cell, e) => {
    const p = segment.scores[e];
    cell.querySelector("span").textContent = percent(p);
    cell.style.setProperty("--fill", `${Math.round(p * 100)}%`);
    cell.classList.toggle("best", p === best);
  });
}

function renderAxis() {
  const every = [1, 2, 5, 10, 15, 20, 30].find((s) => duration / s <= 8) || 60;
  $("axis").replaceChildren();
  for (let t = 0; t <= duration - every * 0.3; t += every) {
    const tick = el("span", { textContent: clock(t) });
    tick.style.left = `${(t / duration) * 100}%`;
    $("axis").append(tick);
  }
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

const goTo = (i) => segments[i] && seek(segments[i].start);

const step = (by) => goTo(spokenAt(player.currentTime) + by);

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
$("back").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));

function timeFrom(event) {
  const box = $("river").getBoundingClientRect();
  return Math.max(0, Math.min(1, (event.clientX - box.left) / box.width)) * duration;
}

// The card over the timeline: all seven scores for the sentence under the pointer.
function showPeek(event) {
  const segment = segments[segmentAt(timeFrom(event))];
  const peek = $("peek");
  peek.hidden = !segment;
  if (segment !== hovered && segment) {
    const list = el("dl");
    const best = segment.scores ? Math.max(...segment.scores) : 0;
    for (const [e, { name, hex }] of EMOTIONS.entries()) {
      const p = segment.scores?.[e] ?? 0;
      const row = el("div", { className: p && p === best ? "best" : "" },
        el("dt", { textContent: name }), el("i"), el("dd", { textContent: segment.scores ? percent(p) : "" }));
      row.style.cssText = `--hue:${hex};--fill:${p * 100}%`;
      list.append(row);
    }
    peek.replaceChildren(el("time", { textContent: `${exact(segment.start)} to ${exact(segment.end)}` }),
      el("p", { textContent: segment.text }), list);
  }
  hovered = segment || null;
  if (!segment) return;
  const wide = $("river").clientWidth;
  const middle = ((segment.start + segment.end) / 2 / duration) * wide;
  peek.style.left = `${Math.max(0, Math.min(wide - peek.offsetWidth, middle - peek.offsetWidth / 2))}px`;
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
  hovered = null;
  $("peek").hidden = true;
});
$("river").addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft" || event.key === "ArrowDown") step(-1);
  else if (event.key === "ArrowRight" || event.key === "ArrowUp") step(1);
  else if (event.key === "Home") goTo(0);
  else if (event.key === "End") goTo(segments.length - 1);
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
  current = "";
  touched = false;
  hovered = null;
  document.body.dataset.state = "idle";
  document.documentElement.style.removeProperty("--ratio");
  $("lines").replaceChildren();
  $("summary").textContent = "";
  $("caption").textContent = "";
  $("mood").replaceChildren();
  for (const id of ["transcript", "river", "play", "clock", "again", "peek", "where"]) $(id).hidden = true;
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
  current = "";
  river.load(segments, duration);
  $("river").setAttribute("aria-valuemax", duration.toFixed(1));
  for (const id of ["river", "play", "clock", "where"]) $(id).hidden = false;
  renderAxis();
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
    setStatus(`Reading the emotion in ${plural(segments.length, "sentence")}`);
  }
  if (event.type === "segment") {
    Object.assign(segments[event.index], { emotions: event.emotions, sentiments: event.sentiments });
    renderScores(event.index);
    setStatus(`Read ${event.index + 1} of ${plural(segments.length, "sentence")}`);
  }
  if (event.type === "done") {
    renderSummary();
    setStatus(`Read ${plural(segments.length, "sentence")} in ${Math.max(1, Math.round(event.seconds))} s. ${matchMedia("(hover: hover)").matches ? "Hover over" : "Tap"} the timeline to see the scores at any moment.`);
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
  setStatus("Demo clip, analyzed earlier by the same model. ");
  $("status").append(el("a", { href: sample.source, target: "_blank", rel: "noopener", textContent: sample.credit }));
  fetch(src).then((r) => r.blob()).then((blob) => listen(blob, id)).catch(() => {});
  play();
}

async function loadSamples() {
  const samples = await fetch("api/samples").then((r) => r.json()).catch(() => []);
  if (!samples.length) return;
  for (const sample of samples) {
    const poster = el("img", { src: `samples/${sample.poster}`, alt: "", width: 128, height: 72 });
    const button = el("button", { type: "button", className: "sample" }, poster,
      el("span", {}, el("strong", { textContent: "Try the demo" }), sample.title));
    button.addEventListener("click", () => openSample(sample));
    $("samples").append(button);
  }
  $("samples").hidden = false;
}

/* Wiring */

$("heads").append(...["Time", "Sentence", ...EMOTIONS.map((e) => e.name)].map((text) => el("th", { scope: "col", textContent: text })));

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
