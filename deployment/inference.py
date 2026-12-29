"""Video -> per-sentence emotion and sentiment.

`Analyzer.stream()` yields results as they are ready, so the interface can show
the transcript within seconds and fill in emotions sentence by sentence.

Preprocessing follows training/meld_dataset.py (BGR frames scaled to 0-1, first
30 frames of the utterance, per-utterance normalised mel), except for VIDEO_SIZE.
"""
import os
import sys
import threading
import time

import av
import cv2
import numpy as np
import torch
import torchaudio
from faster_whisper import WhisperModel
from transformers import AutoTokenizer

from models import MultimodalSentimentModel

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
SENTIMENTS = ["negative", "neutral", "positive"]

SAMPLE_RATE = 16000
FRAMES = 30
MEL_FRAMES = 300
# Training used 224. At 160 the video network is about 5x faster on 2 CPU threads
# and picked the same labels on a 20-line test clip; set 224 for exact parity.
VIDEO_SIZE = int(os.getenv("EVA_VIDEO_SIZE", "160"))
MAX_SECONDS = int(os.getenv("EVA_MAX_SECONDS", "120"))
WHISPER_MODEL = os.getenv("EVA_WHISPER", "base")


class UserError(ValueError):
    """A problem with the uploaded clip, worded for the person who uploaded it."""


def cpu_threads():
    # In a container os.cpu_count() reports the host's cores, and running dozens
    # of threads on 2 vCPUs is far slower than running 2. Spaces set CPU_CORES.
    try:
        return max(1, int(float(os.environ["CPU_CORES"])))
    except (KeyError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        return max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):  # not in a container, or no limit set
        return min(8, os.cpu_count() or 2)


def read_audio(path):
    """The clip's audio as 16 kHz mono float32."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks, samples = [], 0
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                raise UserError("This clip has no audio track. EVA needs speech to work with.")
            packets = container.demux(container.streams.audio[0])
            while samples <= MAX_SECONDS * SAMPLE_RATE:
                packet = next(packets, None)
                if packet is None:
                    break
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:
                    continue  # skip a damaged packet, keep the rest of the clip
                for frame in frames:
                    for out in resampler.resample(frame):
                        chunks.append(out.to_ndarray().reshape(-1))
                        samples += len(chunks[-1])
            chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
    except av.error.FFmpegError as e:
        raise UserError("This file could not be read as a video. Try exporting it as an MP4.") from e
    audio = np.concatenate(chunks or [np.zeros(0, np.int16)]).astype(np.float32) / 32768
    if len(audio) < SAMPLE_RATE // 4:
        raise UserError("This clip is too short. Try one with at least a full sentence.")
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        raise UserError(f"This clip is longer than {MAX_SECONDS} seconds. Trim it and try again.")
    return audio


def read_frames(path, segments):
    """First FRAMES frames of every segment, from a single pass over the file."""
    out = [[] for _ in segments]
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise UserError("This video could not be opened. Try exporting it as an MP4.")
        last_end = max(s["end"] for s in segments)
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t > last_end:
                break
            wanted = [i for i, s in enumerate(segments)
                      if s["start"] <= t < s["end"] and len(out[i]) < FRAMES]
            if not wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            interp = cv2.INTER_LINEAR if VIDEO_SIZE == 224 else cv2.INTER_AREA
            frame = cv2.resize(frame, (VIDEO_SIZE, VIDEO_SIZE), interpolation=interp)
            for i in wanted:
                out[i].append(frame)
    finally:
        cap.release()
    return out


def frames_to_tensor(frames):
    clip = np.zeros((FRAMES, VIDEO_SIZE, VIDEO_SIZE, 3), np.float32)
    if frames:
        clip[:len(frames)] = np.stack(frames)
    return torch.from_numpy(clip / 255.0).permute(0, 3, 1, 2).unsqueeze(0)


class Analyzer:
    def __init__(self, model_dir="."):
        threads = cpu_threads()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(threads)

        # Deployed copy first, then the one training/train.py writes.
        folders = [model_dir, os.path.join(model_dir, "..", "training")]
        paths = [os.path.join(f, "saved_models", "checkpoint.pth") for f in folders]
        path = next((p for p in paths if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(f"Model weights not found at {paths[0]}")
        self.model = MultimodalSentimentModel()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_mels=64, n_fft=1024, hop_length=512)
        # Whisper stays on the CPU: int8 is fast there and needs no CUDA libraries.
        self.whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=threads)
        self.lock = threading.Lock()

    def transcribe(self, audio):
        segments, _ = self.whisper.transcribe(
            audio, beam_size=1, vad_filter=True, condition_on_previous_text=False)
        limit = len(audio) / SAMPLE_RATE
        found = []
        for s in segments:
            start, end = max(0.0, s.start), min(s.end, limit)
            if s.text.strip() and end - start >= 0.1:
                found.append({"start": round(start, 2), "end": round(end, 2), "text": s.text.strip()})
        return found

    def audio_features(self, audio, seg):
        wave = audio[int(seg["start"] * SAMPLE_RATE):int(seg["end"] * SAMPLE_RATE)]
        mel = self.mel(torch.from_numpy(wave.copy()).unsqueeze(0))
        mel = (mel - mel.mean()) / mel.std().clamp_min(1e-8)
        mel = torch.nn.functional.pad(mel, (0, max(0, MEL_FRAMES - mel.size(2))))
        return mel[:, :, :MEL_FRAMES].unsqueeze(0)

    @torch.inference_mode()
    def classify(self, text, frames, mel):
        # No padding to 128: the attention mask makes the result the same, only slower.
        tokens = self.tokenizer(text, truncation=True, max_length=128, return_tensors="pt").to(self.device)
        out = self.model(tokens, frames.to(self.device), mel.to(self.device))
        emotions = out["emotions"].softmax(1)[0].tolist()
        sentiments = out["sentiments"].softmax(1)[0].tolist()
        return dict(zip(EMOTIONS, emotions)), dict(zip(SENTIMENTS, sentiments))

    def stream(self, path):
        """Yield event dicts: queued?, status, transcript, segment..., done."""
        if not self.lock.acquire(blocking=False):
            yield {"type": "queued"}
            self.lock.acquire()
        try:
            t0 = time.perf_counter()
            yield {"type": "status", "stage": "listening"}
            audio = read_audio(path)
            segments = self.transcribe(audio)
            if not segments:
                raise UserError("No speech was found in this clip. Try one where someone is talking.")
            t1 = time.perf_counter()
            yield {"type": "transcript", "duration": round(len(audio) / SAMPLE_RATE, 2),
                   "segments": segments, "seconds": round(t1 - t0, 2)}

            clips = read_frames(path, segments)
            for i, seg in enumerate(segments):
                emotions, sentiments = self.classify(
                    seg["text"], frames_to_tensor(clips[i]), self.audio_features(audio, seg))
                clips[i] = None
                yield {"type": "segment", "index": i, "emotions": emotions, "sentiments": sentiments}
            yield {"type": "done", "seconds": round(time.perf_counter() - t0, 2)}
        finally:
            self.lock.release()

    def analyze(self, path):
        """Same work as stream(), collected into one result."""
        result = {}
        for event in self.stream(path):
            if event["type"] == "transcript":
                result = {"duration": event["duration"], "segments": event["segments"]}
            elif event["type"] == "segment":
                result["segments"][event["index"]].update(
                    emotions=event["emotions"], sentiments=event["sentiments"])
            elif event["type"] == "done":
                result["seconds"] = event["seconds"]
        return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python inference.py path/to/video.mp4")
    here = os.path.dirname(os.path.abspath(__file__))
    for s in Analyzer(here).analyze(sys.argv[1])["segments"]:
        emotion = max(s["emotions"], key=s["emotions"].get)
        sentiment = max(s["sentiments"], key=s["sentiments"].get)
        print(f"{s['start']:6.1f}s  {emotion:<9}{s['emotions'][emotion]:4.0%}  "
              f"{sentiment:<9}{s['sentiments'][sentiment]:4.0%}  {s['text']}")
