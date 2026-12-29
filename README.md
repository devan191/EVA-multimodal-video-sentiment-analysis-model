# EVA: watch the feeling change

EVA reads the words, the face and the voice in a video, and shows the emotion of every sentence as it plays.

**[Live demo](https://huggingface.co/spaces/devangoyal/EVA-multimodal-video-sentiment-analysis-model)**

## What it does

- Upload a clip or record yourself in the browser
- **The room:** a WebGL shader spills light from the video, coloured by the mix of emotions at that moment
- **The lettering:** seven words that grow and shrink with their scores as the video plays
- **The river:** a timeline of all seven scores, as thick as the voice is loud. Drag it to move through the clip
- Results stream in one sentence at a time, and every line is listed below the player

The interface is plain HTML, CSS and JavaScript with no build step or libraries.

## How it works

```
             ┌─ words ── BERT ──────────────┐
clip ─ Whisper ─ face ─── 3D ResNet-18 ─────┼─ fusion ─┬─ emotion (7)
 (split into └─ voice ── mel + 1D CNN ──────┘          └─ sentiment (3)
  sentences)
```

Each encoder produces 128 features. They are concatenated, fused, and passed to two classification heads. BERT and the 3D ResNet are pretrained and frozen; the projections, fusion layer and heads were trained on [MELD](https://affective-meld.github.io/), labelled dialogue from the TV series Friends.

## Making it fast on a free CPU

The demo runs on 2 vCPUs. Profiling the first version showed the 3D ResNet taking 7.4 s per sentence, about 85% of the time spent on each one.

| On 2 CPU threads, 21-second clip | Before | After |
| --- | --- | --- |
| Transcription | 18.7 s | 5.8 s |
| Video network, per sentence | 7.4 s | 1.5 s * |
| Cutting and re-encoding, per sentence | 0.5 s | none |

\* All three encoders together, for the new version.

- Video input reduced from 224 to 160 pixels. On the 20 sentences of the test clip, the top emotion and sentiment were unchanged. This has not been measured on the full MELD test set; set `EVA_VIDEO_SIZE=224` for the training resolution.
- Transcription moved to faster-whisper with int8 weights
- Frames and audio are read in one pass, with no ffmpeg re-encode per sentence
- Results are streamed, so the first ones show up before the clip is finished

Measured on a laptop limited to 2 threads. A hosted vCPU will be slower.

## Run it locally

You need Python 3.10+ and the trained weights at `deployment/saved_models/checkpoint.pth` (stored with Git LFS).

```
cd deployment
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860. A CUDA GPU is used if there is one.

For the terminal instead: `python inference.py path/to/video.mp4`

### API

| Endpoint | Returns |
| --- | --- |
| `POST /predict/` | One JSON result |
| `POST /api/analyze` | Newline-delimited JSON events, as each sentence finishes |

Both take a `video` file, up to 2 minutes and 100 MB.

### Sample clips

To offer ready-made results, put `name.mp4` in `deployment/web/samples/` with a `name.json` next to it: the `/predict/` result plus `"title"` and `"video": "name.mp4"`. Only use footage you have the rights to.

## Layout

```
deployment/   app.py (server), inference.py (engine), models.py, web/ (interface)
training/     dataset loading, model and training scripts
```

## Limits

EVA was trained on acted sitcom dialogue. Treat its output as a demonstration, not as a judgement of what someone actually feels.
