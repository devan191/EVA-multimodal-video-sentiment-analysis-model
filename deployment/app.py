"""EVA web app: serves the interface and streams analysis results.

    GET  /                 the interface
    GET  /api/health       whether the model has finished loading
    GET  /api/samples      ready-made clips with saved results
    POST /api/analyze      upload a clip, get newline-delimited JSON events
    POST /predict/         upload a clip, get one JSON result
"""
import json
import os
import shutil
import tempfile
import threading
import traceback

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from inference import MAX_SECONDS, Analyzer, UserError

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
SAMPLES = os.path.join(WEB, "samples")
MAX_BYTES = 100 * 1024 * 1024

app = FastAPI(title="EVA")
state = {"analyzer": None, "error": None}
loaded = threading.Event()


def load():
    try:
        state["analyzer"] = Analyzer(HERE)
    except Exception as e:
        traceback.print_exc()
        state["error"] = str(e)
    loaded.set()


# Load in the background so the page opens immediately after a cold start.
threading.Thread(target=load, daemon=True).start()


def save_upload(video):
    if video.size and video.size > MAX_BYTES:
        raise HTTPException(413, f"This file is over {MAX_BYTES // 2**20} MB. Trim or compress it and try again.")
    suffix = os.path.splitext(video.filename or "")[1][:8] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        shutil.copyfileobj(video.file, f)
    return f.name


def analyzer():
    loaded.wait()
    if state["analyzer"] is None:
        raise RuntimeError("model failed to load")
    return state["analyzer"]


@app.get("/api/health")
def health():
    return {"ready": state["analyzer"] is not None, "failed": state["error"] is not None,
            "max_seconds": MAX_SECONDS, "max_bytes": MAX_BYTES}


@app.get("/api/samples")
def samples():
    if not os.path.isdir(SAMPLES):
        return []
    found = []
    for name in sorted(os.listdir(SAMPLES)):
        if name.endswith(".json"):
            with open(os.path.join(SAMPLES, name), encoding="utf-8") as f:
                found.append(json.load(f))
    return found


@app.post("/api/analyze")
def analyze(video: UploadFile = File(...)):
    path = save_upload(video)

    def events():
        try:
            if not loaded.is_set():
                yield json.dumps({"type": "status", "stage": "loading"}) + "\n"
            for event in analyzer().stream(path):
                yield json.dumps(event) + "\n"
        except UserError as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
        except Exception:
            traceback.print_exc()
            yield json.dumps({"type": "error", "message": "The analysis stopped unexpectedly. Try again, or try a different clip."}) + "\n"
        finally:
            os.remove(path)

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})


@app.post("/predict/")
def predict(video: UploadFile = File(...)):
    path = save_upload(video)
    try:
        return analyzer().analyze(path)
    except UserError as e:
        raise HTTPException(422, str(e))
    finally:
        os.remove(path)


class WebFiles(StaticFiles):
    """Browsers check for a newer copy on every visit, so an update never mixes old and new files."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", WebFiles(directory=WEB, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "7860")))
