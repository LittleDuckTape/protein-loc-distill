"""
Protein Chatbot: local web app.

Run:  python app.py      then open http://127.0.0.1:8000
Binds to 127.0.0.1 only, so the app is not reachable from other computers.
Sequences are processed in memory and never written to disk.
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import asyncio
from contextlib import asynccontextmanager

from explainer import stream_explanation, warm_up
from predictor import DEFAULT_VARIANT, Predictor

ROOT = Path(__file__).parent
@asynccontextmanager
async def lifespan(_app):
    asyncio.create_task(warm_up())     # load the LLM in the background; the app starts at once
    yield


app = FastAPI(title="Protein Chatbot", lifespan=lifespan)
predictor = Predictor(ROOT / "models")


class Query(BaseModel):
    sequence: str
    model: str = DEFAULT_VARIANT


def _run(q: Query):
    try:
        return predictor.predict(q.sequence, q.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/models")
def models():
    return {"default": DEFAULT_VARIANT, "models": predictor.list_models()}


EXAMPLES = [  # real DeepLoc proteins from models/check_proteins.json, by their true location
    (43, "A mitochondrial protein"),
    (16, "A nuclear and cytoplasmic protein"),
    (76, "A membrane and ER protein"),
]


@app.get("/api/examples")
def examples():
    import json
    path = ROOT / "models" / "check_proteins.json"
    if not path.exists():
        return {"examples": []}
    rows = {p["row"]: p for p in json.loads(path.read_text())["proteins"]}
    return {"examples": [{"name": name, "sequence": rows[r]["sequence"],
                          "true_labels": rows[r]["true_labels"]}
                         for r, name in EXAMPLES if r in rows]}


@app.post("/api/predict")
def predict(q: Query):
    result = _run(q)
    result.pop("_sequence", None)
    return result


@app.post("/api/explain")
async def explain(q: Query):
    result = _run(q)
    result["_variants"] = predictor.variants_predicted(result["_sequence"])
    return StreamingResponse(stream_explanation(result),
                             media_type="text/plain; charset=utf-8")


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)