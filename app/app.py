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

from explainer import stream_explanation
from predictor import DEFAULT_VARIANT, Predictor

ROOT = Path(__file__).parent
app = FastAPI(title="Protein Chatbot")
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


@app.post("/api/predict")
def predict(q: Query):
    result = _run(q)
    result.pop("_sequence", None)
    return result


@app.post("/api/explain")
async def explain(q: Query):
    result = _run(q)
    return StreamingResponse(stream_explanation(result),
                             media_type="text/plain; charset=utf-8")


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)