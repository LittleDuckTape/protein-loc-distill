"""
Builds a grounded prompt and streams an explanation from a local LLM (Ollama).
If Ollama is not running, falls back to a template explanation so the
"Need an explanation?" box always works.

Settings (environment variables):
    OLLAMA_URL    default http://127.0.0.1:11434
    OLLAMA_MODEL  default llama3.2:3b
"""
import json
import os
from pathlib import Path

import httpx

from features import sequence_features

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")

NOTES = json.loads((Path(__file__).parent / "compartments.json").read_text())

SYSTEM_PROMPT = (
    "You explain the output of a protein subcellular localization model to "
    "students. Use ONLY the facts given in the context: the model's scores, the "
    "compartment notes, and the sequence hints. The model only outputs scores: it "
    "gives no reasons and does not look for motifs. The sequence hints come from "
    "separate simple pattern rules, so never say the model found, used or recognised "
    "a motif; present the hints as independent checks that agree or disagree with the "
    "prediction. Do not invent motifs, protein "
    "names, functions, or literature. Say plainly when the evidence is weak or "
    "when the scores are close. Write 2-4 short paragraphs in plain English, "
    "no headings. End with one sentence noting this is a model prediction for "
    "research and education, not a lab result."
)


def build_context(result):
    scores = sorted(result["scores"], key=lambda s: -s["prob"])
    top = scores[:3]
    relevant = {s["label"] for s in top} | set(result["predicted"])
    hints = sequence_features(result["_sequence"])

    lines = [
        f"Model variant: {result['model_name']} (a small ESM-2-8M student model "
        "distilled from larger protein language models).",
        f"Sequence length: {result['length']} residues"
        + (f" (only the first {result['max_len']} residues were given to the model)."
           if result["truncated"] else "."),
        "Predicted compartments (score above threshold): "
        + (", ".join(result["predicted"]) or "none"),
        "All scores (independent yes/no probabilities per compartment; they do not sum to 1):",
    ]
    lines += [f"  - {s['label']}: {s['prob']:.2f} (threshold {s['threshold']:.2f})"
              for s in scores]
    lines.append("Compartment notes:")
    lines += [f"  - {lab}: {NOTES[lab]}" for lab in relevant if lab in NOTES]
    lines.append("Sequence hints from simple pattern rules (separate from the model):")
    lines += [f"  - {h}" for h in hints] or ["  - No obvious targeting motif found by the simple rules."]
    return "\n".join(lines), hints, top


def fallback_explanation(result, hints, top):
    pred = result["predicted"]
    parts = []
    if pred:
        parts.append(f"The {result['model_name']} model predicts this protein is located in "
                     f"**{', '.join(pred)}**. Its scores for the top compartments were "
                     + ", ".join(f"{s['label']} {s['prob']:.2f}" for s in top) + ".")
    else:
        parts.append(f"No compartment passed its threshold. The highest score was "
                     f"{top[0]['label']} at {top[0]['prob']:.2f}, so the prediction is uncertain.")
    main = pred[0] if pred else top[0]["label"]
    if main in NOTES:
        parts.append(f"About this compartment: {NOTES[main]}")
    if hints:
        parts.append("Simple pattern checks (separate from the model): " + " ".join(hints))
    else:
        parts.append("The simple pattern checks found no obvious targeting motif. The model's "
                     "scores are based on patterns it learned from whole sequences.")
    parts.append("(The local language model was not reachable, so this is a template "
                 "explanation. Start Ollama for a written explanation.) This is a model "
                 "prediction for research and education, not a lab result.")
    return "\n\n".join(parts)


async def stream_explanation(result):
    context, hints, top = build_context(result)
    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "options": {"temperature": 0.3},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Context:\n" + context +
             "\n\nExplain what the model predicted and what the pattern checks suggest."},
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=2)) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"Ollama returned {r.status_code}")
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        yield text
                    if chunk.get("done"):
                        return
    except (httpx.HTTPError, RuntimeError, json.JSONDecodeError):
        yield fallback_explanation(result, hints, top)