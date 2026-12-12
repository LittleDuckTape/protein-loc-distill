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

DISCLAIMER = "This is a model prediction for research and education, not a lab result."

NOTES = json.loads((Path(__file__).parent / "compartments.json").read_text())

SYSTEM_PROMPT = (
    "You explain the output of a protein subcellular localization model to "
    "students. Use ONLY the facts in the context. Rules:\n"
    "- The model only outputs scores. It gives no reasons and does not look for "
    "motifs. The pattern checks are separate simple rules.\n"
    "- Each compartment has its own threshold. Never write a number that is not in "
    "the context.\n"
    "- Only discuss the compartments listed under 'Scores worth mentioning'.\n"
    "- For the pattern checks, restate the given statements in your own words. Do not "
    "add, list or reverse any check.\n"
    "- Do not invent motifs, protein names, functions or literature.\n"
    "- Keep the meaning of each pattern-check statement exactly. If it says a check "
    "neither supports nor rules out a compartment, say that.\n"
    "- Write exactly 2 short paragraphs, under 120 words in total, plain English, no "
    "headings, lists or capitalised words for emphasis:\n"
    "  1. What the model predicted, with the scores and their thresholds.\n"
    "  2. What the pattern checks mean for this prediction.\n"
    "- Stop after paragraph 2. Do not write a conclusion or summary: one is added "
    "automatically."
)


# which compartments each pattern check points to
CHECK_POINTS_TO = {
    "ER-retention": ["Endoplasmic reticulum"],
    "peroxisomal": ["Peroxisome"],
    "signal peptide": ["Extracellular", "Endoplasmic reticulum", "Golgi apparatus",
                       "Lysosome/Vacuole", "Cell membrane"],
    "transit peptide": ["Mitochondrion", "Plastid"],
    "transmembrane": ["Cell membrane", "Endoplasmic reticulum", "Golgi apparatus"],
    "nuclear localization": ["Nucleus"],
}
CHECK_NAMES = {
    "ER-retention": "ER-retention signal", "peroxisomal": "peroxisomal signal",
    "signal peptide": "signal peptide", "transit peptide": "mitochondrial/plastid transit peptide",
    "transmembrane": "transmembrane segment", "nuclear localization": "nuclear localization signal",
}


def interpret_checks(seq, predicted, leading=()):
    """Plain-English statements about what the pattern checks mean for this prediction."""
    hints = sequence_features(seq)
    found = {k: next((h for h in hints if k in h), None) for k in CHECK_POINTS_TO}
    pred = set(predicted)
    out = []
    for k, hint in found.items():
        targets = CHECK_POINTS_TO[k]
        if hint:
            hit = [t for t in targets if t in pred]
            lean = [t for t in targets if t in leading] if not pred else []
            if hit:
                out.append(f"{hint} This agrees with the prediction of {', '.join(hit)}.")
            elif lean:
                out.append(f"{hint} Nothing passed its threshold, but this fits the model's "
                           f"highest scores ({', '.join(lean)}).")
            else:
                out.append(f"{hint} This points to {' or '.join(targets[:3])}, which the "
                           "model did not predict, so the check and the model disagree.")
        else:
            for t in targets:
                if t in pred and len(targets) <= 3:
                    out.append(f"No {CHECK_NAMES[k]} was found. Many {t} proteins do not have "
                               f"a clear one, so this neither supports nor rules out {t}.")
                    break
    if "Cytoplasm" in pred:
        if not any(found.values()):
            out.append("No targeting signal of any kind was found, which fits Cytoplasm, "
                       "since cytoplasmic proteins usually have none.")
    if not out:
        out.append("The pattern checks found nothing that bears on this prediction.")
    return out


def verdict(result, statements):
    """Rule-based 'Overall' sentence, so the conclusion never depends on the LLM."""
    pred = [x for x in result["scores"] if x["label"] in result["predicted"]]
    if not pred:
        top = max(result["scores"], key=lambda x: x["prob"])
        first = (f"Overall, the prediction is uncertain: no compartment passed its threshold, "
                 f"and the highest score was {top['label']} at {top['prob']:.2f}.")
    else:
        margin = min(x["prob"] - x["threshold"] for x in pred)
        strength = "clear" if margin >= 0.25 else "moderate" if margin >= 0.1 else "borderline"
        names = " and ".join(x["label"] for x in pred)
        first = f"Overall, the model gives a {strength} prediction of {names}."
    agree = sum(("agrees" in t) or ("fits" in t) for t in statements)
    disagree = sum("disagree" in t for t in statements)
    if disagree:
        second = ("Some pattern checks point elsewhere, so treat the result with extra care.")
    elif agree:
        second = ("The pattern checks are consistent with it, although they are weak "
                  "evidence on their own.")
    else:
        second = "The pattern checks neither confirm nor contradict it."
    return first + " " + second


def build_context(result):
    scores = sorted(result["scores"], key=lambda s: -s["prob"])
    top = scores[:3]
    # predicted compartments, plus any that came close to their threshold
    relevant = set(result["predicted"]) | {
        s["label"] for s in scores if s["prob"] >= 0.2 and s["prob"] >= s["threshold"] - 0.1}
    if not relevant:
        relevant = {s["label"] for s in scores[:2]}
    hints = sequence_features(result["_sequence"])

    lines = [
        f"Model variant: {result['model_name']} (a small ESM-2-8M student model "
        "distilled from larger protein language models).",
        f"Sequence length: {result['length']} residues"
        + (f" (only the first {result['max_len']} residues were given to the model)."
           if result["truncated"] else "."),
        "Predicted compartments (score above threshold): "
        + (", ".join(result["predicted"]) or "none"),
        "Scores worth mentioning (independent yes/no probabilities; they do not sum to 1):",
    ]
    shown = [s for s in scores if s["label"] in relevant]
    lines += [f"  - {s['label']}: {s['prob']:.2f} (its threshold {s['threshold']:.2f})"
              for s in shown]
    rest = [s for s in scores if s["label"] not in relevant]
    if rest:
        lines.append(f"  - All {len(rest)} other compartments scored {max(s['prob'] for s in rest):.2f} or lower.")
    lines.append("Compartment notes:")
    lines += [f"  - {lab}: {NOTES[lab]}" for lab in relevant if lab in NOTES]
    lines.append("What the simple pattern checks (separate from the model) mean here:")
    statements = interpret_checks(result["_sequence"], result["predicted"],
                                  [x["label"] for x in scores[:2]])
    lines += [f"  - {t}" for t in statements]
    result["_verdict"] = verdict(result, statements)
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
    parts.append("This is a short automatic summary. For a fuller written explanation, "
                 "install and start Ollama (see the README).")
    parts.append(DISCLAIMER)
    return "\n\n".join(parts)


async def stream_explanation(result):
    context, hints, top = build_context(result)
    payload = {
        "model": OLLAMA_MODEL,
        "stream": True,
        "options": {"temperature": 0.2, "num_predict": 350},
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
                        yield "\n\n" + result["_verdict"] + "\n\n" + DISCLAIMER
                        return
    except (httpx.HTTPError, RuntimeError, json.JSONDecodeError):
        yield fallback_explanation(result, hints, top)