"""
Explains a prediction in plain English.

How it works
  1. Code works out the facts: the scores worth mentioning, what each simple pattern
     check means for this prediction, and whether the five model variants agree.
  2. A local LLM (Ollama) writes two short paragraphs from those facts.
  3. Code checks the LLM's text (no invented numbers or compartments, no conclusion of
     its own). If the check fails it retries once; if that fails too, it uses a
     written-by-code version of the same two paragraphs.
  4. Code adds the "Overall" verdict and the disclaimer, so the conclusion never
     depends on the LLM.
If Ollama is not running, steps 2-3 are skipped and the written-by-code version is used.

Settings (environment variables):
    OLLAMA_URL    default http://127.0.0.1:11434
    OLLAMA_MODEL  default llama3.2:3b
"""
import json
import os
import re
from collections import OrderedDict
from pathlib import Path

import httpx

from features import sequence_features

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
KEEP_ALIVE = "30m"          # keep the LLM in memory between explanations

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
    "- For the pattern checks, restate the given statements in your own words, keeping "
    "their meaning exactly. Do not add, list or reverse any check. Write 'no ... was "
    "found', never 'the protein does not have'.\n"
    "- A pattern check is only a hint. Keep its hedging words ('can indicate', "
    "'resembles', 'typical of'); never say a signal is present or that the protein "
    "is moved, imported or translocated anywhere.\n"
    "- Do not repeat a point you have already made.\n"
    "- Do not invent motifs, protein names, functions or literature.\n"
    "- Do not judge how confident or strong the prediction is: that is added "
    "automatically. Do not mention 'the context' or 'the notes'.\n"
    "- Write exactly 2 short paragraphs, under 120 words in total, plain English, no "
    "headings, lists or capitalised words for emphasis:\n"
    "  1. What the model predicted, with the scores and their thresholds.\n"
    "  2. What the pattern checks mean for this prediction.\n"
    "- Stop after paragraph 2. Do not write a conclusion or summary: one is added "
    "automatically."
)

# which compartments each pattern check points to, and how much weight it carries
CHECKS = {
    "ER-retention":         ("ER-retention signal", ["Endoplasmic reticulum"], True),
    "peroxisomal":          ("peroxisomal signal", ["Peroxisome"], True),
    "signal peptide":       ("signal peptide", ["Extracellular", "Endoplasmic reticulum",
                             "Golgi apparatus", "Lysosome/Vacuole", "Cell membrane"], True),
    "transit peptide":      ("mitochondrial/plastid transit peptide",
                             ["Mitochondrion", "Plastid"], True),
    "transmembrane":        ("transmembrane segment",
                             ["Cell membrane", "Endoplasmic reticulum", "Golgi apparatus"], True),
    # basic clusters turn up by chance in many proteins: a weak hint only
    "nuclear localization": ("nuclear localization signal", ["Nucleus"], False),
}


# ---------------------------------------------------------------- facts (code) ----

def interpret_checks(seq, predicted, leading=()):
    """Plain-English statements about what the pattern checks mean for this prediction.
    Each is (text, kind) with kind in {'agree', 'disagree', 'neutral'}."""
    hints = sequence_features(seq)
    found = {k: next((h for h in hints if k in h), None) for k in CHECKS}
    pred = set(predicted)
    out = []
    def either(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " or " + xs[-1]

    for k, hint in found.items():
        name, targets, strong = CHECKS[k]
        if hint:
            hit = [t for t in targets if t in pred]
            lean = [t for t in targets if t in leading] if not pred else []
            if hit:
                out.append((f"{hint} This fits the prediction of {' and '.join(hit)}.", "agree"))
            elif lean:
                out.append((f"{hint} Nothing passed its threshold, but this fits "
                            f"{' and '.join(lean)}, one of the higher scores.", "lean"))
            elif strong:
                tail = "which scored low here" if not pred else "which the model did not predict"
                out.append((f"{hint} That would point to {either(targets[:3])}, {tail}.",
                            "disagree"))
            else:
                out.append((f"{hint} Such clusters often occur by chance, so this is weak "
                            "evidence" + (" and does not count against the prediction."
                                          if pred else "."), "neutral"))
        else:
            for t in targets:
                if t in pred and len(targets) <= 3:
                    out.append((f"No {name} was found. Many {t} proteins do not have a clear "
                                f"one, so this neither supports nor rules out {t}.", "neutral"))
                    break
    if "Cytoplasm" in pred and not any(found.values()):
        out.append(("No targeting signal of any kind was found, which fits Cytoplasm, "
                    "since cytoplasmic proteins usually have none.", "agree"))
    if not out:
        out.append(("The pattern checks found nothing that bears on this prediction.", "neutral"))
    return out


def variant_agreement(result):
    """How many of the model variants predict each compartment that this one predicts."""
    others = result.get("_variants") or {}
    if len(others) < 2:
        return None
    labels = result["predicted"] or [max(result["scores"], key=lambda x: x["prob"])["label"]]
    return {lab: sum(lab in p for p in others.values()) for lab in labels}, len(others)


def relevant_scores(result):
    scores = sorted(result["scores"], key=lambda s: -s["prob"])
    # predicted compartments, plus the top three scores that are not negligible
    keep = set(result["predicted"]) | {s["label"] for s in scores[:3] if s["prob"] >= 0.1}
    if not keep:
        keep = {s["label"] for s in scores[:2]}
    shown = [s for s in scores if s["label"] in keep]
    rest = [s for s in scores if s["label"] not in keep]
    return scores, shown, rest


def build_facts(result):
    scores, shown, rest = relevant_scores(result)
    statements = interpret_checks(result["_sequence"], result["predicted"],
                                  [x["label"] for x in shown])
    agreement = variant_agreement(result)

    lines = [
        f"Model variant: {result['model_name']} (a small ESM-2-8M student model "
        "distilled from larger protein language models).",
        f"Sequence length: {result['length']} residues"
        + (f" (only the first {result['max_len']} residues were given to the model)."
           if result["truncated"] else "."),
        ("Predicted compartments (score above its threshold): " + ", ".join(result["predicted"])
         if result["predicted"] else
         "Predicted compartments: none. No score passed its threshold, so the model makes "
         "no prediction; describe the highest scores as below their thresholds."),
        "Scores worth mentioning (independent yes/no probabilities; they do not sum to 1):",
    ]
    lines += [f"  - {s['label']}: {s['prob']:.2f}, "
              f"{'above' if s['prob'] >= s['threshold'] else 'below'} its threshold of "
              f"{s['threshold']:.2f}" for s in shown]
    if rest:
        top_rest = max(s["prob"] for s in rest)
        lines.append(f"  - All {len(rest)} other compartments scored "
                     + (f"{top_rest:.2f} or lower." if top_rest >= 0.005 else "close to 0."))
    lines.append("What the simple pattern checks (separate from the model) mean here:")
    lines += [f"  - {t}" for t, _ in statements]
    context = "\n".join(lines)
    return {"context": context, "shown": shown, "rest": rest, "predicted": result["predicted"],
            "statements": statements, "agreement": agreement}


def verdict(result, facts):
    """Rule-based 'Overall' paragraph, so the conclusion never depends on the LLM."""
    pred = sorted((x for x in result["scores"] if x["label"] in result["predicted"]),
                  key=lambda x: -x["prob"])
    if not pred:
        top = max(result["scores"], key=lambda x: x["prob"])
        out = [f"Overall, the prediction is uncertain: no compartment passed its threshold, "
               f"and the highest score was {top['label']} at {top['prob']:.2f}."]
    else:
        margin = min(x["prob"] - x["threshold"] for x in pred)
        strength = "clear" if margin >= 0.25 else "moderate" if margin >= 0.1 else "borderline"
        out = [f"Overall, the model gives a {strength} prediction of "
               + " and ".join(x["label"] for x in pred) + "."]

    others = result.get("_variants") or {}
    if not pred and len(others) >= 2:
        n = len(others)
        empty = sum(not p for p in others.values())
        picks = {}
        for p in others.values():
            for lab in p:
                picks[lab] = picks.get(lab, 0) + 1
        if empty == n:
            out.append(f"None of the {n} model variants finds a clear compartment either.")
        else:
            common = max(picks, key=picks.get)
            out.append(f"{empty} of {n} model variants also find no clear compartment; "
                       f"the rest lean towards {common}.")
    elif facts["agreement"]:
        counts, n = facts["agreement"]
        everyone = [lab for lab, c in counts.items() if c == n]
        some = [(lab, c) for lab, c in counts.items() if c < n]
        bits = []
        if everyone:
            bits.append(f"all {n} model variants predict " + " and ".join(everyone))
        bits += [f"{c} of {n} variants predict{'s' if c == 1 else ''} {lab}" for lab, c in some]
        sentence = "; ".join(bits)
        out.append(sentence[0].upper() + sentence[1:] + ".")
        shaky = [lab for lab, c in some if c <= n // 2]
        if shaky:
            out.append(f"So {' and '.join(shaky)} depends on how the model was trained.")

    kinds = [k for _, k in facts["statements"]]
    if not pred:
        leans = sorted({lab for t, k in facts["statements"] if k == "lean"
                        for lab in LABELS if lab in t.split("fits ")[-1]})
        if leans:
            out.append(f"The pattern checks hint at {' and '.join(leans)}, but they are weak "
                       "evidence on their own.")
        elif "disagree" in kinds:
            out.append("Some pattern checks hint at compartments that scored low here, so "
                       "there is no consistent signal.")
        else:
            out.append("The pattern checks do not point anywhere in particular.")
    elif "disagree" in kinds:
        out.append("Some pattern checks point elsewhere, so treat the result with extra care.")
    elif "agree" in kinds:
        out.append("The pattern checks are consistent with it, although they are weak "
                   "evidence on their own.")
    else:
        out.append("The pattern checks neither confirm nor contradict it.")
    if result["truncated"]:
        out.append(f"Only the first {result['max_len']} residues were used, so signals "
                   "near the end of this long sequence were not seen by the model.")
    return " ".join(out)


def written_by_code(result, facts):
    """The same two paragraphs the LLM is asked for, written from templates."""
    def score(s):
        side = "above" if s["prob"] >= s["threshold"] else "below"
        return f"{s['label']} at {s['prob']:.2f} ({side} its threshold of {s['threshold']:.2f})"

    def both(xs):
        return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]

    shown = facts["shown"]
    if result["predicted"]:
        hits = [score(s) for s in shown if s["label"] in result["predicted"]]
        p1 = f"The {result['model_name']} model predicts {both(hits)}."
        other = [score(s) for s in shown if s["label"] not in result["predicted"]]
        if other:
            p1 += f" Other notable score{'s were' if len(other) > 1 else ' was'} {both(other)}."
    else:
        p1 = ("No compartment passed its threshold, so the model makes no prediction. "
              f"The highest score{'s were' if len(shown) > 1 else ' was'} "
              f"{both([score(s) for s in shown])}.")
    st = [t for t, _ in facts["statements"]]
    if st == ["The pattern checks found nothing that bears on this prediction."]:
        p2 = ("Simple pattern checks, which are separate from the model, found nothing that "
              "bears on this prediction.")
    else:
        p2 = "Simple pattern checks, which are separate from the model, give these hints. " + " ".join(st)
    return p1 + "\n\n" + p2


# -------------------------------------------------------------- LLM output check ----

LABELS = list(NOTES)
# words for each kind of signal; the LLM may only use them if a check reported it
CONCEPTS = [
    (r"signal peptide|secretory|secreted|hydrophobic stretch", "signal peptide"),
    (r"transit peptide|presequence", "transit peptide"),
    (r"nuclear localization|\bNLS\b|basic cluster", "nuclear localization"),
    (r"transmembrane|hydrophobic segment", "transmembrane"),
    (r"KDEL|HDEL|ER[- ]retention|retention signal", "er-retention"),
    (r"peroxisomal (targeting )?signal|PTS1", "peroxisomal"),
]
BANNED = [
    r"\b(the protein|it) (does not have|doesn't have|lacks)\b",
    r"\bthe model (found|finds|identified|recogni[sz]ed|detected|used|looked)\b",
    r"\b(overall|in conclusion|in summary|to summari[sz]e)\b",
    r"\btransloca\w*|\bimported\b",
    r"\bthe presence of an? (signal|transit|nuclear|ER|peroxisomal|mitochondrial)",
    r"\b(the protein|it) (is|was) not (localized|localised|located|found|present)\b",
    r"\bsupported by the fact\b", r"\bthe fact that\b",
    r"\b(high|low|strong|weak|good|significant|reasonable) (probability|likelihood|chance)\b",
    r"\bconfiden(t|tly|ce)\b", r"\b(un)?certain(ty|ly)?\b", r"\bsure\b",
    r"\bthe model is (fairly|quite|very|highly|not|somewhat|reasonably|moderately|rather)\b",
    r"\b(strong|reliable|robust|convincing) (prediction|evidence|result)\b",
    # scores are separate yes/no scores, not shares of where the protein is
    r"\b(predominantly|exclusively|primarily|mostly|mainly)\b",
    r"\bsecreted (through|via|across|into) the (cell|plasma) membrane\b", r"\bcompartment notes?\b", r"\bthe notes\b", r"\bthe context\b",
]


def sentence_problems(text, facts):
    """Rule breaks in a piece of LLM text (used per sentence)."""
    problems = []
    allowed_nums = set(re.findall(r"\d+(?:\.\d+)?", facts["context"]))
    decimals = [n for n in allowed_nums if "." in n]
    allowed_nums |= {n.rstrip("0").rstrip(".") for n in decimals}      # 0.40 -> 0.4
    allowed_nums |= {str(round(float(n) * 100)) for n in decimals}      # 0.23 -> 23 (%)
    allowed_nums |= {str(i) for i in range(0, 21)}                      # small counts
    for num in re.findall(r"\d+(?:\.\d+)?", text):
        if num not in allowed_nums:
            problems.append(f"the number {num} is not in the context")
    for lab in LABELS:
        word = "Cell membrane" if lab == "Cell membrane" else lab.split("/")[0].split(" ")[0]
        pat = r"\b" + re.escape(word) + r"\b"
        if re.search(pat, text, re.I) and not re.search(pat, facts["context"], re.I):
            problems.append(f"{lab} is mentioned but is not one of the listed compartments")
    for pat in BANNED:
        m = re.search(pat, text, re.I)
        if m:
            problems.append(f"it uses the phrase '{m.group(0)}'")
    # "0.16, which is above its threshold of 0.40" must be true
    rel = (r"(\d\.\d+)[^.\d]{0,70}?\b(above|over|exceed\w*|higher than|greater than|"
           r"below|under|less than|lower than|short of)\b[^.\d]{0,40}?(\d\.\d+)")
    for m in re.finditer(rel, text, re.I):
        a, word, b = m.groups()
        # the first number must be a score, not itself a threshold ("threshold of 0.30, ...")
        if re.search(r"threshold\w*( is| of|:)?\s*$", text[max(0, m.start() - 25):m.start()], re.I):
            continue
        up = word.lower() in ("above", "over", "higher than", "greater than") or \
            word.lower().startswith("exceed")
        if (up and float(a) < float(b)) or (not up and float(a) >= float(b)):
            problems.append(f"it says {a} is {word} {b}, which is false")
    # "scored above the threshold for the extracellular compartment" must be true too,
    # even when no number is given: check each clause's direction word against the scores
    side_of = {s["label"]: s["prob"] >= s["threshold"]
               for s in facts["shown"] + facts["rest"] if "threshold" in s}
    last = frozenset()
    for clause in re.split(r",|;|\bbut\b|\bwhile\b|\bwhereas\b|\bunlike\b", text, flags=re.I):
        labs = _labels_in(clause) & set(side_of)
        if labs:
            last = labs
        d = re.search(r"\b(above|exceed\w*|passe[sd]|below|short of|fail\w*)\b",
                      clause, re.I)
        if not d or re.search(r"\bnot\b|n't\b", clause, re.I):
            continue
        up = d.group(1).lower() in ("above", "passes", "passed") or \
            d.group(1).lower().startswith("exceed")
        for lab in (labs or last):
            if side_of[lab] != up:
                problems.append(f"it says {lab} is {'above' if up else 'below'} its threshold, which is false")
    reported_found = " ".join(t for t, _ in facts["statements"] if not t.startswith("No ")).lower()
    for clause in re.split(r",|;|\bbut\b|\bwhile\b|\bwhereas\b|\bhowever\b", text, flags=re.I):
        negated = re.search(r"\bnot\b|n't\b|\bno\b|\black\w*|\babsen\w*|\bwithout\b",
                            re.sub(r"\b(does|do|did) not rule out\b", "", clause, flags=re.I), re.I)
        # "was also predicted to be in the extracellular space" when Extracellular was not predicted
        if re.search(r"\bpredict(ed|s|ion)\b", clause, re.I) and not negated:
            for lab in _labels_in(clause) - set(facts["predicted"]):
                problems.append(f"it says {lab} was predicted, but it did not pass its threshold")
        # a check that FOUND a signal must not be described as not finding it
        if negated:
            for pat, key in CONCEPTS:
                m = re.search(pat, clause, re.I)
                if m and key in reported_found:
                    problems.append(f"it says there is no {key}, but a pattern check found one")
    if not facts["predicted"] and re.search(
            r"\b(model|it) (predicted|predicts|has predicted)\b(?! no)|\bpredicted (to be|that)\b",
            text, re.I):
        problems.append("it says the model predicted a compartment, but none passed its threshold")
    reported = " ".join(t for t, _ in facts["statements"]).lower()
    found = " ".join(t for t, _ in facts["statements"] if not t.startswith("No ")).lower()
    for pat, key in CONCEPTS:
        m = re.search(pat, text, re.I)
        if m and key not in reported:
            problems.append(f"it mentions '{m.group(0)}', but no pattern check reported that")
        if key in found and re.search(r"\bno (typical |clear |obvious )?(" + pat + ")", text, re.I):
            problems.append(f"it says no {key} was found, but a check found one")
    return problems


def check_llm_text(text, facts):
    """Returns a list of problems in the whole text; empty means it is safe to show."""
    problems = sentence_problems(text, facts)
    paras = [p for p in text.split("\n\n") if p.strip()]
    if not 1 <= len(paras) <= 3:
        problems.append(f"it has {len(paras)} paragraphs instead of 2")
    if len(text.split()) > 180:
        problems.append("it is too long")
    return problems


_STOP = set("the a an of to in is are was were its it this that with and or for as at by on "
            "be has have had also which their than then there these those from".split())


def _content_words(sent):
    return {w for w in re.findall(r"[a-z]+", sent.lower()) if w not in _STOP}


def _label_word(lab):
    return "Cell membrane" if lab == "Cell membrane" else lab.split("/")[0].split(" ")[0]


# other ways the LLM names each compartment (whole words; signal names are left out on purpose,
# so "nuclear localization signal" or "peroxisomal signal" does not count as the compartment)
ALIASES = {
    "Cytoplasm": r"cytoplasm\w*|cytosol\w*",
    "Nucleus": r"nucle(us|i)|nuclear(?! localization)",
    "Extracellular": r"extracellular",
    "Cell membrane": r"cell membrane|plasma membrane",
    "Mitochondrion": r"mitochondri\w*",
    "Plastid": r"plastids?|chloroplasts?",
    "Endoplasmic reticulum": r"endoplasmic|ER(?![- ]retention)",
    "Lysosome/Vacuole": r"lysosom\w*|vacuol\w*",
    "Golgi apparatus": r"golgi",
    "Peroxisome": r"peroxisomes?|peroxisomal(?! (targeting |signal))",
}


def _labels_in(sent):
    # whole words only: "extracellular" must not count as "cell membrane"
    found = set()
    for lab in LABELS:
        pat = ALIASES.get(lab, re.escape(_label_word(lab)))
        flags = 0 if lab == "Endoplasmic reticulum" else re.I    # "ER" must stay upper case
        if lab == "Endoplasmic reticulum":
            pat = r"(?i:endoplasmic)|ER(?![- ]retention)"
        if re.search(r"\b(" + pat + r")\b", sent, flags):
            found.add(lab)
    return frozenset(found)


def salvage(text, facts):
    """Drops only the sentences that break a rule. Returns (two paragraphs, dropped list);
    a paragraph is None when nothing usable is left in it."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()][:2]
    kept, dropped = [], []
    seen = []
    for para in paras:
        good = []
        for sent in re.split(r"(?<=[.!?])\s+", para):
            probs = sentence_problems(sent, facts)
            words = _content_words(sent)
            if not probs and any(len(words & w) / max(1, len(words | w)) >= 0.6
                                 and _labels_in(sent) == labs for w, labs in seen):
                probs = ["it repeats an earlier sentence"]
            if probs:
                dropped.append((sent, probs))
            else:
                good.append(sent)
                seen.append((words, _labels_in(sent)))
        if good:   # a removed sentence can leave the next one starting with a dangling link word
            good[0] = re.sub(r"^(on the other hand|however|additionally|also|in addition|"
                             r"furthermore|moreover|but|this means that|therefore),?\s+", "",
                             good[0], flags=re.I)
            good[0] = good[0][:1].upper() + good[0][1:]
        kept.append(" ".join(good) if good else None)
    while len(kept) < 2:
        kept.append(None)
    return kept, dropped


async def ask_llm(client, facts, temperature, feedback=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Context:\n" + facts["context"] + "\n\nWrite the two "
         "paragraphs. Do not say how certain or confident the model is."
         + ("" if facts["predicted"] else " Start paragraph 1 with exactly: 'No compartment "
            "passed its threshold, so the model makes no prediction.'")},
    ]
    if feedback:
        messages += [
            {"role": "assistant", "content": feedback["text"]},
            {"role": "user", "content": "That breaks the rules: " + "; ".join(feedback["problems"])
             + ". Rewrite the two paragraphs following every rule."},
        ]
    r = await client.post(f"{OLLAMA_URL}/api/chat", json={
        "model": OLLAMA_MODEL, "stream": False, "keep_alive": KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": 350},
        "messages": messages,
    })
    if r.status_code != 200:
        raise RuntimeError(f"Ollama returned {r.status_code}")
    return r.json()["message"]["content"].strip()


# ------------------------------------------------------------------- public API ----

_cache = OrderedDict()      # (model, sequence) -> finished explanation; in memory only


async def warm_up():
    """Load the LLM into memory at app start so the first explanation is quick."""
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=2)) as client:
            r = await client.post(f"{OLLAMA_URL}/api/generate",
                                  json={"model": OLLAMA_MODEL, "keep_alive": KEEP_ALIVE})
        if r.status_code == 200:
            print(f"[explainer] {OLLAMA_MODEL} loaded")
        else:
            print(f"[explainer] Ollama answered {r.status_code}: is {OLLAMA_MODEL} pulled?")
    except httpx.HTTPError:
        print("[explainer] Ollama not reachable: explanations will be written by code")


async def stream_explanation(result):
    key = (result["model"], result["_sequence"])
    if key in _cache:
        _cache.move_to_end(key)
        yield _cache[key]
        return

    facts = build_facts(result)
    body, source = None, "llm"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180, connect=2)) as client:
            text = await ask_llm(client, facts, 0.2)
            paras, dropped = salvage(text, facts)
            # retry only if a paragraph is lost or several sentences had to go
            if None in paras or len(dropped) >= 2:
                problems = sorted({p for _, ps in dropped for p in ps}) or ["a paragraph is missing"]
                print("[explainer] retrying:", "; ".join(problems))
                text2 = await ask_llm(client, facts, 0.0, {"text": text, "problems": problems})
                paras2, dropped2 = salvage(text2, facts)
                if paras2.count(None) < paras.count(None) or (
                        paras2.count(None) == paras.count(None) and len(dropped2) < len(dropped)):
                    paras, dropped = paras2, dropped2
            for sent, ps in dropped:
                print(f"[explainer] dropped a sentence ({'; '.join(ps)}): {sent}")
            code = written_by_code(result, facts).split("\n\n")
            if None in paras:
                print("[explainer] used the written-by-code version for paragraph "
                      + " and ".join(str(i + 1) for i, p in enumerate(paras) if p is None))
            body = "\n\n".join(p if p is not None else code[i] for i, p in enumerate(paras))
    except (httpx.HTTPError, RuntimeError, KeyError, json.JSONDecodeError):
        source = "code"

    if body is None:
        body = written_by_code(result, facts)
    parts = [body, verdict(result, facts)]
    if source == "code":
        parts.append("This is a short automatic summary. For a fuller written explanation, "
                     "install and start Ollama (see the README).")
    parts.append(DISCLAIMER)
    final = "\n\n".join(parts)

    if source == "llm":     # only cache LLM answers, so starting Ollama later takes effect
        _cache[key] = final
        if len(_cache) > 64:
            _cache.popitem(last=False)
    yield final