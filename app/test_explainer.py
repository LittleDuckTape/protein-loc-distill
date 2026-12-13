"""Quick check of the explanation rules, without the model or Ollama.
Run from the app folder:  python test_explainer.py
"""
import explainer as E

# the scores from the cell-membrane example
def s(label, prob, threshold):
    return {"label": label, "prob": prob, "threshold": threshold}

scores = [s("Cell membrane", .40, .30), s("Endoplasmic reticulum", .24, .25),
          s("Extracellular", .16, .20), s("Cytoplasm", .14, .40), s("Golgi apparatus", .12, .15),
          s("Lysosome/Vacuole", .10, .15), s("Nucleus", .03, .35), s("Mitochondrion", .02, .35),
          s("Peroxisome", .00, .10), s("Plastid", .00, .35)]
_, shown, rest = E.relevant_scores({"scores": scores, "predicted": ["Cell membrane"]})
facts = {"shown": shown, "rest": rest, "predicted": ["Cell membrane"],
         "statements": [("signal peptide; transmembrane segment", "agree")],
         "context": "Cell membrane 0.40 0.30 Endoplasmic reticulum 0.24 0.25 "
                    "Extracellular 0.16 0.20 residue 222"}

# (sentence, should it be dropped?)
cases = [
    ("The protein also scored above the threshold for the extracellular compartment, "
     "but below that for the endoplasmic reticulum.", True),
    ("The ER score was above its threshold.", True),
    ("The mitochondrial score passed its threshold.", True),
    ("The cell membrane fell below its threshold.", True),
    ("The model predicted that the protein is located in the cell membrane, "
     "with a score above its threshold of 0.30.", False),
    ("The other compartments scored below their respective thresholds.", False),
    ("Extracellular and endoplasmic reticulum scored below their thresholds.", False),
    ("The cytoplasmic score is below its threshold.", False),
    ("It scored above the threshold for the plasma membrane.", False),
    ("A transmembrane segment could fit the cell membrane.", False),
]

passed = 0
for sentence, should_drop in cases:
    problems = E.sentence_problems(sentence, facts)
    ok = bool(problems) == should_drop
    passed += ok
    print("PASS" if ok else "FAIL", "| dropped" if problems else "| kept   ", "|", sentence[:70])
    if problems:
        print("       ", problems[0])
print(f"\n{passed}/{len(cases)} passed")