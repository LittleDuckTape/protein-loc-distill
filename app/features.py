"""
Cheap, rule-based sequence hints that ground the chatbot's explanation.
They are hints, not proof: the model's prediction is the main result.
"""
import re

HYDROPHOBIC = set("AILMFVWC")


def _hydrophobic_window(seq, width, min_count, start=0, end=None):
    end = len(seq) if end is None else min(end, len(seq))
    for i in range(start, max(start, end - width + 1)):
        if sum(c in HYDROPHOBIC for c in seq[i:i + width]) >= min_count:
            return i
    return None


def sequence_features(seq: str):
    hints = []
    n_term = seq[:30]
    c_term = seq[-4:]

    if seq.endswith(("KDEL", "HDEL")):
        hints.append(f"C-terminal {c_term} motif, a classic ER-retention signal.")

    if re.search(r"[SAC][KRH][LM]$", seq):
        hints.append(f"C-terminus ends in {seq[-3:]}, which resembles a peroxisomal "
                     "targeting signal (PTS1, 'SKL-like').")

    sp = _hydrophobic_window(seq, 8, 6, start=0, end=35)
    if sp is not None:
        hints.append(f"Hydrophobic stretch near the N-terminus (around residues "
                     f"{sp + 1}-{sp + 8}), which can indicate a signal peptide "
                     "for the secretory pathway.")

    pos = sum(c in "RKH" for c in n_term)
    acid = sum(c in "DE" for c in n_term)
    if pos >= 4 and acid <= 1:
        hints.append(f"The first 30 residues are rich in positive charges ({pos} R/K/H) "
                     f"and poor in acidic ones ({acid} D/E), typical of a "
                     "mitochondrial (or plastid) transit peptide.")

    tm = []
    i = 30
    while i < len(seq) - 19:
        if sum(c in HYDROPHOBIC for c in seq[i:i + 19]) >= 14:
            tm.append(i + 1)
            i += 19
        else:
            i += 1
    if tm:
        hints.append(f"{len(tm)} long hydrophobic segment(s) that could be "
                     "transmembrane helices (starting near residue "
                     + ", ".join(map(str, tm[:5])) + ").")

    nls = re.search(r"K[KR].[KR]|[KR]{4,}", seq)
    if nls:
        hints.append(f"Basic cluster '{nls.group(0)}' at residue {nls.start() + 1}, "
                     "which resembles a nuclear localization signal (common motif, "
                     "weak evidence alone).")

    return hints