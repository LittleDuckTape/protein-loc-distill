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


def _join(nums):
    nums = [str(n) for n in nums]
    return nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + " and " + nums[-1]


def sequence_features(seq: str):
    """Short, hedged sentences, one per check that found something."""
    hints = []

    if seq.endswith(("KDEL", "HDEL")):
        hints.append(f"The sequence ends in {seq[-4:]}, a classic ER-retention signal.")

    if re.search(r"[SAC][KRH][LM]$", seq):
        hints.append(f"The sequence ends in {seq[-3:]}, which resembles a peroxisomal "
                     "targeting signal.")

    # skip the starting Met; a dense hydrophobic stretch near the start
    sp = _hydrophobic_window(seq, 10, 8, start=1, end=32)
    if sp is not None:
        hints.append(f"A hydrophobic stretch near the start (residues {sp + 1}-{sp + 10}) "
                     "can indicate a signal peptide for the secretory pathway.")

    # presequence: residues 2-26 basic (R/K), nearly free of acidic residues, and not a
    # signal peptide (those have a continuous hydrophobic core instead)
    pre = seq[1:26]
    pos, acid = sum(c in "RK" for c in pre), sum(c in "DE" for c in pre)
    if pos >= 3 and acid <= 1 and sp is None:
        hints.append(f"Residues 2-26 carry {pos} positive charges and {acid} acidic "
                     f"residue{'s' if acid != 1 else ''}, which is typical of a "
                     "mitochondrial or plastid transit peptide.")

    tm = []
    i = 30
    while i < len(seq) - 19:
        if sum(c in HYDROPHOBIC for c in seq[i:i + 19]) >= 14:
            tm.append(i + 1)
            i += 19
        else:
            i += 1
    if tm:
        if len(tm) == 1:
            hints.append(f"A long hydrophobic segment (starting near residue {tm[0]}) could be "
                         "a transmembrane helix.")
        else:
            hints.append(f"{len(tm)} long hydrophobic segments (starting near residues "
                         f"{_join(tm[:5])}) could be transmembrane helices.")

    nls = re.search(r"K[KR].[KR]|[KR]{4,}", seq)
    if nls:
        hints.append(f"A basic cluster ({nls.group(0)} at residue {nls.start() + 1}) "
                     "resembles a nuclear localization signal.")

    return hints