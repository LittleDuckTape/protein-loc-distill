"""
Step 3 - compute and cache protein embeddings for one model.

Runs each protein through a frozen protein language model, mean-pools the
per-residue vectors (special tokens excluded) and saves one vector per protein.
Teachers only have to run ONCE: everything after this reads the cached files.

Models:  esm2_8m   (student,   facebook/esm2_t6_8M_UR50D,       320-d)
         esm2_650m (teacher 1, facebook/esm2_t33_650M_UR50D,    1280-d)
         prott5    (teacher 2, Rostlab/prot_t5_xl_half_uniref50-enc, 1024-d)

Usage:   python src/embed.py --model esm2_650m --out /content/drive/MyDrive/pld_emb
Resumes automatically: finished chunks are kept if the session disconnects.
Outputs: <out>/<model>.npy (rows in the same order as the CSV)
         <out>/<model>_timing.json (proteins/second -> single-node baseline for RQ3)
"""
import argparse, json, os, re, time
import numpy as np, pandas as pd, torch

MODELS = {
    "esm2_8m": "facebook/esm2_t6_8M_UR50D",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
    "prott5": "Rostlab/prot_t5_xl_half_uniref50-enc",
}


def load_model(name, device):
    if name == "prott5":
        from transformers import T5Tokenizer, T5EncoderModel
        tok = T5Tokenizer.from_pretrained(MODELS[name], do_lower_case=False)
        model = T5EncoderModel.from_pretrained(MODELS[name])
    else:
        from transformers import AutoTokenizer, AutoModel
        tok = AutoTokenizer.from_pretrained(MODELS[name])
        model = AutoModel.from_pretrained(MODELS[name])
    if device == "cuda":
        model = model.half()           # half precision: ~2x faster, half the memory
    return tok, model.to(device).eval()


def prep(seq, name, max_len):
    seq = seq[:max_len]
    if name == "prott5":               # ProtT5 expects spaced residues, rare letters as X
        seq = " ".join(re.sub(r"[UZOB]", "X", seq))
    return seq


@torch.no_grad()
def embed_batch(seqs, name, tok, model, device):
    batch = tok(seqs, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
    h = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    mask = batch["attention_mask"].clone()
    last = mask.sum(1) - 1                          # position of the final special token
    mask[torch.arange(len(seqs)), last] = 0         # drop EOS (both models)
    if name != "prott5":
        mask[:, 0] = 0                              # drop CLS (ESM only)
    m = mask.unsqueeze(-1).float()
    return ((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--csv", default="data/deeploc_clean.csv")
    ap.add_argument("--out", default="embeddings")
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--tokens-per-batch", type=int, default=None,
                    help="padded tokens per batch (default depends on model)")
    ap.add_argument("--chunk", type=int, default=2000, help="proteins per saved chunk")
    ap.add_argument("--limit", type=int, default=0, help="only first N proteins (testing)")
    args = ap.parse_args()

    budget = args.tokens_per_batch or {"esm2_8m": 32000, "esm2_650m": 12000, "prott5": 6000}[args.model]
    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.iloc[:args.limit]
    seqs = df["Sequence"].tolist()
    n = len(seqs)
    chunk_dir = os.path.join(args.out, f"{args.model}_chunks")
    os.makedirs(chunk_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"{args.model}: {n} proteins on {gpu}")
    tok, model = load_model(args.model, device)

    order = np.argsort([-min(len(s), args.max_len) for s in seqs])   # longest first, less padding
    n_chunks = (n + args.chunk - 1) // args.chunk
    t_compute, n_done_now = 0.0, 0
    for c in range(n_chunks):
        path = os.path.join(chunk_dir, f"chunk_{c:04d}.npz")
        if os.path.exists(path):
            continue                                 # resume: already finished
        idx = order[c * args.chunk:(c + 1) * args.chunk]
        out, i = [], 0
        t0 = time.time()
        while i < len(idx):
            L = min(len(seqs[idx[i]]), args.max_len) + 2
            bs = max(1, budget // L)
            part = idx[i:i + bs]
            try:
                out.append(embed_batch([prep(seqs[j], args.model, args.max_len) for j in part],
                                       args.model, tok, model, device))
                i += len(part)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                budget = max(L, budget // 2)
                print(f"  out of memory, tokens-per-batch -> {budget}")
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        t_compute += dt
        n_done_now += len(idx)
        np.savez(path, idx=idx, emb=np.concatenate(out).astype(np.float32))
        print(f"  chunk {c + 1}/{n_chunks} done ({len(idx) / dt:.1f} proteins/s)")

    # assemble in CSV order
    first = np.load(os.path.join(chunk_dir, "chunk_0000.npz"))
    E = np.zeros((n, first["emb"].shape[1]), dtype=np.float32)
    for c in range(n_chunks):
        z = np.load(os.path.join(chunk_dir, f"chunk_{c:04d}.npz"))
        E[z["idx"]] = z["emb"]
    np.save(os.path.join(args.out, f"{args.model}.npy"), E)
    print(f"Saved {args.out}/{args.model}.npy  shape {E.shape}")

    if n_done_now:
        timing = {"model": args.model, "device": gpu, "proteins": n_done_now,
                  "seconds": round(t_compute, 1), "proteins_per_s": round(n_done_now / t_compute, 2),
                  "max_len": args.max_len}
        with open(os.path.join(args.out, f"{args.model}_timing.json"), "w") as f:
            json.dump(timing, f, indent=2)
        print("Timing:", timing)


if __name__ == "__main__":
    main()