"""
Coordinator for distributed teacher serving (RQ3, RQ4).

Splits a benchmark set of proteins into batches, waits for N teacher workers,
starts the clock, watches heartbeats, re-queues the batches of dead workers,
collects the embeddings, checks them against single-GPU embeddings and writes a
JSON summary of the run. sweep.py calls run_once() for a whole schedule.

Modes:
  dynamic  workers pull the next batch when free (heterogeneity-aware load balancing)
  static   batches are pre-assigned round-robin, an equal share per worker

One run by hand:
  export PLD_REDIS_URL="rediss://..."
  python src/distributed/coordinator.py --run test_n2 --workers 2 --mode dynamic --model esm2_650m \
      --n 2000 --out results/distributed --reference /content/drive/MyDrive/pld_emb/esm2_650m.npy
then start the workers with --run test_n2 (or have them already running with --serve).
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distributed.common import connect, k, log_event, now  # noqa: E402

HB_TIMEOUT_CLEANUP = 5

DIMS = {"esm2_8m": 320, "esm2_650m": 1280, "prott5": 1024}


def run_once(r, cfg, df):
    """Run one experiment. cfg keys: run, workers, mode, model, n, batch, max_len, seed, out,
    reference, fake_dim, allowed (list of worker names or None), fail_worker, fail_after."""
    run = cfg["run"]
    if r.exists(k(run, "meta")):
        raise SystemExit(f"Run '{run}' already exists in Redis: choose a new run name.")
    idx = np.sort(np.random.RandomState(cfg["seed"]).choice(len(df), size=min(cfg["n"], len(df)), replace=False))
    seqs = df["Sequence"].iloc[idx].str[:cfg["max_len"]].tolist()
    B = cfg["batch"]
    batches = [seqs[i:i + B] for i in range(0, len(seqs), B)]
    nb, nw, mode = len(batches), cfg["workers"], cfg["mode"]
    dim = cfg.get("fake_dim") or DIMS[cfg["model"]]

    pipe = r.pipeline()
    for b, s in enumerate(batches):
        pipe.set(k(run, "task", b), json.dumps(s))
    meta = {"model": cfg["model"], "mode": mode, "n_batches": nb, "max_len": cfg["max_len"],
            "dim": dim, "workers": nw, "allowed": json.dumps(cfg.get("allowed") or []),
            "fail_worker": cfg.get("fail_worker") or "", "fail_after": cfg.get("fail_after") or 0}
    pipe.hset(k(run, "meta"), mapping=meta)
    pipe.set("pld:current", run)                     # serving workers watch this key
    pipe.execute()
    print(f"\n=== Run {run}: {len(seqs)} proteins, {nb} batches, {nw} workers, {mode}"
          + (f", failure: {cfg['fail_worker']} after {cfg['fail_after']} batches" if cfg.get("fail_worker") else ""))

    print("Waiting for workers ...")
    while r.hlen(k(run, "workers")) < nw:
        time.sleep(1)
    workers = {a.decode(): json.loads(b) for a, b in r.hgetall(k(run, "workers")).items()}
    for w, info in workers.items():
        print(f"  {w}: index {info['index']}, {info['device']}")

    if mode == "dynamic":
        r.rpush(k(run, "pending"), *range(nb))
    else:
        for b in range(nb):
            r.rpush(k(run, "pending", b % nw), b)
    t0 = now()
    r.set(k(run, "go"), t0)
    log_event(r, run, "start")

    dead, requeued, failures = set(), [], []
    last_print = 0
    while True:
        done = r.scard(k(run, "done"))
        if done >= nb:
            break
        for w, info in workers.items():
            if w in dead or r.exists(k(run, "hb", w)):
                continue
            # heartbeat expired: declare the worker dead and give its work to the others
            t_detect = now()
            dead.add(w)
            moved = []
            while True:                                   # take back what the dead worker was holding
                b = r.lpop(k(run, "inflight", w))
                if b is None:
                    break
                moved.append(b.decode())
            alive = [x for x in workers if x not in dead]
            if not alive:
                raise SystemExit("All workers are dead; run cannot finish.")
            if mode == "dynamic":
                if moved:
                    r.lpush(k(run, "pending"), *moved)    # front of the queue: redo them first
            else:
                # static: hand the dead worker's in-flight and remaining batches to live workers
                own = k(run, "pending", info["index"])
                leftover = moved + [b.decode() for b in r.lrange(own, 0, -1)]
                r.delete(own)
                for j, b in enumerate(leftover):
                    r.rpush(k(run, "pending", workers[alive[j % len(alive)]]["index"]), b)
                moved = leftover
            crash_t = [json.loads(e)["t"] for e in r.lrange(k(run, "events"), 0, -1)
                       if json.loads(e).get("kind") == "crash" and json.loads(e).get("worker") == w]
            failures.append({"worker": w, "detected_at": round(t_detect - t0, 2),
                             "crashed_at": round(crash_t[0] - t0, 2) if crash_t else None,
                             "detection_latency": round(t_detect - crash_t[0], 2) if crash_t else None,
                             "requeued_batches": len(moved), "done_when_detected": done})
            requeued += moved
            log_event(r, run, "requeue", worker=w, batches=moved)
            print(f"  ! worker {w} lost heartbeat at {t_detect - t0:.1f}s; re-queued {len(moved)} batches")
        if now() - last_print > 10:
            print(f"  {done}/{nb} batches, {now() - t0:.0f}s")
            last_print = now()
        time.sleep(0.5)

    wall = now() - t0
    r.set(k(run, "stop"), 1)
    counts = {a.decode(): int(b) for a, b in r.hgetall(k(run, "count")).items()}

    E = np.zeros((len(seqs), dim), dtype=np.float32)
    for b in range(nb):
        raw = r.get(k(run, "result", b))
        E[b * B:b * B + len(batches[b])] = np.frombuffer(raw, dtype=np.float16).reshape(-1, dim).astype(np.float32)

    summary = {"run": run, "model": cfg["model"], "mode": mode, "workers": nw,
               "devices": {w: i["device"] for w, i in workers.items()},
               "proteins": len(seqs), "batches": nb, "batch_size": B, "seed": cfg["seed"],
               "wall_seconds": round(wall, 2), "proteins_per_s": round(len(seqs) / wall, 2),
               "batches_per_worker": counts, "failures": failures, "requeued_batches": len(requeued)}
    ref_path = cfg.get("reference")
    if ref_path and os.path.exists(ref_path):
        ref = np.load(ref_path, mmap_mode="r")[idx]
        summary["integrity"] = {"all_batches_present": bool(np.all(np.abs(E).sum(1) > 0)),
                                "max_abs_diff_vs_single_gpu": round(float(np.abs(E - ref).max()), 5),
                                "relative_error_vs_single_gpu": round(float(np.linalg.norm(E - ref) / np.linalg.norm(ref)), 6)}
    os.makedirs(cfg["out"], exist_ok=True)
    with open(os.path.join(cfg["out"], f"{run}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  done: {wall:.1f} s, {summary['proteins_per_s']} proteins/s, batches per worker {counts}"
          + (f", integrity max diff {summary['integrity']['max_abs_diff_vs_single_gpu']}" if "integrity" in summary else ""))

    time.sleep(HB_TIMEOUT_CLEANUP)        # let workers notice the stop flag before keys disappear
    keys = list(r.scan_iter(match=k(run, "*"), count=500))
    for i in range(0, len(keys), 500):
        r.delete(*keys[i:i + 500])
    return summary


def add_common_args(ap):
    ap.add_argument("--model", choices=list(DIMS), default="esm2_650m")
    ap.add_argument("--csv", default="data/deeploc_clean.csv")
    ap.add_argument("--n", type=int, default=2000, help="benchmark proteins (fixed random sample)")
    ap.add_argument("--batch", type=int, default=16, help="proteins per batch")
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="sample seed: keep it fixed so runs are comparable")
    ap.add_argument("--out", default="results/distributed")
    ap.add_argument("--reference", default=None, help="single-GPU embeddings (.npy from embed.py) to verify integrity")
    ap.add_argument("--redis-url", default=None)
    ap.add_argument("--fake-dim", type=int, default=0, help="testing only: embedding size of fake workers")


def main():
    ap = argparse.ArgumentParser(description="Run ONE distributed experiment.")
    ap.add_argument("--run", required=True, help="unique name for this run, e.g. r3_n4_dyn_2")
    ap.add_argument("--workers", type=int, required=True, help="number of workers to wait for")
    ap.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    ap.add_argument("--allowed", default="", help="comma-separated worker names allowed to join (default: any)")
    ap.add_argument("--fail-worker", default="", help="RQ4: name of the worker that should fail")
    ap.add_argument("--fail-after", type=int, default=0, help="RQ4: batches it finishes before failing")
    add_common_args(ap)
    a = ap.parse_args()
    r = connect(a.redis_url)
    df = pd.read_csv(a.csv)
    cfg = vars(a) | {"allowed": [x for x in a.allowed.split(",") if x], "max_len": a.max_len,
                     "fake_dim": a.fake_dim, "fail_worker": a.fail_worker, "fail_after": a.fail_after}
    run_once(r, cfg, df)


if __name__ == "__main__":
    main()