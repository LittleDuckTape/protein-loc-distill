"""
Teacher worker (RQ3, RQ4). Run one per GPU, on any machine with internet access.

It loads a teacher model, registers with the coordinator through Redis, pulls
batches of proteins, embeds them and writes the embeddings back. A heartbeat
tells the coordinator it is alive; if the heartbeat stops, the coordinator
re-queues the batch the worker was holding.

Two ways to run it:
  --serve      stay up and join every run of a sweep that lists this worker's name
               (start once per machine, then run sweep.py)
  --run NAME   join one run started with coordinator.py

Failure injection (RQ4) is requested by the coordinator: the chosen worker
"fails" after a set number of batches by abandoning the batch it holds and going
silent (no heartbeat), as if its node had crashed or lost the network. In serve
mode it rejoins later runs; add --hard-crash to kill the process instead.

  export PLD_REDIS_URL="rediss://..."         # keep it secret, never commit it
  python src/distributed/worker.py --serve --name colab-irene
Testing without a GPU or model:
  python src/distributed/worker.py --serve --name w1 --fake 40   # pretend 40 proteins/s
"""
import argparse, json, os, socket, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distributed.common import connect, k, log_event, HB_TIMEOUT, HB_INTERVAL  # noqa: E402


class FakeModel:
    """Stand-in for testing the system: sleeps like a model of the given speed."""
    def __init__(self, speed, dim):
        self.speed, self.dim = speed, dim

    def embed(self, seqs):
        import hashlib
        time.sleep(len(seqs) / self.speed)
        out = [np.random.default_rng(int(hashlib.md5(q.encode()).hexdigest()[:8], 16)).standard_normal(self.dim)
               for q in seqs]
        return np.array(out, dtype=np.float32)


class TeacherModel:
    def __init__(self, name, max_len):
        import torch
        import embed as E
        self.E, self.name, self.max_len = E, name, max_len
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok, self.model = E.load_model(name, self.device)
        self.device_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"

    def embed(self, seqs):
        return self.E.embed_batch([self.E.prep(s, self.name, self.max_len) for s in seqs],
                                  self.name, self.tok, self.model, self.device)


class Worker:
    def __init__(self, r, name, fake, hard_crash):
        self.r, self.name, self.fake, self.hard_crash = r, name, fake, hard_crash
        self.model, self.model_key, self.device = None, None, None
        self.run = None                      # the run this worker is currently beating for
        threading.Thread(target=self._beat, daemon=True).start()

    def _beat(self):
        while True:
            run = self.run
            if run:
                try:
                    self.r.set(k(run, "hb", self.name), "1", ex=HB_TIMEOUT)
                except Exception as e:       # network blip: try again at the next beat
                    print(f"[{self.name}] heartbeat error: {e}")
            time.sleep(HB_INTERVAL)

    def _ensure_model(self, meta):
        key = (meta["model"], meta["max_len"], meta.get("dim"))
        if self.model_key == key:
            return
        if self.fake:
            self.model, self.device = FakeModel(self.fake, int(meta["dim"])), f"fake-{self.fake}/s"
        else:
            self.model = TeacherModel(meta["model"], int(meta["max_len"]))
            self.device = self.model.device_name
        self.model_key = key
        print(f"[{self.name}] model {meta['model']} ready on {self.device}")

    def join(self, run):
        r, name = self.r, self.name
        meta = {a.decode(): b.decode() for a, b in r.hgetall(k(run, "meta")).items()}
        allowed = json.loads(meta.get("allowed") or "[]")
        if allowed and name not in allowed:
            return False
        self._ensure_model(meta)              # load BEFORE registering: loading time is not measured
        idx = r.incr(k(run, "worker_counter")) - 1
        if idx >= int(meta["workers"]):       # run already full
            return False
        self.run = run
        r.set(k(run, "hb", name), "1", ex=HB_TIMEOUT)
        r.hset(k(run, "workers"), name, json.dumps({"index": idx, "device": self.device}))
        log_event(r, run, "ready", worker=name, index=idx, device=self.device)
        print(f"[{name}] joined run {run} as worker {idx}")

        n_batches, mode = int(meta["n_batches"]), meta["mode"]
        fail_after = int(meta.get("fail_after") or 0) if meta.get("fail_worker") == name else 0
        while not r.exists(k(run, "go")):
            time.sleep(0.2)
        src = k(run, "pending") if mode == "dynamic" else k(run, "pending", idx)
        inflight = k(run, "inflight", name)
        finished = 0
        while not r.exists(k(run, "stop")) and r.scard(k(run, "done")) < n_batches:
            b = r.blmove(src, inflight, timeout=2, src="LEFT", dest="RIGHT")
            if b is None:                     # nothing now (static: wait for re-assigned work)
                continue
            b = b.decode()
            if fail_after and finished >= fail_after:
                log_event(r, run, "crash", worker=name, holding=b)
                print(f"[{name}] simulated failure while holding batch {b}")
                if self.hard_crash:
                    os._exit(1)
                self.run = None               # go silent: no heartbeat, batch abandoned
                while not r.exists(k(run, "stop")):
                    time.sleep(1)
                return True
            seqs = json.loads(r.get(k(run, "task", b)))
            emb = self.model.embed(seqs).astype(np.float16)
            pipe = r.pipeline()
            pipe.set(k(run, "result", b), emb.tobytes())   # same bytes if redone: idempotent
            pipe.sadd(k(run, "done"), b)
            pipe.lrem(inflight, 1, b)
            pipe.hincrby(k(run, "count"), name, 1)
            pipe.execute()
            finished += 1
        self.run = None
        print(f"[{name}] run {run}: {finished} batches")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="stay up and join every run that lists this worker")
    ap.add_argument("--run", default=None, help="join this one run, then exit")
    ap.add_argument("--name", default=f"{socket.gethostname()}-{os.getpid()}")
    ap.add_argument("--redis-url", default=None)
    ap.add_argument("--hard-crash", action="store_true", help="an injected failure kills the process")
    ap.add_argument("--fake", type=float, default=0, help="testing: fake model at this many proteins/s")
    args = ap.parse_args()
    if not args.serve and not args.run:
        ap.error("give --serve or --run NAME")

    r = connect(args.redis_url)
    w = Worker(r, args.name, args.fake, args.hard_crash)
    if args.run:
        print(f"[{args.name}] waiting for run {args.run} ...")
        while not r.exists(k(args.run, "meta")):
            time.sleep(1)
        w.join(args.run)
        return

    print(f"[{args.name}] serving; waiting for runs (stop with Ctrl+C or the stop button)")
    import redis
    seen = set()
    while True:
        try:
            cur = r.get("pld:current")
            if cur:
                cur = cur.decode()
                if cur in seen and not r.exists(k(cur, "meta")):
                    seen.discard(cur)         # finished and cleaned up: a re-run with this name may join
                if cur not in seen and r.exists(k(cur, "meta")):
                    seen.add(cur)
                    if not r.exists(k(cur, "go")):
                        w.join(cur)
        except (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError) as e:
            # network blip: drop out of any run (the coordinator re-queues our batches) and keep serving
            w.run = None
            print(f"[{args.name}] lost Redis connection ({type(e).__name__}); retrying in 5 s")
            time.sleep(5)
            continue
        time.sleep(1)


if __name__ == "__main__":
    main()