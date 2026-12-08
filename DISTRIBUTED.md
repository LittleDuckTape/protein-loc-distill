# Distributed teacher serving (RQ3, RQ4)

Teacher workers run on separate GPU machines (Kaggle, Colab, laptops) and are coordinated
through one Redis database. A coordinator splits a fixed benchmark set of proteins into
batches; workers pull batches, compute teacher embeddings and send them back.

- **Load balancing:** `dynamic` (workers pull the next batch when free, so faster GPUs do more)
  vs `static` (equal round-robin shares fixed in advance).
- **Fault tolerance:** workers send a heartbeat every few seconds. If a heartbeat expires
  (15 s by default, `PLD_HB_TIMEOUT`), the coordinator declares the worker dead and re-queues
  the batch it was holding. Results are keyed by batch, so redoing a batch is harmless.
- **Integrity check:** the collected embeddings are compared with the single-GPU embeddings from
  `embed.py`, so we can show that scaling and failures do not change the data the student learns from.
- **Measured:** wall time, throughput (proteins/s), speedup S(N) = T1/TN, efficiency E(N) = S(N)/N,
  Karp–Flatt serial fraction, batches per worker, failure detection latency, re-queued batches,
  time overhead of a failure.

Code: `src/distributed/` — `worker.py`, `coordinator.py` (one run), `sweep.py` (whole schedule),
`analyze.py` (statistics and figure). `docker-compose.yml` runs a local demo with containers.

## 1. Free Redis database (once)

1. Create a free database at Redis Cloud (redis.io → "Try free"; the free 30 MB plan is enough),
   preferably in an Asia region.
2. Copy the public endpoint and the password of the `default` user and build the URL:
   `redis://default:PASSWORD@HOST:PORT`
3. **Keep it secret.** Never paste it into code or commit it. Store it as a secret named
   `PLD_REDIS_URL` in Colab (🔑 Secrets panel) and Kaggle (Add-ons → Secrets), and send it
   privately to Farrell for his Colab.

## 2. Machines (4 teacher workers)

| Worker name | Where | Notes |
|---|---|---|
| `colab-irene` | Irene's Colab, T4 | also runs the sweep; needs Drive with `pld_emb/esm2_650m.npy` |
| `kaggle-gpu0`, `kaggle-gpu1` | one Kaggle notebook, accelerator "GPU T4 x2", Internet on | two workers, one per GPU (same host) |
| `colab-farrell` | Farrell's Colab, T4 | |

Each worker downloads ESM-2-650M once (about 2.6 GB). Keep every notebook tab open while the sweep runs.

**Kaggle notebook** (start first):
```python
!git clone https://github.com/LittleDuckTape/protein-loc-distill.git
%cd protein-loc-distill
!pip install -q redis
import os, subprocess
from kaggle_secrets import UserSecretsClient
url = UserSecretsClient().get_secret("PLD_REDIS_URL")
for g in [0, 1]:
    env = dict(os.environ, PLD_REDIS_URL=url, CUDA_VISIBLE_DEVICES=str(g))
    subprocess.Popen(["python", "src/distributed/worker.py", "--serve", "--name", f"kaggle-gpu{g}"],
                     env=env, stdout=open(f"worker{g}.log", "w"), stderr=subprocess.STDOUT)
```
Check on them any time with `!tail -n 5 worker0.log worker1.log`.

**Farrell's Colab** (T4 runtime):
```python
!git clone https://github.com/LittleDuckTape/protein-loc-distill.git
%cd protein-loc-distill
!pip install -q -r requirements.txt
import os
from google.colab import userdata
os.environ["PLD_REDIS_URL"] = userdata.get("PLD_REDIS_URL")
!python src/distributed/worker.py --serve --name colab-farrell
```

**Irene's Colab, notebook `03_distributed`** (T4 runtime):
```python
from google.colab import drive, userdata
drive.mount('/content/drive')
!git clone https://github.com/LittleDuckTape/protein-loc-distill.git
%cd protein-loc-distill
!pip install -q -r requirements.txt
!python src/prepare_data.py
import os, subprocess
os.environ["PLD_REDIS_URL"] = userdata.get("PLD_REDIS_URL")
subprocess.Popen(["python", "src/distributed/worker.py", "--serve", "--name", "colab-irene"],
                 env=dict(os.environ), stdout=open("worker.log", "w"), stderr=subprocess.STDOUT)
```
Then the whole experiment (next cell):
```python
!python src/distributed/sweep.py --nodes colab-irene,kaggle-gpu0,kaggle-gpu1,colab-farrell \
    --reps 3 --out /content/drive/MyDrive/pld_distributed \
    --reference /content/drive/MyDrive/pld_emb/esm2_650m.npy
```
And the statistics and figure:
```python
!python src/distributed/analyze.py --runs /content/drive/MyDrive/pld_distributed
```

## 3. What the sweep runs

Benchmark: a fixed random sample of 2,000 DeepLoc proteins (seed 0), teacher ESM-2-650M,
batches of 16 proteins. Per repetition (3 by default):

- **RQ3:** 1 node (`colab-irene`); 2 nodes dynamic and static; 4 nodes dynamic and static.
- **RQ4:** 2 and 4 nodes, dynamic, with `kaggle-gpu0` failing half-way through its share
  (it abandons its batch and goes silent, then rejoins the next run).

That is 21 runs. A 1-node run takes about 2 minutes (17.8 proteins/s on a T4), the rest less,
plus about 15 s detection time in each failure run: expect roughly 40–60 minutes in total.
Finished runs are saved to Drive and skipped, so after a disconnect restart the workers and
run the same sweep command again.

**Fewer machines?** With three workers use `--nodes colab-irene,kaggle-gpu0,kaggle-gpu1 --sizes 1,2,3 --fail-sizes 2,3`.

## 4. Points to state in the paper

- The two Kaggle workers share one host (separate GPUs); the Colab workers are separate machines.
  Network latency to the Redis server differs between machines.
- Speedup is measured on embedding (teacher inference) time, the part that dominates distillation cost;
  model loading is excluded because workers load the model before the clock starts.
- The coordinator and Redis are single points of failure; replicating them (e.g. with Raft) is future work.
- Failures are simulated by a worker abandoning its batch and stopping its heartbeat (as in a crash
  or network loss), not by powering off a machine. `--hard-crash` kills the worker process instead.

## Testing without GPUs

Workers accept `--fake <proteins per second>` to stand in for a model; the coordinator then needs
`--fake-dim 16`. `docker compose up --build` runs the whole system locally this way.