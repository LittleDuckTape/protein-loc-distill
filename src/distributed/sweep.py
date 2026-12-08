"""
Run the whole RQ3/RQ4 experiment schedule automatically.

Start one worker per GPU with `worker.py --serve --name <name>` first; then run
this once. Each run lists which workers may join, so the same machines are used
for the same node count every time.

Default schedule for --nodes A,B,C,D and --reps 3:
  RQ3, per repetition: 1 node (A); 2 nodes (A,B) dynamic and static;
                       4 nodes (A,B,C,D) dynamic and static
  RQ4, per repetition: 2 and 4 nodes, dynamic, with worker B failing half-way
                       through its share of the batches
Finished runs (their JSON exists in --out) are skipped, so after a disconnect
just run the same command again.

  export PLD_REDIS_URL="rediss://..."
  python src/distributed/sweep.py --nodes colab-irene,kaggle-gpu0,kaggle-gpu1,colab-farrell \
      --reps 3 --out /content/drive/MyDrive/pld_distributed \
      --reference /content/drive/MyDrive/pld_emb/esm2_650m.npy
"""
import argparse, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distributed.common import connect  # noqa: E402
from distributed.coordinator import run_once, add_common_args  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", required=True, help="comma-separated worker names, fastest/most reliable first")
    ap.add_argument("--sizes", default="1,2,4", help="node counts to test")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--fail-sizes", default="2,4", help="node counts for failure runs ('' to skip RQ4)")
    ap.add_argument("--prefix", default="ds")
    add_common_args(ap)
    a = ap.parse_args()

    nodes = [x.strip() for x in a.nodes.split(",") if x.strip()]
    sizes = [int(x) for x in a.sizes.split(",") if x]
    fsizes = [int(x) for x in a.fail_sizes.split(",") if x]
    if max(sizes + fsizes) > len(nodes):
        raise SystemExit(f"Need {max(sizes + fsizes)} worker names in --nodes, got {len(nodes)}")
    n_batches = -(-min(a.n, 10 ** 9) // a.batch)

    plan = []
    for rep in range(1, a.reps + 1):
        for n in sizes:
            for mode in (["dynamic"] if n == 1 else ["dynamic", "static"]):
                plan.append(dict(run=f"{a.prefix}_n{n}_{mode}_r{rep}", workers=n, mode=mode, allowed=nodes[:n]))
        for n in fsizes:
            if n < 2:
                continue
            plan.append(dict(run=f"{a.prefix}_fail_n{n}_dynamic_r{rep}", workers=n, mode="dynamic",
                             allowed=nodes[:n], fail_worker=nodes[1],
                             fail_after=max(1, n_batches // (2 * n))))

    todo = [p for p in plan if not os.path.exists(os.path.join(a.out, p["run"] + ".json"))]
    print(f"{len(plan)} runs planned, {len(plan) - len(todo)} already done, {len(todo)} to go")
    r = connect(a.redis_url)
    df = pd.read_csv(a.csv)
    common = dict(model=a.model, n=a.n, batch=a.batch, max_len=a.max_len, seed=a.seed, out=a.out,
                  reference=a.reference, fake_dim=a.fake_dim)
    for i, p in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}]", end="")
        run_once(r, {**common, "fail_worker": "", "fail_after": 0, **p}, df)
    r.delete("pld:current")
    print(f"\nAll runs done. Analyse with: python src/distributed/analyze.py --runs {a.out}")


if __name__ == "__main__":
    main()