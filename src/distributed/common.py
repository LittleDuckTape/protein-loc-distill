"""
Shared helpers for the distributed teacher-serving system (RQ3, RQ4).

All coordination goes through one Redis database (a free cloud Redis such as
Upstash or Redis Cloud works). Keys are namespaced by run id:

  pld:<run>:meta            hash   run settings (model, mode, n_batches, ...)
  pld:<run>:task:<b>        string JSON list of sequences for batch b
  pld:<run>:pending         list   batch ids waiting (dynamic mode)
  pld:<run>:pending:<i>     list   batch ids assigned to worker i (static mode)
  pld:<run>:inflight:<w>    list   batches worker w is processing
  pld:<run>:result:<b>      string float16 embedding bytes for batch b
  pld:<run>:done            set    finished batch ids
  pld:<run>:hb:<w>          string heartbeat, expires after HB_TIMEOUT seconds
  pld:<run>:workers         hash   worker name -> JSON info (index, device, state)
  pld:<run>:events          list   JSON event log (start, done, failure, requeue)
"""
import json, os, time

HB_TIMEOUT = int(os.environ.get("PLD_HB_TIMEOUT", 15))    # seconds without a heartbeat -> worker declared dead
HB_INTERVAL = max(1, HB_TIMEOUT // 5)                     # seconds between heartbeats


def connect(url=None):
    import redis
    url = url or os.environ.get("PLD_REDIS_URL")
    if not url:
        raise SystemExit("No Redis URL: pass --redis-url or set the PLD_REDIS_URL environment variable.")
    from redis.backoff import ExponentialBackoff
    from redis.retry import Retry
    r = redis.Redis.from_url(url, socket_timeout=30, socket_connect_timeout=15, health_check_interval=30,
                             socket_keepalive=True, retry=Retry(ExponentialBackoff(cap=10), 5),
                             retry_on_error=[redis.exceptions.ConnectionError, redis.exceptions.TimeoutError])
    r.ping()
    return r


def k(run, *parts):
    return ":".join(["pld", run] + [str(p) for p in parts])


def log_event(r, run, kind, **info):
    r.rpush(k(run, "events"), json.dumps({"t": time.time(), "kind": kind, **info}))


def now():
    return time.time()