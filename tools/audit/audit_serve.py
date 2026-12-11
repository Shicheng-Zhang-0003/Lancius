#!/usr/bin/env python3
"""HTTP contract audit for serve_lancius.

Starts the server on an ephemeral port, drives it with http.client, and
checks the documented contract:

  - /health introspection
  - /generate determinism (same seed), greedy stability, best_of on greedy
  - position-bound clamping
  - /score determinism and prefix consistency
  - text output with --bytes
  - 4xx errors for bad paths, methods, ids, and malformed JSON
  - concurrent requests are serialized safely (server stays correct)
  - SIGTERM shuts the server down cleanly

Exit 0 iff every check passes.
"""
import http.client
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(ROOT, "build", "bin")
OUT = os.path.join(ROOT, "temp", "audit", "serve")

checks = 0
fails = 0


def check(ok, what, detail=""):
    global checks, fails
    checks += 1
    if not ok:
        fails += 1
        print(f"  FAIL: {what} [{detail}]")


class Server:
    def __init__(self, args):
        self.proc = subprocess.Popen(
            [os.path.join(BIN, "serve_lancius")] + args,
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.port = None
        deadline = time.time() + 10
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                break
            m = re.search(r"http://[^:]+:(\d+)", line)
            if m:
                self.port = int(m.group(1))
                break
        if self.port is None:
            self.proc.kill()
            raise RuntimeError("server did not report a port")

    def request(self, method, path, body=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = raw if raw is not None else (json.dumps(body) if body is not None else None)
        headers = {"Content-Type": "application/json"} if data is not None else {}
        c.request(method, path, body=data, headers=headers)
        r = c.getresponse()
        payload = r.read()
        c.close()
        try:
            parsed = json.loads(payload) if payload else None
        except json.JSONDecodeError:
            parsed = None
        return r.status, parsed

    def stop(self, sig=signal.SIGTERM):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        return self.proc.returncode


def make_model(name, flag, *extra):
    path = os.path.join(OUT, name)
    subprocess.run([os.path.join(BIN, "audit_creation_ops"), flag, path, *extra],
                   cwd=ROOT, check=True)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    model = make_model("fixture.lancius", "--write-decode-fixture")
    byte_model = make_model("byte_fixture.lancius", "--write-byte-fixture")

    # ---------------- id-level server ----------------
    srv = Server([model, "--port", "0"])
    try:
        st, body = srv.request("GET", "/health")
        check(st == 200 and body and body.get("ok") is True, "health responds", f"{st} {body}")
        check(body and body.get("vocab") == 4, "health reports the vocab")
        check(body and body.get("max_seq") == 8, "health reports the position bound")
        check(body and body.get("tokenizer") is None, "health reports no tokenizer")

        st, a = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 3, "seed": 5})
        st2, b = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 3, "seed": 5})
        check(st == 200 and st2 == 200, "seeded generate responds", f"{st} {st2}")
        check(a and b and a.get("tokens") == b.get("tokens"), "same seed gives the same tokens")
        check(a and a.get("tokens", [])[:2] == [1, 2], "prompt is preserved")
        check(a and len(a.get("tokens", [])) == 5, "max_new tokens are generated")

        # temperature defaults to 1.0, so be explicit for the greedy check:
        st, g1 = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 4, "temperature": 0, "seed": 1})
        st2, g2 = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 4, "temperature": 0, "seed": 999})
        check(g1 and g2 and g1.get("tokens") == g2.get("tokens"), "explicit greedy is seed-independent")

        st, bo1 = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 4, "temperature": 0, "best_of": 1})
        st2, bo4 = srv.request("POST", "/generate", {"prompt": [1, 2], "max_new": 4, "temperature": 0, "best_of": 4})
        check(st == 200 and st2 == 200, "best_of responds")
        check(bo1 and bo4 and bo1.get("tokens") == bo4.get("tokens"),
              "best_of over identical greedy candidates keeps the first")
        check(bo4 and "best_score" in bo4, "best_of reports the winning score")

        st, clamp = srv.request("POST", "/generate", {"prompt": [1, 2, 3, 0, 1, 2, 3], "max_new": 5})
        check(st == 200 and clamp and len(clamp.get("generated", [])) == 1,
              "max_new is clamped to the position bound", f"{st} {clamp}")

        st, _ = srv.request("POST", "/generate", {"prompt": [99]})
        check(st == 400, "out-of-vocabulary prompt is a 400", str(st))
        st, _ = srv.request("POST", "/generate", raw="{not json")
        check(st == 400, "malformed JSON is a 400", str(st))
        st, _ = srv.request("POST", "/generate", {"max_new": 2})
        check(st == 400, "missing prompt is a 400", str(st))
        st, _ = srv.request("POST", "/generate", {"prompt": [1], "top_p": 2})
        check(st == 400, "invalid top_p is a 400", str(st))
        st, _ = srv.request("POST", "/generate", {"prompt": [1], "unknown_key": {"a": [1, 2]}})
        check(st == 200, "unknown JSON keys are ignored", str(st))

        st, sc = srv.request("POST", "/score", {"tokens": [1, 2, 3]})
        check(st == 200 and sc and math.isfinite(sc.get("logprob", math.nan)) and sc["logprob"] < 0,
              "score responds with a finite negative log-prob", f"{st} {sc}")
        check(sc and sc.get("tokens") == 3, "score echoes the token count")
        st2, sc2 = srv.request("POST", "/score", {"tokens": [1, 2, 3]})
        check(sc == sc2, "score is deterministic")
        st, pre = srv.request("POST", "/score", {"tokens": [1, 2]})
        check(st == 200 and pre and sc and sc["logprob"] < pre["logprob"],
              "a longer sequence has a lower log-prob")
        st, _ = srv.request("POST", "/score", {"tokens": []})
        check(st == 400, "empty score sequence is a 400", str(st))
        st, _ = srv.request("POST", "/score", {"tokens": [42]})
        check(st == 400, "out-of-vocabulary score token is a 400", str(st))

        st, _ = srv.request("GET", "/nope")
        check(st == 404, "unknown path is a 404", str(st))
        st, _ = srv.request("GET", "/generate")
        check(st == 405, "wrong method is a 405", str(st))
        st, _ = srv.request("POST", "/health")
        check(st == 405, "POST /health is a 405", str(st))

        # Concurrent requests: the session is mutex-guarded, so every request
        # must succeed and every seeded request must agree with its solo run.
        results = []
        lock = threading.Lock()

        def worker(seed):
            st, body = srv.request("POST", "/generate", {"prompt": [3, 1], "max_new": 4, "seed": seed})
            with lock:
                results.append((seed, st, body))

        threads = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        check(len(results) == 8 and all(r[1] == 200 for r in results),
              "concurrent requests all succeed")
        by_seed = {r[0]: r[2] for r in results}
        consistent = True
        for seed, _, body in results:
            st_solo, solo = srv.request("POST", "/generate", {"prompt": [3, 1], "max_new": 4, "seed": seed})
            if st_solo != 200 or solo.get("tokens") != by_seed[seed].get("tokens"):
                consistent = False
        check(consistent, "concurrent seeded outputs match solo runs")
    finally:
        rc = srv.stop(signal.SIGTERM)
    check(rc == 0, "server exits cleanly on SIGTERM", str(rc))

    # ---------------- byte-level server with text output ----------------
    srv = Server([byte_model, "--port", "0", "--bytes"])
    try:
        st, body = srv.request("POST", "/generate",
                               {"prompt": [104, 105], "max_new": 3, "temperature": 0})
        check(st == 200 and body and body.get("tokens") == [104, 105, 105, 105, 105],
              "byte decode echoes the last token", f"{st} {body}")
        check(body and body.get("text") == "iii", "byte text is decoded", f"{body}")
        st, body = srv.request("GET", "/health")
        check(body and body.get("tokenizer") == "bytes", "health reports the byte tokenizer")
    finally:
        rc = srv.stop(signal.SIGINT)
    check(rc == 0, "server exits cleanly on SIGINT", str(rc))

    # ---------------- continuous-batching engine ----------------
    batch_model = make_model("batch_fixture.lancius", "--write-batch-fixture", "3")

    def run_engine(extra):
      srv = Server([batch_model, "--port", "0", "--batch", "3"] + extra)
      try:
        st, body = srv.request("GET", "/health")
        check(st == 200 and body and body.get("batch") == 3, "health reports the batch", f"{body}")

        prompts = [[1], [2, 3], [0, 1, 2], [3, 3, 2, 1]]
        results = {}
        lock = threading.Lock()

        def worker(i):
            st, body = srv.request("POST", "/generate",
                                   {"prompt": prompts[i], "max_new": 2, "seed": 100 + i})
            with lock:
                results[i] = (st, body)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for i, (st, body) in results.items():
            check(st == 200 and body is not None, f"engine request {i} succeeds", str(st))
            check(body is not None and body.get("tokens", [])[:len(prompts[i])] == prompts[i],
                  f"engine response {i} keeps its own prompt")
            st2, solo = srv.request("POST", "/generate",
                                    {"prompt": prompts[i], "max_new": 2, "seed": 100 + i})
            check(st2 == 200 and solo == body, f"engine output {i} matches a solo run")

        # More requests than slots: queued work reuses finished slots.
        reuse_ok = True
        for i in range(10):
            st, body = srv.request("POST", "/generate",
                                   {"prompt": [i % 4], "max_new": 6, "seed": i})
            if st != 200 or body is None or len(body.get("tokens", [])) != 7:
                reuse_ok = False
        check(reuse_ok, "slot reuse across many queued requests")

        st, _ = srv.request("POST", "/score", {"tokens": [1]})
        check(st == 501, "/score is 501 in engine mode", str(st))
        st, _ = srv.request("POST", "/generate", {"prompt": [1], "best_of": 2})
        check(st == 400, "best_of is rejected in engine mode", str(st))
      finally:
        rc = srv.stop(signal.SIGTERM)
      check(rc == 0, "batched server exits cleanly", str(rc))

    run_engine([])
    run_engine(["--paged", "4"])

    print(f"SERVE AUDIT: {checks} checks, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
