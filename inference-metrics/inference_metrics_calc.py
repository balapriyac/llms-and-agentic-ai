import time
from types import SimpleNamespace


def measure(stream):
    s = time.perf_counter()
    arrivals = [time.perf_counter() for chunk in stream if chunk.text]
    n = len(arrivals)

    ttft = arrivals[0] - s
    e2e = arrivals[-1] - s
    itl = [b - a for a, b in zip(arrivals, arrivals[1:])]
    tpot = (arrivals[-1] - arrivals[0]) / (n - 1) if n > 1 else 0.0
    return {"ttft": ttft, "tpot": tpot, "e2e": e2e, "itl": itl, "n": n}


def goodput(results, window, tau_ttft, tau_tpot, tau_e2e):
    good = [r for r in results
            if r["ttft"] <= tau_ttft and r["tpot"] <= tau_tpot and r["e2e"] <= tau_e2e]
    return len(good) / window


def fake_stream(prefill_s, token_s, n_tokens):
    """Mock server: wait for prefill, then emit one token chunk every token_s seconds."""
    time.sleep(prefill_s)
    for i in range(n_tokens):
        if i > 0:
            time.sleep(token_s)
        yield SimpleNamespace(text=f"tok{i} ")


if __name__ == "__main__":
    # Three mock requests: (prefill seconds, seconds per token, number of tokens).
    configs = [(0.20, 0.02, 20), (0.30, 0.03, 20), (0.80, 0.05, 20)]
    start = time.perf_counter()
    results = [measure(fake_stream(*c)) for c in configs]
    window = time.perf_counter() - start

    for c, r in zip(configs, results):
        print(f"prefill={c[0]:.2f}s  TTFT={r['ttft']:.3f}s  TPOT={r['tpot']:.3f}s  "
              f"E2E={r['e2e']:.3f}s  tokens={r['n']}")

    print(f"RPS     = {len(results) / window:.2f}")
    print(f"Goodput = {goodput(results, window, tau_ttft=0.5, tau_tpot=0.04, tau_e2e=2.0):.2f} "
          "(TTFT <= 0.5s, TPOT <= 0.04s, E2E <= 2.0s)")

