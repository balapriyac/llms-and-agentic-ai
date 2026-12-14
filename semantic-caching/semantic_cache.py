"""A semantic cache for LLM responses, with a threshold sweep and a break-even check.

Usage:
    python semantic_cache.py
    python semantic_cache.py --threshold 0.75 --ttl 3600
    python semantic_cache.py --lookup-latency 0.05 --model-latency 2.0 \\
                             --lookup-cost 0.00002 --model-cost 0.004

The embedder and the model are mock functions, so the script runs anywhere.
Replace `embed` and `llm` with calls to your own embedding model and LLM.
"""
import argparse
import hashlib
import re
import time

import numpy as np

# ----------------------------------------------------------- mock embedder, mock LLM
SAME_MEANING = {"change": "reset", "passcode": "password", "cost": "price"}


def embed(text, dim=256):
    """Hash each word into a slot of a fixed-length vector. Synonyms share a slot."""
    vector = np.zeros(dim)
    for word in re.findall(r"[a-z]+", text.lower()):
        word = SAME_MEANING.get(word, word)
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1
    return vector


llm_calls = 0


def llm(query):
    global llm_calls
    llm_calls += 1
    return f"Model answer for: {query}"


def normalize(vector):
    return vector / np.linalg.norm(vector)


def similarity(a, b):
    """Cosine similarity between two query strings."""
    return float(normalize(embed(a)) @ normalize(embed(b)))


# ----------------------------------------------------------------------- the cache
class SemanticCache:
    def __init__(self, threshold=0.8, ttl_seconds=3600, max_entries=1000):
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.entries = []

    def lookup(self, query, scope):
        now = time.time()
        self.entries = [e for e in self.entries if now - e["created"] < self.ttl_seconds]
        candidates = [e for e in self.entries if e["scope"] == scope]
        if not candidates:
            return None, 0.0
        q = normalize(embed(query))
        scores = [float(e["vector"] @ q) for e in candidates]
        best = int(np.argmax(scores))
        if scores[best] >= self.threshold:
            candidates[best]["last_used"] = now
            return candidates[best]["response"], scores[best]
        return None, scores[best]

    def store(self, query, response, scope):
        if len(self.entries) >= self.max_entries:
            self.entries.remove(min(self.entries, key=lambda e: e["last_used"]))
        now = time.time()
        self.entries.append(
            {
                "vector": normalize(embed(query)),
                "response": response,
                "scope": scope,
                "created": now,
                "last_used": now,
            }
        )


def answer(cache, query, scope):
    cached, score = cache.lookup(query, scope)
    if cached is not None:
        return cached, "hit", score
    response = llm(query)
    cache.store(query, response, scope)
    return response, "miss", score


# ------------------------------------------------------------------------ the demo
REQUESTS = [
    ("How do I reset my password", "tenant_a"),
    ("How do I change my passcode", "tenant_a"),
    ("How do I change my passcode", "tenant_b"),
    ("What is the price of the pro plan", "tenant_a"),
    ("What does the pro plan cost", "tenant_a"),
    ("How do I export my data", "tenant_a"),
]

# Pairs labeled by intent, used to tune the threshold.
SAME_INTENT = [
    ("How do I reset my password", "How do I change my passcode"),
    ("What is the price of the pro plan", "What does the pro plan cost"),
    ("How do I export my data", "How can I export my data"),
]
DIFFERENT_INTENT = [
    ("How do I enable notifications", "How do I disable notifications"),
    ("How do I export my data", "How do I delete my data"),
    ("What is the price of the pro plan", "What is the price of the team plan"),
]


def run_demo(threshold, ttl):
    print(f"Request path (threshold={threshold}, ttl={ttl}s)")
    cache = SemanticCache(threshold=threshold, ttl_seconds=ttl)
    for query, scope in REQUESTS:
        _, outcome, score = answer(cache, query, scope)
        print(f"  {outcome:4}  score={score:.2f}  {scope}  {query}")
    print(f"  hit rate = {len(REQUESTS) - llm_calls}/{len(REQUESTS)}, model calls = {llm_calls}\n")


def run_sweep():
    print("Threshold sweep on labeled pairs")
    print(f"  {'threshold':>9}  {'same intent accepted':>21}  {'different intent accepted':>26}")
    same = [similarity(a, b) for a, b in SAME_INTENT]
    different = [similarity(a, b) for a, b in DIFFERENT_INTENT]
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        caught = sum(s >= t for s in same)
        wrong = sum(s >= t for s in different)
        print(f"  {t:>9.2f}  {caught:>14}/{len(same)}  {wrong:>19}/{len(different)}")
    print("  Pick the loosest threshold whose false-hit count you can accept.\n")


def run_break_even(args):
    if None in (args.lookup_latency, args.model_latency, args.lookup_cost, args.model_cost):
        return
    print("Break-even hit rate")
    print(f"  latency: h > {args.lookup_latency / args.model_latency:.3f}")
    print(f"  cost:    h > {args.lookup_cost / args.model_cost:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--ttl", type=int, default=3600, help="time to live in seconds")
    parser.add_argument("--lookup-latency", type=float, help="seconds for one embedding call plus search")
    parser.add_argument("--model-latency", type=float, help="seconds for one model call")
    parser.add_argument("--lookup-cost", type=float, help="cost of one embedding call plus search")
    parser.add_argument("--model-cost", type=float, help="cost of one model call")
    args = parser.parse_args()
    run_demo(args.threshold, args.ttl)
    run_sweep()
    run_break_even(args)


if __name__ == "__main__":
    main()

