"""Offline checks for the SemanticCache class using hash-based mock vectors and a mock clock."""
import hashlib, re
import numpy as np

from semantic_cache import SemanticCache

def mock_embed(text, dim=64):
    v = np.zeros(dim, dtype=np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        w = {"plan": "subscription", "stop": "cancel"}.get(w, w)
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1
    return v / np.linalg.norm(v)

t = [1000.0]
c = SemanticCache(64, threshold=0.8, ttl_seconds=100, max_entries=2, clock=lambda: t[0])
q1 = mock_embed("how do i cancel my subscription")
assert c.lookup(q1, "a").response is None          # empty cache misses
c.store(q1, "R1", "a")
assert c.lookup(mock_embed("how do i stop my plan"), "a").response == "R1"   # paraphrase hits
assert c.lookup(q1, "b").response is None           # scope isolation
assert c.lookup(mock_embed("how do i update my payment method"), "a").response is None  # different intent
t[0] += 101
assert c.lookup(q1, "a").response is None           # TTL expiry
c.store(q1, "R1", "a"); t[0] += 1
q2 = mock_embed("download my invoice"); c.store(q2, "R2", "a"); t[0] += 1
assert c.lookup(q1, "a").response == "R1"           # refresh R1 last_used
q3 = mock_embed("pause my subscription"); c.store(q3, "R3", "a")   # full -> evicts least recently used (R2)
assert c.lookup(q2, "a").response is None and c.lookup(q1, "a").response == "R1" and c.lookup(q3, "a").response == "R3"
print("all cache checks passed")
