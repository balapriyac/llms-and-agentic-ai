"""Semantic cache for LLM applications, built on open models.

Run `python semantic_cache.py` on a machine with a GPU to answer sample requests through the cache
and to sweep the similarity threshold. The `SemanticCache` class needs only NumPy.
"""
import time
from dataclasses import dataclass

import numpy as np

EMBED_ID = "Qwen/Qwen3-Embedding-0.6B"
LLM_ID = "Qwen/Qwen3-4B-Instruct-2507"


@dataclass
class Lookup:
    response: str | None
    score: float


class SemanticCache:
    def __init__(self, dim, threshold=0.8, ttl_seconds=3600, max_entries=1000, clock=time.time):
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self.vectors = np.zeros((max_entries, dim), dtype=np.float32)
        self.scopes = np.full(max_entries, None, dtype=object)
        self.responses = np.full(max_entries, None, dtype=object)
        self.created = np.zeros(max_entries)
        self.last_used = np.zeros(max_entries)
        self.used = np.zeros(max_entries, dtype=bool)

    def _alive(self, now):
        return self.used & (now - self.created < self.ttl_seconds)

    def lookup(self, vector, scope):
        now = self.clock()
        candidates = self._alive(now) & (self.scopes == scope)
        if not candidates.any():
            return Lookup(None, 0.0)
        scores = np.where(candidates, self.vectors @ vector, -1.0)
        best = int(scores.argmax())
        score = float(scores[best])
        if score >= self.threshold:
            self.last_used[best] = now
            return Lookup(self.responses[best], score)
        return Lookup(None, score)

    def store(self, vector, response, scope):
        now = self.clock()
        free = np.flatnonzero(~self._alive(now))
        slot = int(free[0]) if len(free) else int(self.last_used.argmin())
        self.vectors[slot] = vector
        self.scopes[slot] = scope
        self.responses[slot] = response
        self.created[slot] = now
        self.last_used[slot] = now
        self.used[slot] = True


def load_models():
    """Load the embedding model and the chat model. Return `embed`, `generate`, and the embedding size."""
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # bfloat16 needs a GPU with compute capability 8.0 or higher; older GPUs use float16.
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        dtype = "bfloat16"
    else:
        dtype = "float16"

    embedder = SentenceTransformer(EMBED_ID, model_kwargs={"dtype": dtype})
    tokenizer = AutoTokenizer.from_pretrained(LLM_ID)
    llm = AutoModelForCausalLM.from_pretrained(LLM_ID, dtype=dtype, device_map="auto")

    def embed(text):
        """Return one unit-length vector, so a dot product equals cosine similarity."""
        return embedder.encode(text, normalize_embeddings=True).astype(np.float32)

    def generate(query, max_new_tokens=150):
        messages = [
            {"role": "system", "content": "You are a support assistant. Answer in at most three sentences."},
            {"role": "user", "content": query},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(llm.device)
        with torch.no_grad():
            output = llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return embed, generate, embedder.get_sentence_embedding_dimension()


def answer(cache, query, scope, embed, generate):
    start = time.perf_counter()
    vector = embed(query)
    found = cache.lookup(vector, scope)
    if found.response is not None:
        return found.response, "hit", found.score, time.perf_counter() - start
    response = generate(query)
    cache.store(vector, response, scope)
    return response, "miss", found.score, time.perf_counter() - start


REQUESTS = [
    ("How do I cancel my subscription?", "tenant_a"),
    ("What are the steps to cancel my plan?", "tenant_a"),
    ("What are the steps to cancel my plan?", "tenant_b"),
    ("Where can I download last month's invoice?", "tenant_a"),
    ("How can I get a copy of last month's invoice?", "tenant_a"),
    ("How do I update my payment method?", "tenant_a"),
]

SAME_INTENT = [
    ("How do I cancel my subscription?", "What are the steps to cancel my plan?"),
    ("Where can I download last month's invoice?", "How can I get a copy of last month's invoice?"),
    ("How do I update my payment method?", "How do I change the credit card on my account?"),
]

DIFFERENT_INTENT = [
    ("How do I cancel my subscription?", "How do I pause my subscription?"),
    ("How do I switch from monthly to annual billing?", "How do I switch from annual to monthly billing?"),
    ("How do I update my payment method?", "How do I remove my payment method?"),
]


def run_samples(dim, embed, generate):
    cache = SemanticCache(dim, threshold=0.75)
    for query, scope in REQUESTS:
        response, outcome, score, seconds = answer(cache, query, scope, embed, generate)
        print(f"{outcome:4}  score={score:.2f}  {seconds:6.3f}s  {scope}  {query}")
        print(f"      {response[:100]}")


def sweep_threshold(embed):
    def similarity(a, b):
        return float(embed(a) @ embed(b))

    same_scores = [similarity(a, b) for a, b in SAME_INTENT]
    different_scores = [similarity(a, b) for a, b in DIFFERENT_INTENT]
    print("same intent     :", [round(s, 2) for s in same_scores])
    print("different intent:", [round(s, 2) for s in different_scores])

    print(f"{'threshold':>9}  {'same accepted':>13}  {'different accepted':>18}")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        caught = sum(s >= t for s in same_scores)
        wrong = sum(s >= t for s in different_scores)
        print(f"{t:>9.2f}  {caught:>10}/{len(same_scores)}  {wrong:>15}/{len(different_scores)}")


def main():
    embed, generate, dim = load_models()
    run_samples(dim, embed, generate)
    sweep_threshold(embed)


if __name__ == "__main__":
    main()
