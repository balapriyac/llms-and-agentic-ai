# Semantic cache with open models

A semantic cache for LLM applications that uses `Qwen/Qwen3-Embedding-0.6B` for embeddings and `Qwen/Qwen3-4B-Instruct-2507` for answers. Both models are Apache-2.0 and download without an API key.

## Run it in a notebook with a GPU (for example, Google Colab)

1. Open [`building_a_semantic_cache.ipynb`](https://github.com/balapriyac/llms-and-agentic-ai/blob/main/building-a-semantic-cache/building_a_semantic_cache.ipynb) on a GPU runtime and run the cells in order.
2. The Python files hold the same code. Run `python semantic_cache.py` on a machine with a GPU to answer the sample requests and sweep the threshold, and use `test_cache_logic.py` checks the cache with mock vectors.

## Check the cache logic without models

```
python test_cache_logic.py
```

The test uses hash-based mock vectors and a mock clock to check hits, scope isolation, TTL expiry, and least-recently-used eviction.

## Notes

- Swap `LLM_ID` for a smaller instruct model if the 4B model does not fit on your GPU.
- Thresholds depend on the embedding model. Run the sweep at the end of the notebook and choose your own value.
