
A single script that builds a semantic cache for LLM responses.

The script sends sample requests through the cache, sweeps the similarity threshold over labeled query pairs to show hits and false hits, and prints the break-even hit rate when you supply latency and cost figures. The embedder and the model are mock functions, so it needs only NumPy.

## Usage

```bash
pip install numpy

python semantic_cache.py
```

Options: `--threshold` and `--ttl` set the cache, and `--lookup-latency`, `--model-latency`, `--lookup-cost`, and `--model-cost` print the break-even hit rate. To use your own models, replace `embed` and `llm` in the script.
