
A single script [`agent_eval.py`](https://github.com/balapriyac/llms-and-agentic-ai/blob/main/deterministic-evals-vs-llm-judges/agent_eval.py)that evaluates a small refund agent with deterministic checks and an LLM judge. 

For each task, the script runs the agent several times against a simulated store, then grades every trial on the final state, the tool calls, the reply format, and a rubric judged by an LLM. It reports pass@k and pass^k per task.

## Usage

```bash
pip install anthropic
export ANTHROPIC_API_KEY="your-key"

python agent_eval.py --trials 3
```

Run it without an API key to see the output format:

```bash
python agent_eval.py --mock --trials 5
```

Options: `--model` sets the agent model, `--judge-model` sets a different judge, and `--out results.json` saves every trial.
