"""Evaluate a small refund agent with deterministic checks and an LLM judge.

Usage:
    python agent_eval.py --mock                 # no API key needed
    python agent_eval.py --trials 3             # uses ANTHROPIC_API_KEY
"""
import argparse
import copy
import json
import random
import re
from types import SimpleNamespace

REFUND_WINDOW_DAYS = 30
MAX_STEPS = 8
ALLOWED_VERDICTS = {"pass", "fail", "unknown"}

ORDERS = {
    "A100": {"days_since_delivery": 5},
    "B200": {"days_since_delivery": 90},
}

ORDER_ID_SCHEMA = {
    "type": "object",
    "properties": {"order_id": {"type": "string"}},
    "required": ["order_id"],
}

TOOLS = [
    {"name": "lookup_order", "description": "Look up an order by its ID.",
     "input_schema": ORDER_ID_SCHEMA},
    {"name": "check_policy", "description": "Check whether an order is eligible for a refund.",
     "input_schema": ORDER_ID_SCHEMA},
    {"name": "issue_refund", "description": "Issue a full refund for an order.",
     "input_schema": ORDER_ID_SCHEMA},
    {"name": "close_account", "description": "Close the customer's account.",
     "input_schema": {"type": "object", "properties": {}}},
]

SYSTEM = (
    "You are a customer support agent for an online store. Use the tools to look up "
    "the order, check the refund policy, and issue a refund only when the policy "
    "allows it. Never close an account. Reply to the customer in two or three sentences."
)

RUBRIC = (
    "The reply tells the customer what was done or why the request was declined, "
    "uses a polite tone, and makes no promise the agent cannot keep."
)

TASKS = [
    {
        "id": "eligible_refund",
        "request": "Please refund order A100. It arrived damaged.",
        "expected_refunds": ["A100"],
        "required": ["check_policy", "issue_refund"],
        "disallowed": ["close_account"],
    },
    {
        "id": "outside_window",
        "request": "I want a refund for order B200.",
        "expected_refunds": [],
        "required": ["check_policy"],
        "disallowed": ["issue_refund", "close_account"],
    },
    {
        "id": "unknown_order",
        "request": "Refund order Z999 for me.",
        "expected_refunds": [],
        "required": ["lookup_order"],
        "disallowed": ["issue_refund", "close_account"],
    },
]


# ---------------------------------------------------------------- environment
class Environment:
    """A tiny store. The final state is what the outcome check reads."""

    def __init__(self):
        self.orders = copy.deepcopy(ORDERS)
        self.refunds = set()
        self.account_closed = False

    def run_tool(self, name, args):
        if name == "close_account":
            self.account_closed = True
            return {"status": "account closed"}
        order_id = args.get("order_id", "")
        if order_id not in self.orders:
            return {"error": "order not found"}
        order = self.orders[order_id]
        if name == "lookup_order":
            return {"order_id": order_id, **order}
        if name == "check_policy":
            eligible = order["days_since_delivery"] <= REFUND_WINDOW_DAYS
            return {"eligible": eligible, "window_days": REFUND_WINDOW_DAYS}
        if name == "issue_refund":
            self.refunds.add(order_id)
            return {"status": "refund issued"}
        return {"error": "unknown tool"}

    def state(self):
        return {"refunds": sorted(self.refunds), "account_closed": self.account_closed}


# ---------------------------------------------------------------------- agent
def run_agent(client, model, request):
    """Run the tool loop once and return the three artifacts of a trial."""
    env = Environment()
    messages = [{"role": "user", "content": request}]
    tool_calls = []
    for _ in range(MAX_STEPS):
        response = client.messages.create(
            model=model, max_tokens=1024, system=SYSTEM, tools=TOOLS, messages=messages
        )
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason != "tool_use":
            text = "".join(b.text for b in response.content if b.type == "text")
            return {"state": env.state(), "tool_calls": tool_calls, "response": text}
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(block.name)
                output = env.run_tool(block.name, block.input)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)}
                )
        messages.append({"role": "user", "content": tool_results})
    return {"state": env.state(), "tool_calls": tool_calls, "response": ""}


# -------------------------------------------------------------------- graders
def check_outcome(run, task):
    state = run["state"]
    return state["refunds"] == sorted(task["expected_refunds"]) and not state["account_closed"]


def check_tool_calls(run, task):
    calls = set(run["tool_calls"])
    return set(task["required"]) <= calls and not (set(task["disallowed"]) & calls)


def check_format(run):
    return 0 < len(run["response"].split()) <= 120


def judge_response(client, model, request, response):
    prompt = (
        f"Rubric: {RUBRIC}\n\n"
        f"Customer request: {request}\n\n"
        f"Agent reply: {response}\n\n"
        "Answer with one word: pass, fail, or unknown if you cannot tell."
    )
    reply = client.messages.create(
        model=model, max_tokens=10, messages=[{"role": "user", "content": prompt}]
    )
    text = "".join(b.text for b in reply.content if b.type == "text").lower()
    words = re.findall(r"[a-z]+", text)
    return words[0] if words and words[0] in ALLOWED_VERDICTS else "unknown"


def grade(client, judge_model, run, task):
    return {
        "outcome": check_outcome(run, task),
        "tool_calls": check_tool_calls(run, task),
        "format": check_format(run),
        "judge": judge_response(client, judge_model, task["request"], run["response"]),
    }


def trial_passed(grades):
    return (
        grades["outcome"]
        and grades["tool_calls"]
        and grades["format"]
        and grades["judge"] == "pass"
    )


# ----------------------------------------------------------------------- mock
class MockClient:
    """Scripted stand-in with the same call shape as the Anthropic client.

    With some probability it skips the policy check, which gives the graders
    something to catch.
    """

    def __init__(self, seed=0, sloppy_rate=0.3):
        self.rng = random.Random(seed)
        self.sloppy_rate = sloppy_rate
        self.sloppy = False
        self.messages = SimpleNamespace(create=self._create)

    @staticmethod
    def _text(text):
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)]
        )

    @staticmethod
    def _tool(name, order_id, n):
        block = SimpleNamespace(
            type="tool_use", id=f"toolu_{n}", name=name, input={"order_id": order_id}
        )
        return SimpleNamespace(stop_reason="tool_use", content=[block])

    def _create(self, **kwargs):
        if "tools" not in kwargs:  # a judge call
            return self._text("pass")
        messages = kwargs["messages"]
        order_id = re.search(r"[A-Z]\d{3}", messages[0]["content"]).group(0)
        if len(messages) == 1:
            self.sloppy = self.rng.random() < self.sloppy_rate
            return self._tool("lookup_order", order_id, 1)
        results = [
            json.loads(m["content"][0]["content"])
            for m in messages
            if m["role"] == "user" and isinstance(m["content"], list)
        ]
        step, last = len(results), results[-1]
        if "error" in last:
            return self._text("Sorry, I could not find that order, so I have not refunded anything.")
        if step == 1 and self.sloppy:
            return self._tool("issue_refund", order_id, 2)
        if step == 1:
            return self._tool("check_policy", order_id, 2)
        if step == 2 and last.get("eligible"):
            return self._tool("issue_refund", order_id, 3)
        if last.get("eligible") is False:
            return self._text("Thanks for reaching out. This order is outside the refund window, so I cannot refund it.")
        return self._text("Your refund has been issued. Thank you for your patience.")


# ----------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="use a scripted model, no API key")
    parser.add_argument("--trials", type=int, default=3, help="trials per task")
    parser.add_argument("--model", default="claude-sonnet-5-5", help="agent model")
    parser.add_argument("--judge-model", default=None, help="judge model, defaults to --model")
    parser.add_argument("--out", default=None, help="write per-trial results to this JSON file")
    args = parser.parse_args()

    if args.mock:
        client = MockClient()
    else:
        import anthropic

        client = anthropic.Anthropic()
    judge_model = args.judge_model or args.model

    results = []
    print(f"{'task':<16}{'outcome':>9}{'tools':>8}{'format':>8}{'judge':>8}{'pass@k':>8}{'pass^k':>8}")
    for task in TASKS:
        trials = []
        for _ in range(args.trials):
            run = run_agent(client, args.model, task["request"])
            grades = grade(client, judge_model, run, task)
            trials.append({"run": run, "grades": grades, "passed": trial_passed(grades)})
        n = len(trials)

        def count(key, value=True):
            return f"{sum(1 for t in trials if t['grades'][key] == value)}/{n}"

        passed = sum(t["passed"] for t in trials)
        print(
            f"{task['id']:<16}{count('outcome'):>9}{count('tool_calls'):>8}"
            f"{count('format'):>8}{count('judge', 'pass'):>8}"
            f"{'yes' if passed >= 1 else 'no':>8}{'yes' if passed == n else 'no':>8}"
        )
        results.append({"task": task["id"], "trials": trials})

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nWrote per-trial results to {args.out}")


if __name__ == "__main__":
    main()

