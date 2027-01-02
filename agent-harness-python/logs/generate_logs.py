"""Generate synthetic service logs with one planted root cause, a few misleading entries, and a ground-truth file."""
import json
import random
from datetime import datetime, timedelta

random.seed(7)
START = datetime(2026, 3, 12, 13, 30, 0)
END = datetime(2026, 3, 12, 14, 30, 0)
CHANGE = datetime(2026, 3, 12, 14, 2, 11)       # planted cause: pool size lowered
FIRST_TIMEOUT = CHANGE + timedelta(minutes=3)

def ts(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{random.randint(0, 999):03d}Z"

def rid():
    return "req-" + "".join(random.choice("0123456789abcdef") for _ in range(8))

lines = {"api-gateway": [], "orders-service": [], "payments-service": [], "config-audit": []}

def add(service, t, level, message):
    lines[service].append((t, f"{ts(t)} {level:<5} {message}"))

t = START
while t < END:
    t += timedelta(seconds=random.randint(4, 14))
    r = rid()
    degraded = t >= FIRST_TIMEOUT
    path = random.choice(["/orders", "/orders/status", "/payments/intent", "/catalog"])
    if path.startswith("/orders") and degraded and random.random() < 0.55:
        wait = random.randint(4800, 5100)
        add("orders-service", t, "ERROR", f"request_id={r} timeout acquiring database connection after {wait}ms (pool_size=5, in_use=5)")
        add("api-gateway", t + timedelta(seconds=5), "ERROR", f"request_id={r} upstream=orders-service status=504 latency_ms={wait + random.randint(30, 90)}")
    else:
        ms = random.randint(40, 140) if not (path.startswith("/orders") and degraded) else random.randint(180, 420)
        if path.startswith("/orders"):
            add("orders-service", t, "INFO", f"request_id={r} handled {path} in {ms}ms")
        elif path.startswith("/payments"):
            add("payments-service", t, "INFO", f"request_id={r} handled {path} in {ms}ms")
        add("api-gateway", t, "INFO", f"request_id={r} upstream={path.split('/')[1]}-service status=200 latency_ms={ms + 8}")

# planted cause and its audit entry
add("config-audit", CHANGE, "INFO", "user=deploy-bot service=orders-service change=db.pool.max_size from=50 to=5 ticket=OPS-2291")
add("orders-service", CHANGE + timedelta(seconds=3), "INFO", "configuration reloaded: db.pool.max_size=5")

# misleading entries that are not the cause
add("config-audit", datetime(2026, 3, 12, 13, 51, 40), "INFO", "user=alice service=payments-service change=log.level from=INFO to=DEBUG ticket=OPS-2288")
add("payments-service", datetime(2026, 3, 12, 13, 44, 5), "WARN", "TLS certificate for ledger.internal expires in 29 days")
add("payments-service", datetime(2026, 3, 12, 14, 1, 20), "WARN", "retrying ledger call request_id=req-0a1b2c3d attempt=2")
add("payments-service", datetime(2026, 3, 12, 14, 1, 21), "INFO", "ledger call succeeded request_id=req-0a1b2c3d attempt=2")
add("api-gateway", datetime(2026, 3, 12, 13, 58, 0), "WARN", "disk usage on /var/log at 81%")
add("api-gateway", datetime(2026, 3, 12, 14, 12, 30), "ERROR", "upstream=catalog-service status=503 latency_ms=12 request_id=req-9f8e7d6c")
add("api-gateway", datetime(2026, 3, 12, 14, 12, 33), "INFO", "upstream=catalog-service healthy again")

for name, rows in lines.items():
    rows.sort(key=lambda r: r[0])
    with open(f"{name}.log", "w") as f:
        f.write("\n".join(text for _, text in rows) + "\n")

truth = {
    "root_cause": "db.pool.max_size on orders-service was lowered from 50 to 5",
    "changed_at": CHANGE.isoformat() + "Z",
    "first_symptom_at": FIRST_TIMEOUT.isoformat() + "Z",
    "ticket": "OPS-2291",
    "evidence_files": ["config-audit.log", "orders-service.log", "api-gateway.log"],
    "not_the_cause": ["TLS certificate warning", "payments log level change", "disk usage warning", "single catalog 503"],
}
json.dump(truth, open("ground_truth.json", "w"), indent=2)

