from dataclasses import dataclass
import hashlib
import json
import time

RISKY_TOOLS = {"send_email", "approve_payout", "delete_record"}


@dataclass
class GuardrailConfig:
    max_steps: int = 6
    max_seconds: float = 25.0
    max_repeats: int = 2


def call_signature(tool: str, args: dict) -> str:
    canonical = json.dumps({"tool": tool, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def run_guarded_loop(goal: str, step_fn, approve_fn, cfg: GuardrailConfig):
    start = time.monotonic()
    seen_calls: dict[str, int] = {}

    for step in range(1, cfg.max_steps + 1):
        elapsed = time.monotonic() - start
        if elapsed > cfg.max_seconds:
            return {"status": "fallback", "reason": "timeout", "step": step}

        action = step_fn(goal, step)
        if action["type"] == "final":
            return {"status": "ok", "output": action["output"], "steps": step}

        sig = call_signature(action["tool"], action["args"])
        seen_calls[sig] = seen_calls.get(sig, 0) + 1
        print(f"step={step} tool={action['tool']} sig={sig} count={seen_calls[sig]}")

        if seen_calls[sig] > cfg.max_repeats:
            return {"status": "fallback", "reason": "tool_loop_detected", "step": step}

        if action["tool"] in RISKY_TOOLS:
            if not approve_fn(action):
                return {"status": "paused_for_approval", "pending_action": action, "step": step}

    return {"status": "fallback", "reason": "max_steps_exceeded", "steps": cfg.max_steps}


if __name__ == "__main__":
    # Case 1: Agent loops on the same search with reordered keys.
    scripted_loop = iter([
        {"type": "tool", "tool": "search_docs", "args": {"q": "SLA", "k": 3}},
        {"type": "tool", "tool": "search_docs", "args": {"k": 3, "q": "SLA"}},
        {"type": "tool", "tool": "search_docs", "args": {"q": "SLA", "k": 3}},
    ])
    print("Case 1:", run_guarded_loop("Check SLA", lambda g, s: next(scripted_loop), lambda a: True, GuardrailConfig()))

    # Case 2: Agent tries a risky write -> pauses for human approval.
    scripted_risky = iter([
        {"type": "tool", "tool": "approve_payout", "args": {"invoice_id": "INV-99", "amount": 500}},
    ])
    print("Case 2:", run_guarded_loop("Pay INV-99", lambda g, s: next(scripted_risky), lambda a: False, GuardrailConfig()))