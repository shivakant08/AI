from dataclasses import dataclass
import hashlib
import json
import time

RISKY_TOOLS = {"send_email", "approve_payout", "delete_record"}

@dataclass
class GuardrailConfig:
    max_steps: int = 6
    max_seconds: float = 25.0
    max_repeats: int= 2

def call_signature(tool: str, args: dict)-> str:
    canonical = json.dumps({"tool":tool, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

def run_guarded_loop(goal: str, step_fn, approve_fn, cfg: GuardrailConfig):
    start = time.monotonic()
    seen_calls: dict[str, int] = {}