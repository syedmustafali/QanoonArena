"""Claude development backend with a hard spending cap (DEV ONLY, logged as a deviation).

Official, submitted results always come from `--backend hf` with the pinned Qwen model in
harness/config.yaml. This backend only exists so we can do fast, cheap development runs
(M0 vs M2 with A0) and label errors. Run it through scripts/eval_claude.py, which writes
results under a separate group id ending in "C" (e.g. G25C) so they never mix with ours.

Environment variables
    QA_ANTHROPIC_API_KEY    the API key (falls back to ANTHROPIC_API_KEY)
    QA_ANTHROPIC_BASE_URL   API base URL (default https://api.anthropic.com).
                            We deliberately IGNORE ANTHROPIC_BASE_URL: the dev machine sets it
                            for an unrelated tool, and we never want to send our key there.
    QA_CLAUDE_MODEL         model id (default claude-haiku-5-5; claude-sonnet-5-5 only when told)
    QA_CLAUDE_BUDGET_USD    hard spend cap in US dollars (default 1.80; the key's limit is $2)

How the cost guard works
    Every request's real token usage (from the API's "usage" field) is added to
    results/claude_spend.json. Before each request we estimate its worst-case cost
    (prompt tokens + the full max_tokens of output). If what we have already spent plus that
    estimate would go over the budget, we raise RuntimeError and make no request.
    Note: the file is per machine. If two group members use the same key, add up both files.

Only the Python standard library is used (urllib), so nothing extra has to be installed.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness.backends import Backend
from harness.common import ROOT, approx_tokens, load_config

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_BUDGET_USD = 1.80
API_VERSION = "2026-10-21"          # value of the required "anthropic-version" header
SPEND_FILE = Path(os.environ.get("QA_CLAUDE_SPEND_FILE") or (ROOT / "results" / "claude_spend.json"))

# Prices in US dollars per 1 million tokens: (input, output).
# Source: the Claude API reference (claude-api skill, model table cached 2026-11-03).
# claude-haiku-5-5 costs $0.10 / $0.50 for prompts up to 100K tokens and $0.50 / $2.50 above
# that. Our prompts are capped at 3072 tokens by config.yaml, so we always pay the low rate,
# but the long rate is kept here so the arithmetic is honest.
PRICES = {
    "claude-haiku-5-5": {"short": (0.10, 0.50), "long": (0.50, 2.50), "long_from": 100_000},
    "claude-sonnet-5-5": {"short": (2.00, 10.00), "long": (2.00, 10.00), "long_from": 10**12},
}

# Our token counts use the harness's rough "4 characters = 1 token" rule. Claude's tokenizer
# can produce more tokens than that, so every ESTIMATE is multiplied by this safety factor.
# (Real spend always uses the exact counts the API reports back.)
TOKEN_SAFETY = 1.35

RETRY_STATUS = {429, 500, 502, 503, 504, 529}   # rate limited / overloaded / server error
MAX_RETRIES = 5


# --------------------------------------------------------------------------- prices
def price_per_mtok(model: str, input_tokens: int) -> tuple[float, float]:
    """(input $/MTok, output $/MTok) for this model and prompt length."""
    if model not in PRICES:
        raise RuntimeError(
            f"No price is known for model '{model}'. Add it to PRICES in agent/claude_backend.py "
            "(from the official pricing page) before using it, so the spend cap stays correct."
        )
    p = PRICES[model]
    return p["long"] if input_tokens > p["long_from"] else p["short"]


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = price_per_mtok(model, input_tokens)
    return input_tokens * pin / 1e6 + output_tokens * pout / 1e6


def budget_usd() -> float:
    return float(os.environ.get("QA_CLAUDE_BUDGET_USD", DEFAULT_BUDGET_USD))


def api_key() -> str:
    key = os.environ.get("QA_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""
    if not key:  # fallback: a one-line, git-ignored file .qa_key in the repository root
        kf = Path(__file__).resolve().parent.parent / ".qa_key"
        if kf.exists():
            key = kf.read_text(encoding="utf-8").strip()
    return key


# --------------------------------------------------------------------------- spend tracker
class SpendTracker:
    """Running total of tokens and dollars, saved to results/claude_spend.json after every call."""

    def __init__(self, path: Path = SPEND_FILE):
        self.path = Path(path)
        self.data = {"input_tokens": 0, "output_tokens": 0, "usd": 0.0, "requests": 0}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    @property
    def usd(self) -> float:
        return float(self.data["usd"])

    def check(self, estimated_usd: float, budget: float) -> None:
        """Refuse (raise) if this request could take us over the budget."""
        if self.usd + estimated_usd > budget:
            raise RuntimeError(
                f"Claude spend cap reached: already spent ${self.usd:.4f}, this request could cost up "
                f"to ${estimated_usd:.4f}, budget is ${budget:.2f} (QA_CLAUDE_BUDGET_USD). "
                f"No request was sent. See {self.path}."
            )

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.data["input_tokens"] += input_tokens
        self.data["output_tokens"] += output_tokens
        self.data["usd"] = round(self.usd + cost_usd(model, input_tokens, output_tokens), 6)
        self.data["requests"] += 1
        self.data["last_model"] = model
        self.data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")            # write then rename: never a half-written file
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


SPEND = SpendTracker()   # one shared tracker for the whole program (module level)


# --------------------------------------------------------------------------- backend
class ClaudeBackend(Backend):
    name = "claude"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.key = api_key()
        if not self.key:
            raise RuntimeError(
                "No Anthropic API key found. Set QA_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) first, e.g.\n"
                "  Git Bash:   export QA_ANTHROPIC_API_KEY=sk-ant-...\n"
                "  cmd.exe:    set QA_ANTHROPIC_API_KEY=sk-ant-...\n"
                "  PowerShell: $env:QA_ANTHROPIC_API_KEY = 'sk-ant-...'"
            )
        base = os.environ.get("QA_ANTHROPIC_BASE_URL", DEFAULT_BASE_URL)   # NOT ANTHROPIC_BASE_URL
        self.url = base.rstrip("/") + "/v1/messages"
        self.model = os.environ.get("QA_CLAUDE_MODEL", DEFAULT_MODEL)
        price_per_mtok(self.model, 0)   # fail now (not mid-run) if the model has no known price

    # count_tokens is inherited from Backend: the harness's approx 4-characters-per-token rule.

    def _body(self, messages: list[dict]) -> dict:
        """Turn the harness messages [system, user] into a Messages API request body."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        body = {
            "model": self.model,
            "max_tokens": self.cfg["decoding"]["max_new_tokens"],   # 384, same as Qwen
            "system": system,                                       # system is a top-level field
            "messages": chat,
            # Thinking off + low effort: Qwen3-4B-Instruct does not think either, and thinking
            # tokens would eat the 384-token output budget (and cost money).
            # Haiku 5.5 accepts {"type": "disabled"} at effort low/medium/high;
            # Sonnet 5.5 rejects "disabled" and uses {"type": "between_tools"} instead.
            "thinking": {"type": "between_tools" if self.model.startswith("claude-sonnet-5-5") else "disabled"},
            "output_config": {"effort": "low"},
        }
        # NOTE: no temperature / top_p / seed. Claude Haiku 5.5 and Sonnet 5.5 return a 400
        # for non-default sampling values, and API version 2026-10-21 rejects these fields on
        # every model. So config.yaml's temperature 0.2 / top_p 0.9 CANNOT be honoured and the
        # model samples at its default. The seed is also ignored (the API has no seed).
        # This is part of the logged deviation.
        return body

    def _post(self, body: dict) -> dict:
        """POST with retries for 429 / 529 / 5xx and network errors (at most MAX_RETRIES)."""
        data = json.dumps(body).encode("utf-8")
        headers = {"content-type": "application/json", "x-api-key": self.key,
                   "anthropic-version": API_VERSION}
        for attempt in range(MAX_RETRIES + 1):
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                try:
                    detail = json.loads(detail)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    pass
                if e.code not in RETRY_STATUS or attempt == MAX_RETRIES:
                    raise RuntimeError(f"Claude API error {e.code}: {detail}") from None
                wait = float(e.headers.get("retry-after") or 2 ** attempt)   # 1, 2, 4, 8, 16 s
                print(f"[claude] HTTP {e.code}, retry {attempt + 1}/{MAX_RETRIES} in {wait:.0f}s")
            except urllib.error.URLError as e:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(f"Cannot reach {self.url}: {e.reason}") from None
                wait = 2 ** attempt
                print(f"[claude] network error ({e.reason}), retry {attempt + 1}/{MAX_RETRIES} in {wait}s")
            time.sleep(min(wait, 60))
        raise RuntimeError("unreachable")

    def generate(self, messages: list[dict], seed: int) -> tuple[str, int, int]:
        body = self._body(messages)
        # 1) cost guard: worst case = our prompt estimate + the full max_tokens of output
        est_in = int(approx_tokens("\n".join(m["content"] for m in messages)) * TOKEN_SAFETY)
        SPEND.check(cost_usd(self.model, est_in, body["max_tokens"]), budget_usd())
        # 2) the request
        data = self._post(body)
        # 3) record the real usage reported by the API
        usage = data.get("usage") or {}
        tin, tout = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        SPEND.add(self.model, tin, tout)
        # The answer is the text blocks only (skip any other block types).
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if data.get("stop_reason") == "refusal":
            print("[claude] the model declined this request (stop_reason=refusal); scored as unparsable.")
        return text, tin, tout
