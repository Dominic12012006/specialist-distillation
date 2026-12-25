"""Teacher top-up: real reason -> act -> observe trajectories, fully cached.

Why this exists: no public dataset provides execution-verified
``search_report`` / ``calculate`` trajectories over FinQA reports (see
docs/A1_DATASET_AUDIT.md). The teacher sees ONLY the question and the tool
schemas (the same information as the student). Every tool call it makes is
executed by our real tools and the observation is returned to it.

Caching: every request is keyed by a hash of the full request body and its
response is appended (and fsynced) to a JSONL file immediately. Re-running
after an interruption replays cached turns with ZERO API calls, because the
conversation is rebuilt deterministically from cached responses.

No API key is ever read here: the caller passes in a ``chat_fn``.
"""

import hashlib
import json
import os
import random
import time
from urllib.parse import urlparse

from a1.protocol import SYSTEM_PROMPT, make_assistant_message
from a1.tools import ToolSession
from a1.verify_traj import verify_trajectory

TEACHER_GUIDANCE = (
    "\n\nStyle for this task: before each tool call write one short sentence about "
    "what you need next. Search with specific keywords (row labels, years, metric "
    "names) rather than the whole question. If a search does not return what you "
    "need, search again with different keywords. Do not put numbers into calculate "
    "that you have not seen in a search result."
)


# Frozen copy of the PILOT tool schemas as sent to the teacher. Do not edit: the teacher request cache is keyed by
# the full request body, so changing this block would invalidate every cached response (and cost API calls).
# Its calculate description contains a numeric example; teacher trajectories were verified to never contain it.
TEACHER_TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_report",
        "description": "Keyword search over the financial report text and tables.",
        "parameters": {"type": "object", "properties": {"query": {
            "type": "string", "description": "Keywords describing the facts to look up."}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {
            "type": "string", "description": "Arithmetic expression, e.g. (120 - 100) / 100 * 100."}}, "required": ["expression"]}}},
]


class BudgetExhausted(RuntimeError):
    """Raised when the configured API request budget is used up."""


def request_key(request):
    blob = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedChat:
    """Append-only request/response cache around any chat function.

    ``chat_fn(request) -> dict`` must return a JSON-serialisable normalised
    response: {"content": str, "tool_calls": [{"name", "arguments"(dict|str)}],
    "finish_reason": str, "usage": dict}.
    """

    def __init__(self, chat_fn, cache_path, max_requests=None, min_interval_s=0.0,
                 max_retries=6, sleep=time.sleep):
        self.chat_fn = chat_fn
        self.cache_path = cache_path
        self.max_requests = max_requests
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._sleep = sleep
        self.cache = {}
        self.api_calls = 0
        self.cache_hits = 0
        self._last_call = 0.0
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a torn last line from a killed run
                    self.cache[entry["key"]] = entry["response"]

    def __call__(self, request):
        key = request_key(request)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if self.max_requests is not None and self.api_calls >= self.max_requests:
            raise BudgetExhausted(f"API request budget of {self.max_requests} reached")

        wait = self.min_interval_s - (time.time() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        response, attempts = self._call_with_retry(request)
        self._last_call = time.time()
        self.api_calls += 1
        # Provenance comes from the chat function that ACTUALLY made the call (its real client endpoint and the
        # provider's own response fields), never from a config value that may have been overridden afterwards.
        meta = dict(response.pop("meta", None) or getattr(self.chat_fn, "endpoint_info", None) or {})
        provenance = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "attempts": attempts,
                      "model_requested": request.get("model"), **meta}
        self.cache[key] = response
        with open(self.cache_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "request": request, "response": response, "provenance": provenance},
                                    ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return response

    def _call_with_retry(self, request):
        """Returns (response, attempts). Backoff with jitter; honours a provider Retry-After header."""
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                return self.chat_fn(request), attempt + 1
            except Exception as exc:  # noqa: BLE001 - provider exceptions vary
                status = getattr(exc, "status_code", None)
                retryable = status in (408, 409, 429, 500, 502, 503, 504) or status is None and \
                    exc.__class__.__name__ in ("APIConnectionError", "APITimeoutError", "RateLimitError")
                if not retryable or attempt == self.max_retries - 1:
                    raise
                wait = _retry_after_seconds(exc)
                self._sleep(min(wait if wait is not None else delay * (1 + 0.25 * random.random()), 120.0))
                delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")


def _retry_after_seconds(exc):
    """Seconds from a Retry-After header on an HTTP error, if the exception carries one."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
        return float(value) if value is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def sanitize_base_url(base_url):
    """scheme://host[:port]/path with credentials, query and fragment removed."""
    parsed = urlparse(str(base_url))
    host = parsed.hostname or ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}{parsed.path}".rstrip("/")


def verify_cache(path):
    """Integrity report for a teacher request cache (read-only).

    Checks: parseable lines, duplicate keys, key == sha256(request) (tamper/corruption), response shape,
    and how many entries carry request-level provenance.
    """
    report = {"entries": 0, "unparseable_lines": 0, "duplicate_keys": 0, "key_mismatches": 0,
              "malformed_responses": 0, "with_provenance": 0, "without_provenance_legacy": 0,
              "models_requested": {}, "endpoints": {}, "served_by": {}}
    seen = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                report["unparseable_lines"] += 1
                continue
            report["entries"] += 1
            if entry.get("key") in seen:
                report["duplicate_keys"] += 1
            seen.add(entry.get("key"))
            if entry.get("key") != request_key(entry.get("request")):
                report["key_mismatches"] += 1
            response = entry.get("response") or {}
            if not isinstance(response.get("content"), str) or not isinstance(response.get("tool_calls"), list):
                report["malformed_responses"] += 1
            prov = entry.get("provenance")
            if prov:
                report["with_provenance"] += 1
                for field, bucket in (("model_requested", "models_requested"), ("endpoint_host", "endpoints"),
                                      ("served_by", "served_by")):
                    value = prov.get(field) or "unknown"
                    report[bucket][value] = report[bucket].get(value, 0) + 1
            else:
                report["without_provenance_legacy"] += 1
    report["ok"] = not (report["unparseable_lines"] or report["duplicate_keys"] or report["key_mismatches"]
                        or report["malformed_responses"])
    return report


def make_openai_chat_fn(base_url, api_key):
    """OpenAI-compatible chat function (Groq, DeepInfra, ...). Key passed in."""
    from openai import OpenAI  # lazy import

    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=120)
    # taken from the client object that will really be used for the calls
    endpoint_url = sanitize_base_url(client.base_url)
    endpoint_host = urlparse(endpoint_url).hostname

    def chat_fn(request):
        body = dict(request)
        extra_body = body.pop("extra_body", None)
        response = client.chat.completions.create(**body, **({"extra_body": extra_body} if extra_body else {}))
        choice = response.choices[0]
        message = choice.message
        calls = []
        for call in (message.tool_calls or []):
            calls.append({"name": call.function.name, "arguments": call.function.arguments})
        usage = response.usage
        return {
            "content": message.content or "",
            "tool_calls": calls,
            "finish_reason": choice.finish_reason,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
            },
            "model": response.model,
            "meta": {
                "endpoint_host": endpoint_host, "endpoint_base_url": endpoint_url,
                "model_returned": response.model,
                # OpenRouter reports the upstream provider that served the request in a `provider` field
                "served_by": getattr(response, "provider", None) or (getattr(response, "model_extra", None) or {}).get("provider"),
            },
        }

    chat_fn.endpoint_info = {"endpoint_host": endpoint_host, "endpoint_base_url": endpoint_url}
    return chat_fn


def _parse_arguments(raw):
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def strip_think(text):
    """Remove <think>...</think> blocks some providers inline into content."""
    text = text or ""
    while "<think>" in text and "</think>" in text:
        start, end = text.index("<think>"), text.index("</think>") + len("</think>")
        text = text[:start] + text[end:]
    return text.strip()


def run_teacher_episode(record, chat, model, request_params, max_turns=8):
    """Run one teacher trajectory with real tool execution.

    Returns dict(status, messages, n_requests, reason). ``messages`` contains
    only assistant/tool turns (the student's system prompt and the user
    question are re-attached at dataset assembly time).
    """
    session = ToolSession(record)
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT + TEACHER_GUIDANCE},
        {"role": "user", "content": record["question"]},
    ]
    stored = []
    n_requests = 0
    for _ in range(max_turns):
        request = {"model": model, "messages": conversation, "tools": TEACHER_TOOL_SCHEMAS,
                   "tool_choice": "auto", **request_params}
        response = chat(request)
        n_requests += 1
        content = strip_think(response.get("content", ""))
        raw_calls = response.get("tool_calls") or []

        if not raw_calls:
            final = make_assistant_message(content, [])
            stored.append(final)
            return {"status": "completed", "messages": stored, "n_requests": n_requests, "reason": None}
        if len(raw_calls) != 1:
            return {"status": "rejected", "messages": stored, "n_requests": n_requests,
                    "reason": "multiple_tool_calls_in_turn"}

        name = raw_calls[0]["name"]
        arguments = _parse_arguments(raw_calls[0]["arguments"])
        if arguments is None:
            return {"status": "rejected", "messages": stored, "n_requests": n_requests,
                    "reason": "unparseable_tool_arguments"}
        result = session.execute(name, arguments)
        if not result["success"]:
            return {"status": "rejected", "messages": stored, "n_requests": n_requests,
                    "reason": f"tool_error:{name}:{result['error_type']}"}

        call_id = f"call_{len(stored)}"
        assistant = make_assistant_message(content, [{"name": name, "arguments": arguments}])
        stored.append(assistant)
        stored.append({"role": "tool", "name": name, "content": result["observation"]})
        # The provider-facing history needs ids on the call and its result.
        conversation.append({
            "role": "assistant", "content": content,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}],
        })
        conversation.append({"role": "tool", "tool_call_id": call_id, "content": result["observation"]})
    return {"status": "rejected", "messages": stored, "n_requests": n_requests, "reason": "max_turns_exceeded"}


def generate_verified(records, chat, model, request_params, max_turns=8,
                      stop_after_verified=None, progress=None, max_wall_s=None):
    """Run the teacher over ``records`` and verify every completed trajectory.

    Returns (accepted, ledger). The ledger has one entry per attempted record
    with its status and every rejection reason, so nothing is silently dropped.
    """
    accepted, ledger = [], []
    started = time.time()
    for position, record in enumerate(records):
        if max_wall_s is not None and time.time() - started > max_wall_s:
            ledger.append({"id": record["id"], "status": "not_attempted", "reasons": ["wall_clock_budget"]})
            continue
        try:
            episode = run_teacher_episode(record, chat, model, request_params, max_turns)
        except BudgetExhausted:
            ledger.append({"id": record["id"], "status": "not_attempted", "reasons": ["budget_exhausted"]})
            break
        entry = {"id": record["id"], "status": episode["status"], "n_requests": episode["n_requests"]}
        if episode["status"] == "completed":
            verdict = verify_trajectory(record, episode["messages"])
            entry["reasons"] = verdict["reasons"]
            entry["n_tool_calls"] = verdict["n_calls"]
            if verdict["accepted"]:
                entry["status"] = "verified"
                accepted.append({"id": record["id"], "messages": episode["messages"],
                                 "checks": verdict["checks"]})
            else:
                entry["status"] = "rejected"
        else:
            entry["reasons"] = [episode["reason"]]
        ledger.append(entry)
        if progress:
            progress(position + 1, len(records), len(accepted))
        if stop_after_verified and len(accepted) >= stop_after_verified:
            break
    return accepted, ledger
