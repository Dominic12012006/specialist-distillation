"""B2: concurrent, resumable sampling of additional verified teacher trajectories.

SmartAD samples K teacher trajectories per question (temperature 1.0) and keeps the correct ones. For B2 the K attempts are
    k = 0        : the trajectory A1 already verified (reused from A1's output; never regenerated),
    k = 1 .. K-1 : new attempts, same teacher prompts and tool schema as A1, temperature 1.0, distinct per-sample ``seed``.
Each new attempt is verified by the SAME independent verifier as A1 (re-execution, grounding, answer == executed program).

Resume safety: (a) every request is appended to a JSON-lines cache keyed by the full request body (seed included), so a
re-run replays finished requests for free; (b) every finished attempt is appended to ``attempts.jsonl``; finished
(question, k) pairs are skipped on re-run; transient errors are retried, not recorded as results.
"""

import collections
import concurrent.futures
import hashlib
import json
import os
import threading
import time

from a1.teacher import BudgetExhausted, CachedChat, request_key, run_teacher_episode, verify_cache
from a1.verify_traj import verify_trajectory

DONE_STATUSES = ("verified", "rejected")


class ThreadSafeCachedChat(CachedChat):
    """``CachedChat`` usable from many threads.

    Differences from the parent: the cache, counters and the append-only file are protected by a lock; the live-request
    budget counts in-flight requests (so concurrency can never overshoot it); calls are paced globally; and identical
    concurrent requests are single-flight: one thread calls the API, the others wait and replay its cached response.
    (Without this, two questions with the same text sampled at the same k both missed the cache and stored two different
    responses under one key. See docs/B2_EXECUTION_NOTES.md.)
    """

    def __init__(self, chat_fn, cache_path, max_requests=None, min_interval_s=0.0, max_retries=6, sleep=time.sleep):
        super().__init__(chat_fn, cache_path, max_requests, min_interval_s, max_retries, sleep)
        self._lock = threading.Lock()
        self._pace_lock = threading.Lock()
        self._reserved = 0
        self._next_slot = 0.0
        self._inflight = {}                 # key -> Event, set when the owning thread has finished (or failed)

    def _pace(self):
        if self.min_interval_s <= 0:
            return
        with self._pace_lock:
            now = time.time()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.min_interval_s
        if slot > now:
            self._sleep(slot - now)

    def __call__(self, request):
        key = request_key(request)
        while True:
            with self._lock:
                if key in self.cache:
                    self.cache_hits += 1
                    return self.cache[key]
                owner_done = self._inflight.get(key)
                if owner_done is None:
                    if self.max_requests is not None and self._reserved >= self.max_requests:
                        raise BudgetExhausted(f"API request budget of {self.max_requests} reached")
                    self._reserved += 1
                    self._inflight[key] = threading.Event()
                    break
            owner_done.wait()               # then re-check: a cache hit, or this thread takes over if the owner failed
        try:
            return self._request_and_store(key, request)
        finally:
            with self._lock:
                self._inflight.pop(key).set()

    def _request_and_store(self, key, request):
        try:
            self._pace()
            response, attempts = self._call_with_retry(request)
        except BaseException:
            with self._lock:
                self._reserved -= 1
            raise
        meta = dict(response.pop("meta", None) or getattr(self.chat_fn, "endpoint_info", None) or {})
        provenance = {"recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "attempts": attempts,
                      "model_requested": request.get("model"), **meta}
        line = json.dumps({"key": key, "request": request, "response": response, "provenance": provenance}, ensure_ascii=False) + "\n"
        with self._lock:
            self.api_calls += 1
            self.cache[key] = response
            with open(self.cache_path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return response


def read_attempts(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue            # torn last line of a killed run
    return rows


def finished_pairs(rows):
    return {(r["finqa_id"], r["k"]) for r in rows if r.get("status") in DONE_STATUSES}


def attempt_params(base_params, k, seed_base):
    """Per-sample request parameters: the seed makes every (sample index) a distinct, replayable cache key."""
    return {**base_params, "seed": int(seed_base) + int(k)}


def _as_completed_or_stop(futures, stop):
    """``as_completed`` that, on an interrupt (Kaggle/Jupyter "stop"), cancels queued attempts so that re-running the cell
    cannot leave a second pool working on the same attempts."""
    try:
        yield from concurrent.futures.as_completed(futures)
    except BaseException:
        stop.set()
        for future in futures:
            future.cancel()
        raise


def sample_candidates(records_by_id, question_ids, k_values, chat, model, base_params, seed_base, attempts_path,
                      max_turns=8, workers=8, max_wall_s=None, progress=None, abort_after_errors=8):
    """Run every unfinished (question, k) attempt. Returns a summary dict; results are appended to ``attempts_path``.

    Raises the first exception if the first ``abort_after_errors`` finished tasks all failed (e.g. a bad API key), so a
    systematic failure cannot silently burn the session.
    """
    done = finished_pairs(read_attempts(attempts_path))
    tasks = [(qid, k) for k in k_values for qid in question_ids if (qid, k) not in done]
    summary = collections.Counter()
    reasons = collections.Counter()
    stop = threading.Event()
    started = time.time()
    first_error = []

    def one(task):
        qid, k = task
        if stop.is_set():
            return task, "not_attempted", None
        if max_wall_s is not None and time.time() - started > max_wall_s:
            stop.set()
            return task, "not_attempted", None
        params = attempt_params(base_params, k, seed_base)
        try:
            episode = run_teacher_episode(records_by_id[qid], chat, model, params, max_turns)
        except BudgetExhausted:
            stop.set()
            return task, "not_attempted", None
        row = {"finqa_id": qid, "k": k, "seed": params["seed"], "temperature": params.get("temperature"),
               "n_requests": episode["n_requests"]}
        if episode["status"] == "completed":
            verdict = verify_trajectory(records_by_id[qid], episode["messages"])
            row.update(status="verified" if verdict["accepted"] else "rejected", reasons=verdict["reasons"],
                       checks=verdict["checks"], n_tool_calls=verdict["n_calls"])
            if verdict["accepted"]:
                row["messages"] = episode["messages"]
        else:
            row.update(status="rejected", reasons=[episode["reason"]])
        return task, "row", row

    finished = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool, \
            open(attempts_path, "a", encoding="utf-8") as sink:
        futures = [pool.submit(one, t) for t in tasks]
        for future in _as_completed_or_stop(futures, stop):
            try:
                task, kind, row = future.result()
            except Exception as exc:  # noqa: BLE001 - provider/network errors: not recorded as a result (retried next run)
                summary["errors"] += 1
                reasons[f"error:{type(exc).__name__}"] += 1
                first_error.append(exc)
                if summary["errors"] >= abort_after_errors and summary["verified"] + summary["rejected"] == 0:
                    stop.set()
                    for pending in futures:
                        pending.cancel()
                    raise first_error[0]
                continue
            if kind == "not_attempted":
                summary["not_attempted"] += 1
                continue
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            summary[row["status"]] += 1
            for reason in row.get("reasons", []):
                reasons[reason.split(":")[0] if reason.startswith(("ungrounded", "tool_error")) else reason] += 1
            finished += 1
            if progress:
                progress(finished, len(tasks), summary["verified"])
    return {"tasks_total": len(tasks), "already_done": len(done),
            **{key: summary.get(key, 0) for key in ("verified", "rejected", "errors", "not_attempted")},
            "rejection_reasons": dict(reasons.most_common()), "api_calls": getattr(chat, "api_calls", None),
            "cache_hits": getattr(chat, "cache_hits", None),
            "stopped_early": bool(summary.get("not_attempted"))}


def candidate_pool(a1_trajectories, attempts_rows, question_ids, k_total):
    """{question_id: [candidate dicts]} with candidate k=0 = A1's verified trajectory and k>=1 = verified new attempts.

    Also returns a completeness report: which (question, k) attempts have not been finished.
    """
    pool = {qid: [] for qid in question_ids}
    for qid, item in a1_trajectories.items():
        if qid in pool:
            pool[qid].append({"finqa_id": qid, "k": 0, "source": "a1_reused", "messages": item["messages"]})
    done = finished_pairs(attempts_rows)
    for row in attempts_rows:
        if row.get("status") == "verified" and row["finqa_id"] in pool and row["k"] >= 1:
            pool[row["finqa_id"]].append({"finqa_id": row["finqa_id"], "k": row["k"], "source": "b2_new", "messages": row["messages"]})
    for candidates in pool.values():
        candidates.sort(key=lambda c: c["k"])
    missing = [(qid, k) for qid in question_ids for k in range(1, k_total) if (qid, k) not in done]
    return pool, {"missing_attempts": len(missing), "complete": not missing, "missing_sample": missing[:5]}


# ---------------------------------------------------------------- auditing a finished pool
def cache_duplicates(cache_path):
    """Read-only: duplicated request keys in the cache and how many of those groups hold different responses."""
    responses = collections.defaultdict(list)
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue                    # counted as unparseable by verify_cache
                responses[entry.get("key")].append(json.dumps(entry.get("response"), sort_keys=True))
    groups = [r for r in responses.values() if len(r) > 1]
    return {"duplicate_groups": len(groups), "conflicting_duplicate_groups": sum(len(set(r)) > 1 for r in groups)}


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_candidate_pool(rows, pool, records_by_id, question_ids, k_total, cache_path=None, allow_incomplete=False):
    """The gate before selection. Never modifies the cache.

    ``ok`` requires: no CORRUPTION in the request cache (unparseable lines, keys that do not hash their request, malformed
    responses); every (question, k) attempt recorded exactly once (missing ones only if ``allow_incomplete``); and every
    pooled candidate accepted by an independent re-verification. Duplicate cache keys are reported as a WARNING, not a
    failure: selection uses the recorded, re-verified trajectories, never the cache. They do mean that replaying the cache
    may not reproduce those attempts exactly.
    """
    report = {"raw_cache_integrity": None, "conflicting_duplicate_groups": 0}
    problems, warnings = [], []
    if cache_path and os.path.exists(cache_path):
        integrity = verify_cache(cache_path)
        report.update(raw_cache_integrity=integrity, cache_sha256=_file_sha256(cache_path), **cache_duplicates(cache_path))
        problems += [f"cache {name}: {integrity[name]}" for name in ("unparseable_lines", "key_mismatches", "malformed_responses") if integrity[name]]
        if integrity["duplicate_keys"]:
            warnings.append(f"{integrity['duplicate_keys']} duplicate cache keys ({report['conflicting_duplicate_groups']} groups with "
                            "different responses): a cache replay may not reproduce those attempts exactly")
        if len(integrity["endpoints"]) > 1:
            warnings.append(f"mixed teacher endpoints: {integrity['endpoints']}")
    counts = collections.Counter((r["finqa_id"], r["k"]) for r in rows if r.get("status") in DONE_STATUSES)
    expected = {(q, k) for q in question_ids for k in range(1, k_total)}
    missing, unexpected = expected - set(counts), set(counts) - expected
    repeated = [pair for pair, n in counts.items() if n > 1]
    if missing:
        (warnings if allow_incomplete else problems).append(f"{len(missing)} attempts missing")
    if unexpected:
        problems.append(f"{len(unexpected)} unexpected attempts")
    if repeated:
        problems.append(f"{len(repeated)} attempts recorded more than once")
    failures = [[qid, c["k"]] for qid, candidates in pool.items() for c in candidates
                if not verify_trajectory(records_by_id[qid], c["messages"])["accepted"]]
    if failures:
        problems.append(f"{len(failures)} pooled candidates fail re-verification")
    report.update(candidates_reverified=sum(len(c) for c in pool.values()), candidate_failures=failures,
                  recorded_pool_validated=not (missing or unexpected or repeated or failures), problems=problems, warnings=warnings,
                  ok=not problems)
    return report


def describe_api_error(exc, secrets=()):
    """A useful one-line description of a provider error (type, HTTP status, message) with any secret value removed."""
    status = getattr(exc, "status_code", None)
    text = " ".join(str(exc).split())
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return type(exc).__name__ + (f" (HTTP {status})" if status is not None else "") + f": {text[:500]}"
