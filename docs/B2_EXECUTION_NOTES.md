# B2 execution notes: what happened on Kaggle, and what was corrected afterwards

Run: 25-26 December 2026, Kaggle, Tesla T4. The research method was not changed after seeing results: the corrections below affect only future runs, and no measured file was edited.

Evidence labels: **[M]** in a measured file · **[N]** in the saved notebook `notebooks/B2_SMARTAD_KAGGLE_EXECUTED.ipynb` · **[T]** reproduced by a test · **[I]** inference.

## 1. What ran

| Item | Value |
|---|---|
| New teacher attempts | 2,700 of 2,700 finished; 2,453 verified (90.9%) [M] |
| Candidate pool | 2,453 new + 300 reused from A1 = **2,753** verified candidates [M] |
| Questions with more than one candidate | 298 of 300 [M] |
| Selected tool trajectories | 299 [M] |
| Training | seeds 42, 123, 456; 338 steps each; 5,008 s per seed on average [M] |
| Evaluation | A1 and B2, three seeds each, the same 883 dev questions [M] |

## 2. Deviations

### 2.1 Duplicate keys in the teacher cache
9,395 cache entries contain 15 duplicate-key occurrences. In 12 of the groups the stored responses differ [M].

- **Cause.** The cache client checked for a key, released its lock, then called the API. Two threads sending the same request at once both missed the cache and both stored an answer. A test reproduces this on the old code [T]. The likely trigger is two training questions with the same text on the same report page: `MRO/2009/page_32.pdf-2` and `-4` are both among the 500 questions given to the teacher, though the local files do not show whether both were accepted [I]. An interrupted and restarted sampling cell could have the same effect [I].
- **Effect on the results.** Selection used the recorded attempts, not the cache. Every (question, attempt) pair was recorded exactly once, and all 2,753 candidates were re-verified independently with no failure [M, N]. The original cache was kept unchanged.
- **What is lost.** Replaying the cache may not reproduce the affected attempts exactly.

### 2.2 Mixed teacher provenance
All requests asked for `openai/gpt-oss-120b`. 9,296 went to OpenRouter and 99 directly to Groq [M]. OpenRouter used 11 named upstream providers, mainly Crusoe (6,500), BaseTen (1,181) and PrimeIntellect (1,009). The 99 entries marked `unknown` match the 99 direct Groq calls, which carry no provider field; the 87 marked `Groq` were routed by OpenRouter [I]. Providers may serve the model differently, and this was not controlled.

### 2.3 No separate reasoning tokens
The selected tool trajectories hold 23,421 action tokens, 20,718 final tokens and **0 reason tokens** [M]. The teacher called tools without writing any text first, although the prompt asked for a sentence. The pilot shows the same pattern: 0 of 266 tool-call turns contain text. The client stores only the visible message, so any separate reasoning channel was not captured [I]. As a result the reason weight never applied, and weighting shifted loss towards the tool layer as a whole (15.8% to 24.6%).

### 2.4 299 tool trajectories instead of 300
- **Proven from the counts:** one question, in A1's training split, had no candidate that could be scored. 9 of 2,753 candidates were not scorable in total. The selection code skips a candidate only when it exceeds the 3,072-token training window or its score is not finite.
- **Most likely [I]:** all of its candidates were too long. A1's own length filter dropped two tool trajectories from the same split. If this question was one of them, A1 did not train on it either, and the other gained a usable trajectory in B2. That fits B2 training on 1,799 examples against A1's 1,798.
- **Not recoverable here:** the question id and the recorded reason. They are in `work/selection/` of the Kaggle output.

### 2.5 The notebook was edited during the run
The saved copy is a snapshot from 25 December 14:26 UTC, after candidate sampling and before scoring, training or evaluation. Differences from the generated notebook [N]:

1. Free-disk requirement lowered from 25 to 15 GB (20.9 GB was available).
2. A different secret name added for the teacher key.
3. The hidden API error replaced with the full error text.
4. The strict cache check replaced with a corruption check, a completeness check and full re-verification.
5. Two inspection cells added.

**The version that ran training and evaluation is not in the repository.** It must differ from the snapshot: the preflight cell there requires all three weights to occur, yet the measured preflight file has only 1.5 and 2.0 [M, N].

### 2.6 No report or bundle
The Kaggle run left no `B2_FINAL_REPORT.md`, `acceptance_checks.json` or bundle among the downloaded files. In the snapshot, the acceptance cell still required a cache without duplicates, so it would have stopped after writing the results and before writing these files [I]. The report was rebuilt offline from the measured results.

## 3. Corrections for future runs

All are in the generated notebook `notebooks/B2_SMARTAD_COMPLETE.ipynb` and have CPU tests. **None has been run on Kaggle.**

| Problem | Correction | Where |
|---|---|---|
| Concurrent identical requests stored twice | One thread calls the API; the others wait and reuse its answer | `a1/b2_candidates.py` |
| Interrupting the cell left queued attempts running | Queued attempts are cancelled | `a1/b2_candidates.py` |
| Duplicates treated as corruption | `audit_candidate_pool`: corruption, missing or repeated attempts and failed re-verification stop the run; duplicates and mixed endpoints are warnings | `a1/b2_candidates.py`, notebook |
| Preflight failed on an empty segment | Checks only segments that occur, and warns about empty ones | notebook |
| The reason for a dropped question was not reported | The summary names it and counts too-long candidates | `a1/b2_select.py` |
| Disk requirement above what Kaggle offers | 25 to 15 GB | `configs/b2.yaml` |
| API error hidden | Status and message shown, with the key removed | notebook |
| Secret name fixed in code | `TEACHER_KEY_SECRET_NAME` in the configuration cell | notebook |
| Re-running the sampling cell used a stale list of pending attempts | The list is recomputed | notebook |
| A failed check prevented the report and bundle; the bundle never contained the report | Report and bundle are written first, then the notebook fails | notebook |

Selection, loss, training, evaluation and statistics are unchanged.

## 4. Artifacts still to download from Kaggle

Listed by value. Without them the bootstrap intervals and the points marked [I] cannot be checked.

1. `runs/{A1,B2}/seed_*/eval/dev883/{scores,traces}.jsonl`: per-question outcomes; also needed to diagnose non-answers.
2. The notebook version that ran training and evaluation.
3. `work/selection/{selection,nll_scores}.jsonl`.
4. `runs/B2/seed_*/{config,train_result,provenance}.json`, `train_log.jsonl`, `run_log.txt`, `env.json`.
5. `work/candidates/attempts.jsonl` and the teacher cache (keep private; do not commit).
6. The three B2 adapters (keep outside Git).
