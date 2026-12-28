# Distilled Specialist AI — Handoff File (continue from here)

Written 16 December 2026 at the end of a long working session. Give this whole file to a new chat and ask it to continue from Section 18 ("Immediate next step"). Everything needed to continue is here, including the decisions made, the reasons for them, what was verified online, and what is still unverified.

---

## 0. Instructions for the assistant reading this

**Your role.** You are helping Siddhesh (final-year B.Tech, CSE AI & ML, SRM Institute of Science and Technology) build a research project and write a journal paper for *Expert Systems with Applications* (ESWA, Elsevier). He is working with no GPU on his laptop, so heavy compute is free-tier cloud only. He has a deadline pressure: he wanted a pilot of arm A1 finished **today (16 Dec 2026)**.

**How he likes to work.**
- Step by step. He asks for an ordered list (milestones, arms) and then goes "one by one". Do not dump everything at once.
- Plain language. He asked "what is an arm?" and "is B2 an extension of A1?", so define terms simply and check he follows before building on them.
- He wants honesty about novelty and feasibility, not hype. He pushed back on an evaluation-only framing earlier (see Section 2).
- He prefers practical, free options and wants to avoid fragile plans.
- Ask at most one question at the end of a reply.

**Honesty rules (important).**
- Tags used below: **[V]** = checked in this session against a web listing or the paper; **[U]** = from memory or a third-party summary, not confirmed; **[P]** = placeholder or proposal, not decided.
- Do not invent numbers. The abstract and highlights contain result slots that must stay empty until experiments run.
- Prices, rate limits and free-tier quotas change. Re-check them on the provider's own page before relying on them.
- Never claim novelty without the caveats in Section 6.

**Date.** Today is Wednesday 16 December 2026. Web searches should use that date.

---

## 1. Project snapshot

| Item | Value |
|---|---|
| Title (original) | Distilled Specialist AI: Building Lightweight AI Models for Task-Specific Applications |
| Working framing | A framework that turns a large generalist LLM plus a *chosen domain* into a small *specialist* carrying domain knowledge, domain tool use and just enough English |
| Student | Siddhesh, B.Tech major project, SRMIST (guide name and registration number still placeholders on the slides) |
| 0th review | 4 November 2026 (already done; a 16-slide template deck was produced in an earlier chat) |
| Target journal | ESWA (Elsevier), JIF about 7.5, Q1 |
| Base paper | SmartAD (Tang & Zhao, Findings of ACL 2026) |
| Compute | No local GPU; Kaggle/Colab free tiers; teacher through a hosted API |
| Current stage | Milestone M0 (setup) in progress; paper Sections "Abstract" and "Introduction" drafted; experiment design done; data strategy being decided |
| Pilot domain (decided) | FinQA (financial numerical reasoning) [V: chosen by the student] |
| Transfer domain (tentative) | Narrow AI-related coding (DS-1000-style library code), replacing legal Q&A [P] |

---

## 2. Original project statement, goals and the pivot

**Original description (as given).** Develop a lightweight, task-specific AI model using knowledge distillation. A larger, more capable teacher generates responses or predictions used to train a smaller student specialised for a particular task (text classification, question answering, information extraction). Compare the student with the teacher and a conventionally fine-tuned model on accuracy, response quality, inference latency, model size and memory. Investigate performance on unfamiliar or slightly modified inputs. Goal: decide whether a smaller model can keep enough task-specific performance with fewer resources, making AI usable on ordinary computers and constrained devices.

**What the student wanted.** Journal-publishable, a flagship project in its domain, challenging, novel and attractive.

**The pivot (important).** The first framing was mainly an evaluation study (teacher vs student vs fine-tuned). The student rejected it:

> "I'm not a big fan of just making an evaluation framework. I want the final thing to be a framework for making a specialist model distilled from a generalist big model, where it doesn't just make a smaller generalist but rather we choose the domain whose specialist we want made, as well as distilling relevant tool usage and required English understanding."

So the contribution is a **specialist-building framework**. Evaluation is how it is validated, not the product. Consequences:
1. The **domain is a choice**, an input to the recipe.
2. **Tool use is distilled** into the specialist.
3. **English (language) understanding is distilled/retained** as a deliberately sized "language core".

The student later added: first do logit-level (vertical, domain) distillation on a ~3B model, then fine-tune the distilled model with data-level training, and compare (this became the arm design in Section 11).

---

## 3. Glossary (plain language)

- **Teacher / student.** Big model / small model being trained.
- **Distillation, two kinds.**
  - *Logit-level (classic, Hinton 2015):* student matches the teacher's full probability distribution over next tokens (soft targets). Loss: `α·CE(gold, student) + (1−α)·T²·KL(teacher, student)`. Needs the teacher's logits for every training token and a shared tokenizer. Heavy.
  - *Data-level / sequence-level:* teacher generates text (answers, rationales, tool trajectories), the student is fine-tuned on it with ordinary cross-entropy. This is what Orca, Distilling Step-by-Step, phi-1, Kang et al. 2025 and SmartAD do and call distillation. Cheap.
  - In the paper, define the main method as "sequence-level (data-level) distillation, i.e. supervised training on verified teacher outputs" so no reviewer has to guess.
- **Trajectory.** One complete reason → act (tool call) → observe run. **Verified trajectory:** every tool call is executed and only successful runs are kept.
- **Language core.** The general-language data (instruction following, comprehension, paraphrase/typo tolerance) deliberately included in training to protect the English ability the domain and tool tasks depend on. Define it **operationally** (Section 11.3) so it is a measured quantity, not a label.
- **Capability profile.** Written statement of what the specialist must keep (knowledge areas, tools, language needs) and what it may drop.
- **Staged training.** Order: language core → domain knowledge (with rationales) → tool use. Helps limit catastrophic forgetting.
- **Ablation.** Remove one component and measure the drop.
- **LoRA/QLoRA.** Train small low-rank adapter weights instead of the whole model (QLoRA loads the base in 4-bit).
- **Quantization (INT8/4-bit, GGUF).** Store weights in fewer bits to cut memory and speed up CPU inference.
- **ECE, Brier, risk–coverage (AURC).** Calibration and abstention metrics.
- **Arm.** One experimental condition: one version of the model trained one specific way, compared against the other arms. Everything else (base model, training sequences, test set) is held fixed so a difference is attributable to the one thing changed. Each trained arm is run with several seeds.
- **A1, B1, B2, etc.** See Section 11.

---

## 4. Research questions and hypotheses

- **RQ1 (Specialization recipe).** Can a domain-driven recipe reliably turn a generalist teacher into a small specialist?
- **RQ2 (Tool-use learnability).** Can verified teacher tool-use trajectories be learned by a small model together with domain knowledge?
- **RQ3 (Minimum language core).** How much general language competence must a specialist retain to use its knowledge and tools reliably?
- **RQ4 (Payoff).** How does the specialist compare with a small generalist and a conventionally fine-tuned model on accuracy, efficiency, calibration and robustness?

**Hypotheses.**
- **H1.** The specialist retains at least ~X% (placeholder, originally 90%; fix after a pilot) of the teacher's in-domain and tool-use performance at a fraction of the size.
- **H2.** Each layer earns its place: removing the language core, domain knowledge or tool layer measurably hurts.
- **H3.** A compact language core is enough, and the staged recipe beats fine-tuning on domain data alone.

**Standing on 28 December 2026 (development data, 1.5B; details in Sections 23 and 24).** RQ1 partly supported · RQ2 supported · RQ3 partly answered · RQ4 partly answered (accuracy, confidence, typos; laptop efficiency open) · H1 untested · H2 not supported as stated (true for the tool layer only) · H3 staging half not supported, compact-core half mixed. The hypotheses above are kept as originally written.

---

## 5. The framework (five stages)

1. **Scope the domain.** Choose the domain; write the domain specification and capability profile (tasks, users, vocabulary/documents, executable tools, language needs).
2. **Synthesize / acquire teacher data** for three layers: language-core data; domain-knowledge data with teacher answers and rationales (probabilities where available); tool-use trajectories (teacher solves tasks with real tools). *Update from this session: where large public verified teacher corpora exist, acquire and filter them instead of generating everything (Section 13).*
3. **Select and shape.** Filter for relevance/quality; execute every tool call and keep only successful trajectories; choose trajectories the student can learn and weight important tokens (SmartAD's two ideas).
4. **Train in stages** on one base small model: language core → domain knowledge with rationales → tool use.
5. **Compress, verify, deploy.** Quantize (INT8/4-bit), measure latency and memory on an ordinary laptop, calibrate, add abstention.

Key experiment: the **language-core size sweep** (domain and tool performance vs amount of language-core data). A flat curve is also a publishable finding.

---

## 6. Novelty: honest assessment and positioning

**Verdict: moderately novel.** Publishable if executed well; not a breakthrough idea. Realistic target: ESWA is plausible with two domains and solid experiments; do not oversell.

**Already exists (cannot be claimed):** domain/vertical distillation of LLMs (named in the Xu et al. 2024 survey); distilling tool use and agent behaviour into small models (Kang et al. 2025; SmartAD, SOD, AMD, Progress-Aware Distillation in 2026); synthetic teacher data and rationales (Distilling Step-by-Step, Orca, phi-1); catastrophic forgetting and data replay (many papers).

**Plausibly new (to our knowledge):**
1. A **domain-parameterized recipe**: domain in, specialist out.
2. Language, knowledge and verified tool use distilled **together in stages**.
3. A **measured answer to "how much English is enough"** (language-core sweep plus probes).
4. **Layer ablations** plus efficiency, calibration and robustness checks, with code released.

**Reviewer risks.**
- "This is just agent distillation + domain data + ablation." Reply: the contribution is the empirical finding about the language core and layers, not a new loss. We reuse SmartAD's two ideas inside a larger recipe.
- ESWA's guide stresses genuine innovation rather than renaming existing concepts [V]. "Language core" can look like a rename of replay / general-capability retention. Define it operationally (Section 11.3) and relate it to the replay literature.
- Searches were not exhaustive. Before claiming novelty, search Google Scholar and arXiv for "domain-specific agent distillation" and "language competence in specialist distillation".
- Novelty depends on experiments working. If the sweep shows no threshold, the contribution shrinks (but a flat curve is still reportable).

**How to strengthen:** two or more domains; make the language-core sweep the headline; include a SmartAD-style baseline.

**Safe wording for a panel/paper:** "Each ingredient exists. To my knowledge, nobody has combined them into a domain-driven recipe and measured how much language competence a specialist needs. That measurement is my contribution."

**Related work found in this session that must be cited and distinguished [V unless noted]:**
- **Tu et al. (2026), "Training Specialist Models without Reasoning Trajectories for Domain Expert Distillation", arXiv:2609.13770.** Uses the term "specialist distillation"; studies how tuning choices (full fine-tuning, LoRA, layer-selective) shape supervision and the specialization–generalization trade-off. No tool use, no language-core question. Cite in related work (domain adaptation) and distinguish.
- **Progress-Aware Distillation, Cao et al., arXiv:2610.19439** — now confirmed on arXiv (earlier it was marked unverified).
- **Harness-Aware Distillation for Small Language Model Agents, arXiv:2610.02858 (Oct 2026)** — new; skim; authors not extracted.
- **A Comprehensive Survey of Agent Distillation across Models, Artifacts, and Harnesses, arXiv:2609.36630** — new; skim for overlap with gaps G1–G4 before claiming them.
- **SOD, arXiv:2605.07725** — authors not extracted; add before citing.
- **Belcak et al. (2025), "Small Language Models are the Future of Agentic AI", arXiv:2506.02153** — strong motivation citation: agents use a narrow slice of LLM capability; SLMs suffice for many invocations.
- **Replay/forgetting:** Kotha & Liang (2026), arXiv:2603.04964 (replaying general data during fine-tuning can even help target performance); Ding & Wang, arXiv:2506.09428 (forgetting mitigation in SFT); a replay-ratio study, arXiv:2510.11842, found more than about 5–10% replay was not needed for general-knowledge retention in its setup. This is a prior for the sweep: a flat curve is plausible.
- **Kang et al. date:** one 2026 paper cites it as 2026, but it is NeurIPS 2025 (arXiv:2505.17612).

---

## 7. Target journal: ESWA requirements

Checked against ESWA author-guide material in this session [V, but re-check the official Guide for Authors before submission]:
- **Abstract:** under 250 words; purpose and procedure; no references; define abbreviations; must stand alone.
- **Highlights:** 3 to 5 bullets, at most 85 characters each including spaces, submitted as a separate editable file. Avoid acronyms.
- **Keywords:** at most six, American spelling, avoid general or plural terms.
- **Other required items:** APA reference style, CRediT authorship statement, declaration of competing interest, funding statement, generative-AI declaration (if used), data and code availability statement.
- **Scope/emphasis:** applications. Name a concrete application and user early. The guide emphasizes genuine innovation, not renaming existing concepts.
- Graphical abstract is optional but recommended (the five-stage pipeline).

---

## 8. Agreed paper structure (final)

**Front matter:** title, authors, highlights, abstract, keywords, graphical abstract.

**1. Introduction**
- 1.1 Motivation · 1.2 Problem statement and gaps · 1.3 Research questions and hypotheses · 1.4 Contributions · 1.5 Paper organization

**2. Related Work**
- 2.1 Knowledge distillation foundations (Hinton, DistilBERT, TinyBERT)
- 2.2 LLM-era distillation: rationales and synthetic data (Distilling Step-by-Step, Orca, phi-1, MiniLLM, GKD)
- 2.3 Tool-use learning and agent distillation (Toolformer, ToolLLM, ReAct, Kang et al., SmartAD, SOD, AMD, Progress-Aware, Harness-Aware, the survey)
- 2.4 Domain-specific and vertical LLM adaptation (fine-tuning, LoRA, domain distillation incl. Tu et al. 2026; forgetting and replay)
- 2.5 Compression and deployment (quantization, on-device inference)
- 2.6 Research gaps and positioning (comparison table)

**3. Problem Formulation and Preliminaries**
- 3.1 Notation · 3.2 Formal definition of the specialist-building task · 3.3 Capability profile · 3.4 Background (distillation loss, trajectories, SmartAD's selection and weighting) · include the operational definition of the language core and the sequence-level vs logit-level definition here.

**4. Proposed Framework**
- 4.1 Overview (main architecture figure) · 4.2 Stage 1 domain scoping · 4.3 Stage 2 teacher data (4.3.1 language core, 4.3.2 domain knowledge with rationales, 4.3.3 verified tool-use trajectories) · 4.4 Stage 3 selection and shaping · 4.5 Stage 4 staged training · 4.6 Stage 5 compression, calibration, abstention · 4.7 Algorithm and cost analysis

**5. Experimental Setup**
- 5.1 Domains · 5.2 Datasets and tools · 5.3 Teacher and student · 5.4 Compared systems · 5.5 Metrics · 5.6 Implementation details · 5.7 Held-out protocol and leakage control

**6. Results and Analysis**
- 6.1 Main comparison (RQ1, RQ4) · 6.2 Tool-use learnability (RQ2) · 6.3 Language-core size sweep (RQ3, headline) · 6.4 Layer ablations (H2) · 6.5 Staged vs fine-tuning alone (H3) · 6.6 Efficiency · 6.7 Calibration and abstention · 6.8 Robustness · 6.9 Transfer domain · 6.10 Error analysis

**7. Discussion** — 7.1 Answers to RQs/hypotheses · 7.2 Practical implications · 7.3 Limitations and threats to validity · 7.4 Ethical/responsible use

**8. Conclusion and Future Work**

**Back matter:** CRediT, competing interest, funding, generative-AI declaration, data/code availability, acknowledgements, references (APA), appendices.

Decisions: two domains are the realistic bar (Section 6.9 is required, not optional). Make the title/stage naming consistent so reviewers do not read "distillation then fine-tuning" as plain fine-tuning.

---

## 9. Drafted text (abstract, highlights, keywords, introduction)

Status: drafted, not yet locked by the student. Result slots must stay bracketed until experiments run. `[FRAMEWORK]` needs a name; `[domain A]` = finance (FinQA), `[domain B]` = transfer domain.

### 9.1 Abstract (about 240 words once slots are filled; limit 250)

Serving single-domain applications with large language models (LLMs) is costly, cloud-dependent and often unsuitable for sensitive data, while standard distillation yields smaller generalists that retain skills the application never uses. We present [FRAMEWORK], a domain-parameterized framework that turns a general-purpose teacher LLM into a compact specialist. From a domain specification and capability profile, it synthesizes teacher data for three layers: a language core (instruction following and comprehension), domain knowledge with teacher rationales, and tool use in which every call is executed and verified. A single small base model is trained on these layers in stages, then quantized for commodity hardware. A language-core size sweep measures how much general language competence a specialist needs, and layer ablations test whether each layer earns its place. We evaluate on [domain A] and [domain B] against the teacher, a small generalist, a conventionally fine-tuned model and a recent agent-distillation baseline, measuring accuracy, tool-use success, memory, latency, calibration and robustness. [Result 1: share of teacher accuracy and tool-use success retained, at what fraction of size.] [Result 2: the language-core finding.] [Result 3: ablation or deployment finding.] The findings give practitioners an evidence-based recipe for deciding what a specialist must keep from a large model.

*(Note: if public teacher corpora are used for the tool layer, change "synthesizes teacher data" to "assembles teacher data" and adjust accordingly.)*

### 9.2 Keywords
Knowledge distillation; Small language models; Domain specialization; Tool use; Agent distillation; Model compression

### 9.3 Highlights (character counts checked; no acronyms)
1. Domain-driven recipe distills a large language model into a small specialist (76)
2. Language, domain and verified tool-use layers are distilled in three stages (75)
3. A size sweep measures how much general language a specialist needs (66)
4. Layer ablations show which capabilities a specialist cannot do without (70)
5. [Quantized specialist runs on a laptop with X% of teacher accuracy] (fill in)

### 9.4 Introduction (draft)

**1.1 Motivation.** Large language models (LLMs) now support applications in law, finance, customer service and other knowledge-intensive settings. Most of these applications do not need a model that can do everything. They need one domain's knowledge, a few tools such as a search or calculation service, and enough command of language to understand how users phrase requests. Belcak et al. (2025) make the same point for agentic systems: agents typically exercise only a narrow slice of an LLM's abilities, and small language models (SLMs) are sufficiently capable, more suitable to operate and more economical for many such invocations. Serving a very large model for this work brings cost, latency and cloud dependence, and may send sensitive text off the user's device. Compact models that run on ordinary hardware would address each of these, and would put capable domain AI within reach of students, small organizations and low-resource institutions. [Insert one concrete application scenario.]

**1.2 Problem statement and gaps.** Knowledge distillation (Hinton et al., 2015) is the standard route to compact models. Its LLM-era variants transfer reasoning rationales (Hsieh et al., 2023), synthetic explanation traces (Mukherjee et al., 2023) and instruction data, as surveyed by Xu et al. (2024). Most of this work produces a smaller version of the teacher's general competence, so scarce student capacity is spent on skills the target application will never call on.

A parallel line distills tool use. Agent Distillation (Kang et al., 2025) trains small models on a teacher's full reason–act–observe trajectories. Later work improves which trajectories and tokens the student learns (Tang & Zhao, 2026), how teacher experience is transferred (Kim et al., 2026) and how small agents avoid stalling on long tool tasks (Cao et al., 2026). These methods are evaluated on general multi-hop question answering and mathematics with generic tools. A chosen application domain is not an input, and they do not ask what else a specialist needs. Separately, specialist distillation has been studied as a way to understand how domain tuning choices shape the supervision passed to a student (Tu et al., 2026), and the forgetting literature shows that domain training erodes general abilities and that replaying general data can help (Kotha & Liang, 2026). To our knowledge, none of this isolates how much general language competence a tool-using domain specialist must retain to follow instructions, tolerate paraphrase and typos, and use its tools reliably.

Four gaps follow. (G1) The domain is not an input to distillation. (G2) Domain knowledge and verified tool use are not distilled together and evaluated systematically. (G3) The required language competence is unspecified and unmeasured. (G4) Validation rarely combines layer ablations with deployment-grade measures: latency, memory, calibration and robustness.

**1.3 Research questions and hypotheses.** RQ1–RQ4 and H1–H3 as in Section 4. H1 uses "[X]%" until fixed after a pilot.

**1.4 Contributions.** We do not propose a new distillation loss. We reuse student-aware trajectory selection and segment-weighted supervision (Tang & Zhao, 2026) inside a larger recipe. Our contributions are: (1) a domain-parameterized framework that takes a domain specification and capability profile and produces a small specialist, with execution-verified tool use and staged training (language core, then domain knowledge, then tool use); (2) a measured answer to "how much language is enough", through a language-core size sweep with instruction-following and comprehension probes, reported with the full performance curve; (3) layer ablations showing which capability layers matter and how much, on [domain A] and a transfer domain [domain B]; (4) deployment-grade validation against the teacher, a small generalist, a fine-tuned model and an agent-distillation baseline, covering size, memory, latency after quantization, calibration, abstention and robustness, with [code and data released].

**1.5 Organization.** Section 2 reviews related work, Section 3 formalizes the task, Section 4 presents the framework, Section 5 describes the setup, Section 6 reports results, Section 7 discusses implications and limitations, and Section 8 concludes.

---

## 10. Literature list (for references/related work)

**A. Foundations:** Hinton, Vinyals, Dean (2015) arXiv:1503.02531; Sanh et al. (2019) DistilBERT arXiv:1910.01108; Jiao et al. (2020) TinyBERT arXiv:1909.10351; Stanton et al. (2021) *Does Knowledge Distillation Really Work?* arXiv:2106.05945.
**B. LLM-era distillation:** Hsieh et al. (2023) Distilling Step-by-Step arXiv:2305.02301; Gu et al. (2024) MiniLLM arXiv:2306.08543; Agarwal et al. (2024) GKD arXiv:2306.13649; Xu et al. (2024) survey arXiv:2402.13116.
**C. Tool use:** Schick et al. (2023) Toolformer arXiv:2302.04761; Patil et al. (2023) Gorilla arXiv:2305.15334; Qin et al. (2024) ToolLLM arXiv:2307.16789; Yao et al. (2023) ReAct arXiv:2210.03629.
**D. Agent distillation, synthetic data, shift:** Kang et al. (2025) NeurIPS, arXiv:2505.17612; Mukherjee et al. (2023) Orca arXiv:2306.02707; Gunasekar et al. (2023) phi-1 arXiv:2306.11644; Zhang et al. (2023) ShiftKD arXiv:2312.16242.
**Datasets cited:** Zhou et al. (2023) IFEval arXiv:2311.07911; Rajpurkar et al. (2016) SQuAD arXiv:1606.05250; Chen et al. (2021) FinQA arXiv:2109.00122 (EMNLP 2021).
**2025–2026 agent distillation (found by search):** SmartAD (Tang & Zhao, Findings of ACL 2026, pp. 27045–27057, DOI 10.18653/v1/2026.findings-acl.1349); SOD arXiv:2605.07725; Agent Memory Distillation arXiv:2608.07169 (Kim, Kim, Hwang); Agentic Knowledge Distillation for SMS Threat Detection arXiv:2602.10869; Progress-Aware Distillation arXiv:2610.19439 (Cao et al.); Harness-Aware Distillation arXiv:2610.02858; agent distillation survey arXiv:2609.36630; Tu et al. arXiv:2609.13770; Belcak et al. arXiv:2506.02153; Kotha & Liang arXiv:2603.04964; Ding & Wang arXiv:2506.09428; replay-ratio study arXiv:2510.11842.

**SmartAD details (read in full by the earlier chat) [V]:** capacity-unaware existing methods use every correct teacher trajectory and weight tokens equally. Method: (1) student-aware trajectory selection: sample K=10 teacher trajectories per question (temperature 1.0), keep correct ones with successful tool calls, score each with the *untrained student* by average per-token NLL per turn, keep the lowest-NLL one; (2) segment-weighted loss: tokens labelled reason / action (code or tool call) / final answer, loss weights 1 : 1.5 : 2; tool observations not trained on. Setup: teacher Qwen2.5-32B-Instruct; students Qwen2.5-1.5B/3B-Instruct; LoRA, 2 epochs, lr 2e-4; data 1,000 HotpotQA + 2,000 MATH; tools Wikipedia retrieval + code interpreter; metric Pass@1. Results (avg Pass@1): 1.5B 28.42 vs Agent Distillation 24.19 (+4.23); 3B 34.00 vs 30.92 (+3.08). Not best on every benchmark (3B Math500 55.0 vs 57.0). Limitations: offline preprocessing cost; only training-time data studied. Gaps we address: generic benchmarks, no chosen domain, tool layer only, no language-competence check, fixed tools, no latency/memory/calibration/robustness, ablates only its own two parts, one setting.

---

## 11. Experimental design

### 11.1 Principles
- All arms use the **same training sequences** (same prompts and teacher outputs) and the **same test set**; only the thing being tested changes.
- A **compute-matched control** (A6) is needed because sequential arms get twice the training.
- **At least 3 seeds** per trained arm; report variance.
- Keep the **official FinQA test set sealed**; the teacher/data pipeline never sees it.
- The specialist and small baselines use the **same base model**.
- Systems compared: teacher (upper bound), small generalist (floor), small model fine-tuned on human domain data (conventional baseline), the specialist, ablations, quantized specialist, and a SmartAD-style baseline.

### 11.2 Arms (ordered lightest to heaviest compute; T = one standard 3B training pass with cross-entropy; estimates, not measured)

| Order | Arm | What it is | Cost |
|---|---|---|---|
| 1 | A0 | Base 3B, no training | Eval only |
| 2 | T0 (Teacher) | Upper bound | Eval only (large model) |
| 3 | B1 | Human-data fine-tune: only human-labeled domain data (for FinQA: gold reasoning programs converted to `calculate(...)` calls), cross-entropy | ≤ 1T |
| 4 | A1 | **Data-level distillation (main recipe):** cross-entropy on verified teacher text (rationales, executed tool trajectories) | 1T |
| 5 | B2 | SmartAD-style baseline: A1 plus student-aware selection (lowest-NLL of K candidates) plus segment-weighted loss (1 : 1.5 : 2). Same questions and same number of examples as A1; needs K>1 teacher samples (K=2–4 instead of SmartAD's 10, report the deviation) and a scoring pass with the untrained student | ~1.3T |
| 6 | A2 | Logit-level only: KL to teacher's stored top-k token distribution on the same sequences, assistant tokens only | ~1.2T + teacher logit precompute |
| 7 | A3 | Joint single stage: α·CE + (1−α)·T²·KL | ~1.2T + precompute |
| 8 | A6 | A1 with 2× steps (compute-matched control) | 2T |
| 9 | A4 | A2 checkpoint then A1 (the student's proposed ordering) | ~2.3T (≈1T if A2 reused) |
| 10 | A5 | A1 checkpoint then A2 (optional order test) | ~1.2T if A1 reused |

Framework ablations (on the "best arm" F): X1 minus domain-knowledge layer; X2 minus tool layer; X3 minus student-aware selection; X4 unverified trajectories; X5 mixed instead of staged training. Language-core sweep L0–L4 (N = 0, 250, 1,000, 5,000, 20,000; provisional) and composition C1–C3 (instruction-following only, comprehension only, paraphrase/typo only, at size N*). Deployment Q1 (8-bit GGUF), Q2 (4-bit GGUF). Transfer D2 (second domain).

**Missing row to add to the spreadsheet: F = full framework (best arm).** It is A1's data plus language core, selection and staged training; Q1/Q2 derive from it; it is the row compared with the teacher for the retention claim. The ablations and sweep depend on it. The assistant offered to add it; the student has not answered yet.

**Relationships:** B1 is a *separate competing baseline*, not an extension of A1 (same student, trainer, loss, tools, eval; data from humans instead of the teacher). To make it fair, report a size-matched B1 (same number of questions as A1) and a full-size B1, and use the same tool-call format/prompt. B2 *is* A1 plus two additions. A4/A5 and F are real extensions of A1.

**Execution gates:** (1) after A0, B1, A1: does A1 beat B1 in-domain beyond seed noise? If not, fix data/verification before the logit arms. (2) After A2, A3: if logit supervision adds nothing beyond A1, skip A4/A5 and report that.

**Logit-level practicalities.** Teacher and student must share a tokenizer. Precompute teacher top-k (k≈20–50) log-probs once and store them; apply KL only to assistant tokens and exclude tool observations. Forward-KL on fixed teacher text has known weaknesses for generation (MiniLLM/GKD moved to on-policy); on-policy is future work. A 7B same-family teacher fits quantized on a free T4 but a 7B→3B gap is small. **Idea:** a public dataset exists that ships teacher logprobs (Superior-Reasoning-SFT, gpt-oss-120b; math/code/science CoT, no tools [U: only seen via a third-party README copy; locate the original and check its license]); it could make the logit arms cheap for that domain only.

### 11.3 How to measure "how much English is needed"
The base model already knows English, so the question is: how much general-language training must accompany specialization to keep the language competence the domain and tool tasks depend on?

**Operational definition.** N* is the smallest language-core size at which the specialist keeps at least (1 − ε) of its best domain accuracy and tool-use success, *and* (1 − ε) of the base model's score on language probes. Fix ε in advance (e.g. 0.05).

**Three measurements.**
1. **Dose–response sweep (main).** Fixed domain and tool data; vary language-core size N; record language probes, domain accuracy, tool-use success; ≥3 seeds; fit a saturating curve (ceiling − a·N^(−b)); report N at 95% of ceiling with bootstrap CIs. Run two variants to avoid a confound: token-matched (the core displaces other data) and additive (core added on top).
2. **Dependence test.** Compare each specialist on canonical questions vs paraphrased/typo-laden/informal/jargon-swapped versions; the gap should be larger for smaller cores if language truly matters; also check whether probe scores predict domain/tool performance across runs, controlling for training amount.
3. **Task-side language demand.** Add increasing perturbation to the domain test set and plot accuracy vs noise for the base model and specialists.

**Probes (non-circular):** IFEval (instruction following), SQuAD-style (reading comprehension), a domain-agnostic robustness set (paraphrase/typos built the same way across domains), tool-call format adherence. Check contamination.

**Composition factorial:** instruction-following only / comprehension only / paraphrase-typo only / all three.

**Risks:** LoRA keeps the base frozen so forgetting may be small and the curve flat (valid result, but include contrast conditions: no-core run, higher LoRA rank or more epochs, a smaller 0.5B student); the threshold is conditional on this setup (phrase it as "a sufficiency threshold under this recipe" and test on the second domain and another student size); probe saturation (check base scores first); mixture order (fix staged vs mixed for the main sweep and ablate the other).

### 11.4 Evaluation metrics
Domain accuracy (F1/exact match/task-specific); tool-use success (correct tool, arguments, order, executed against real tools); tool-call validity; language probes (IFEval, SQuAD); accuracy on perturbed inputs and robustness drop; calibration (ECE, Brier); risk–coverage (AURC); model size (GB); peak memory (GB); latency on the laptop CPU (tokens/s, time to first token); seeds completed. The CPU-only laptop is the deployment target, so quantized latency/memory measured on it is the headline efficiency number.

---

## 12. The experiment spreadsheet (already built)

A Claude Sheets artifact was created: https://claude.ai/artifact/SK7Ae3ABVvJ5kC3dghbxn4 (title "Distilled Specialist AI: Experiment Arms Tracker"). If the new chat cannot open it, recreate it from this section. It has two sheets.

**Sheet "Experiments"** (26 rows). Columns A–G: ID, Condition, Group, What we're testing, Setup, Relative cost (T = one 3B training pass), Linked RQ/hypothesis. Columns H–V (empty, to be filled with results): Domain accuracy (F1/exact match), Tool-use success, Tool-call validity, Instruction following (IFEval), Reading comprehension (SQuAD), Accuracy on perturbed inputs, Robustness drop (clean − perturbed), ECE, Brier score, Risk–coverage (AURC), Model size (GB), Peak memory (GB), Latency on laptop (tokens/s), Seeds completed, Notes.

Rows in order (ID: condition — group): A0 Base 3B, no training — Floor · T0 Teacher LLM — Upper bound · B1 Human-data fine-tune — Conventional baseline · A1 Data-level distillation (main recipe) — Core method · B2 SmartAD-style baseline — External baseline · A2 Logit-level only — Loss-type test · A3 Joint CE + KL single stage — Loss-type test · A6 A1 with 2× steps — Compute control · A4 Logit stage then data-level stage — Sequential · A5 Data-level stage then logit stage (optional) — Sequential · X1 Minus domain-knowledge layer · X2 Minus tool-use layer · X3 Minus student-aware selection · X4 Unverified trajectories · X5 Mixed instead of staged training · L0–L4 Language core N = 0 / 250 / 1,000 / 5,000 / 20,000 — Language-core sweep · C1 Core: instruction following only · C2 Core: comprehension only · C3 Core: paraphrase and typo variants only — Core composition · Q1 Quantized specialist, 8-bit · Q2 Quantized specialist, 4-bit — Deployment · D2 Transfer domain — Generalization.

**Sheet "Metric key"** defines each metric (what it measures, how measured, applies to). Definitions are in Section 11.4.

**To do:** add row F (full framework, best arm). Sizes in L0–L4, the "best arm" and the teacher/student sizes are provisional.

---

## 13. Domain decision and dataset findings

### 13.1 Why FinQA was chosen as the pilot [V]
- FinQA: 8,281 expert-annotated question–answer pairs over financial reports (about 2.8k reports) with annotated numerical reasoning programs; a HF copy is listed CC-BY-4.0 (ibm-research/finqa and ibm/finqa); official train/dev/test splits exist (confirm exact counts when downloading).
- Tool use genuinely matters (lookup + arithmetic); answers verifiable as numbers; plenty of data; credible ESWA application.
- Cautions: answer normalization (percent vs decimal, rounding) and some label noise, so the verifier needs a tolerance and a spot check; FinQA is from 2021 and may be in base-model training data (contamination check; same issue for any public benchmark).
- Planned tools: `search_report(query)` (keyword/BM25 search over the question's own financial report) and `calculate(expression)` (safe arithmetic evaluator). The report is **not** placed in the student's prompt, otherwise the tool is pointless. Verification rule: every tool call executes without error and the final numeric answer matches gold within tolerance.

### 13.2 Alternatives considered and why they ranked lower
- **Legal Q&A** (Bar Exam QA: 1,195 examples, CC-BY-SA-4.0, passage corpus 856,835; Housing Statute QA: 6,853 yes/no with gold statutes): the benchmark authors found retrieval gains in downstream accuracy often modest, so the tool layer and its ablation could show nothing; multiple-choice guess rate 25%/50%; heavy corpus to index. Candidate transfer domain originally, later replaced by coding.
- **Narrow AI-related coding** (DS-1000: 1,000 problems across 7 libraries, e.g. 115 scikit-learn, 68 PyTorch, 45 TensorFlow, more than half modified against memorization; ML-Bench: MIT, 9,641 examples, 169 tasks, 18 repos, repository-level): DS-1000 is a benchmark (no training pool), so training tasks would be teacher-synthesized with a circularity risk (teacher writes task and test); base Qwen models are heavily code-trained so headroom may be small; small code models already exist (e.g. Qwen2.5-Coder series [U]), so a code-specialist baseline would be needed; sandbox needed. Judged a good **transfer domain** (different tools and answer type from finance) after A1 works.
- **Text-to-SQL** (tool = SQL executor, verify by result equality): attractive for verification; dataset availability/licences not checked [U].
- **Software engineering** (many trajectories exist) rejected: very long trajectories and heavy sandboxes.

### 13.3 The student's concern: generating 1,000+ teacher responses ourselves is infeasible
Under free limits this is mostly true (Section 14). The student asked to search for existing datasets. Findings [V from dataset pages unless noted]:

| Dataset | What it contains | Notes |
|---|---|---|
| **UltraData-SFT-Agent-2609** (openbmb, Sept 2026) | 483,661 agent trajectories: General-Agent 311,006; Tool-Use 82,760 (function calling, virtual tools, databases, financial workflows, multi-turn); Code-Agent 69,895; Search-Agent 20,000. Outcome verification by program tests, sandbox execution, numerical checks, evidence checks, file checks or model review. Fields: uuid, messages, tools, source, domain (domain ∈ General_Agent-Claw_Agent, General_Agent-Office_Agent, Search_Agent-en, Search_Agent-zh, Search_Agent-plan, Tool_Use, Code_Agent). Configs: Code-Agent, Search-Agent, General-Agent, Tool-Use. | Apache-2.0 but aggregates upstream data (upstream terms still apply); forbids unauthorized unchanged redistribution; **static only: no environments, tool implementations or tests, cannot replay or re-verify locally**; tools are often virtual APIs; trajectories run up to 588 messages; mixed teachers; about 54 GB total (stream, don't download everything); includes turn-level mask metadata; decontamination only against benchmarks known at construction. |
| Fino1 Reasoning Paths (FinQA), TheFinAI | FinQA questions with GPT-4o chain-of-thought; listed CC-BY-4.0; 1K–10K rows | No tool calls; **gated (request access)**; GPT-4o outputs may carry provider terms; **must remove any question present in the official FinQA test split** |
| FinCoT (TheFinAI) | GPT-4o generated, iteratively verified reasoning paths for seven financial QA datasets | CC-BY-NC-SA-4.0 (non-commercial, share-alike) |
| Agentar-DeepFinance-100K | Large financial CoT dataset distilled from reasoning models | CoT only, not FinQA-specific |
| FinTrace | 800 expert-annotated financial tool-calling trajectories; a training set of 8,196 trajectories is described in the paper | Public listing seen showed a test split only; financial-API tools, not FinQA |
| SWE trajectories (SWE-Hero, Open-SWE-Traces, Orchard 107,185, OpenThoughts-Agent 100K) | Execution-verified coding-agent trajectories | Too long/heavy for a free T4 |
| Superior-Reasoning-SFT (gpt-oss-120b) [U] | 435K math/code/science long-CoT samples, plus a companion teacher-logprobs dataset | Only seen via a third-party README copy; no tools; relevant to the logit arms |

**FinQA's own gold programs** can be converted instantly into `calculate(...)` trajectories (human-written, executes to gold by construction). That is **B1 data (human), not A1 data (teacher).**

### 13.4 Recommended route (Route A) — keep FinQA, assemble layers from public data
- **Tool layer:** short trajectories from the UltraData Tool-Use subset (filter by length, e.g. ≤2,048–4,096 tokens [P]); the student learns to call whatever tools are shown in its prompt.
- **Domain layer:** Fino1 FinQA reasoning paths (after test-set de-duplication).
- **Language core:** a public instruction dataset (to be chosen), sized by the sweep.
- **Evaluation:** official FinQA test questions with our *real, executable* tools; we execute and verify at evaluation time.
- **Bridge weakness:** tool-calling is learned from generic data while FinQA reasoning is learned from tool-free CoT, so the student might do arithmetic in its head instead of calling `calculate`. Mitigation: a small FinQA-specific top-up (about 100–200 trajectories from gold programs or the teacher); the layer ablations can measure it.
- **Paper consequences:** stage 2 becomes "teacher data acquisition: reuse public verified teacher corpora where they exist, synthesize where not"; one teacher across arms becomes one public corpus across arms; the data cannot be redistributed, so release filtering scripts and sample IDs; state clearly that verification relies on the corpus builders' checks. A possible reframing is "domain-driven selection from large public teacher corpora" (assess whether it strengthens or dilutes novelty).

### 13.5 Census of UltraData Tool-Use (run by the student on Kaggle, first 20,000 rows streamed)
Output: `20000 {'calculator': 16382, 'database': 374} short: 5786`.
- No finance-keyword hits in that sample (does not prove absence; the card mentions financial workflows).
- Database-like: 374 (~1.9%); if it held across all 82,760 rows that would be about 1,500, but the sample is file-order, not random.
- Short (≤12 messages): 5,786 (~29%) — a healthy pool for a small student.
- The "calculator" count (82%) is unreliable: the keywords ("compute", "math") were too broad.
- Harmless warning: add `HF_TOKEN` to avoid unauthenticated Hub requests.

---

## 14. Compute, access and tooling plan

### 14.1 Tiers
| Tier | Where | What runs there |
|---|---|---|
| 0 | Student's laptop (CPU) | Pipeline code, tool servers, verifiers, data filtering, tiny-model smoke tests, final latency/memory benchmarks (the laptop is the "ordinary computer" deployment target) |
| 1 | Free notebooks (Kaggle main, Colab backup) | LoRA training, evaluation sweeps |
| 2 | Paid burst (optional) | Teacher generation / anything too big for free tiers |

Free-tier facts [U: third-party sources; check your own Kaggle settings page]: Kaggle about 30 GPU-hours/week, ~12-hour sessions, ~20 GB saved storage; Colab free tier gives no guaranteed hardware or limits. Kaggle notes: turn on Internet and GPU in notebook settings; keys go in Add-ons → Secrets (never in code); only `/kaggle/working` persists after a run (save outputs as a private Kaggle Dataset or push adapters to the HF Hub); a T4 has no bf16, so train in fp16; use "Save & Run All" for long runs; phone verification is required to enable GPU/internet [U]. Colab: mount Drive, checkpoint often.

### 14.2 Models
- **Student:** Qwen2.5-3B-Instruct (0.5B for CPU smoke tests / dry runs, 1.5B for first real runs). Downloaded from Hugging Face inside the notebook (HF token needed only for download/upload). **[U] license of the 3B model may be a Qwen research license rather than Apache-2.0; read the model card before committing.**
- **Teacher:** Qwen3-32B through a hosted OpenAI-compatible API, non-thinking mode, never downloaded. SmartAD used Qwen2.5-32B-Instruct, but one provider tracker listed **no hosted providers for Qwen2.5-32B-Instruct** in Dec 2026, while Qwen3-32B is widely hosted (about six providers, cheapest ~$0.064/M input and $0.224/M output on DeepInfra; AWS Bedrock $0.15/$0.60) [V, third-party trackers dated Oct–Dec 2026]. B2 is therefore a reimplementation of SmartAD's method on our teacher (state this in the paper; numbers will not match SmartAD's).
- **Tokenizer caveat [U]:** the logit arms need a shared tokenizer. Not verified that Qwen3-32B and Qwen2.5-3B share one. Decide before A2: verify compatibility, or switch the student to a Qwen3 model (a Qwen3 student guarantees family compatibility but adds chat-template/thinking-tag complexity).
- **Deployment:** merge the LoRA adapter, convert to GGUF Q4/Q8, run with llama.cpp on the laptop.

### 14.3 Teacher access: Groq (student's choice)
- Free tier needs no credit card. OpenAI-compatible base URL `https://api.groq.com/openai/v1`.
- Qwen3-32B id was `qwen/qwen3-32b` (confirm in the Groq console Models page; listings were compiled at various dates). Free limits listed for it: **1,000 requests/day and 6,000 tokens/minute**; Llama 3.3 70B: 1,000 requests/day, 12,000 tokens/minute [V from third-party lists; check the console, Settings → Limits]. Fallback model: `llama-3.3-70b-versatile` (different tokenizer family; fine for A1 since the teacher only produces text).
- Paid Groq price for Qwen3 32B listed at $0.29/M input and $0.59/M output (April 2026 third-party article). The same article claims adding a card with zero minimum spend unlocks up to 10× free limits and a 25% discount [U: verify in the console].
- Thinking mode: Qwen3 can emit hidden thinking. Groq may allow `reasoning_effort: "none"` via `extra_body` [U: parameter name unverified]; fallback `/no_think` in the prompt, or strip `<think>...</think>`.
- Teacher-call rules: cache every request/response to JSONL immediately (restartable, no double pay, publishable); record model id, provider, date and sampling settings; handle HTTP 429 with retry/backoff; keys in Kaggle Secrets only.
- Free-tier arithmetic: full original plan (2,000 questions × K=4, multi-turn, ~32,000 calls, ~88M tokens) is impractical (about a month at 1,000 requests/day; ~10 days of tokens at 6,000 TPM). My rough cost estimate on paid pricing was $10–30 (unmeasured; measure on a 50-question run first).

### 14.4 Planned notebook layout
| Notebook | Runs on | Job |
|---|---|---|
| `01_data_tools` | CPU | Build tools, question splits, verifier |
| `02_teacher_gen` (or public-data assembly) | CPU + API | Sample/filter trajectories → `a1_train.jsonl` |
| `03_train_a1` | GPU | LoRA training, save adapter |
| `04_eval` | GPU (or CPU for small tests) | Test-set evaluation, write metrics |

Repo layout: `domain/`, `tools/`, `teacher_gen/`, `verify/`, `select/`, `train/`, `eval/`, `deploy/`, `configs/`. Training settings (SmartAD-like): LoRA rank 16–64 on all linear layers, lr 2e-4, 2 epochs, fp16, gradient checkpointing, small per-device batch with gradient accumulation; try 4-bit (QLoRA) if the 3B does not fit; memory/time unmeasured, so debug on 1.5B first. Loss only on tokens the model should produce (reasoning, tool calls, final answer); mask system/user/tool-output tokens (SmartAD does the same).

---

## 15. Milestones

| # | Milestone | Deliverable | Gate |
|---|---|---|---|
| **M0** | Lock domain and setup | Domain, models, accounts, keys | Domain has executable tools and checkable answers |
| M1 | Tools and data | Working tools, question set with gold answers, locked train/dev/test split | Tools deterministic; test set sealed |
| M2 | Eval harness | Script that runs any model through the tool loop and scores it | Runs end to end on a handful of questions |
| M3 | A0 baseline | Untrained model scored on dev and test | Scores recorded; harness trusted |
| M4 | Teacher data | Trajectories (generated or assembled from public corpora), cached | Teacher's own dev score sensible (T0 row) |
| M5 | Verifier and filter | `a1_train.jsonl` plus pass-rate report | Enough verified examples |
| M6 | Training dry run | Full train-and-eval loop on the 0.5B student with ~50 examples | Pipeline runs without manual fixes; loss decreases |
| M7 | B1 baseline | Student fine-tuned on human-labeled data only | Scores recorded |
| M8 | A1 on 1.5B | First trained specialist | Beats A0 clearly; plausible against B1 |
| M9 | A1 on 3B with seeds | Final A1 row, ≥3 seeds | **Go/no-go:** A1 beats B1 in-domain beyond seed noise |

If M9 passes → logit-level arms (A2 onward). If not → fix data/recipe first.

**Status:** M0 in progress. Whether the student has created the GitHub, Hugging Face, Groq and Kaggle accounts is **unknown** (not reported). The student ran the dataset census (Section 13.5) but has **not** reported the results of the three M0 connection-test cells.

### 15.1 M0 steps (updated for Groq)
1. **GitHub:** private repo (e.g. `distilled-specialist`), `.gitignore` with `.env`, `*.key`, `data/raw/`, `outputs/`; empty folders with `.gitkeep`.
2. **Hugging Face:** account, write token, two private repos: dataset `finqa-a1-data`, model `a1-adapters`.
3. **Groq:** account at console.groq.com, create an API key (no payment needed for now).
4. **Kaggle:** verify account (phone), note GPU quota; notebook `00_setup_check` with Internet on and GPU T4; Secrets `HF_TOKEN`, `TEACHER_API_KEY`, `TEACHER_BASE_URL` (= `https://api.groq.com/openai/v1`).
5. **Connection test** (three cells; code in Appendix A). Checks: Cell 1 prints a GPU name; Cell 2 prints a sensible answer from the 0.5B student; Cell 3 prints `391` with no long reasoning text.
6. **Commit `configs/m0.yaml`:**
```yaml
domain: finqa
transfer_domain: ai_coding   # decide later
student: Qwen/Qwen2.5-3B-Instruct   # 0.5B dry run, 1.5B first real runs
teacher: qwen/qwen3-32b   # verify id in the Groq console
teacher_provider: groq
teacher_mode: non_thinking
tools: [search_report, calculate]
verification: tool_calls_execute_and_answer_matches_gold_within_tolerance
splits: official_finqa_train_dev_test
test_set_sealed: true
min_verified_trajectories: 2000   # placeholder; revisit after seeing pass rates
```
M0 is done when the three cells pass and the config is committed.

---

## 16. "A1 done today" plan (free, one day)

The full A1 (about 2,000 verified trajectories, 3B student, several seeds) is not possible free in a day. A **pilot A1** is.

| Item | Pilot version |
|---|---|
| Student | Qwen2.5-1.5B-Instruct (faster on a free T4 than the 3B) |
| Training data | 150–400 verified trajectories (K = 1–2) |
| Evaluation | 100–150 **dev** questions (keep the official test set sealed for real runs) |
| Seeds | 1 |
| Baselines | A0 through the same harness; B1 from gold programs |

Expected outcome: shows the pipeline works and A1 beats A0 on tool format and answer rate; not paper-quality accuracy. Present as a pilot, rerun at full scale.

**Cheaper teacher design (one call per question).** Give the teacher the question *and* the full report; ask for the complete solution (rationale, the `search_report`/`calculate` calls it would make, and the answer). Execute those calls ourselves with the real tools; keep the trajectory only if every call runs, the retrieved passages actually contain the numbers used, and the final answer matches gold. The student sees only the question, so it must learn to search. At ~1,000 requests/day on Groq free that is ~1,000 questions/day and roughly half passing, a few hundred verified trajectories. **This is a method variant and must be disclosed** (teacher uses privileged context; verified after execution; interleaved observation-reacting trajectories are a planned full-scale variant). Not yet confirmed by the student.

**If public data replaces teacher generation (Route A, Section 13.4),** the teacher-call bottleneck largely disappears, and A1 for today could be assembled from the UltraData Tool-Use short slice plus Fino1, evaluated on FinQA with real tools. The student asked for this after realizing generation is the bottleneck; the census is the first step.

**Rough schedule (about 10–11 hours):** hour 0–1 M0; hours 1–3 tools, verifier, prompts, test on ~20 questions; hour 3 start data generation/assembly in the background; hours 3–9 build training/eval notebooks and run A0; hours 9–11 filter, LoRA-train 1.5B (my guess 15–30 min on a T4 for a few hundred examples, unmeasured), evaluate A1 vs A0. Any bug early pushes the finish to tomorrow. B2 is skipped today (needs K>1 samples).

---

## 17. Open decisions and things still to verify

**Decisions pending (the student has not answered):**
1. Add row F to the spreadsheet? (offered)
2. Accept the one-call teacher synthesis design? (offered)
3. After the census: keep FinQA with public-data layers (Route A), or reconsider the domain (e.g. a database/text-to-SQL domain if the data supports it)?
4. Framework name; pilot-domain application scenario sentence for the introduction; guide name and registration number (slides placeholders); venue plan (ESWA targeted).
5. Whether to include the logit-level arms (A2–A5) in the first version or keep the first version purely data-level (last asked; unanswered). Recommendation was: data-level main recipe, logit-level as an ablation on the domain-knowledge layer.
6. Whether the student has a budget for a short rented-GPU session (teacher logit precompute) or a Groq card.

**Unverified items to check:** Qwen2.5-3B license; whether Qwen3-32B and Qwen2.5 share a tokenizer; Groq `reasoning_effort` parameter and the exact Groq limits/pricing/card benefits; Qwen3-32B still on Groq; Kaggle quota and phone-verification requirement; official FinQA split counts and any overlap of Fino1/FinCoT with the FinQA test set; OpenAI terms for GPT-4o-generated CoT data; Superior-Reasoning-SFT original dataset and license; text-to-SQL dataset availability/licences; whether UltraData Tool-Use has finance-like trajectories; authors of SOD and Harness-Aware Distillation; novelty searches on Google Scholar/arXiv.

---

## 18. Immediate next step (exact point to continue from)

The student just pasted the first census result (Section 13.5). The assistant had proposed a **second, more informative census** and the student has not run it yet. Ask them to run this on a CPU Kaggle notebook (streams, no big download), paste the output, then decide using the logic below.

```python
from datasets import load_dataset
from collections import Counter
import json
ds = load_dataset("openbmb/UltraData-SFT-Agent-2609", "Tool-Use", split="train", streaming=True)
names, fin, db_examples = Counter(), 0, []
for i, ex in enumerate(ds):
    tn = [t["function"]["name"] for t in ex["tools"]]
    names.update(tn)
    first_user = str(next((m["content"] for m in ex["messages"] if m["role"] == "user"), ""))
    low = (first_user + " " + " ".join(tn)).lower()
    if any(k in low for k in ["stock", "revenue", "financial", "balance sheet", "earnings", "profit"]):
        fin += 1
    if any(k in " ".join(tn).lower() for k in ["sql", "database"]) and len(db_examples) < 3:
        db_examples.append({"tools": tn[:6], "user": first_user[:300], "n_msgs": len(ex["messages"])})
    if i >= 20000:
        break
print("finance-like:", fin)
print(names.most_common(30))
print(json.dumps(db_examples, indent=1))
```

**Decision logic after the output:**
- Finance-like hits above about 1,000 (short ones counted): keep FinQA with public-data layers (Route A).
- Few finance hits but real SQL-style database trajectories: database / text-to-SQL becomes a serious alternative domain (we could execute SQL against Spider or BIRD for evaluation; dataset availability and licences still to verify). That would be a domain *switch*, so show the trade-off first.
- Neither: the tool layer is generic by necessity; keep FinQA and add a small FinQA-specific top-up set to bridge the gap.

In parallel, remind the student to finish M0 (accounts, connection test) and report what each of the three cells printed. After the decision, start M1: FinQA tools (`search_report`, `calculate`), the train/dev/test split, and the verifier; also convert FinQA gold programs into B1 data (no API needed). Then update Section 5 (stage 2 wording), the spreadsheet (add row F; note public-data provenance), and the paper drafts (abstract "synthesizes" → "assembles"; contributions) once the data route is fixed.

---

## Appendix A — M0 connection-test cells (Kaggle)

```python
# Cell 1: secrets and GPU
from kaggle_secrets import UserSecretsClient
import torch
s = UserSecretsClient()
HF_TOKEN = s.get_secret("HF_TOKEN")
KEY = s.get_secret("TEACHER_API_KEY")
URL = s.get_secret("TEACHER_BASE_URL")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
```

```python
# Cell 2: student downloads and generates (tiny model, connectivity test only)
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name, token=HF_TOKEN)
m = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto", token=HF_TOKEN)
x = tok.apply_chat_template([{"role":"user","content":"2+2?"}], add_generation_prompt=True, return_tensors="pt").to(m.device)
print(tok.decode(m.generate(x, max_new_tokens=20)[0][x.shape[1]:]))
```

```python
# Cell 3: teacher responds (Groq). Check parameter names against Groq's docs.
from openai import OpenAI
c = OpenAI(base_url=URL, api_key=KEY)
r = c.chat.completions.create(
    model="qwen/qwen3-32b",
    messages=[{"role":"user","content":"What is 17*23? Answer with the number only."}],
    extra_body={"reasoning_effort": "none"})
print(r.choices[0].message.content)   # expect 391, no long reasoning text
```

## Appendix B — Label masking skeleton for LoRA training

```python
# Each example: list of (text, train) segments, e.g.
# [(system_and_user, False), (reasoning+tool_call, True), (tool_output, False), (final_answer, True)]
def encode(segments, tok, max_len=2048):
    ids, labels = [], []
    for text, train in segments:
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if train else [-100] * len(t)
    return {"input_ids": ids[:max_len], "labels": labels[:max_len]}
```
Then `peft` LoRA config + standard `Trainer`; pin library versions (transformers, peft, trl, datasets) in a requirements file.

## Appendix C — Student and teacher access patterns

```python
# Student (Hugging Face download in the notebook)
from transformers import AutoModelForCausalLM, AutoTokenizer
name = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")

# Teacher (hosted API, never downloaded)
from openai import OpenAI
client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=KEY)
resp = client.chat.completions.create(model="qwen/qwen3-32b",
    messages=[{"role": "user", "content": prompt}], temperature=1.0)
```

---

## Appendix D — Other context from the student's original project file (summary)

- **Problem/need:** task-specific AI is often served by very large, costly, slow, cloud-tied models that may send sensitive text off-device; compression usually gives a smaller generalist. Need: cost and speed, privacy (on-device), access (students, small organisations, low-resource institutions, offline), fit (one domain's knowledge, a few tools, enough language).
- **Datasets in the original plan:** ToolBench (Qin et al., ICLR 2024, 16,000+ RapidAPI APIs; tool-trajectory format reference), IFEval (Zhou et al., 2023, ~500 prompts, 25 verifiable instruction types; language-core probe), SQuAD (Rajpurkar et al., 2016, 100,000+ questions; reading probe), pilot-domain corpus plus teacher-generated data. Domain selection criteria: executable tools, available data, teacher competence, automatic verification of answers.
- **16-week plan:** Weeks 1–2 literature, domain/tools/capability profile/datasets/base model; 3–5 teacher data pipeline; 6–9 staged training, baselines, layer ablations; 10–11 language-core sweep, quantization, latency/memory; 12–14 transfer domain, calibration, robustness; 15–16 analysis, documentation, paper draft. Map to the real semester calendar with the guide.
- **Risks/mitigations:** noisy tool traces (execute every call, keep only successful, student-aware selection); language core too big/small (sweep and report curve); overlap with agent distillation (lead with domain parameterization, layer ablations, language question); catastrophic forgetting between stages (staged curriculum, test earlier skills after each stage); compute cost (LoRA, small base models, cached teacher outputs); no clear language-core threshold (report it as a finding; add the second domain).
- **SDG justification:** SDG 9 (Industry, Innovation and Infrastructure): efficient domain AI on ordinary computers instead of large GPU infrastructure; reusable open framework. SDG 10 (Reduced Inequalities): capable domain AI for students, small organisations and low-resource institutions, including offline, with sensitive text on-device.
- **Earlier deliverables (from a previous chat):** a 16-slide SRMIST Zeroth Review template deck (`Zeroth_Review_Distilled_Specialist_AI.pptx`, SmartAD not yet added, placeholders for guide name and registration number), a 19-slide Slides artifact with speaker notes, study guides v1 (outdated) and v2. The deck still needs SmartAD added as the base paper and the reference list extended.
- **Panel Q&A highlights:** "Isn't this just distillation?" — standard distillation shrinks a generalist; here the domain drives what is kept and tool use and language competence are distilled and measured as separate layers. "How is it different from fine-tuning?" — fine-tuning uses human domain data only; the specialist learns from teacher outputs, rationales and verified tool trajectories and is compared against a fine-tuned baseline. "What if the language core does not matter?" — that is a result too; the sweep will show it. "Where is the 90% from?" — a target, to be set after a pilot.

## Appendix E — Source links

- SmartAD: https://aclanthology.org/2026.findings-acl.1349/
- Kang et al. 2025: https://arxiv.org/abs/2505.17612
- SOD: https://arxiv.org/abs/2605.07725 · AMD: https://arxiv.org/abs/2608.07169 · SMS: https://arxiv.org/abs/2602.10869 · Progress-Aware: https://arxiv.org/abs/2610.19439 · Harness-Aware: https://arxiv.org/abs/2610.02858 · Agent-distillation survey: https://arxiv.org/abs/2609.36630
- Tu et al.: https://arxiv.org/abs/2609.13770 · Belcak et al.: https://arxiv.org/abs/2506.02153 · Kotha & Liang: https://arxiv.org/abs/2603.04964
- FinQA: https://arxiv.org/abs/2109.00122 · HF copy: https://huggingface.co/datasets/ibm-research/finqa
- UltraData-SFT-Agent-2609: https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609
- Fino1 Reasoning Paths (FinQA): https://huggingface.co/datasets/TheFinAI/Fino1_Reasoning_Path_FinQA
- Bar Exam QA: https://huggingface.co/datasets/reglab/barexam_qa · DS-1000: https://arxiv.org/abs/2211.11501 · ML-Bench: https://huggingface.co/datasets/super-dainiu/ml-bench
- Experiment spreadsheet: https://claude.ai/artifact/SK7Ae3ABVvJ5kC3dghbxn4
- Earlier-chat artifacts (may be inaccessible): Slides deck https://claude.ai/artifact/NYbJY4ZdY44ikfjrLco6my · Study guide v2 https://claude.ai/artifact/SHC8jLE8W3MebHocapH9cB · Study guide v1 (outdated) https://claude.ai/artifact/DfMpSYsvCqNuJ63zUiMU6t

---

## 19. Update after the A1 pilot build (supersedes Sections 13.4, 13.5 and 18)

Written 16 December 2026 by the engineering pass that built `notebooks/A1_complete_kaggle.ipynb`. Evidence and numbers: `docs/A1_DATASET_AUDIT.md`. Usage: `docs/A1_NOTEBOOK_GUIDE.md`.
Tags as in Section 0: [V] checked this session; [U] not checked; measured numbers are from local CPU runs on public FinQA train/dev and 754 UltraData rows.

**Decisions**
- **Route A as written in 13.4 is replaced.** UltraData Tool-Use is **rejected** for the pilot [V]: sampled sources are customer-service dialogues, synthetic API graphs and web search; calculator tools are defined in 162/754 rows but called in 2/754;
  `toolmind_graphsyn` rows (528/528 sampled) contain no tool observations; trajectories are long; the Arrow loader fails on its `tools` field. The 13.5 census counted keyword matches and tool definitions, not usage, so it is not evidence of usable calculator/finance trajectories.
- **A1 = language core (SmolTalk, 4 Apache-2.0 subsets) + audited Fino1 reasoning (only rows that pass an independent audit) + a small cached teacher top-up of real-tool, re-executed trajectories.** The top-up is needed because no public data has verified `search_report`/`calculate` trajectories over FinQA reports.
- **B1 = FinQA gold programs converted to `calculate()` trajectories**, built into separate files and never mixed into A1. Gold answers/programs serve in A1 only as a verification oracle.
- FinQA labels are not fully trustworthy: 478/6,251 train and 61/883 dev answers conflict with their own executed programs [V, measured]; they are excluded from training and reported separately in evaluation.
- Retrieval is the bottleneck: question-as-query `search_report` top-5 surfaces all gold operands for only 54.6% of questions [V, measured]. Protocol default `top_k=5`.
- Student for the pilot stays Qwen2.5-1.5B-Instruct (Apache-2.0 [V]). Teacher in `configs/a1.yaml` follows `configs/m0.yaml` (`openai/gpt-oss-120b` on Groq); that id is [U] and overridable via the `TEACHER_MODEL` secret.

**Still unverified / pending the Kaggle run:** Fino1 yield and its real prompt format, leakage counts against the test split, teacher pass rate, training memory/time on T4/P100, dependency behaviour with Kaggle's torch, and every model metric (A0 and A1). Licensing risks (GPT-4o text in Fino1, Llama-3.1 outputs in `smol-magpie-ultra`, teacher-provider terms) are open; see the audit report.

**Next step:** run the notebook on Kaggle (suggested smoke configuration in the guide), read `audit/` and `teacher/summary.json`, then decide whether the verified tool-trajectory count supports a full run.

---

## 20. Final A1 engineering pass (supersedes the "next steps" of Sections 17-19)

Status: the full A1 experiment is **engineered and CPU-tested but not executed**. Read `PROJECT_STATUS.md` first, then `A1_REMAINING_WORK.md`.
- **Fino1 resolved:** the 0/5,499 yield was a parser defect (prompts end `Question: <q>\nAnswer:`); parser repaired, standards unchanged; repaired audit accepts 1,563 train-aligned rows; domain layer kept (`docs/A1_FINO1_DECISION.md`).
- **Authoritative notebook:** `notebooks/A1_FINAL_COMPLETE.ipynb` (matrix: A0 zero-shot, A0 few-shot, A1, B1 size-matched, B1 full; seeds 42/123/456; presets pilot24/dev200/dev883; guarded sealed test). The pilot notebook is frozen as executed.
- **Outputs live in `runs/`** (pilot under `runs/a1_pilot/`); the sealed test split was never opened.
- **Needs you:** Kaggle secrets and Fino1 access, several GPU sessions (~12-13 h estimated), roughly 1,240 teacher requests (~$0.3 at illustrative prices), the licence decisions, and the single sealed-test opening after a freeze.


---

## 21. Update after A1/B1 and B2 were run (26 December 2026; supersedes the "next steps" of Sections 17-20)

Read `README.md`, then `PROJECT_COMPLETION_STATUS.md`. Do not start from Section 18.

- **Complete:** A0 (two variants), A1, B1 (two variants) on 200 dev questions; B2 vs A1 on all 883. Three seeds per trained arm. Student: Qwen2.5-1.5B-Instruct. Teacher: `openai/gpt-oss-120b`.
- **Findings:** A1 and B2 clearly beat the untrained model. Neither is shown to beat B1. B2 is not shown to beat A1 (+0.8 points, 95% CI -0.7 to +2.3). Never write "B2 outperforms A1".
- **B2 differs from the plan in Section 11:** K = 10 instead of 2-4; 299 trajectories instead of 300; no reasoning tokens, so the 1 : 1.5 : 2 weighting was in effect 1.5 : 2. Details: `docs/B2_EXECUTION_NOTES.md`.
- **Gate M9 has not passed**, so the logit-level arms (A2-A6) stay on hold.
- **Sealed test:** never opened.
- **Next:** (1) download the per-question scores and traces from Kaggle; (2) diagnose why about 15% of questions get no final answer; (3) evaluate the teacher (T0); (4) decide whether to change the recipe; (5) freeze and open the sealed test once.

## 22. Update after the first follow-up run (27 December 2026; supersedes the findings and "Next" of Section 21)

Read `README.md`, then `results/followup/FOLLOWUP_ANALYSIS.md`, then `PROJECT_COMPLETION_STATUS.md`.

- **New and complete:** all arms on the 883 dev questions; L0, L1, L2 (0, 250, 1,000 language examples) with IFEval and SQuAD probes; diagnosis of unanswered questions.
- **Gate M9 still not passed.** A1 beats B1 size-matched (+9.5 points, supported) but not B1 full (+2.6, 95% CI -0.3 to +5.6). Do not write "A1 beats human supervision" without saying which B1, and do not call A1 and B1 full equal.
- **RQ3 so far:** no detectable effect of the language core on FinQA accuracy. It protects IFEval (250 examples are enough; exploratory statistics) but not SQuAD. No tested size meets the N* definition of Section 11.3.
- **Unanswered questions:** mostly repeated calls. Only about 1% had the right result, so they do not hide accuracy. The language core is not the cause.
- **Not run:** L3 (data build stopped at 968 of 970 examples), C1-C3, X1-X5, 3B student, confidence, typos, quantization, T0, sealed test.
- **Sealed test:** never evaluated. Its questions were read only to exclude overlapping training text; "never opened" in Section 21 should be read that way.
- **Next:** see `PROJECT_COMPLETION_STATUS.md` Section 7.

## 23. Update after the ablations (28 December 2026; supersedes the findings, "Not run" and "Next" of Section 22)

Read `README.md`, then `results/followup/ablations/ABLATION_ANALYSIS.md`, then `docs/PAPER_READINESS.md`.

- **New and complete:** X1, X2, both X3 variants, X4 and X5, three seeds each, on the 883 dev questions. They are changes to A1; the "full framework" F was never defined.
- **X5 is the reverse of Section 11.2.** A1 is mixed, so X5 tests staged training against it.
- **Tool layer:** the only supported effect (X2 − A1 = −41.4 points).
- **Domain layer, verification, staging, selection:** no detectable effect. Do not write "has no effect" or "is unnecessary". X4 is a weak test of verification (208 of 300 trajectories were valid).
- **Weighted loss:** +1.2 points with and without selection, not supported. Do not make it the method because it has the highest development score.
- **Loops:** present without the domain layer (X1) and without the language layer (L0). The teacher's tool trajectories are the main suspect, by elimination only. After a repeated identical call, 93-97% of questions are never answered.
- **Two corrections to Section 22.** The SQuAD drop is mostly longer answers, not shown to be lost comprehension. A fallback for unanswered questions could add up to about 2.5 points, not 0.2; the 0.2 is for stopping alone.
- **Data:** traces, scores and logs of the follow-up and ablations are in `results/followup/ablations_results/` on the author's machine only (git-ignored). Back them up. A1's and B2's per-question scores are still on Kaggle.
- **Not run:** T0, 3B student, L3, L4, C1-C3, confidence, typos, quantization, second domain, sealed test (never evaluated).
- **Next:** `PROJECT_COMPLETION_STATUS.md` Section 7.

## 24. Update after the confidence, typo and quantization run (28 December 2026; adds to Section 23, whose findings stand)

Read `results/followup/reliability/RELIABILITY_ANALYSIS.md`.

- **New and complete:** confidence (A1, B2, both B1), typos on 200 questions (the same arms and A0 few-shot), and A1 in 8-bit and 4-bit. Three seeds per trained arm.
- **Confidence (exploratory):** A1 is 60.0% right on its most confident half, B1 full 40.9%. All arms are badly overconfident, so do not present the number as a probability.
- **Typos (exploratory):** A1 −0.3 points, B2 −3.3, B1 about −5. B1 copies the question into its search; A1 writes its own query.
- **Quantization:** −2.7 points (8-bit) and −3.9 (4-bit), not supported. Do not blame quantization alone: there is no 16-bit llama.cpp control.
- **Audit gap closed:** all 17 planned accuracy comparisons, including those with A1 and B2, were recomputed exactly. Their dev883 traces are still on Kaggle, and so are the GGUF files.
- **Data:** `results/followup/quant,robust,conf/` contains the earlier `ablations_results/` download, byte for byte, plus the new runs. Traces, scores and logs are git-ignored: back this folder up.
- **Not run:** T0, 3B student, L3, L4, C1-C3, a tool-trajectories-only arm, the 16-bit control, laptop measurements, second domain, sealed test (never evaluated).
