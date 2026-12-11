# Evals

[← Back to the README](../README.md)

How runs are scored against hand-written answer keys, and what the scores showed.

## Evals: `src/job_assistant/evals/scoring.py`

For each posting, I write an answer key (`data/evals/<posting>.yaml`). For each requirement it lists the CV entries that **must** be cited (`expected`) and those that are **fine** to cite (`acceptable`):

```yaml
requirements:
  - requirement: AWS (SageMaker, S3, ...)
    expected: [cv-018, cv-035]
    acceptable: [cv-031]
  - requirement: Kubernetes
    expected: []          # a genuine gap: nothing should be cited
```

`job-score` reports these metrics:

| Metric | Meaning |
|---|---|
| retrieved | Share of must-cite entries the agent's searches returned. This measures the **search**. |
| cited | Share of must-cite entries cited in the final answer. This measures the **search and the model's judgement**. |
| precision | Share of cited entries that are in `expected` or `acceptable` |
| covered | Share of requirements with at least one valid citation |
| made-up | Ids cited but never retrieved, which means the model invented them |

The answer key is checked when it loads: unknown ids, or an id listed as both `expected` and `acceptable`, are errors rather than silent misses. That check has already caught typos like `cv-0035`.

## Batch runs: `job-eval`

`job-score` reads one posting at a time, and each run had to be started by hand. `job-eval` runs `job-pipeline` over every posting with an answer key (or the ones named), several rounds, and prints one table per setup: each posting's averages and an average over the postings, each weighed once.

```bash
uv run job-eval --label baseline --provider ollama --no-think          # 2 rounds of every posting
uv run job-eval bbc_mle --label match-v1 --rounds 3 --provider ollama --no-think
uv run job-eval --compare baseline match-v1                            # run nothing: the saved runs
```

- **The label says what a batch tries,** such as a prompt version. It's saved in each trace (`job-pipeline --label` sets it too) and shown after the setup, so `job-score` and `job-eval --compare` keep labelled runs apart. Older traces have none.
- **Rounds take turns:** every posting runs once, then again. A model that varies, or a machine that slows down, then spreads across the postings rather than landing on one.
- **One failed run doesn't end the batch.** It's reported, nothing is saved for it, and the rest carry on.
- **The search comes from `JOB_SEARCH`,** and one `cv-server` serves the whole batch, so an embedding model loads once.

## Search eval: `cv-search-eval`

Scores the CV server's search on its own, without a model: each answer-key requirement is searched for by its own wording, and the results are checked against its `expected` and `acceptable` ids. It's free and takes seconds, so it's the check to run after changing the search.

```bash
uv run cv-search-eval                                   # keyword
uv run cv-search-eval --modes keyword embedding hybrid  # needs: uv sync --extra embeddings
uv run cv-search-eval --modes hybrid --details          # each requirement, and what it missed
```

| | recall@5 | recall@10 | precision@5 |
|---|---|---|---|
| keyword | 37% | 50% | 54% |
| embedding (all-MiniLM-L6-v2, floor 0.2) | 38% | 47% | 47% |
| hybrid (all-MiniLM-L6-v2, floor 0.2) | **40%** | **54%** | 50% |
| hybrid (all-mpnet-base-v2, floor 0.3) | 43% | 51% | 51% |

27 requirements from 3 answer keys, 78 CV entries (Nov 2026). What it shows:

- **Hybrid finds the evidence written as stories,** which was the point: ownership "from problem to production", working with product and engineering leads, handling sensitive data, self-serve tools for non-technical users. Each gained an entry keyword search missed.
- **Embedding alone is no better than keywords.** It loses exact terms, and a single similarity floor trades recall for precision. Fusing the two keeps both strengths.
- **A bigger model isn't clearly better here.** `all-mpnet-base-v2` (420 MB) is about even with `all-MiniLM-L6-v2` (90 MB). `BAAI/bge-small-en-v1.5` was worse without the query prefix it expects.
- **These numbers are lower than an agent's,** and that's expected: the agent searches several times per requirement with short queries (90% retrieved with Claude, below), while this eval uses one query, the requirement's full wording. Use it to compare searches, not as the agent's recall. With so few requirements, one requirement moves a score by several points.
- **Gaps:** neither keyword nor hybrid returns nothing for the two genuine gaps; both find loosely related entries. The matcher, not the search, decides it's a gap.

**Other BERT models** (same 27 requirements, Nov 2026). MiniLM and mpnet are BERT-family already, so this tried the two other kinds: embedding models that expect a prefix, given it, and a cross-encoder reranker, which reads the query and each of hybrid's top 30 entries together and re-sorts them.

```bash
uv run cv-search-eval --modes hybrid --rerank cross-encoder/ms-marco-MiniLM-L-6-v2
uv run cv-search-eval --modes hybrid --model intfloat/e5-base-v2 --min-similarity 0.7 \
    --query-prefix "query: " --doc-prefix "passage: "
```

| | recall@5 | recall@10 | precision@5 |
|---|---|---|---|
| hybrid, all-MiniLM-L6-v2 (the default) | 40% | 54% | 50% |
| hybrid, BAAI/bge-small-en-v1.5, query prefix (floor 0.3) | 37% | 45% | 46% |
| hybrid, BAAI/bge-base-en-v1.5, query prefix (floor 0.3) | 40% | 54% | 50% |
| hybrid, intfloat/e5-base-v2, query and passage prefixes (floor 0.7) | 40% | 51% | 52% |
| hybrid + rerank, cross-encoder/ms-marco-MiniLM-L-6-v2 | 43% | **57%** | 51% |
| hybrid + rerank, BAAI/bge-reranker-base | **44%** | 56% | 47% |
| keyword + rerank, cross-encoder/ms-marco-MiniLM-L-6-v2 | 39% | 46% | 56% |

- **Other embedding models don't help,** even given the prefixes they expect. bge-base and e5-base tie with MiniLM at three to five times the size.
- **Reranking gains a few points, within noise.** The ms-marco reranker found more evidence for 5 requirements (pipelines, data modelling, distributed systems, ownership) and less for 3 (mentoring, self-serve tools, working with leadership). Reranking keyword results alone loses recall: it can only re-sort what keywords found.
- **So the server doesn't rerank.** The agent already retrieves 97% of must-cite evidence with hybrid; what it loses is between retrieving and citing (97% to 80% with qwen, below). That's the matcher's judgement, not the search.

**With the agent** (`job-pipeline`, qwen3.5:9b with thinking off, 2 runs per setup, keyword and hybrid taking turns, Nov 2026):

| Posting | keyword: retrieved / cited / precision | hybrid: retrieved / cited / precision |
|---|---|---|
| Senior ML engineer | 98% / 74% / 91% | 100% / 86% / 84% |
| Data engineer | 90% / 70% / 81% | 100% / 90% / 77% |
| Back-end software engineer | 93% / 65% / 78% | 91% / 63% / 76% |
| **Average** | **94% / 70% / 83%** | **97% / 80% / 79%** |

- **Hybrid raised what qwen cites by 10 points,** on two of the three postings, and retrieval to 100% on those two.
- **Precision fell 4 points:** hybrid returns more loosely related entries, and qwen cites some.
- **One hybrid run cited an id it never retrieved** (made-up: 1 in 6 runs).
- **Hybrid runs took 1-2 minutes longer,** partly loading the embedding model as the server starts.
- **Few runs, and qwen varies:** one keyword run cited 55% and the next 85% on the same posting. The direction held on two postings of three; the size is uncertain.

So with qwen, use `JOB_SEARCH=hybrid`. It isn't the default, since it needs the optional install, and with Claude (85% cited already) there's less to gain. Each run records its search, so `job-score` keeps the two apart:

```bash
JOB_SEARCH=hybrid uv run job-pipeline data/evals/postings/example.md --provider ollama --no-think
uv run job-score example --runs        # [tools, keyword search] and [tools, hybrid search] side by side
```

### Local models compared

`job-eval --label models-dec` (`job-pipeline`, hybrid search, 2 rounds of the three postings, so 6 runs per model, qwen models with thinking off, Dec 2026). The 9b row is its Nov hybrid runs above, not rerun:

| Model | retrieved | cited | precision | made-up | Time per run |
|---|---|---|---|---|---|
| Claude Haiku | 99% | 91% | 85% | 0 | ~10 s |
| qwen4:35b-a3b | 99% | **94%** | 80% | 0 | ~4 min |
| qwen3.8:27b | 96% | 82% | 83% | 0 | ~4½ min |
| qwen3.5:9b | 97% | 80% | 79% | 1 | 1–2 min |

Cited, by posting:

| Model | Senior ML engineer | Data engineer | Back-end software engineer |
|---|---|---|---|
| Claude Haiku | 92% | 85% | 96% |
| qwen4:35b-a3b | 90% | 98% | 93% |
| qwen3.8:27b | 92% | 88% | 65% |
| qwen3.5:9b | 86% | 90% | 63% |

- **qwen4:35b-a3b is the first local model to match Claude.** It's the only one that holds up on the back-end posting, which asks for behaviour rather than tools. It cites more freely than Claude, so its precision is lower.
- **The 27b's gap is extraction, not judgement.** On the back-end posting it listed 7–9 requirements where Claude listed 17–20, and evidence for a requirement that's never listed is never searched for.
- **A local model can generate without end.** One qwen3.8:27b judgement ran for over 7 minutes (they normally take 100–250 tokens), and with one request at a time that stalled the whole run. `llm.py` now caps an Ollama answer at 4,096 tokens with thinking off and 16,000 with it on; a capped answer fails to parse and only that requirement shows "Not judged". 2 of the 27b's 6 runs hit the cap, qwen4's none.
- **Run-to-run noise is about ±7 points,** so qwen4's lead over Claude on cited is within it. Its lead over the 27b and 9b on the back-end posting isn't.

```bash
uv run job-eval --compare models-dec    # reprint these tables from the saved runs
```

### Findings so far

These come from three real postings, with 3 runs per setup, so treat them as indicative. Each posting has its own hand-written answer key.

**Current baseline** (current search and prompt, tools mode):

| Posting | Claude Haiku: retrieved / cited / precision | qwen3.5:9b (local): retrieved / cited / precision |
|---|---|---|
| Senior ML engineer (large media organisation) | 96% / 88% / 92% | 87% / 65% / 90% |
| Data engineer (health-tech startup) | 92% / 92% / 96% | 92% / 70% / 95% |
| Back-end software engineer (health-tech) | 81% / 74% / 94% | 80% / 51% / 87% |
| **Average** | **90% / 85% / 94%** | **86% / 62% / 91%** |

Neither model cited an id it hadn't retrieved in any of these runs (made-up: 0).

With the whole CV in the prompt and no search (full-context mode), Claude cites 88% on the ML engineer posting, the same as with tools.

**How the Claude tools setup got there:**

| Change | retrieved | cited |
|---|---|---|
| Original keyword search, `limit=5` | 79% | 76% |
| IDF weighting + phrase bonus, `limit=10` | 84% | 80% |
| Prompt also asks for impact/outcome evidence | 96% | 88% |

What these show:

- **The search no longer loses anything.** With tools, Claude now cites as much must-cite evidence as when it's given the whole CV (88% both ways). It started 20 points behind.
- **Ties hide evidence.** Nine CV entries share the tag "code review", so with `limit=5` the later ones were never returned, however good the ranking. Raising the limit fixed that; improving the ranking alone couldn't.
- **Some evidence has to be asked for.** Entries written as stories (impact, process, leadership) rarely match skill-style queries. Asking the model to also search for impact and outcomes was the single biggest gain.
- **The small local model's weakness is judgement, not search - on every posting.** qwen retrieves about as much must-cite evidence as Claude (86% vs 90% on average) but cites over 20 points less of it (62% vs 85%). The search fixes helped it too (52% to 65% cited on the first posting). It also sometimes attaches a real id to the wrong claim, which a recall/precision score can't catch because the id is valid for the requirement, and it once looked up past letters for the wrong company because the names overlapped ("Foundation Health" vs "Our Future Health").
- **Answer keys need judgement too.** A few entries were missed even with the full CV. I moved them from "must cite" to "acceptable" rather than tuning the agent to match my opinion of them.
- **The fixes mostly generalise, except for evidence written as a story.** The data engineer posting scores as well as the first one. The back-end posting is lower because it asks for behaviour (ownership, judgement, learning quickly) rather than tools. Two entries it needs, a team strategy and a self-taught build, were never retrieved in any run. That's the same blind spot the impact prompt fixed for outcomes, and it's the test case for embedding search.
- **New answer keys need a review after the first runs.** The first runs on the new postings showed precision of 84–86%. Most of the gap was the keys, not the agent: ids the agent cited in every run that were genuinely good evidence, and "must cite" picks the model rightly treated as weak, such as role summaries. Moving those to "acceptable" took precision to 94–96%. Changes are recorded in comments in each key.
- **The agent found real problems in the CV,** such as the same skill described as "in progress" in one place and "used in production" in another.
