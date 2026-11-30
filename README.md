# Agentic RAG research paper assistant

Answers questions about a collection of arXiv papers and cites the exact passages it used.
An agent grades what it retrieves, retries or searches the web when retrieval is weak, and
abstains when the sources don't support an answer.

Live demo: <https://researchpaper-agentic-rag.ganesh-valtule.in> (once deployed — see
[docs/deploy.md](docs/deploy.md)).

| | |
|---|---|
| Corpus | 399 arXiv papers on LLM fine-tuning, 24,146 structure-aware chunks (4,292 table chunks, 1,770 equation chunks, 2,619 figure captions as detected by GROBID) |
| LLM | One open-weight model (`gemma4`, 8B) on an Ollama server, no paid API |
| Retrieval | BM25 + BGE embeddings fused with RRF, metadata filters, cross-encoder rerank, neighbour-chunk expansion |
| Agent | LangGraph: route → retrieve → grade → (rewrite → retrieve) → (web) → write → check, ≤ 8 model calls |
| Production | AWS always-free serverless: Lambda + CloudFront + DynamoDB, guarded by a quota and a budget kill switch |
| Evaluation | 100 test questions, four versions: correctness 0.41 (plain RAG) → 0.54 (full agent), uncovered-question handling 0.85 → 0.95, faithfulness 0.91 → 0.99 |

## How the agent answers

```mermaid
flowchart TD
    Q([question]) --> C{answer cache?}
    C -- hit --> R0([cached AgentResult])
    C -- miss --> route

    route["route<br/><small>small model: papers / metadata /<br/>multi_part / out_of_scope + filters</small>"]
    route -- "papers / multi_part" --> retrieve
    route -- metadata --> metadata
    route -- out_of_scope --> web_search

    retrieve["retrieve<br/><small>hybrid + filter + rerank,<br/>per sub-question, dedupe</small>"] --> grade
    grade{"grade<br/><small>small model, one call:<br/>enough relevant passages?</small>"}
    grade -- pass --> write
    grade -- "fail, no retry yet" --> rewrite
    rewrite["rewrite<br/><small>small model, once</small>"] --> retrieve
    grade -- "fail after retry" --> web_search

    web_search["web_search<br/><small>SearxNG, top results<br/>labelled web</small>"]
    web_search -- results --> write
    web_search -- nothing --> abstain

    metadata["metadata<br/><small>SQL over the papers table</small>"]
    metadata -- rows --> write
    metadata -- none --> abstain

    write["write<br/><small>strong model, [n] on every claim</small>"]
    write -- "check_answer" --> check
    write -- "check_answer = False" --> ret
    write -- "no citations / declined" --> abstain

    check{"check<br/><small>small model, one call:<br/>is each claim supported?</small>"}
    check -- "supported claims remain" --> ret
    check -- "nothing supported" --> abstain

    ret([return: answer + citations + path])
    abstain([abstain: what was not found + closest passages])
```

An answer reaches the user only after the check step: unsupported claims are removed, and if
nothing supported remains the agent abstains and shows the closest passages. Limits: one query
rewrite, one web search, at most eight model calls, a timeout on each call. Paper and web text is
treated as data, never as instructions. Details: [docs/agent.md](docs/agent.md).

## Architecture

| | Development / self-hosted (Docker) | Production (AWS, $0 within always-free limits) |
|---|---|---|
| API + chat page | FastAPI (`api` service) | Same FastAPI app on Lambda (Web Adapter, streaming) behind CloudFront |
| Search | Qdrant (dense + BM25 sparse) | Exported index bundle loaded into Lambda memory; parity-tested against Qdrant |
| Metadata, traces, feedback, cache | Postgres | SQLite (in the bundle) + DynamoDB |
| Web fallback | SearxNG | Wikipedia, arXiv and Semantic Scholar APIs |
| New papers | `ingest-daily` container | GitHub Actions cron publishes a new index release |

Why serverless: a Docker host needs ~2.5 GB RAM (measured), which no free-forever EC2 offers.
Cost guardrails, the worst-case math and the setup steps are in [docs/deploy.md](docs/deploy.md).

## Quick start (Docker)

Everything is open source: an open-weight LLM (`gemma4`, 8B) served by Ollama, BGE embeddings
and reranker, BM25, Qdrant, Postgres, GROBID, SearxNG. The LLM runs on a remote Ollama server
(`OLLAMA_URL`), so no GPU is needed; a local Ollama container is available as an option.

```bash
cp .env.example .env                            # set ARXIV_QUERY; uncomment COMPOSE_FILE if you have an NVIDIA GPU
docker compose up -d                            # Qdrant, Postgres, GROBID, SearxNG, API
# optional local LLM instead of a remote one:
#   docker compose --profile local-llm up -d ollama && docker compose run --rm ollama-pull
docker compose --profile jobs build             # app image (jobs are in a profile, so plain `build` skips them)

docker compose run --rm ingest --max-papers 5   # smoke run
docker compose run --rm ingest                  # full corpus (MAX_PAPERS, default 400)
docker compose --profile daily up -d ingest-daily   # re-checks arXiv for new papers every 24 h

docker compose run --rm eval                                        # retrieval metrics -> ./results
docker compose run --rm eval python -m paperqa.eval.answers --system plain
```

Services talk over the compose network (`postgres`, `qdrant`, `grobid`); those addresses
override the `localhost` values in `.env`. PDFs, TEI files and embedding models live in the
`app_data` volume and LLM weights in `ollama_models`, so re-runs don't re-download.

| Tier | Default | Used for |
|---|---|---|
| small | `gemma4:latest` | routing, grading passages, checking claims |
| strong | `gemma4:latest` | writing answers, judging in evaluation |

One model serves both tiers so a shared Ollama server never swaps models mid-question.

Swap either with `SMALL_MODEL` / `STRONG_MODEL` (any Ollama tag). Cost per question is
machine time: seconds of inference x `COMPUTE_COST_PER_HOUR`.

## Local development

```bash
docker compose up -d                            # backing services only
uv venv --python 3.12 .venv && uv pip install -e ".[dev]"
python -m paperqa.ingest --max-papers 5
pytest                                          # fast suite; RUN_LIVE_TESTS=1 adds live-service parity tests
bash scripts/install-hooks.sh                   # blocks commits/pushes that contain private endpoints
```

## Ingestion

| Stage | How |
|---|---|
| Collect | arXiv API, newest first, 3 s between calls. Metadata goes to the Postgres `papers` table. |
| Parse | GROBID turns each PDF into TEI XML. `ingest/tei.py` rebuilds the section tree from heading numbers. |
| Chunk | 300-500 tokens, ending at paragraph boundaries, never crossing a section. |
| Embed | Each chunk is prefixed with the paper title and section path, then gets a dense (BGE) and a BM25 sparse vector in Qdrant. |
| Keep current | Chunk ids are a hash of the embedded text: unchanged chunks are never re-embedded. A new arXiv version re-processes only that paper. |

Structure rules:

- **Sections**: every chunk carries its section path, e.g. `Method > Training setup`.
- **Equations**: an equation is glued to the paragraph before it and the one after it.
- **Tables**: one chunk per table with its caption, never split.
- **Figures**: each caption is its own chunk, linked to the first section that refers to it.
- **References**: stripped from the searchable text and kept as metadata (`papers.refs`).

Paper status (`new → downloaded → indexed`, or `failed` with the error) makes every run resumable.

### Parse quality

```bash
python -m paperqa.eval.parse_review sample --n 20   # writes results/parse_review/
# compare each .md file with its PDF, fill in review.csv
python -m paperqa.eval.parse_review report
```

Hand review of 20 randomly sampled papers against their PDFs (strict rule: a table is intact only
with its caption and all rows/columns, no fused rows; an equation only if no operator, accent or
bracket that changes its meaning was lost):

| Element | In PDFs | Intact after parsing | Rate |
|---|---|---|---|
| Tables | 201 | 70 | 35% |
| Equations | 153 | 91 | 59% (55-65% given reviewer variance on dropped brackets) |

Main failure modes, all from GROBID's PDF extraction: appendix and last-page tables dropped
entirely; caption-only or header-only tables; a caption attached to the next table's cells; rows
fused into one line; figures and code boxes detected as tables. For equations: Σ/∏/√ dropped,
hats and tildes lost (which can make an equation circular), and appendix equations missing. The
automatic `tables_with_cells` count is not a usable quality proxy: it gives 147 for these 20
papers against 70 actually intact. Parsing LaTeX sources from arXiv instead of PDFs is the
obvious next step.

## Retrieval

`Retriever.search(query, mode, filters)` in `retrieval/search.py`:

| Mode | What it does |
|---|---|
| `dense` | Embedding search only (plain RAG baseline) |
| `hybrid` | BM25 + embedding search, merged with reciprocal rank fusion inside Qdrant |
| `hybrid_rerank` | Hybrid candidates re-scored by a cross-encoder, top 5 kept (`bge-reranker-base` over 30 in Docker; `ms-marco-MiniLM-L-6` over 15 on Lambda to fit the free compute budget) |

Metadata filters (year range, author, category) are applied inside both searches. Author
names are matched loosely against the `papers` table. Each selected text chunk is returned
with the chunk before and after it from the same section.

```bash
python -m paperqa.eval.retrieval    # recall@5 and MRR@10 for all three modes
```

70 test questions with gold passages (the 30 metadata and uncovered questions have none):

| Retrieval | Recall@5 | MRR@10 | s / query |
|---|---|---|---|
| Embedding only | 0.671 | 0.516 | 0.03 |
| Hybrid | 0.771 | 0.622 | 0.02 |
| Hybrid + rerank | **0.929** | **0.774** | 17.8 (CPU, `bge-reranker-base` over 30) |

BM25 adds 10 points of recall over embeddings alone (exact method and dataset names); the
cross-encoder adds 16 more, at the cost of nearly all of the retrieval time.

## Evaluation

Test set: `data/testset/questions.jsonl` (100 questions; reviewer checklist in
`data/testset/REVIEW.md`), format in `eval/testset.py`. Gold passages are labelled by arXiv id and
a short quote, so labels survive re-chunking. Every gold quote is verified against the corpus.

| Question type | Count |
|---|---|
| Single-paper fact | 35 |
| Cross-paper comparison | 20 |
| Table or equation lookup | 15 |
| Metadata question | 10 |
| Not covered by the papers (5 of them prompt-injection cases) | 20 |

```bash
python -m paperqa.eval.answers --system plain          # 1. plain RAG
python -m paperqa.eval.answers --system plain_hybrid   # 2. + hybrid search and rerank
python -m paperqa.eval.answers --system agent_nocheck  # 3. agent without the answer check
python -m paperqa.eval.answers --system agent          # 4. full agent
python -m paperqa.eval.answers --agreement results/handcheck_<tag>.csv   # judge vs you
python -m paperqa.eval.answers --system plain --subset 20 --baseline results/summary_<tag>.json  # CI gate
```

All 100 questions, `gemma4:latest` (8B) for every model call including the judge, run on
2026-11-30/12-01. Correctness is over the 80 answerable questions; abstention accuracy over the 20
uncovered ones (abstaining or answering from the web both count as correct).

| Version | Correctness | Faithfulness | Citation acc. | Abstention acc. | False abstention | Routing | p50 / p95 s | Cost / question |
|---|---|---|---|---|---|---|---|---|
| Plain RAG | 0.41 | 0.91 | 0.94 | 0.85 | 10% | - | 2 / 4 | $0 |
| + hybrid + rerank | 0.54 | 0.94 | 0.96 | 0.70 | 9% | - | 19 / 45 | $0 |
| Agent, no check | **0.55** | 0.98 | **0.99** | **0.95** | 19% | 0.89 | 65 / 144 | $0 |
| Full agent | 0.54 | **0.99** | **0.99** | **0.95** | 19% | 0.89 | 57 / 123 | $0 |

Correctness by question type:

| Version | Single fact (35) | Comparison (20) | Table / equation (15) | Metadata (10) |
|---|---|---|---|---|
| Plain RAG | 0.63 | 0.05 | 0.67 | 0.00 |
| + hybrid + rerank | **0.83** | 0.20 | **0.67** | 0.00 |
| Agent, no check | 0.69 | **0.30** | 0.60 | **0.50** |
| Full agent | 0.69 | 0.25 | 0.60 | **0.50** |

What the numbers say:

- **Better search is the biggest single gain** (0.41 → 0.54), mostly on single-paper facts.
- **The agent wins where plain RAG cannot work at all**: metadata questions (0 → 0.50, via the SQL
  path), comparisons (0.20 → 0.30, via sub-questions) and uncovered questions (0.70 → 0.95,
  abstaining or using the web instead of answering from unrelated passages).
- **It loses on easy questions by abstaining too often**: 15 of 80 answerable questions (19%) end
  in "not enough evidence", 14 of them because the grader rejected the passages twice and the web
  search found nothing. Plain hybrid RAG, with the same search, answered 12 of those 15 correctly,
  so the grader is too strict; that costs single-fact correctness 0.83 → 0.69.
- **The answer check buys faithfulness, not correctness**: 0.98 → 0.99 supported claims, with
  correctness unchanged within one question (0.55 vs 0.54).
- **Cost** is $0 in API fees (self-hosted open model); set `COMPUTE_COST_PER_HOUR` to price the
  machine time. Latency is dominated by CPU reranking and by up to 8 sequential calls to an 8B model.
- The judge is the same 8B model; agreement with a human on 30 sampled verdicts
  (`results/handcheck_*.csv`) is not measured yet, so read differences under ~5 points as noise.

## Known weaknesses

- The passage grader is too strict: the agent abstains on 19% of answerable questions, which plain
  hybrid RAG answers correctly most of the time. Next fix: let the writer try when the reranker's
  top passage scores high, even if the grader fails it.
- One 8B model does routing, grading, writing, checking and judging; routing is 89% accurate and
  not fully deterministic even at temperature 0, and the judge is not yet validated by hand.
- The check confirms a claim is supported by its cited text, not that the source itself is right:
  a typo in a web page is repeated faithfully.
- PDF parsing is the weakest stage: only 35% of tables and 59% of equations survive intact
  (hand review, see Parse quality), so table and equation questions are capped by extraction.
- Lambda serves one question at a time (free-tier cost cap), so a second visitor waits or gets
  "busy"; answers take ~30-60 s, mostly CPU reranking.
- The prompt-injection filter for web text is pattern-based.

## Layout

```
src/paperqa/
  config.py            settings from .env
  db.py                Postgres schema: papers, chunks
  models.py            fastembed dense / BM25 / cross-encoder
  llm.py               open models via Ollama: tokens, latency, compute cost per call
  ingest/              arXiv client, GROBID, TEI parser, chunker, Qdrant indexer, CLI
  retrieval/search.py  three-stage retrieval
  rag/plain.py         plain RAG baseline
  agent/               LangGraph agent: state, prompts, nodes, graph, claim checking
  tools/               web search (SearxNG), metadata SQL, answer cache, injection filter
  api/ + web/          FastAPI service, chat page, dashboard
  serverless/          Lambda backend: index bundle, embedded retrieval, DynamoDB storage
  contracts.py         shared result/citation/trace types
  tracing.py redact.py trace storage; scrubbing of internal endpoints from any user-facing text
  eval/                test set, retrieval metrics, answer metrics, parse review
deploy/aws/            SAM template (Lambda, CloudFront, DynamoDB, kill switch), GitHub OIDC role
.github/workflows/     CI (tests, leak check, Lambda package, eval subset), deploy, daily index
```
