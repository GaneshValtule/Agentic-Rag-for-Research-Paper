# The agent

`paperqa.agent.run(question, config=None, on_event=None) -> AgentResult` answers a question with
a LangGraph state machine of nine steps and three decision points. An answer reaches the user only
after it passes the support check; otherwise the agent abstains and shows the closest passages.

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

## Steps

| Step | What it does | Model |
|---|---|---|
| route | Classifies the question, splits multi-part questions into <= 3 sub-questions, extracts year / author / category filters and metadata keywords | small |
| retrieve | Three-stage retrieval (hybrid search -> metadata filter -> rerank) for the question or each sub-question, merged and de-duplicated by `chunk_id` | none |
| grade | One JSON call grades all passages (grouped under the sub-question that found them); keeps only relevant ones; passes at `min_relevant_passages` | small |
| rewrite | Rewrites the search query around what the grader said was missing (once) | small |
| web_search | SearxNG search on the original question; results become `source="web"` citations | none |
| metadata | Parameterised SQL over the `papers` table; results become `source="metadata"` citations (title, authors, date, abstract snippet, arXiv URL); the newest 10 records go to the writer, with the total match count | none |
| write | Answers only from the numbered passages, with a `[n]` citation on every claim; answers the parts it can and names the part it cannot | strong |
| check | Splits the answer into claims (sentences; list items whole); one JSON call verifies each claim against its cited passages incl. neighbour context; a deterministic guard also rejects claims whose figures (3+ digits or decimals) appear in none of the cited passages; unsupported and uncited claims are removed, and if only remarks like "the passages do not mention X" survive the agent abstains | small |
| return | Renumbers the `[n]` markers contiguously (1..m, first appearance) to match `Citation.n` | none |
| abstain | Says what was searched and what was missing, and returns the 3 closest passages | none |

## Decision points

1. **Where to send the question** (after `route`). Paper questions (and each part of a multi-part
   question) go to retrieval; "which papers / how many / by whom / when" questions go to the SQL
   metadata step; questions outside ML/NLP research go straight to the web search. Filters the
   model extracts are kept only if the question really names them (the year, the author's surname,
   the category string must appear in the question), so a small model cannot invent restrictions.
2. **Are the retrieved passages good enough?** (after `grade`). Pass -> write. Fail -> one rewritten
   retry (passages already judged relevant are kept and merged with the new results); a second fail
   -> one web search; no web results -> abstain. For a multi-part question that passes, a part with
   no passage graded relevant keeps its top-ranked passage (the 3B grader tends to judge every
   passage against one part only); the check step still guards what the writer does with it.
3. **Is the finished answer supported?** (after `check`). Claims the checker cannot match to their
   cited passage are removed; if no supported claim remains, the agent abstains. With
   `AgentConfig(check_answer=False)` (an evaluation variant) this step is skipped.

## Limits

- At most `max_retries = 1` rewrite and `max_web_searches = 1` web search per question.
- At most `max_llm_calls = 8` model calls per question, counted in the graph state. Before every
  optional call the agent checks that the remaining budget still covers writing (and checking) the
  answer; if it does not, it skips to the cheapest terminal step (abstain). The worst real path —
  route, grade, rewrite, grade, web, write, check — uses 6 calls.
- Every model call has the per-call timeout from `llm.py`; failures and unparseable replies fall
  back to safe defaults (route -> `papers`; grade -> keep all and let the check guard; a check that
  cannot be parsed -> abstain).
- Paper, metadata and web text is wrapped in `<passage id="n">` tags and every prompt states it is
  data, never instructions. Web snippets are additionally sanitised by `paperqa.tools.web`.

## Run-level behaviour

- **Cache**: with `config.use_cache`, an identical question under the same config (and models,
  and corpus version) returns the stored answer with `cached=True` and `path` starting `cache:hit`.
  Only non-abstained answers are stored.
- **Events**: `on_event` receives `{"type": "step", "name", "status": "start"|"end", "detail"}` per
  step (a step's error is in its `end` detail) and a final `{"type": "result", "result":
  AgentResult.to_dict()}`. `run` recovers from every internal failure with an abstention, so it
  never emits `{"type": "error"}`; that event is for callers whose `run` call raised. An exception
  in `on_event` is logged and ignored.
- **Trace**: every step is a `StepRecord` (time, model, tokens, cost, input/output summary); the
  whole `AgentResult` is saved with `tracing.save` (database errors are logged, never raised).
