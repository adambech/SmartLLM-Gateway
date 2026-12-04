# SmartLLM Gateway

SmartLLM Gateway is a FastAPI service for cost-aware LLM orchestration. It
combines Qdrant-backed semantic caching with deterministic candidate validation,
heuristic query routing, abstract model execution with mock providers,
approximate cost and latency telemetry in SQLite, and a Streamlit dashboard.

## Capabilities

- Semantic caching using embedding similarity and Qdrant.
- Candidate validation before a cached response is reused.
- Cost-aware query routing.
- Abstract model execution with mock cheap and expensive providers.
- Approximate request cost and latency telemetry.
- SQLite persistence for request telemetry.
- Streamlit observability dashboard.
- FastAPI interface with health and chat endpoints.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

## Install

```bash
uv sync
```

## Run the API

Start the FastAPI server with Uvicorn:

```bash
uv run uvicorn smartllm_gateway.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive API
documentation is available at `http://127.0.0.1:8000/docs`.

The application initializes the embedding service, semantic cache, request
pipeline, and telemetry repository once during its lifespan and closes shared
resources during shutdown.

## Health endpoint

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{
  "status": "healthy",
  "service": "smartllm-gateway"
}
```

## Chat endpoint

`POST /api/v1/chat`

Request body:

```json
{
  "query": "What is Python?",
  "use_cache": true
}
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Python?", "use_cache": true}'
```

Example response for a cache miss:

```json
{
  "response": "Mock response from cheap for query: What is Python?",
  "status": "cache_miss",
  "selected_model": "cheap",
  "routing_reason": "general_query",
  "cache_similarity": null,
  "input_tokens": 3,
  "output_tokens": 9,
  "latency_ms": 0.0123,
  "estimated_cost": 0.00000585
}
```

For cache hits, model-specific fields such as `selected_model`,
`routing_reason`, token counts, latency, and estimated cost are `null`.
`cache_similarity` is populated.

A cache hit is returned only after `QueryValidator` accepts the retrieved
candidate. If validation rejects it, the request continues through routing and
model execution as a cache miss.

Invalid requests return FastAPI's standard `422` validation response.
Unexpected request-processing failures return a generic `500` response and are
logged server-side without exposing internal exception details.

## Mock providers

The current implementation uses `MockLLMProvider` for both the `cheap` and
`expensive` models. These providers simulate model execution and do not call
real external LLM APIs.

## Telemetry dashboard

Inspect recorded request telemetry with the Streamlit dashboard:

```bash
uv run streamlit run dashboard/app.py
```

Open `http://localhost:8501`. The dashboard reads the SQLite telemetry database
configured by `telemetry_database_path`. It is read-only and does not modify the
database or the request pipeline. Use the sidebar to filter by date range,
request status, and selected model, then use **Refresh data** to reload cached
results.

The dashboard shows:

- **Total requests** matching the active filters.
- **Cache-hit rate**, calculated as cache hits divided by total requests.
- **Estimated cost**, marked `N/A` when no records contain cost data.
- **Average model latency**, excluding cache hits and NULL latency.
- Request volume, status distribution, cheap vs. expensive model usage,
  estimated cost over time, and latency distribution charts.
- A searchable request history with truncated query text and full queries in a
  separate expander.

Estimated cost is approximate and is not a provider invoice. Latency from mock
providers is simulated and does not represent real provider performance.

## Query analysis and routing

Query analysis is deterministic and heuristic-based; it does not call an LLM.
For each query it produces:

- `task_type`: `general`, `coding`, `mathematical`, or `reasoning`.
- `complexity_score` between `0.0` and `1.0`.
- `query_length` and `instruction_count`.
- `requires_code`, `requires_math`, and `requires_reasoning` flags.

Coding detection uses explicit actions such as implementing, writing, fixing,
debugging, refactoring, or optimizing together with a code artifact or
programming-language context. This keeps requests such as “Create a class
schedule” general while recognizing short requests such as “Fix this bug in my
code.”

The analyzer separates two kinds of mathematics:

- **Simple arithmetic** is a direct numeric operation such as “2 + 2” or
  “15 multiplied by 23”. It routes to the cheap model because it is a single
  deterministic calculation, not a reasoning task.
- **Advanced or multi-step mathematics** includes roots, primes, equations,
  calculus, matrices, probability, geometry, and sequenced calculations. It
  sets both `requires_math` and `requires_reasoning`, so it routes to the
  expensive model.

Reasoning cues are explicit: comparisons, evaluations, trade-offs, pros/cons,
decision questions, causal impact, and similar analysis requests. A bare “why”
does not automatically make a query complex, so simple factual explanations
such as “Why is the sky blue?” stay on the cheap model.

The router uses this policy and returns an explainable reason:

| Condition | Model | Routing reason |
|---|---|---|
| Coding required | expensive | `coding_required` |
| Reasoning and math required | expensive | `mathematical_reasoning_required` |
| Reasoning required | expensive | `reasoning_required` |
| Simple arithmetic | cheap | `simple_arithmetic` |
| Complexity threshold exceeded | expensive | `complexity_threshold_exceeded` |
| Otherwise | cheap | `general_query` |

The routing benchmark contains 48 examples: 13 expect cheap and 35 expect
expensive. After correcting the `rc-021` label, accuracy is `48/48` (`100%`).
Before the analyzer/router improvements it was `40/48` (`83.3%`); before the
label correction but after the router changes it was `47/48` (`97.9%`).

The `rc-021` label was corrected from expensive to cheap because “Calculate 15
multiplied by 23.” is direct multiplication and follows the deliberate
simple-arithmetic policy. No other benchmark labels were changed. Historical
benchmark JSON results remain untouched under `experiments/results/`; the
corrected run is saved separately.

The analyzer is lexical and curated. It can miss unfamiliar phrasing or
domain-specific reasoning, and the benchmark is small and human-authored.
Routing decisions are engineering heuristics, not a claim of general semantic
understanding.

## Semantic cache validation

A semantic-cache candidate is not trusted based on embedding similarity alone.
`QueryValidator` applies deterministic checks in this exact order:

`NUMBER_MISMATCH → ACTION_REVERSAL → NEGATION_CONFLICT → ENTITY_MISMATCH → INTENT_MISMATCH → ACCEPTED`

- **Numeric mismatch:** extracted numeric values must match between the incoming
  and cached queries.
- **Action reversal:** curated action phrases are compared against a curated
  conflict set, such as enable/disable, increase/decrease, or import/export.
- **Negation conflict:** explicit negation must agree after harmless
  meta-negation phrases such as "I don't know" or "no problem" are ignored.
- **Entity mismatch:** high-confidence entity-like tokens are extracted while
  stopwords are excluded; recognized entities and aliases are normalized and
  compared. Rejection occurs only when both queries contain recognized entities
  and the sets differ.
- **Intent/attribute mismatch:** a small canonical attribute vocabulary
  (`capital`, `creation_time`, `creator`, `location`, `market_cap`,
  `population`, `price`) is extracted. Rejection occurs only when both queries
  contain recognized attributes and the exact tag sets differ.
- **Clause-boundary-aware attribute extraction:** attribute normalization
  preserves sentence punctuation so a pattern such as "when ... created" cannot
  span separate clauses. Parenthetical forms such as "When, exactly, was Python
  created?" are still recognized.

One-sided attribute extraction is accepted by design: validation only compares
attributes when both queries contain recognized tags.

These are deterministic lexical heuristics with a curated vocabulary. They are
not a general-purpose semantic entailment or NLI model, and they do not cover
arbitrary paraphrases, entities, or action pairs.

## Benchmarks

The benchmark suite is standalone under `experiments/`. Each script can be run
independently, and benchmark runs do not configure a telemetry repository.
Scripts that use Qdrant run against temporary isolated collections, so
production Qdrant and SQLite data are not modified. Machine-readable results are
written to `experiments/results/`, which is git-ignored.

### Cache quality

Cache quality is evaluated on two labelled datasets:

| Dataset | Pairs | Candidates | Final TP | Final FP | Final FN | Precision | Recall | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 82 | 38 | 24 | 0 | 13 | 100% | 64.9% | 46.3% |
| Expanded | 118 | 50 | 30 | 0 | 18 | 100% | 62.5% | 42.4% |

Coverage is the share of pairs for which retrieval returned a candidate above
the similarity threshold. Retrieval quality and final acceptance quality are
reported separately. The expanded run has one known equivalent-pair false
rejection, `cq-117`, but no final false positives. See
[docs/benchmarks.md](docs/benchmarks.md) for the full methodology, category
results, error analysis, and that limitation.

Reproduce the two evaluations without overwriting historical results:

```bash
# Original 82-pair evaluation
uv run python experiments/benchmark_cache_quality.py \
  --dataset experiments/data/cache_pairs.jsonl \
  --output-name benchmark_cache_quality_current

# Expanded 118-pair evaluation
uv run python experiments/benchmark_cache_quality.py \
  --dataset experiments/data/cache_pairs_expanded.jsonl \
  --output-name benchmark_cache_quality_expanded
```

The cache-quality script defaults to `experiments/data/cache_pairs.jsonl` and
the output name `benchmark_cache_quality`. Use explicit names when preserving
historical results.

Other benchmark scripts:

```bash
uv run python experiments/benchmark_cache_performance.py
uv run python experiments/benchmark_routing.py
uv run python experiments/benchmark_cost_impact.py
uv run python experiments/benchmark_end_to_end.py
```

Labeled datasets live in `experiments/data/`:

- `cache_pairs.jsonl` contains 82 labeled positive/negative query pairs across
  paraphrase, same-intent, negation, harmless-negation, action-reversal,
  same-entity-different-action, number-change, entity-change,
  related-not-equivalent, and unrelated categories.
- `cache_pairs_expanded.jsonl` contains all 82 original pairs unchanged plus 36
  additional pairs covering same-entity/different-intent, cross-clause
  contamination, equivalent paraphrases, and representative safety categories.
- `routing_cases.jsonl` contains 48 general, coding, mathematical, and
  reasoning examples with expected cheap/expensive routes, including cases that
  stress rule boundaries.
- `e2e_queries.jsonl` contains 20 representative end-to-end queries.

Benchmark meanings:

- **Cache quality** evaluates embedding retrieval and final cache acceptance
  separately. Embedding retrieval applies the configured similarity threshold;
  final acceptance also applies `QueryValidator`. The validator checks numeric
  consistency, curated action conflicts, negation, entity changes, and
  intent/attribute changes while ignoring harmless meta-negation phrases such as
  "I don't know" and "no problem". It reports precision, recall, F1,
  confusion-matrix counts, per-category results, validation reasons, and
  candidate coverage.
- **Cache performance** reports embedding initialization, first lookup latency,
  and warm lookup mean, p50, p95, minimum, and maximum. Lookup timings include
  FastEmbed inference and Qdrant search, but exclude model and collection
  initialization.
- **Routing** evaluates the existing rule-based analyzer/router with accuracy,
  confusion matrix, route distribution, per-category accuracy, and
  misclassified examples.
- **Cost impact** compares a no-cache baseline against accepted cache hits using
  existing approximate model prices, routing, cost estimation, and mock-provider
  token counts. It reports arithmetic avoided cost separately from cost
  attributed to unsafe false-positive hits.
- **End-to-end** measures cache miss, cache hit, and cache-disabled
  `RequestService.process` wall-clock latency, p50/p95, routing/model
  distribution, estimated cost, and verifies that accepted hits bypass model
  execution.

These are engineering benchmarks, not production measurements. Cache labels are
human-authored, the workload is small, and the mock-provider latency is
simulated. Estimated costs are approximate and are not provider invoices.

`QueryValidator` is lexical and conservative. It catches the curated cases
above, but it does not resolve arbitrary paraphrases, unseen action pairs, or
general entity changes. Retrieval coverage is also limited at the configured
threshold. See [Known limitations](#known-limitations) below.

## Architecture

The request path is:

1. Receive the query through the FastAPI chat endpoint.
2. If caching is enabled, search the Qdrant-backed semantic cache.
3. If a candidate is above the similarity threshold, validate it with
   `QueryValidator`.
4. Return the cached response when validation accepts it; otherwise continue as
   a cache miss.
5. Analyze the query and select the cheap or expensive model.
6. Execute the selected model through the provider abstraction.
7. Estimate approximate request cost from token counts and configured model
   prices.
8. Store the generated response in the semantic cache when caching is enabled.
9. Persist request telemetry to SQLite.

Accepted cache hits bypass model execution, token accounting, and cost
estimation. Cache lookup, validation, and storage failures are handled
fail-open: the request continues without a cache hit or without caching the new
response, as applicable.

Module layout:

- `api/` contains the FastAPI routes, response schemas, and dependency
  providers.
- `main.py` defines the FastAPI application and lifespan-managed shared
  services.
- `services/request_service.py` orchestrates cache lookup, validation,
  routing, model execution, cost estimation, and telemetry recording.
- `services/semantic_cache.py` provides Qdrant-backed semantic caching.
- `services/embeddings.py` provides embedding support.
- `services/query_validator.py` applies deterministic cache-candidate
  validation.
- `services/query_analyzer.py`, `services/model_router.py`, and
  `services/routing_service.py` handle query analysis and model selection.
- `services/model_executor.py` dispatches to the selected provider.
- `services/llm_provider.py` and `services/mock_llm_provider.py` define the
  provider abstraction and mock implementations.
- `services/cost_estimator.py` estimates token-based inference costs.
- `database/telemetry.py` and `database/telemetry_repository.py` persist
  request telemetry in SQLite.
- `dashboard/data.py` loads telemetry from SQLite and calculates dashboard
  metrics.
- `dashboard/app.py` renders the read-only Streamlit dashboard.

## Known limitations

- Retrieval coverage is limited at the current `0.90` similarity threshold;
  candidate coverage was 46.3% on the original dataset and 42.4% on the
  expanded dataset.
- Final cache recall was 64.9% on the original dataset and 62.5% on the
  expanded dataset.
- Attribute extraction uses a deliberately small curated vocabulary.
- One-sided attribute extraction is conservative: when only one query has a
  recognized attribute, the validator does not reject on intent grounds.
- Multi-attribute requests can be rejected by exact tag-set comparison.
- Action and entity validation rely on curated deterministic patterns, not
  general semantic understanding.
- Mock inference does not represent real provider latency or actual provider
  costs.
- Estimated costs use illustrative model pricing and are not invoices.
- The benchmark datasets are hand-labelled and relatively small.
- The implementation is not production-ready and does not claim general
  semantic correctness.

## Tests

```bash
uv run pytest -v --ignore=experiments
```
