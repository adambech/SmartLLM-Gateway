# Cache Quality Benchmarks

## Scope

The cache-quality benchmark measures two separate questions:

1. **Retrieval quality:** does the embedding model return a cached query above
   the configured similarity threshold?
2. **End-to-end cache acceptance quality:** after retrieval, does
   `QueryValidator` accept equivalent pairs and reject non-equivalent pairs?

The validator can only act on candidates that retrieval returns. A
non-equivalent pair below the similarity threshold is a retrieval miss, not
evidence that the validator correctly rejected it.

## Configuration

- Embedding model: `BAAI/bge-large-en-v1.5`
- Embedding dimensions: `1024`
- Similarity threshold: `0.90`
- Vector store: temporary, isolated Qdrant collections
- Validator: deterministic `QueryValidator`
- Model execution: mock providers only

The benchmark does not use production Qdrant storage or the production SQLite
telemetry database.

## Datasets

- `experiments/data/cache_pairs.jsonl`: 82 pairs, 37 equivalent and 45
  non-equivalent.
- `experiments/data/cache_pairs_expanded.jsonl`: 118 pairs, 48 equivalent and
  70 non-equivalent. It contains all 82 original pairs unchanged plus 36
  additional labelled pairs covering same-entity/different-intent,
  cross-clause contamination, equivalent paraphrases, and representative safety
  categories.

## Reproducing the Evaluations

The cache-quality script accepts `--dataset` and `--output-name`. Its defaults
are `experiments/data/cache_pairs.jsonl` and the output name
`benchmark_cache_quality`. Use explicit output names when preserving historical
results.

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

Results are written to:

- `experiments/results/benchmark_cache_quality_current.json`
- `experiments/results/benchmark_cache_quality_expanded.json`

Historical result files under `experiments/results/` are not overwritten by
these commands.

## Original Dataset: 82 Pairs

Dataset: 37 equivalent and 45 non-equivalent pairs. Retrieval returned a
candidate for 38 pairs, for candidate coverage of 46.3%.

| Measure | Embedding retrieval | Final cache acceptance |
|---|---:|---:|
| TP | 24 | 24 |
| FP | 14 | 0 |
| TN | 31 | 45 |
| FN | 13 | 13 |
| Precision | 63.2% | 100% |
| Recall | 64.9% | 64.9% |
| F1 | 64.0% | 78.7% |
| Accuracy | 67.1% | 84.1% |

Validation reasons:

- `accepted`: 24
- `no_candidate_above_threshold`: 44
- `negation_conflict`: 9
- `action_reversal`: 2
- `number_mismatch`: 2
- `entity_mismatch`: 1

The 13 equivalent pairs that were not accepted were all retrieval misses. The
validator rejected no retrieved equivalent candidates on this dataset. All 14
retrieved non-equivalent candidates were rejected.

## Expanded Dataset: 118 Pairs

Dataset: 48 equivalent and 70 non-equivalent pairs. Retrieval returned a
candidate for 50 pairs, for candidate coverage of 42.4%.

| Measure | Embedding retrieval | Final cache acceptance |
|---|---:|---:|
| TP | 31 | 30 |
| FP | 19 | 0 |
| TN | 51 | 70 |
| FN | 17 | 18 |
| Precision | 62.0% | 100% |
| Recall | 64.6% | 62.5% |
| F1 | 63.3% | 76.9% |
| Accuracy | 69.5% | 84.7% |

Validation reasons:

- `accepted`: 30
- `no_candidate_above_threshold`: 68
- `negation_conflict`: 11
- `intent_mismatch`: 3
- `number_mismatch`: 3
- `action_reversal`: 2
- `entity_mismatch`: 1

The 18 final false negatives are 17 retrieval misses plus one validator
rejection. All 19 retrieved non-equivalent candidates were rejected.

### Expanded Category Results

| Category | N | Retrieval TP | Retrieval FP | Retrieval TN | Retrieval FN | Final TP | Final FP | Final TN | Final FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| action_reversal | 11 | 0 | 0 | 11 | 0 | 0 | 0 | 11 | 0 |
| cross_clause_contamination | 10 | 0 | 1 | 9 | 0 | 0 | 0 | 10 | 0 |
| entity_change | 6 | 0 | 1 | 5 | 0 | 0 | 0 | 6 | 0 |
| equivalent_paraphrase | 10 | 6 | 0 | 0 | 4 | 6 | 0 | 0 | 4 |
| negation | 11 | 0 | 11 | 0 | 0 | 0 | 0 | 11 | 0 |
| negation_harmless | 6 | 6 | 0 | 0 | 0 | 5 | 0 | 0 | 1 |
| number_change | 6 | 0 | 3 | 3 | 0 | 0 | 0 | 6 | 0 |
| paraphrase | 15 | 12 | 0 | 0 | 3 | 12 | 0 | 0 | 3 |
| related_not_equivalent | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 0 |
| same_entity_different_action | 6 | 0 | 1 | 5 | 0 | 0 | 0 | 6 | 0 |
| same_entity_different_intent | 10 | 0 | 2 | 8 | 0 | 0 | 0 | 10 | 0 |
| same_intent | 17 | 7 | 0 | 0 | 10 | 7 | 0 | 0 | 10 |
| unrelated | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 0 |

Coverage is uneven across categories. For example, only 1 of 10 cross-clause
contamination negatives and 2 of 10 same-entity/different-intent negatives were
retrieved. Those retrieved candidates were rejected, but the unretrieved pairs
do not demonstrate validator effectiveness. Action-reversal negatives were not
retrieved at all in this run.

## Interpreting the Metrics

- **Retrieval quality** is measured before the validator. Retrieval false
  positives are non-equivalent pairs above the similarity threshold. Retrieval
  false negatives are equivalent pairs below the threshold.
- **Validator quality** is measured on retrieved candidates. The validator can
  reject an unsafe candidate or accept a safe one, but it cannot recover a
  retrieval miss.
- **End-to-end cache acceptance quality** combines both stages. Final precision
  and recall describe the cache behavior a user would actually experience.
- **Candidate coverage** is the fraction of all pairs for which retrieval
  returned a candidate. Low coverage limits recall and limits how much of the
  validator's behavior the benchmark exercises.

Zero final false positives does not mean the cache is generally reliable.
Non-equivalent pairs that were never retrieved are not evidence of validator
correctness, and the datasets are small and hand-labelled.

## Error Analysis

Original dataset:

- Retrieval false positives: 14, dominated by negation pairs (10), with 2
  number changes, 1 entity change, and 1 same-entity/different-action pair.
- Final false positives: 0; the validator rejected all 14 retrieved
  non-equivalent candidates.
- Retrieval false negatives: 13, including 10 same-intent and 3 paraphrase
  pairs.

Expanded dataset:

- Retrieval false positives: 19, dominated by negation pairs (11), with 3
  number changes, 1 entity change, 1 same-entity/different-action pair, 2
  same-entity/different-intent pairs, and 1 cross-clause contamination pair.
- Final false positives: 0; the validator rejected all 19 retrieved
  non-equivalent candidates.
- Retrieval false negatives: 17, including 10 same-intent, 3 paraphrase, and 4
  equivalent-paraphrase pairs.
- Final false negatives: 18, the 17 retrieval misses plus one validator
  rejection described below.

## Known Limitation: cq-117

`cq-117` is an equivalent paraphrase in the expanded dataset:

- Query A: "I can't figure out how to export my data."
- Query B: "How do I export my data?"
- Similarity: `0.9324`
- Validation result: rejected as `negation_conflict`

This is a false rejection, not an unsafe cache acceptance. It reduces recall by
one pair but does not create an incorrect cache hit. The harmless-negation
handling does not recognize the phrase "can't figure out" as harmless in this
context.

## Historical Comparison

The current original 82-pair result matches the historical
`benchmark_cache_quality_entity_validation.json` result exactly.

| Result | N | Final TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `before_validation_extended` | 82 | 24 | 12 | 33 | 13 | 66.7% | 64.9% | 65.8% |
| `after_validation` | 82 | 24 | 1 | 44 | 13 | 96.0% | 64.9% | 77.4% |
| `entity_validation` | 82 | 24 | 0 | 45 | 13 | 100% | 64.9% | 78.7% |
| `current` | 82 | 24 | 0 | 45 | 13 | 100% | 64.9% | 78.7% |

## Limitations

- Retrieval coverage is limited at the `0.90` threshold.
- Final recall is approximately 63% on the expanded dataset.
- Attribute vocabulary is intentionally limited.
- One-sided attribute extraction is conservative and accepts cases where only
  one query has a recognized attribute.
- Multi-attribute requests can be rejected by exact tag-set comparison.
- Action and entity validation rely on curated deterministic patterns.
- Mock inference does not represent real provider latency or actual provider
  costs.
- Estimated costs use illustrative model pricing.
- The datasets are hand-labelled and relatively small.
- These results do not establish production readiness or general semantic
  correctness.
