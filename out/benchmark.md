# Benchmark results

25 questions · generator = MODEL_STRONG (`gemini-3.5-flash-lite`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 2 / 10 · fast 0.1 / 0.5

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 22% | 0% | 3.95 | 1.0 | 41 / 84 | 0.0009 | 0 |
| flat | 56% | 93% | 5.98 | 1.0 | 1057 / 63 | 0.0027 | 0 |
| agentic | 67% | 89% | 14.42 | 2.2 | 2328 / 92 | 0.0026 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic |
|---|---|---|---|
| aggregation (n=2) | 25% | 50% | 0% |
| conflict (n=1) | 0% | 0% | 100% |
| cross_component (n=3) | 33% | 67% | 100% |
| multi_hop (n=4) | 25% | 75% | 100% |
| single_hop (n=13) | 15% | 46% | 57% |
| unanswerable (n=2) | 50% | 100% | – |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 22 | 33314 / 17914 | 89.4 | 0.2458 |
| graph | 100 | 119280 / 25449 | 354.4 | 0.493 |

## Per-question scores

| id | type | closed_book | flat | agentic |
|---|---|---|---|---|
| q01 | single_hop | 0.0 | 0.0 | 0.0 |
| q02 | single_hop | 0.0 | 0.0 | 1.0 |
| q03 | single_hop | 0.0 | 0.0 | 1.0 |
| q04 | single_hop | 0.0 | 0.0 | 0.0 |
| q05 | single_hop | 0.0 | 1.0 | 1.0 |
| q06 | multi_hop | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 1.0 | 0.0 |
| q08 | single_hop | 0.0 | 0.0 | 0.0 |
| q09 | cross_component | 0.0 | 0.0 | 1.0 |
| q10 | cross_component | 0.0 | 1.0 | 1.0 |
| q11 | conflict | 0.0 | 0.0 | 1.0 |
| q12 | single_hop | 0.0 | 1.0 | 1.0 |
| q13 | single_hop | 1.0 | 1.0 | – |
| q14 | cross_component | 1.0 | 1.0 | – |
| q15 | single_hop | 0.0 | 1.0 | – |
| q16 | single_hop | 0.0 | 0.0 | – |
| q17 | multi_hop | 0.0 | 1.0 | – |
| q18 | multi_hop | 0.0 | 0.0 | – |
| q19 | single_hop | 1.0 | 0.0 | – |
| q20 | single_hop | 0.0 | 1.0 | – |
| q21 | aggregation | 0.5 | 0.0 | – |
| q22 | single_hop | 0.0 | 1.0 | – |
| q23 | multi_hop | 0.0 | 1.0 | – |
| q24 | unanswerable | 1.0 | 1.0 | – |
| q25 | unanswerable | 0.0 | 1.0 | – |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
