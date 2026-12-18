# Hubness diagnostic: e5-large | docs=ar | queries=en | token-256 ov=0.0 | split=test | title=False

- queries: 471; chunks: 6838; docs: 188
- hit@10: 0.911; hit@20: 0.945

## Rank of the gold law (fraction of queries)

| rank | share |
|---|---|
| 1 | 0.616 |
| 2-5 | 0.242 |
| 6-10 | 0.053 |
| 11-20 | 0.034 |
| 21-50 | 0.034 |
| >50/not found | 0.021 |

## Hubness (top-10 slots)

- the 20 most-retrieved chunks fill 8.1% of all top-10 slots (uniform would be 0.29%)
- chunks never in any top-10: 63.2%
- Gini of top-10 occurrence counts: 0.767
- most-retrieved chunk appears for 36 of 471 queries

## Failing queries (gold not in top-10)

- count: 42
- mean share of top-10 held by ONE document: 0.35 (a high value = a block of chunks from one law sits in front)
- share of tiny (<32 tok) chunks in top-10: failures 0.010 vs successes 0.003

Read hubs.csv first (what ARE the hub chunks?), then failures.csv (top1_text).
Typical findings: headings/definitions/enacting clauses, boilerplate, one big code with many near-identical articles, or tail fragments left by hard splits.