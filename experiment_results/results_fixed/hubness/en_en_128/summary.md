# Hubness diagnostic: e5-large | docs=en | queries=en | token-128 ov=0.0 | split=test | title=False

- queries: 471; chunks: 16514; docs: 188
- hit@10: 0.909; hit@20: 0.941

## Rank of the gold law (fraction of queries)

| rank | share |
|---|---|
| 1 | 0.620 |
| 2-5 | 0.225 |
| 6-10 | 0.064 |
| 11-20 | 0.032 |
| 21-50 | 0.032 |
| >50/not found | 0.028 |

## Hubness (top-10 slots)

- the 20 most-retrieved chunks fill 5.5% of all top-10 slots (uniform would be 0.12%)
- chunks never in any top-10: 81.9%
- Gini of top-10 occurrence counts: 0.875
- most-retrieved chunk appears for 31 of 471 queries

## Failing queries (gold not in top-10)

- count: 43
- mean share of top-10 held by ONE document: 0.40 (a high value = a block of chunks from one law sits in front)
- share of tiny (<32 tok) chunks in top-10: failures 0.000 vs successes 0.001

Read hubs.csv first (what ARE the hub chunks?), then failures.csv (top1_text).
Typical findings: headings/definitions/enacting clauses, boilerplate, one big code with many near-identical articles, or tail fragments left by hard splits.