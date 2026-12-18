# Hubness diagnostic: e5-large | docs=en | queries=ar | token-128 ov=0.0 | split=test | title=False

- queries: 471; chunks: 16514; docs: 188
- hit@10: 0.860; hit@20: 0.907

## Rank of the gold law (fraction of queries)

| rank | share |
|---|---|
| 1 | 0.554 |
| 2-5 | 0.255 |
| 6-10 | 0.051 |
| 11-20 | 0.047 |
| 21-50 | 0.047 |
| >50/not found | 0.047 |

## Hubness (top-10 slots)

- the 20 most-retrieved chunks fill 8.7% of all top-10 slots (uniform would be 0.12%)
- chunks never in any top-10: 83.7%
- Gini of top-10 occurrence counts: 0.896
- most-retrieved chunk appears for 83 of 471 queries

## Failing queries (gold not in top-10)

- count: 66
- mean share of top-10 held by ONE document: 0.31 (a high value = a block of chunks from one law sits in front)
- share of tiny (<32 tok) chunks in top-10: failures 0.002 vs successes 0.001

Read hubs.csv first (what ARE the hub chunks?), then failures.csv (top1_text).
Typical findings: headings/definitions/enacting clauses, boilerplate, one big code with many near-identical articles, or tail fragments left by hard splits.