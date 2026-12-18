# Hubness diagnostic: e5-large | docs=ar | queries=en | token-128 ov=0.0 | split=test | title=False

- queries: 471; chunks: 15144; docs: 188
- hit@10: 0.919; hit@20: 0.960

## Rank of the gold law (fraction of queries)

| rank | share |
|---|---|
| 1 | 0.631 |
| 2-5 | 0.227 |
| 6-10 | 0.062 |
| 11-20 | 0.040 |
| 21-50 | 0.021 |
| >50/not found | 0.019 |

## Hubness (top-10 slots)

- the 20 most-retrieved chunks fill 4.0% of all top-10 slots (uniform would be 0.13%)
- chunks never in any top-10: 78.4%
- Gini of top-10 occurrence counts: 0.838
- most-retrieved chunk appears for 19 of 471 queries

## Failing queries (gold not in top-10)

- count: 38
- mean share of top-10 held by ONE document: 0.38 (a high value = a block of chunks from one law sits in front)
- share of tiny (<32 tok) chunks in top-10: failures 0.005 vs successes 0.009

Read hubs.csv first (what ARE the hub chunks?), then failures.csv (top1_text).
Typical findings: headings/definitions/enacting clauses, boilerplate, one big code with many near-identical articles, or tail fragments left by hard splits.