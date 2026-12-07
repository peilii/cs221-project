# What the learned policy does

Model `results/throughput_synthetic_v2/supervised_model.json`, 20P/10D, 512 in flight, trace `test_trace.jsonl`; 1993 routing decisions.

## Agreement with simple rules

| rule | share of decisions where the learned policy picks the same worker |
|---|---|
| most cached prefix | 77% |
| least queued prefill | 41% |
| Dynamo default cost (uncached + queued) | 48% |

## Exchange rate (local slopes of the learned cost at real candidate states)

- 1k more cached tokens is worth **4.08k** queued prefill tokens (interquartile -0.30–13.85). Dynamo's default: 1.00.
- One more active request costs as much as -2.05k queued prefill tokens (interquartile -6.15–-0.16).
- More queued prefill raises the cost in 93% of states; more cached prefix lowers it in 70%.

## When the best-cached worker is not the least-loaded one

775 decisions had that conflict.

| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |
|---|---|---|---|---|---|
| 0–2 | 46 | 48% | 28% | 24% | 13.1 |
| 2–5 | 59 | 56% | 24% | 20% | 15.9 |
| 5–10 | 89 | 46% | 39% | 15% | 11.3 |
| 10–20 | 160 | 50% | 32% | 18% | 16.6 |
| 20–40 | 221 | 50% | 32% | 18% | 16.4 |
| 40–80 | 142 | 47% | 28% | 25% | 18.7 |
| ≥80 | 58 | 22% | 53% | 24% | 16.9 |

![cost contour](cost_contour.png)