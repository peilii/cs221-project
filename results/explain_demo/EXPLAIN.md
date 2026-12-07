# What the learned policy does

Model `results/throughput_synthetic_v2/cem_model.json`, 20P/10D, 512 in flight, trace `test_trace.jsonl`; 1993 routing decisions.

## Agreement with simple rules

| rule | share of decisions where the learned policy picks the same worker |
|---|---|
| most cached prefix | 93% |
| least queued prefill | 28% |
| Dynamo default cost (uncached + queued) | 42% |

## Exchange rate (local slopes of the learned cost at real candidate states)

- 1k more cached tokens is worth **16.18k** queued prefill tokens (interquartile 11.80–30.12). Dynamo's default: 1.00.
- One more active request costs as much as -1.09k queued prefill tokens (interquartile -1.42–2.20).
- More queued prefill raises the cost in 81% of states; more cached prefix lowers it in 95%.

## When the best-cached worker is not the least-loaded one

777 decisions had that conflict.

| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |
|---|---|---|---|---|---|
| 0–2 | 66 | 94% | 2% | 5% | 17.7 |
| 2–5 | 40 | 98% | 0% | 2% | 16.6 |
| 5–10 | 60 | 98% | 0% | 2% | 18.9 |
| 10–20 | 116 | 92% | 3% | 5% | 18.4 |
| 20–40 | 232 | 80% | 12% | 8% | 17.4 |
| 40–80 | 156 | 80% | 9% | 11% | 17.7 |
| ≥80 | 107 | 62% | 19% | 20% | 7.2 |

![cost contour](cost_contour.png)