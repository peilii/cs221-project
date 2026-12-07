# What the learned policy does

Model `results/throughput_synthetic_v2/cem_model.json`, 20P/10D, 512 in flight, trace `test_trace.jsonl`; 1993 routing decisions.

## Agreement with simple rules

| rule | share of decisions where the learned policy picks the same worker |
|---|---|
| most cached prefix | 94% |
| least queued prefill | 26% |
| Dynamo default cost (uncached + queued) | 38% |

## Exchange rate (local slopes of the learned cost at real candidate states)

- 1k more cached tokens is worth **16.31k** queued prefill tokens (interquartile 11.73–29.88). Dynamo's default: 1.00.
- One more active request costs as much as -1.09k queued prefill tokens (interquartile -1.42–1.62).
- More queued prefill raises the cost in 81% of states; more cached prefix lowers it in 94%.

## When the best-cached worker is not the least-loaded one

771 decisions had that conflict.

| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |
|---|---|---|---|---|---|
| 0–2 | 85 | 89% | 9% | 1% | 11.8 |
| 2–5 | 28 | 89% | 4% | 7% | 14.6 |
| 5–10 | 33 | 100% | 0% | 0% | 14.8 |
| 10–20 | 104 | 90% | 4% | 6% | 16.9 |
| 20–40 | 237 | 88% | 4% | 8% | 18.9 |
| 40–80 | 167 | 83% | 8% | 8% | 17.9 |
| ≥80 | 117 | 72% | 10% | 18% | 7.7 |

![cost contour](cost_contour.png)