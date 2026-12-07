# What the learned policy does

Model `results/throughput_synthetic_v2/cem_model.json`, 20P/10D, 512 in flight, trace `test_trace.jsonl`; 1993 routing decisions.

## Agreement with simple rules

| rule | share of decisions where the learned policy picks the same worker |
|---|---|
| most cached prefix | 94% |
| least queued prefill | 27% |
| Dynamo default cost (uncached + queued) | 41% |

## Exchange rate (local slopes of the learned cost at real candidate states)

- 1k more cached tokens is worth **15.90k** queued prefill tokens (interquartile 11.52–29.54). Dynamo's default: 1.00.
- One more active request costs as much as -1.09k queued prefill tokens (interquartile -1.42–2.21).
- More queued prefill raises the cost in 81% of states; more cached prefix lowers it in 94%.

## When the best-cached worker is not the least-loaded one

760 decisions had that conflict.

| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |
|---|---|---|---|---|---|
| 0–2 | 93 | 90% | 8% | 2% | 16.4 |
| 2–5 | 30 | 90% | 7% | 3% | 15.9 |
| 5–10 | 55 | 98% | 2% | 0% | 21.0 |
| 10–20 | 97 | 94% | 4% | 2% | 17.4 |
| 20–40 | 236 | 83% | 9% | 8% | 16.9 |
| 40–80 | 134 | 80% | 7% | 13% | 17.9 |
| ≥80 | 115 | 74% | 10% | 16% | 7.7 |

![cost contour](cost_contour.png)