# What the learned policy does

Model `results/throughput_v4_w0.1/cem_model.json`, 20P/10D, 512 in flight, trace `test_trace.jsonl`; 1993 routing decisions.

## Agreement with simple rules

| rule | share of decisions where the learned policy picks the same worker |
|---|---|
| most cached prefix | 97% |
| least queued prefill | 20% |
| Dynamo default cost (uncached + queued) | 30% |

## Exchange rate (local slopes of the learned cost at real candidate states)

- 1k more cached tokens is worth **7.91k** queued prefill tokens (interquartile 6.83–16.41). Dynamo's default: 1.00.
- One more active request costs as much as 3.93k queued prefill tokens (interquartile 3.70–3.93).
- More queued prefill raises the cost in 100% of states; more cached prefix lowers it in 100%.

## When the best-cached worker is not the least-loaded one

796 decisions had that conflict.

| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |
|---|---|---|---|---|---|
| 0–2 | 27 | 85% | 4% | 11% | 18.4 |
| 2–5 | 41 | 95% | 0% | 5% | 6.7 |
| 5–10 | 56 | 95% | 4% | 2% | 16.9 |
| 10–20 | 107 | 97% | 1% | 2% | 11.3 |
| 20–40 | 307 | 94% | 1% | 5% | 17.4 |
| 40–80 | 236 | 89% | 3% | 8% | 15.9 |
| ≥80 | 22 | 82% | 14% | 5% | 17.2 |

![cost contour](cost_contour.png)