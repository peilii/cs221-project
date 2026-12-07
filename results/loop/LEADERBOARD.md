
## r1_A_p90, r1_B_p50p90

| run | policy | selection score | throughput vs kv_default (mean) | (worst condition) | p50 TTFT | p90 TTFT |
|---|---|---|---|---|---|---|
| r1_A_p90 | kv_default | nan | +nan% | +nan% | +0.0% | +0.0% |
| r1_A_p90 | two_tier | nan | +nan% | +nan% | -4.3% | +10.2% |
| r1_A_p90 | tuned_default | nan | +nan% | +nan% | -3.7% | -0.4% |
| r1_A_p90 | init_model | nan | +nan% | +nan% | +5.4% | +30.6% |
| r1_A_p90 | current_best_v4 | nan | +nan% | +nan% | -2.6% | +0.8% |
| r1_A_p90 | previous_v2 | nan | +nan% | +nan% | +5.3% | +31.0% |
| r1_A_p90 | cem_throughput | nan | +nan% | +nan% | -5.8% | -0.9% |
| r1_B_p50p90 | kv_default | nan | +nan% | +nan% | +0.0% | +0.0% |
| r1_B_p50p90 | two_tier | nan | +nan% | +nan% | -4.2% | +10.3% |
| r1_B_p50p90 | tuned_default | nan | +nan% | +nan% | -3.5% | -0.5% |
| r1_B_p50p90 | init_model | nan | +nan% | +nan% | +5.9% | +30.8% |
| r1_B_p50p90 | current_best_v4 | nan | +nan% | +nan% | -2.7% | +0.6% |
| r1_B_p50p90 | previous_v2 | nan | +nan% | +nan% | +5.3% | +30.9% |
| r1_B_p50p90 | cem_throughput | nan | +nan% | +nan% | -3.1% | +0.2% |

## r1_val

| run | policy | selection score | throughput vs kv_default (mean) | (worst condition) | p50 TTFT | p90 TTFT |
|---|---|---|---|---|---|---|
| r1_val | previous_v2 | 1.2531 | +26.1% | -0.7% | -42.2% | +5.2% |
| r1_val | r1_B_p50p90 | 1.1819 | +18.2% | -0.9% | -30.7% | -4.6% |
| r1_val | r1_A_p90 | 1.1758 | +17.6% | -0.8% | -31.7% | -5.4% |
| r1_val | balanced_v4 | 1.1752 | +17.5% | -2.1% | -31.3% | -4.2% |
| r1_val | tuned_default | 1.1494 | +14.9% | -0.0% | -29.8% | -4.0% |
| r1_val | two_tier | 1.1424 | +14.6% | -0.0% | -29.0% | +2.6% |
| r1_val | kv_default | 1.0000 | +0.0% | +0.0% | +0.0% | +0.0% |

## r2_agentx

| run | policy | selection score | throughput vs kv_default (mean) | (worst condition) | p50 TTFT | p90 TTFT |
|---|---|---|---|---|---|---|
| r2_agentx | kv_default | 1.0000 | +0.0% | +0.0% | +0.0% | +0.0% |
| r2_agentx | tuned_default | 0.9951 | -0.1% | -0.4% | +0.2% | -15.6% |
| r2_agentx | previous_v2 | 0.9694 | +0.4% | +0.2% | +5.3% | +28.4% |
| r2_agentx | balanced_v4 | 0.9657 | +0.1% | -0.5% | +4.7% | +25.1% |
| r2_agentx | cem_throughput | 0.9651 | +0.3% | +0.2% | +3.6% | +27.5% |
| r2_agentx | init_model | 0.9621 | +0.0% | -0.9% | +4.5% | +27.4% |
| r2_agentx | two_tier | 0.9212 | -0.4% | -1.4% | +6.6% | +68.6% |

## r3_mixed_from_balanced, r3_mixed_from_default

| run | policy | selection score | throughput vs kv_default (mean) | (worst condition) | p50 TTFT | p90 TTFT |
|---|---|---|---|---|---|---|
| r3_mixed_from_balanced | previous_v2 | 1.2010 | +21.3% | -0.8% | -33.7% | +8.0% |
| r3_mixed_from_default | previous_v2 | 1.1947 | +20.7% | -0.6% | -34.1% | +8.0% |
| r3_mixed_from_balanced | init_model | 1.1392 | +14.5% | -0.6% | -27.1% | +0.1% |
| r3_mixed_from_default | balanced_v4 | 1.1385 | +14.4% | -1.0% | -26.7% | +0.6% |
| r3_mixed_from_balanced | balanced_v4 | 1.1375 | +14.2% | -1.3% | -26.3% | -0.9% |
| r3_mixed_from_balanced | agentx_r2 | 1.1374 | +14.1% | -1.1% | -25.9% | -1.7% |
| r3_mixed_from_default | agentx_r2 | 1.1352 | +14.0% | -1.4% | -24.9% | -0.3% |
| r3_mixed_from_balanced | cem_throughput | 1.1330 | +13.7% | -1.0% | -25.3% | -0.3% |
| r3_mixed_from_balanced | tuned_default | 1.1252 | +12.6% | -0.4% | -26.1% | -5.0% |
| r3_mixed_from_default | tuned_default | 1.1248 | +12.5% | -0.1% | -26.8% | -5.6% |
| r3_mixed_from_default | two_tier | 1.1083 | +11.9% | -0.9% | -23.7% | +9.0% |
| r3_mixed_from_balanced | two_tier | 1.1080 | +11.9% | -1.2% | -24.4% | +9.2% |
| r3_mixed_from_default | cem_throughput | 1.0915 | +9.5% | -0.6% | -20.6% | -0.9% |
| r3_mixed_from_balanced | kv_default | 1.0000 | +0.0% | +0.0% | +0.0% | +0.0% |
| r3_mixed_from_default | kv_default | 1.0000 | +0.0% | +0.0% | +0.0% | +0.0% |
| r3_mixed_from_default | init_model | 0.9914 | -0.1% | -4.3% | +3.2% | +3.3% |
