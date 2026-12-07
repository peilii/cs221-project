# Prompt tokens per steady-state request by source, AgentX test sessions, 512 sessions (thousands)

| configuration | local hit | tier served | conflict | capacity | compulsory | recomputed | mean TTFT ms |
|---|---|---|---|---|---|---|---|
| 20P/10D default | 100.82 | 0.00 | 2.49 | 0.00 | 5.40 | 7.89 | 230 |
| 8P/6D default | 97.99 | 0.00 | 3.42 | 0.01 | 5.49 | 8.91 | 526 |
| 8P/6D improved router | 100.41 | 0.00 | 1.03 | 0.00 | 5.57 | 6.60 | 315 |
| 8P/6D default + host tier & peer pulls | 97.71 | 3.73 | 0.00 | 0.00 | 5.59 | 5.59 | 290 |
| 6P/6D default | 84.56 | 0.00 | 12.47 | 6.21 | 5.65 | 24.33 | 5717 |
| 6P/6D default + host tier | 92.61 | 4.57 | 4.29 | 0.06 | 5.49 | 9.84 | 798 |

Checks per run (steady requests, without trace match, reused beyond blocks seen in the play):

- 20p10d_default_s0.json.gz: n=4484, unmatched=0, reused_beyond_seen=4
- 20p10d_default_s1.json.gz: n=4496, unmatched=0, reused_beyond_seen=3
- 8p6d_default_s0.json.gz: n=3642, unmatched=0, reused_beyond_seen=4
- 8p6d_default_s1.json.gz: n=3620, unmatched=0, reused_beyond_seen=4
- 8p6d_improved_s0.json.gz: n=3671, unmatched=0, reused_beyond_seen=4
- 8p6d_improved_s1.json.gz: n=3624, unmatched=0, reused_beyond_seen=4
- 8p6d_store_s0.json.gz: n=3673, unmatched=0, reused_beyond_seen=4
- 8p6d_store_s1.json.gz: n=3665, unmatched=0, reused_beyond_seen=4
- 6p6d_default_s0.json.gz: n=3209, unmatched=0, reused_beyond_seen=0
- 6p6d_default_s1.json.gz: n=3307, unmatched=0, reused_beyond_seen=1
- 6p6d_host_s0.json.gz: n=3633, unmatched=0, reused_beyond_seen=2
- 6p6d_host_s1.json.gz: n=3590, unmatched=0, reused_beyond_seen=3
