
**Warm hit rate (%), tokens >= 100**

| policy | 1 GB (9 slots) | 2 GB (19 slots) | 4 GB (39 slots) | 6 GB (59 slots) | 8 GB (79 slots) | 10 GB (99 slots) |
|---|---|---|---|---|---|---|
| LRU | 42.1 | 63.5 | 84.2 | 93.2 | 97.6 | 99.0 |
| LFU | 44.2 | 64.6 | 84.7 | 93.8 | 97.8 | 99.1 |
| LFU-aging | 45.4 | 66.0 | 85.7 | 94.3 | 97.9 | 99.1 |
| pinned | 9.5 | 18.6 | 40.3 | 58.8 | 74.2 | 87.7 |
| pinned+LRU | 26.4 | 50.9 | 74.2 | 87.6 | 95.1 | 98.8 |
| Belady | 61.8 | 79.7 | 92.5 | 97.2 | 98.9 | 99.2 |
| pinned-prompt | 27.2 | 42.6 | 61.8 | 74.9 | 84.7 | 91.8 |
| pinned-oracle | 45.3 | 66.2 | 86.2 | 95.0 | 98.6 | 99.8 |
| global-LRU | 39.8 | 61.3 | 84.7 | 93.7 | 98.1 | 99.2 |

**Cold-start hit rate (%), whole generation from an empty cache**

| policy | 1 GB (9 slots) | 2 GB (19 slots) | 4 GB (39 slots) | 6 GB (59 slots) | 8 GB (79 slots) | 10 GB (99 slots) |
|---|---|---|---|---|---|---|
| LRU | 42.1 | 63.5 | 83.5 | 92.1 | 96.0 | 97.2 |
| LFU | 44.2 | 64.4 | 84.1 | 92.7 | 96.1 | 97.2 |
| LFU-aging | 45.3 | 65.6 | 84.9 | 93.0 | 96.2 | 97.2 |
| pinned | 9.5 | 18.7 | 40.4 | 58.9 | 74.3 | 87.8 |
| pinned+LRU | 26.4 | 51.1 | 74.0 | 87.2 | 94.4 | 97.8 |
| Belady | 61.7 | 79.3 | 91.6 | 95.7 | 97.0 | 97.3 |
| pinned-prompt | 28.2 | 43.9 | 63.1 | 76.0 | 85.5 | 92.2 |
| pinned-oracle | 44.9 | 65.7 | 85.9 | 94.8 | 98.5 | 99.8 |
| global-LRU | 39.9 | 61.4 | 84.0 | 92.6 | 96.4 | 97.3 |

**Warm expert misses per token (all 30 layers; 240 selections/token)**

| policy | 1 GB (9 slots) | 2 GB (19 slots) | 4 GB (39 slots) | 6 GB (59 slots) | 8 GB (79 slots) | 10 GB (99 slots) |
|---|---|---|---|---|---|---|
| LRU | 139.0 | 87.6 | 38.0 | 16.2 | 5.8 | 2.3 |
| LFU | 134.0 | 84.9 | 36.7 | 14.8 | 5.3 | 2.2 |
| LFU-aging | 131.0 | 81.7 | 34.2 | 13.7 | 5.1 | 2.2 |
| pinned | 217.3 | 195.3 | 143.3 | 99.0 | 62.0 | 29.6 |
| pinned+LRU | 176.6 | 117.8 | 62.0 | 29.8 | 11.7 | 2.8 |
| Belady | 91.7 | 48.6 | 17.9 | 6.7 | 2.7 | 1.8 |
| pinned-prompt | 174.7 | 137.7 | 91.8 | 60.2 | 36.7 | 19.7 |
| pinned-oracle | 131.3 | 81.2 | 33.1 | 12.1 | 3.4 | 0.5 |
| global-LRU | 144.4 | 92.8 | 36.8 | 15.1 | 4.6 | 1.9 |

**Warm flash bytes read per token (MB)**

| policy | 1 GB (9 slots) | 2 GB (19 slots) | 4 GB (39 slots) | 6 GB (59 slots) | 8 GB (79 slots) | 10 GB (99 slots) |
|---|---|---|---|---|---|---|
| LRU | 465 | 293 | 127 | 54 | 19 | 8 |
| LFU | 448 | 284 | 123 | 50 | 18 | 8 |
| LFU-aging | 438 | 273 | 115 | 46 | 17 | 7 |
| pinned | 727 | 653 | 479 | 331 | 207 | 99 |
| pinned+LRU | 591 | 394 | 207 | 100 | 39 | 9 |
| Belady | 307 | 163 | 60 | 22 | 9 | 6 |
| pinned-prompt | 584 | 461 | 307 | 201 | 123 | 66 |
| pinned-oracle | 439 | 272 | 111 | 40 | 11 | 2 |
| global-LRU | 483 | 311 | 123 | 51 | 16 | 6 |

**Storage-limited decode ceiling, tokens/s = B / bytes-per-token (warm, demand fetch only, no prefetch overlap)**

| policy | budget | MB/token | 0.5 GB/s | 1 GB/s | 2 GB/s |
|---|---|---|---|---|---|
| LRU | 1 GB | 465 | 1.1 | 2.2 | 4.3 |
| LRU | 2 GB | 293 | 1.7 | 3.4 | 6.8 |
| LRU | 4 GB | 127 | 3.9 | 7.9 | 15.7 |
| LRU | 6 GB | 54 | 9.2 | 18.4 | 36.8 |
| LRU | 8 GB | 19 | 25.7 | 51.4 | 102.8 |
| LRU | 10 GB | 8 | 64.5 | 129.1 | 258.2 |
| LFU-aging | 1 GB | 438 | 1.1 | 2.3 | 4.6 |
| LFU-aging | 2 GB | 273 | 1.8 | 3.7 | 7.3 |
| LFU-aging | 4 GB | 115 | 4.4 | 8.7 | 17.5 |
| LFU-aging | 6 GB | 46 | 10.9 | 21.8 | 43.6 |
| LFU-aging | 8 GB | 17 | 29.5 | 59.0 | 118.0 |
| LFU-aging | 10 GB | 7 | 66.9 | 133.8 | 267.5 |
| pinned+LRU | 1 GB | 591 | 0.8 | 1.7 | 3.4 |
| pinned+LRU | 2 GB | 394 | 1.3 | 2.5 | 5.1 |
| pinned+LRU | 4 GB | 207 | 2.4 | 4.8 | 9.6 |
| pinned+LRU | 6 GB | 100 | 5.0 | 10.0 | 20.1 |
| pinned+LRU | 8 GB | 39 | 12.8 | 25.6 | 51.3 |
| pinned+LRU | 10 GB | 9 | 53.5 | 107.1 | 214.1 |
| Belady | 1 GB | 307 | 1.6 | 3.3 | 6.5 |
| Belady | 2 GB | 163 | 3.1 | 6.1 | 12.3 |
| Belady | 4 GB | 60 | 8.4 | 16.7 | 33.4 |
| Belady | 6 GB | 22 | 22.3 | 44.5 | 89.1 |
| Belady | 8 GB | 9 | 54.9 | 109.7 | 219.4 |
| Belady | 10 GB | 6 | 82.4 | 164.8 | 329.6 |

**Predictor recall (%), all 8 needed experts**

| predictor | k=8 | k=16 | k=24 | k=32 |
|---|---|---|---|---|
| recency | 40.9 | 59.8 | 71.3 | 79.3 |
| union2 | 40.9 | 53.3 | 53.3 | 53.3 |
| union4 | 42.9 | 59.7 | 65.6 | 65.9 |
| popularity | 8.9 | 16.0 | 24.9 | 34.0 |
| prev+pop | 40.9 | 45.9 | 50.4 | 55.9 |
| crosslayer | 11.2 | 19.8 | 27.8 | 35.4 |
| prev+cross | 40.9 | 47.4 | 52.7 | 57.6 |
| selfhist | 43.7 | 62.3 | 73.6 | 81.4 |
| selfhist+prompt | 42.2 | 59.8 | 70.8 | 78.6 |
| random | 6.2 | 12.5 | 18.7 | 25.0 |

**Predictor recall (%), misses vs 2 GB LRU pool (19 slots)**

| predictor | k=8 | k=16 | k=24 | k=32 |
|---|---|---|---|---|
| recency | 28.8 | 48.7 | 62.7 | 72.8 |
| union2 | 0.0 | 0.0 | 0.0 | 0.0 |
| union4 | 8.5 | 8.6 | 8.6 | 8.6 |
| popularity | 7.3 | 15.2 | 25.2 | 36.0 |
| prev+pop | 7.3 | 15.2 | 25.2 | 36.0 |
| crosslayer | 10.2 | 19.4 | 28.2 | 37.1 |
| prev+cross | 10.2 | 19.4 | 28.2 | 37.1 |
| selfhist | 37.2 | 56.4 | 68.8 | 77.5 |
| selfhist+prompt | 33.6 | 51.9 | 65.1 | 74.6 |
| random | 7.3 | 14.7 | 22.0 | 29.3 |

**Predictor recall (%), misses vs 4 GB LRU pool (39 slots)**

| predictor | k=8 | k=16 | k=24 | k=32 |
|---|---|---|---|---|
| recency | 27.4 | 47.1 | 61.3 | 71.4 |
| union2 | 0.0 | 0.0 | 0.0 | 0.0 |
| union4 | 0.0 | 0.0 | 0.0 | 0.0 |
| popularity | 7.6 | 17.0 | 28.5 | 40.6 |
| prev+pop | 7.6 | 17.0 | 28.5 | 40.6 |
| crosslayer | 10.6 | 20.9 | 31.4 | 42.2 |
| prev+cross | 10.6 | 20.9 | 31.4 | 42.2 |
| selfhist | 35.7 | 54.8 | 67.5 | 76.5 |
| selfhist+prompt | 31.1 | 50.6 | 64.4 | 74.6 |
| random | 8.9 | 17.9 | 26.8 | 35.7 |

Misses per token per layer at 19 slots: 2.85. Precision of prefetch (share of prefetched experts that were needed misses) = recall * 2.85 / k.

Misses per token per layer at 39 slots: 1.25. Precision of prefetch (share of prefetched experts that were needed misses) = recall * 1.25 / k.