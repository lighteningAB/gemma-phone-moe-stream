# 08 - Roleplay only: is the hot expert set stable, and does that make a smaller phone possible?

Mac only, uncensored Gemma 4 26B Q4_0, thinking off, 2026-12-20. No engine change. Nothing here ran on a phone with less than 16 GB.

**Answer:** the hot set is stable across English roleplay characters, unlike the general prompts of note 01. It still saves almost no pool memory,
because LFU finds the same set by itself. The useful levers for small phones are a smaller pool, 6 experts per token and less non-expert memory.

## Data

18 chats with one app's real system prompt: 3 characters x 2 seeds (explicit) and 12 new characters x 1 (not explicit; `bench/prompts/roleplay/characters.json`,
one of them in Chinese). 34,625 written tokens, 12,360 read tokens. Sets are always chosen on the other characters.
Written tokens of the 12 new chats are the picks of the live run; the other 6 chats were read back in one batch.

Pitfall: the template puts an empty thought marker (`<|channel>thought\n<channel|>`) before a reply. A read-back without it shifts the picks (popularity overlap
with the live run 0.91; with it 0.985) and understates the hit rate by about 4 points at 2 GB. `chat_trace.py` adds it.

Checks: the simulator on the live picks gives 79.46 % at 21 slots, the engine reported 79.45 %. At 42 slots it gives 94.1 % (mean of chats); roleplay runs on the phone measured 94.3 and 95.5 %.

## Experts needed per layer (of 128, mean over layers)

| | never picked | 80 % | 95 % | 99 % |
|---|---|---|---|---|
| writing, one chat | 36 | 23 | 43 | 62 |
| writing, 14 English characters | 13 | 25 | 46 | 67 |
| reading, 14 English characters | 7 | 38 | 68 | 92 |
| both, 14 English characters | 4 | 32 | 59 | 84 |
| general prompts (note 01 prompts, uncensored Q4_K) | 2 | 62 | 95 | 112 |

## Does the set transfer? Share of written picks covered by N experts per layer

| N | the character's own best N | other English characters' N | general prompts' N | English N on the Chinese chat |
|---|---|---|---|---|
| 21 (2 GB) | 77.0 % | 75.4 % | 37.9 % | 47.8 % |
| 42 (4 GB) | 94.0 % | 92.9 % (worst character 91.7 %) | 65.5 % | 57.7 % |
| 64 | 98.8 % | 98.3 % | 81.3 % | 66.1 % |
| 96 | 100.0 % | 99.9 % | 95.4 % | 78.1 % |

Top-42 sets of two English characters overlap 90 % (chance 33 %). "Never picked" is not safe: the experts never picked while writing English roleplay get 10.6 % of the picks on general prompts.

## Pools: hit rate and experts read from flash per written token (all 15 characters)

| policy | 1 GB (10 slots) | 1.5 GB (16) | 2 GB (21) | 4 GB (42) |
|---|---|---|---|---|
| LFU, as today | 57.6 %, 102 | 71.7 %, 68 | 79.2 %, 50 | 94.1 %, 14.1 |
| LFU started from the roleplay set | 57.7 %, 101 | 71.8 %, 68 | 79.3 %, 50 | 94.3 %, 13.6 |
| half pinned, half LFU | 57.8 %, 101 | 71.5 %, 68 | 79.2 %, 50 | 94.3 %, 13.7 |
| all pinned | 53.0 %, 113 | 66.3 %, 81 | 74.0 %, 62 | 89.8 %, 24.6 |
| LFU, slots per layer vary | 57.8 %, 101 | 72.1 %, 67 | 79.7 %, 49 | 94.7 %, 12.8 |
| LFU, 6 experts per token | 62.2 %, 68 | 75.2 %, 45 | 82.2 %, 32 | 95.3 %, 8.5 |
| perfect foresight (bound) | 70.6 %, 71 | 81.3 %, 45 | 86.7 %, 32 | 96.4 %, 8.7 |

The 6-expert row takes the best 6 of the 8 traced picks; a real 6-expert run routes slightly differently.

## Blocking rare experts (they can never be picked)

| keep per layer | file smaller by | written picks changed, English / with Chinese | flash reads per token at 2 GB (today 50) |
|---|---|---|---|
| 112 | 1.6 GB | 0.05 % / 0.6 % | not simulated |
| 96 | 3.2 GB | 0.3 % / 1.5 % (Chinese chat alone: about 22 %) | 49 |
| 64 | 6.4 GB | 3.3 % / 5.8 % | 41 |

The reads are a lower bound: a blocked pick is dropped, while the engine would pick a substitute. Blocking saves storage, not pool memory.
Quality check it would need: mask the blocked experts in the router, then compare next-token agreement and KL divergence on held-out chats (characters and languages not used to choose the set),
then blind-grade pairs of replies. Not done.

## Where the memory goes (phone settings, 4 GB pool, 8,192-token context)

Buffer sizes are from the Mac log of the same engine. They sum to 7.0 GB; the phone measured 7.05-7.12 GB of own memory at the end of a chat.

| part | GB | can shrink? |
|---|---|---|
| expert pool, 42 slots | 4.22 | 2.11 at 21 slots, 1.61 at 16, 1.00 at 10 |
| core weights | 0.93 | no |
| chat state | 0.48 | 0.21 with a 4,096 context and 8-bit state |
| staging copy of one layer, for prompts | 0.43 | engine work |
| 2 saved copies of the chat state | 0.42 | about half with 8-bit state, or with one copy; each needs a check |
| small copy of the output head | 0.42 | can be turned off, slower |
| work buffers | 0.13 | 0.03 with prompt batches of 128, slower prompts |

Also 0.6 GB of token embeddings in file pages, which Android can drop and read again.

With fewer slots than 2 x (experts per token + prefetch) the engine turns its prefetch (`MOE_FLASH_LOOKAHEAD=4`) off without a message. That needs 24 slots at 8 experts, so it is off
with a 2 GB pool (21 slots); at 6 experts it needs 20 and stays on.

## Limits

One app prompt, one model file, one sampling setting, scripted user turns, 1 chat per new character, 1 non-English chat. The general traces are from the Q4_K build and have no thought marker.

## Reproduce

```
# a llama-server with the app's flags on port 8132, then:
python3 tools/trace/chat_gen.py --url http://127.0.0.1:8132 --out build/roleplay/chats [--prompt-from DIR --prompt-fn NAME]
python3 tools/trace/chat_trace.py --server BIN --model GGUF --out build/roleplay/picks new-chess=build/roleplay/chats/chess/transcript.json ...
python3 tools/trace/roleplay.py build/roleplay/picks --out results/analysis/roleplay-15-characters.json
```
For this note the written picks of the new chats came from `--moe-trace` on the generating server instead of the read-back.
