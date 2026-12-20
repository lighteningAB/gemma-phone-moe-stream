# 09. Long chats: what to drop, and how

**Answer.** When a chat outgrows its memory, deleting the oldest messages straight from the chat state, with nothing read again, writes as well as today's way of dropping them and reading the rest again. A short summary of what was dropped wins back about a fifth of what dropping loses. Storing the chat state in 8 bits made no measurable difference. Mac only, teacher-forced on 12 generated chats. Nothing in the engine or the app was changed.

## Words used here

- **Chat state** (KV cache): what the model keeps of every token it has read, so it does not read it again. Example: a 3,000-token chat needs 3,000 entries.
- **Sliding window layers**: 25 of Gemma 4's 30 layers only look at the last 1,024 tokens. Their part of the chat state has a fixed size (300 MB). Only the other 5 layers grow with the chat: 20 KB per token, or 10.6 KB in 8 bits.
- **Reread**: what the app does today. The roleplay app drops the oldest messages after the opener when the chat passes its budget, so the text after the opener changes and the engine reads it all again.
- **Gap**: the engine deletes the dropped messages' entries from the chat state and goes on. The kept tokens keep their old positions, so there is a gap. Nothing is read again; the delete took 0.2 ms.

## The test

Each chat: system prompt and opener (about 370 tokens), then 4 old exchanges (about 850 tokens, dropped), 1 recent exchange, then the last 3 replies, which are scored. The note is a summary of the 4 old exchanges written by the same model (about 150 tokens).
Scores are on the tokens the model wrote: how unlikely the written token was (lower is better), how far the next-word choices moved from the full chat (KL, lower is better), and how often the first choice stayed the same.

| variant | unlikeliness | moved (KL) | same first choice | tokens read again at the trim |
|---|---|---|---|---|
| full chat (reference) | 0.509 | 0 | 100% | 0 |
| reread, today's way | 0.755 | 0.312 | 83.3% | 241 |
| gap | 0.758 | 0.280 | 84.0% | 0 |
| reread + note after the opener | 0.666 | 0.254 | 84.1% | 387 |
| gap + note after the recent messages | 0.704 | 0.257 | 84.0% | 146 |
| full chat, 8-bit chat state | 0.510 | 0.007 | 96.9% | 0 |
| gap + note, 8-bit chat state | 0.704 | 0.258 | 84.2% | 146 |

11 English chats. The Chinese chat shows the same order. Per chat, gap minus reread ranges from -0.06 to +0.05: noise around zero.
The replies were written with the full chat in view, so every dropped variant looks worse than it would in use. Compare the variants with each other, not with the full chat.

## What it costs on the phone (arithmetic, not measured)

| context | chat state, 16-bit | 8-bit |
|---|---|---|
| 4,096 (engine service today) | 0.38 GB | 0.19 GB |
| 16,384 | 0.62 GB | 0.32 GB |
| 32,768 | 0.95 GB | 0.49 GB |

Rereading today: once a chat passes the app's budget (16,000 tokens, set for the cloud model), every new message drops a little and reads the whole history again. At the phone's 40-64 tokens/s that is 4-7 minutes per message.

## Limits

12 chats, one model file, one drop size, teacher-forced (the model never wrote after a trim). Speed at long contexts was not measured. Recall of a dropped fact was not tested.

## Reproduce

```
python3 tools/long-chat/prep.py --url http://127.0.0.1:8132 --out build/long-chat/chats.txt build/roleplay/chats/*/transcript.json
build/long-chat/long-chat MODEL.gguf build/long-chat/chats.txt > results/analysis/long-chat-trim.csv
```
Build line: `clang++ -O3 -std=c++17` against `libllama.a` and the ggml libraries of a CPU build, with `-framework Accelerate -framework Foundation`. The chats file holds chat content as token ids: keep it in `build/`.
