# New or edited chat after a long one: replies written with part of the memory missing (2026-12-23)

**The bug.** The engine keeps the common beginning of the old and the new chat in memory and reads only the rest.
Some layers of Gemma look back over a sliding window only (E4B: 512 tokens, 26B: 1,024), and their memory keeps only the
latest tokens. After a long chat the early tokens are already overwritten there. The engine did not notice and
wrote the reply with a hole in its memory.

- **New chat.** Every chat starts with the same few template tokens, so even an unrelated new chat "shares" a beginning.
- **Edited chat.** The user goes back and changes an early message, or a long message is cut short.

**The fix** (`moeflash_generate` in `moeflash-core.cpp`). After the cut, the oldest position still in memory is compared
with the oldest one the next token looks at. If it is gone, the whole prompt is read again and the log says
`moeflash-core: context memory: sliding window needs position N, oldest cell M: reading the prompt again`.
The check comes from PR #14. New here: up to 4 tokens at the far end of a full window may be missing (see "The 4-token allowance").

All runs but one are on a Mac; the one in the app on a phone is under "Phone run". "Main" is d3f5c964, and #14 was merged with it. Main has since moved to b1a7bfa9 (PR #22), which changes no C++ file, patch or engine source. Nothing was run on a GPU. On the 26B
"staged" is the GPU prompt route with the Mac's CPU standing in for the GPU.

**How replies are judged.** Each reply is compared with a fresh read of the same tokens. "Changed": words where the first choice is
another one. "Gap": how far, at the worst word, the engine's choice is below the fresh read's best (0 = the same choice every time). A reply
is called wrong from a gap of 0.5.

## New chat after a long one, as the app sends it

`scripts/app-request.cpp` sends a chat of about 2,680 tokens, then an unrelated question, with the chat app's request fields
(`cachePrompt` on, 512 tokens, temperature 0.7, random seed, thinking off). Five questions.

| | wrong replies | gaps | tokens read |
| --- | --- | --- | --- |
| E4B, main | **4 of 5** | 3.98, 0.00, 2.25, 2.19, 2.59 | all but 4 |
| E4B, fix | 0 of 5 | 0.00, 0.00, 0.08, 0.00, 0.10 | all |
| 26B staged, main | **5 of 5** | 20.4, 16.7, 7.0, 14.1, 8.4 | all but 4 |
| 26B staged, fix | 1 of 5 | 0.12, 0.00, 0.00, 0.00, **0.65** | all |

**The 0.65.** The memory had been cleared and the whole prompt read, so nothing old was left. Control (`run-mac.sh control-moe`): the same
questions three times, on main with **no** long chat before them, and on the fix after a long chat.

| 26B | wrong replies | largest gap | changed words |
| --- | --- | --- | --- |
| main, no long chat before (the bug cannot occur) | 2 of 15 | 0.764 | 33 of 3,409 (1.0 %) |
| fix, after a long chat | 2 of 15 | 0.808 | 43 of 3,305 (1.3 %) |
| main, after a long chat (first table) | 5 of 5 | 20.4 | 149 of 1,152 (12.9 %) |

So a clean 26B chat passes 0.5 now and then: writing word by word and reading in one batch round differently. The limit is too strict for
the 26B. It was not changed. The smallest gap with the bug is 7.0.

**Through the service's own entry points** (`run-mac.sh jni`, E4B): the JNI library, called from a Java program as `EngineHost` calls it. Main reads 13
of the new chat's 17 tokens; the fix reads 17 and logs the line. This run shows the tokens read; it does not judge the reply.

Logs: [E4B main](logs/mac/app-new-e4b-main.txt), [E4B fix](logs/mac/app-new-e4b-fix.txt), [26B main](logs/mac/app-new-26b-main.txt), [26B fix](logs/mac/app-new-26b-fix.txt),
[control main](logs/mac/control-26b-main-alone.txt), [control fix](logs/mac/control-26b-fix-after-long.txt), [JNI main](logs/mac/jni-main.txt), [JNI fix](logs/mac/jni-fix.txt).

## Edited chats: the test

`moeflash-core-test --edits`: first choice every time, tokens read / gap. **Bold** = failed.

| E4B, CPU | main | PR #14 | fix | PR #14 with this limit |
| --- | --- | --- | --- | --- |
| first message | 740 of 740 / 0.000 | same | same | same |
| follow-up | 228 of 1007 / 0.052 | same | same | same |
| same message again | 1 of 1007 / 0.000 | same | same | same |
| edit inside the window | 20 of 907 / 0.047 | same | same | same |
| long chat, then cut far back | **20 of 740 / 10.567** | 740 / 0.000 | 740 / 0.000 | 740 / 0.000 |
| long chat, then new chat | **13 of 17 / 2.430** | 17 / 0.000 | 17 / 0.000 | 17 / 0.000 |
| edit inside the window, then much new text | 1433 of 2082 / 0.077 | same | same | same |
| cut after that | **20 of 1406 / 0.964** | 1406 / 0.000 | 1406 / 0.000 | 1406 / 0.000 |

| 26B | main, CPU | fix, CPU | main, staged | fix, staged |
| --- | --- | --- | --- | --- |
| first message | 1461 of 1461 / 0.119 | same | 1461 / 0.000 | same |
| follow-up | 460 of 1917 / 0.000 | same | 460 / 0.000 | same |
| same message again | 1 of 1917 / 0.026 | same | 1 / 0.000 | same |
| edit inside the window | 24 of 1714 / 0.000 | same | 24 / 0.085 | **all** 1714 / 0.022 (see below) |
| long chat, then cut far back | **24 of 1461 / 13.055** | 1461 / 0.119 | **24 / 15.819** | 1461 / 0.000 |
| long chat, then new chat | **17 of 21 / 11.868** | 21 / 0.055 | **17 / 29.005** | 21 / 0.055 |
| edit 0.83 of a window back, then much new text | 2865 of 4158 / 0.000 | all 4158 / 0.000 | 2865 / 0.000 | all 4158 / 0.000 |
| cut after that | **24 of 2791 / 5.321** | 2791 / 0.000 | **24 / 15.889** | 2791 / 0.000 |

Logs: E4B [main](logs/mac/e4b-main.txt), [PR #14](logs/mac/e4b-pr14.txt), [fix](logs/mac/e4b-fix.txt), [PR #14 with this limit](logs/mac/e4b-pr14-merged.txt); 26B CPU [main](logs/mac/26b-cpu-main.txt),
[fix](logs/mac/26b-cpu-fix.txt); 26B staged [main](logs/mac/26b-staged-main.txt), [fix](logs/mac/26b-staged-fix.txt).

The first 26B CPU run of the fix failed on "edit 0.83 of a window back", with a gap of 0.000: the test demanded that memory be reused. That was right
for E4B, whose memory holds 2 windows, and wrong for the 26B, whose memory holds 1.5. The test now accepts either there, and the second run passes.

**What the fix costs.** Two 26B rows are read again in full although main's reply was fine there. In both, part of the window is really gone
(positions 667 to 891, and 270 to 639), so the check is right to refuse, but the user waits longer. After a GPU prompt read, every
edit of the last message is such a case, because only one window comes back from the GPU.
A reply longer than about 514 tokens (the app stops at 512) has the same effect: the next message then reads the whole chat again, which a correct reply needs.

The logs here are from before a wording fix: with a full window before the cut, their "needs position N" is 4 too high (671 for 667). The condition is the same.

**Chats that only grow** (`run-mac.sh growing`, E4B): 10 replies, 5 with thinking, are byte-identical on main and with the fix
([main](logs/mac/growing-main-0.txt), [fix](logs/mac/growing-fix-0.txt)). With thinking on, the 60 tokens ran out inside the thought on all
5 turns, and that chat never passed 1,024 cells. So the thinking case covers neither answers nor a memory that has started to overwrite itself.

## The 4-token allowance

A GPU prompt read hands the memory over with exactly one window in it. With thinking off, the 26B's template ends a request with an empty
thought block (4 tokens) that is not in the history later, so the next message starts 4 tokens before the end of what was
read. A strict check then finds 2 tokens missing and reads the whole chat again on every such follow-up
([log of the first version](logs/26b-staged-edits-strict-check.txt)). PR #14's check does that:

| 26B, staged read of 2,686 tokens, then a follow-up as the app sends it | tokens read | time to read | gap |
| --- | --- | --- | --- |
| main | 85 of 2,767 | 2.2 s | 0.110 |
| PR #14 | **2,767 of 2,767** | 34.2 s | 0.103 |
| fix | 85 of 2,767 | 2.3 s | 0.217 |
| PR #14 with this limit | 85 of 2,767 | 2.1 s | 0.133 |

A second, separate run read 85, 2,767, 85 and 84 of 2,766 (2.2, 33.6, 2.1, 2.0 s): [main](logs/mac/follow-up-26b-main-again.txt), [#14](logs/mac/follow-up-26b-pr14-again.txt),
[fix](logs/mac/follow-up-26b-fix-again.txt), [#14 with this limit](logs/mac/follow-up-26b-pr14-merged-again.txt).

So up to 4 of the window's tokens may be missing, only when a whole window lies before the cut. A new chat never gets this allowance.

**What missing tokens do to replies.** [Rule](allowance-rule.md) written before the run. 16 texts, 1,024 words per row:

| missing | E4B: changed, gap | 26B: changed, gap |
| --- | --- | --- |
| 0 | 14, 0.129 | 19, 0.443 |
| 0, read in two pieces | 10, 0.071 | 26, 0.627 |
| 1 | 11, 0.129 | 26, 0.627 |
| 2 | 14, 0.150 | 19, 0.627 |
| 3 | 13, 0.150 | 23, 0.627 |
| 4 | 8, 0.129 | 26, 0.627 |

Both pass. The rule's gap limit is twice the largest gap with nothing missing: 0.259 on E4B, 1.253 on the 26B. The second is loose, but no row with
missing tokens went above the 0.627 that also occurs with nothing missing. More changes than with 0 missing: lowest p 0.59 (E4B), 0.084 (26B); the rule fails
below 0.05. The test can only find effects larger than this rounding noise. [E4B](logs/mac/allowance-e4b.txt), [26B](logs/mac/allowance-26b.txt).

## How often a user meets it

Nothing clears the memory when a chat starts. All of this is read from the code:

- `android/client/.../MoeFlashClient.kt:50`: every `chatRequest` sets `cachePrompt = true`. The chat app sends all messages this way (`ChatActivity.kt:108`).
- `android/demo-kit/.../Engine.kt:40`: `cachePrompt` is on by default for the other demo apps; `ServiceEngine.kt:76` passes it on.
- `EngineHost.kt:634` hands it to the engine unchanged. No call clears the memory between requests; only a model load, an unload or an error does. Unloading when idle is off by default (`Settings.kt:24`).
- A new chat is an empty message list in the app (`ChatActivity.kt:44`, `:91`), and the engine is not told about it.
- The engine is shared: the long chat and the new one can come from different apps.

So the first request after any chat of more than about 1,024 tokens (E4B), or about 1,536 (26B; about 1,024 after a GPU
prompt read), goes wrong on main. The limits come from the memory's size (window + 512). They were not measured; the runs below used chats of about 2,680 tokens.
Only raw prompts (`rawRequest`) are safe: they leave `cachePrompt` off.

## Which paths

| Path | Hit by the bug? | How known |
| --- | --- | --- |
| E4B on the CPU | yes | run |
| 26B, CPU route | yes | run |
| 26B, GPU prompt read | yes | run with the CPU standing in for the GPU (staged); not on a GPU |
| E4B, NPU only (in main since PR #19 and PR #20) | yes: it goes through the same `moeflash_generate`, so this change covers it too | run in the app on a phone, new chat and follow-up: see "Phone run" |
| CPU reads, NPU writes (`t3/npu-cpu-reads-npu-writes`) | its two-copy mode checks this itself; its one-copy modes do not | read; its own test was run on the Mac with this change merged in, see below |
| Android library | | compiled and linked with the NPU part on; not run |

## Merging with the open branches (trial merges with main at d3f5c964, not kept)

#14, #17 and #18 already conflict with that main without this change (in the core, its test, the JNI file, `EngineHost.kt`, `NativeEngine.kt`; #17 and #18
in a few more). In the core and its test those are additions on both sides: keep both. This change adds:

| Branch | Added conflict | Resolution |
| --- | --- | --- |
| #14, #17, #18 | one block in `moeflash-core.cpp`: this check against #14's | keep the PR's block, but replace its line `const llama_pos lo = e->cached_pos[tail - 1] + 1 - n_swa;` with `llama_pos lo = e->cached_pos[tail - 1] + 2 - n_swa;` and `if (lo > 0) { lo += 4; }` |
| `t3/npu-cpu-reads-npu-writes` | `CMakeLists.txt`: `if (ANDROID)` against `if (NOT APPLE)` | either one |
| `t3/npu-cpu-reads-npu-writes` | none reported in `moeflash-core.cpp`, but an edit is needed | `if (mem_ok && n_swa > 0 && !e->split) {`. Otherwise the check clears the memory before `place_chat` can go on from the CPU copy |

Keeping #14's block without the new `lo` still fixes the bug, but brings back the full re-read on 26B follow-ups after a
GPU read. In #18 the files are under `android/engine-core/`; git follows the move.

The two-copy branch's own test (`--mode-test`, E4B, a second CPU copy standing in for the NPU), with this change merged in and the edit above: 57 checks pass, 3 fail.
The branch alone (at 6df0c195): the same 57 pass and the same 3 fail; they are about dropping the CPU copy when memory is low. On an earlier version of the
branch (01fba17f), one more check failed without the edit ("the CPU went on from what it had read") and none with it. Logs: [merged](logs/mac/npu-merged.txt), [branch alone](logs/mac/npu-branch.txt).

## Phone run

2026-12-24, Nothing Phone (3) (Snapdragon 8s Gen 4, 16 GB), E4B on Auto = NPU, one run per build, greedy replies, chat app started with the adb extras below. "Main" is b1a7bfa9.
Battery 34 to 39 C. Tokens read / tokens in the prompt, from the app's log:

| step | main | fix |
| --- | --- | --- |
| long chat (`long-research.txt`) | 2682 / 2682 | 2682 / 2682 |
| follow-up `Say that in one sentence.` | 17 / 2898 | 17 / 2898, same reply |
| same long chat again | 1 / 2682 | 1 / 2682 |
| app closed and opened, new chat `Write a short poem about the sea.` | **13 / 17** | 17 / 17, and the log line `needs position 0, oldest cell -1` (-1: no cell left) |
| control: the same question on a freshly loaded engine | 17 / 17 | 17 / 17, same reply as main |

After the long chat the fix writes the control's poem, byte for byte. Main writes another one, from its second line on. Both read as normal text: a user
cannot see on E4B that the memory had a hole. Not run on the phone: an edited chat, and the 26B with its real GPU.

### Steps

Build and install, from this branch: `scripts/apply-patches.sh`, `android/build-native.sh`, then in `android/`
`./gradlew :engine-service:assembleDebug :demo-chat:assembleDebug`, and `adb install -r` for both APKs
(`docs/android-service.md`, "Build and install"). For the "before" run use the same steps on `origin/main`.

Set the model to E4B, clear the log (`adb logcat -c`), then in the chat app:

1. **Long chat.** Paste the whole of `bench/prompts/long-research.txt` as the first message. Wait for the reply.
2. **New chat.** Close the app, open it again, and send `Write a short poem about the sea.`
3. **Edited chat.** Repeat step 1 in a new chat. Close and reopen the app. Send the first 40% of the same text, followed by
   `Which topics did the text above cover last? Answer in two sentences.` (the app has no edit button; to the engine this is the same thing).
4. **Follow-up.** In that chat send `Say that in one sentence.`

The same steps by adb, with greedy replies that can be compared: `--es prompt_b64 ... --ef temperature 0 --es tag NAME`, plus `--ez reset true` for a new chat.

Look at `adb logcat -s 'moeflash-native:*' 'MoeDemo:*'`:

- Steps 2 and 3: one line `sliding window needs position ...: reading the prompt again`, and `prompt_tokens=N/N` (all read). On main: no line, and only part is read.
- Step 4: no such line, and `prompt_tokens` far below the total.
- Then steps 1 and 4 on the 26B with GPU prompt reading on Auto: the follow-up must not print the line.
