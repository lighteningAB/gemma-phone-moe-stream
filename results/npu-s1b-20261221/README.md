# NPU-S1 slice B: Hexagon backend in the engine library, skels in the APK, NPU device for dense models

Phone 3 (SM8735, Hexagon v73), E4B Q4_0 (`gemma-4-E4B_q4_0-it.gguf`), engine native path (`moeflash-core-test`,
the code `libmoeflash_jni.so` wraps), raw prompt, greedy, `-t 6 -c 4096 -n 96 --pool 0`. Script: `scripts/text.sh`.
NPU runs: `--device npu` = HTP0, all layers, `--no-host`, `GGML_HEXAGON_NHMX=0` (set by the engine),
skel next to the binary. x4 = `GGML_HEXAGON_MM_X4=1` (4-row kernel of patch 0023).

## Result in one line

NPU text is **not** identical to CPU text on 2 of 3 prompts. It is identical to stock `llama-completion` on the
NPU (slice A's text is a byte prefix of ours on all 3), and x2 = x4 on all 3. So the engine runs the NPU exactly as
stock llama.cpp does; the NPU and CPU backends pick a different token at a near tie.

## Text, `text/` (ids in the `moe_tok:` lines of `*.err.gz`)

| Prompt | Prompt tokens | CPU vs NPU | CPU vs NPU x4 | NPU vs x4 |
|---|---|---|---|---|
| prose-turn | 42 | differ at generated token 9: CPU id 623 (` "`), NPU id 5213 (` **`) | same as NPU | same |
| code-turn | 61 | same 96 ids | same 96 ids | same |
| q-tides | 516 | differ at generated token 33: CPU id 6247 (` spring`), NPU id 5213 (` **`): `was a spring tide.` vs `was a **spring tide**.` | same as NPU | same |

Both first differences are the same choice: the NPU puts bold (`**`) where the CPU does not. After that the
texts drift (prose-turn: same words to the end of the paragraph; q-tides: other wording from line 5).

## Speed (same runs, one each, shell 30-37 C)

| Run | prompt t/s | decode t/s |
|---|---|---|
| CPU prose / code / q-tides | 128.6 / 126.3 / 102.9 | 11.2 / 13.0 / 11.6 |
| NPU prose / code / q-tides | 73.6 / 75.5 / 73.2 | 17.0 / 16.2 / 15.5 |
| NPU x4 prose / code / q-tides | 71.1 / 73.8 / 68.6 | 16.3 / 16.4 / 15.8 |

## App (debug APK, `--es action set --es dense_device npu`, Load, Generate), `app-npu.png`

```
I llama   : ggml-hex: HTP0 hwinfo: threads 6, hvx 4, hmx 0, vtcm 8 MB
I llama   : ggml-hex: HTP0 new session : session-id 0 domain-id 3 uri file:////data/app/~~b56YYh1l3QzKR2yFoUiijg==/dev.moeflash.engine-Tq8c5avYDJvbdIUN8gZXyA==/lib/arm64/libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0 handle 0xb400006f21a666d0
I moeflash-jni: loaded /data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf on NPU (HTP0 v73, 2731 MiB on the NPU, 2730 MiB on the CPU, skel /data/app/~~b56YYh1l3QzKR2yFoUiijg==/dev.moeflash.engine-Tq8c5avYDJvbdIUN8gZXyA==/lib/arm64/libggml-htp-v73.so) pool=0 MiB k=8 threads=6 n_ctx=4096 ...
I MoeEngine: job 1 done: model=gemma-4-E4B_q4_0-it reason=length prompt=20/20 tok 65.76 t/s, decode=256 tok (0 thought) 16.15 t/s, ...
I MoeEngine: model loaded in 3449 ms (including any unload): /data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf dense on CPU threads=6 ...
```

The 2730 MiB on the CPU are the input embeddings (the token and per-layer embedding tables stay on the CPU in
llama.cpp); every layer and the output head are on HTP0.

Fix round (branch t3/npu-s1-b2): `fix-round/README.md`. With the HTP0-HOST buffers removed, NPU text differs from the text above on prose-turn and q-tides (q-tides now equals the CPU text).
