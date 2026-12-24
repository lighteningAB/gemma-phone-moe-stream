# Custom NPU kernels on Snapdragon: what applies to our phone

Research only, 2026-12-21 (task NPU-R1). Nothing was run on the phone. No code was changed.

## The answer

Almost nothing that makes other phones fast on the neural chip carries over to ours. The fast results (the Galaxy Z Fold 8 post, a Snapdragon 8 Elite fork that runs a 35B mixture-of-experts model at about 19 tok/s) depend on the chip's matrix unit, newer chip generations (V79, V81), and bigger memory. Our matrix unit gives wrong answers, so we only have the vector unit.

One thing is worth a cheap test. An open upstream pull request (llama.cpp #29740) adds a separate integer matrix-unit path. It is aimed at V73 chips where the fp16 matrix unit is broken, and it gave correct text on another V73 chip that has the same fault as ours. Our earlier int8 test used a different upstream path (`matmul-hmx-w8a8.c`, `GGML_HEXAGON_MM_SELECT=3`), not this pull request. If it works on our chip, prompt reading on the neural chip could go up about 2 to 3 times. Reply speed would not change.

For replies, the realistic limit on our chip is about +5 to 10% from better memory streaming. Bigger reply gains need fewer bits per weight, and that costs answer quality.

For mixture-of-experts models (the 26B), no one has shown the neural chip beating the main processor at writing replies without the matrix unit or speculative decoding. Our 1.17 vs 1.98 tok/s result fits what others see.

## Terms

- **Neural chip (NPU, Hexagon):** the phone's AI processor. It has a vector unit (**HVX**, works on 128 bytes at once) and a matrix unit (**HMX**, multiplies whole tiles at once; much faster for prompts).
- **Kernel:** one small routine that runs on the chip, for example "multiply 4-bit weights by a row of numbers".
- **Prompt speed (prefill):** how fast the chip reads your message. Many rows at once, so compute matters.
- **Reply speed (decode):** how fast it writes, one token at a time. Each token reads all the weights once, so memory speed matters.
- **Mixture of experts (MoE):** a model where each token uses only a few of many small sub-networks ("experts").
- **VTCM:** 8 MB of fast memory inside the neural chip. **DMA:** a copy engine that fills VTCM from main memory while the chip computes.
- **Bits per weight (bpw):** Q4_0 is about 4.5 bpw. Fewer bits means less to read per token, so faster replies, but answers get worse.

## 1. The Galaxy Z Fold 8 + Qwen4-35B-A3B post

Found, through press coverage. I did not open the X post itself.

| Item | What the sources say |
|---|---|
| Who, when | Paolo Rosson (@redp314), X post 2026-12-07 ([x.com/redp314/status/2130027338125721705](https://x.com/redp314/status/2130027338125721705)); Show HN 2026-12-09 |
| Chip | Snapdragon 8 Elite Gen 5 for Galaxy, Hexagon **V81** |
| Matrix unit | Not stated. The post says DeltaNet layers get "their own custom matrix-engine kernel", so it very likely uses HMX |
| Stack | From-scratch "bare-metal Hexagon v81 C" engine. Not llama.cpp, not QNN |
| Speed | "~520 tok/s reading", "~22 tok/s writing" |
| Memory | "6 GB on a 12 GB phone"; a "20B Engram table (11.5 GB) streams straight from UFS storage" |
| Quantization | Not stated. Memeburn estimates "roughly 1.4 bits per weight" from 6 GB / 35B. That is their guess |
| MoE | A whole MoE layer "runs fused inside the NPU's 8 MB on-chip memory" |
| Code | None published. All numbers are self-reported and unverified |

Sources: [Memeburn, 2026-12-10](https://memeburn.com/galaxy-z-fold-8-npu-qwen4/), [hn.today, 2026-12-09](https://hn.today/s/show-hn-qwen4-35b-running-at-20tps-a-on-phone-npu-with-a-from-scratch-c), [mezha.net](https://mezha.net/eng/news/mezha-94b3ffdebca982532f4ecb73_developer_says_galaxy), [wpnews](https://wpnews.pro/news/galaxy-z-fold-8-runs-qwen4-35b-a3b-on-its-npu-at-22-tokens-per-second).

**For us:** not reproducible. Different chip generation, probably the matrix unit, and no code.

## 2. Who built model-specific NPU kernels, and do they work without HMX?

| Project | Chip | What is custom | Needs HMX? | Result |
|---|---|---|---|---|
| [Kyoufi/llama.cpp-sm8750-hexagon](https://github.com/Kyoufi/llama.cpp-sm8750-hexagon) (fork, undated, "© 2026") | 8 Elite, V79, 24 GB | Sparse flash-attention prefill on HMX; "flattened cross-expert HVX MoE decode" (9.73 → 7.95 ms); native IQ2/IQ3 kernels; MTP verify on HVX; int8 KV cache | Prefill yes. MoE decode and MTP verify are HVX | Qwen4-35B-A3B IQ2_XXS: prompt ~500–540 tok/s, reply 18–20 tok/s with MTP (15 without, at 55K context), CPU ~60 / 11.25 |
| llama.cpp [PR #29740](https://github.com/ggml-org/llama.cpp/pull/29740) (open, last activity 2026-11-24) | SM7750 and SM6650, both **V73** | Integer HMX for Q4_0 matmul and flash-attention prompt | Uses the **integer** HMX path; made for chips where fp16 HMX is broken | SM7750 Qwen3.5-4B pp512 177 vs CPU 57; SM6650 (fp16 HMX garbled, like ours) pp512 272 vs 45 with HVX only. Reply unchanged (~8 NPU vs ~9.7 CPU) |
| llama.cpp [PR #29974](https://github.com/ggml-org/llama.cpp/pull/29974) (merged 2026-10-05) | S24U V75 | Better work split in matmul and MoE (`MUL_MAT_ID`) | Mixed | Gemma 4 E2B tg 25.5 → 28.8; "Gemma-4 MoE: no change" |
| MixFold, [arXiv 2611.26976](https://arxiv.org/html/2611.26976) (2026-11-24) | 8 Elite Gen 5, V81 | 2- and 3-bit weights on integer HMX; DMA prefetch 3 chunks ahead into VTCM | Yes | Qwen3-4B reply 30.1 vs 25.3 (llama.cpp Q4_0); at 2 bpw 43.3. Its W4 kernel reaches 91% of the DMA limit vs 80% for llama.cpp Q4_0. No code |
| T-MAN, [arXiv 2511.11248](https://arxiv.org/html/2511.11248v1) (2025-11-14); code in [microsoft/T-MAC/t-man](https://github.com/microsoft/T-MAC/tree/main/t-man) | 8 Gen 3, 8 Elite | Table-lookup (VLUT16) low-bit matmul | Reply on the vector unit; prompt uses the matrix core | Reply 1.5–1.8× over QNN, 3.1× over llm.npu; 2- and 4-bit. It also measured that a W4A16 matrix-vector product runs 3.8× slower on the NPU than the CPU because NPU dequantization is ~10× slower. Separate runtime, not llama.cpp |
| [PrismPhi/dragon-q6a-hexagon-llm](https://github.com/PrismPhi/dragon-q6a-hexagon-llm) | QCS6490, V68 | VLUT decode, integer-HMX flash attention, 1.75-bpw ternary | Yes | Ternary 2B: prompt ~200, reply ~32–35 tok/s |
| [ara142/llama-cpp-hexagon-npu](https://github.com/ara142/llama-cpp-hexagon-npu) | X Elite | HVX DeltaNet kernel (Qwen3.5) | No | Not relevant to Gemma |

**Works without HMX, could help us:** the HVX parts only. That is MoE expert batching (Kyoufi), lookup-table low-bit decode (T-MAN), and the DMA pipelining idea (MixFold). Plus the integer-HMX pull request, if our chip's integer path is healthier there than in the upstream w8a8 path we tested.

## 3. Has anyone run MoE on the Hexagon NPU, and did it beat the CPU?

- **Prompt: yes, on V79/V81 with long prompts.** [BigMoeOnEdge PR #200](https://github.com/Helldez/BigMoeOnEdge/pull/200) (merged 2026-09-28, V81, 12 GB): Qwen3.6-35B-A3B, 1418-token prompt in 8.2 s on NPU vs 63.8 s on CPU (7.8×). Reply stayed on the CPU (3.41 vs 3.25 tok/s). "Short prompts do not gain." Kyoufi (V79): ~520 vs ~60 tok/s.
- **Reply: only with HMX-era chips plus tricks.** Kyoufi reports 18–20 tok/s on NPU vs 11.25 on CPU, but that uses multi-token prediction (guess-and-verify) on a 24 GB V79 phone with the whole model in memory. Without MTP it is 15 tok/s at long context.
- **Reply without those tricks: no.** [cera PR #466](https://github.com/hyeons-lab/cera/pull/466) (merged 2026-10-02, S25 Ultra): LFM2.5-8B-A1B with experts on the NPU, reply 20 vs 48 tok/s on CPU, prompt 70 vs 83. The author calls it "an offload path, not a speed path."
- **Upstream llama.cpp:** a bug report says `MUL_MAT_ID` gives inf or wrong values past the fp16 range ([issue #32198](https://github.com/ggml-org/llama.cpp/issues/32198)).

Our 26B split (core on NPU 1.17 tok/s vs CPU 1.98) matches the cera result. On our phone the graphics chip is the better prompt reader for MoE anyway (it does 258 tok/s on E4B vs the NPU's 78).

## 4. Each idea on our chip

| Idea | Prompt gain | Reply gain | Effort | Replaces or adds |
|---|---|---|---|---|
| Try integer HMX from PR #29740 | 2–3× if correct on our chip (others: 3–6× on V73); zero if it is wrong like w8a8 | none | Small: build the PR, run the correctness script and pp512 | Adds a second matrix path next to our HVX Q4_0 kernel; HVX stays for reply |
| Deeper DMA prefetch for the HVX reply kernel (MixFold idea) | none | +5–10% at best (80% → ~90% of the memory limit) | Medium: rework of the matvec loop; our kernel is already load-bound | Replaces the M=1 path of the HVX matmul |
| Fewer bits: 3-bit or lookup-table 2/3-bit kernels (T-MAN, Kyoufi IQ kernels) | small or negative | +20–35% at ~3 bpw (bandwidth bound), more at 2 bpw | Large: new HVX kernels plus a quality study; E4B quality at 3 bits is a real risk | Adds a new weight format; new model file |
| Output head cheaper (head is ~17% of reply time) | none | up to ~+10% if the head is in a heavy format and can drop to Q4_0 | Small: check head format first | Changes the model file only |
| Fused MoE expert kernels on NPU for 26B | likely none vs GPU | none expected (others: 0.4× CPU without HMX) | Large | Would replace the expert path; not advised |
| From-scratch engine like the Fold 8 post | unknown | unknown | Very large; no code; V81-specific | Would replace llama.cpp; not advised |

## Ranked follow-up candidates

1. **Test integer HMX (llama.cpp PR #29740) on Phone 3.** Prompt: 2–3× on the neural chip (78 → ~150–250 tok/s) if the text is correct; reply unchanged. Effort: half a day (build the skel, run `correct.sh` and pp512). This is the only idea that could change the D1 choice between "neural chip everything" and "split with graphics chip".
2. **Check the output head format, then try a lighter head.** Reply: up to ~+10% if it is stored above 4 bits. Effort: an hour to check, a day to test quality.
3. **Deeper DMA prefetch in the HVX matrix-vector kernel.** Reply: +5–10%. Effort: a few days. Do this only if reply speed is the bottleneck after S1.

Not recommended: MoE experts on the neural chip, or any idea that needs the fp16 matrix unit.

## Not read

- The X post itself (read through press quotes only).
- [MixMoMo, arXiv 2611.33981](https://arxiv.org/pdf/2611.33981) and ["Is Your NPU Ready for LLMs?", arXiv 2607.05475](https://arxiv.org/pdf/2607.05475): the PDFs did not come through as text.
