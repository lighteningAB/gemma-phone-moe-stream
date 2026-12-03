# Prior art survey — 2026-12-02

Collected by two research agents from web sources. Items marked (unverified)
were not checked against primary source by us yet.

## Headline

Expert streaming for Gemma 4 26B A4B is not new on desktop-class hardware.
Nobody we found has done it on an Android phone, or published energy and
thermal numbers, or published Gemma 4 routing-locality data.

## llama.cpp (base engine)

- `gemma4` arch supported in master (`src/models/gemma4.cpp`).
- Experts are stacked 3D tensors per layer: `blk.N.ffn_down_exps.weight`
  and fused `ffn_gate_up_exps` (or split gate/up). Expert `e` is a contiguous
  slab, so per-expert reads work on a stock GGUF: 2–3 reads per expert.
- Selection: `llm_graph_context::build_moe_ffn` in `src/llama-graph.cpp`,
  top-k via `ggml_argsort_top_k`, then `ggml_mul_mat_id`.
- Trace hook: tensor `ffn_moe_topk-<layer>` readable from a `cb_eval`
  callback. No existing expert-usage logger.
- In master: `src/llama-moe-cache.{h,cpp}` — a GPU slot cache for experts
  held in host RAM (`--moe-cache-mib`, `--moe-cache-cpu-share`, SLRU).
- Open PRs (not merged): #33248 disk-backed host cache
  (`--moe-cache-host-mib`, pread, mmap fallback); #33490 O_DIRECT reads with
  N threads (`--moe-cache-io-threads`).
- Unknown: whether the cache path works on the OpenCL backend or CPU-only.
- Nothing in llama.cpp prefetches from a routing prediction.

## Snapdragon 8s Gen 4 (SM8735, Adreno 825)

- Not on the OpenCL verified list (750, 810, 830, 840, X1-85, X2-90 are).
- OpenCL backend supports `MUL_MAT_ID` and Q4_0 / Q4_K / MXFP4.
- No public reports of llama.cpp on this chip. Hexagon version unverified.
- Phone has `/vendor/lib64/libOpenCL.so`.

## Model files

| Repo | File | Size |
| --- | --- | --- |
| google/gemma-4-26B-A4B-it-qat-q4_0-gguf | q4_0 (QAT) | 14.4 GB |
| ggml-org/gemma-4-26B-A4B-it-GGUF | Q4_0 | 14.6 GB |
| unsloth/gemma-4-26B-A4B-it-GGUF | UD-Q3_K_M / UD-Q4_K_M | 12.7 / 16.9 GB |
| huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF | Q4_K | 16.8 GB |

## Other streaming projects

| Project | Platform | Model | Result | Notes |
| --- | --- | --- | --- | --- |
| anyesh `moe-stream` llama.cpp fork | Jetson Orin Nano 8 GB | Gemma 4 26B A4B | 2.95 tok/s vs 1.94 `--cpu-moe` | per-layer slot pool, LFU, pread overlapped with shared FFN |
| TurboFieldfare | Apple Silicon | Gemma 4 26B A4B | ~2 GB RAM, >23 tok/s reported on M3 | `.gturbo` repack, per-layer LFU of 16 |
| Swiftlet | Mac / iPhone | Qwen 35B / 80B | 8 GB LRU hits ~92% / 83%; iPhone 17 ~1 tok/s | Swift only |
| SwiftLM | Mac | Qwen 35B | 14 tok/s streamed | app LRU hurt vs page cache; speculative decoding no gain |
| SGLang Expert Pack | RTX 5090 + NVMe | DeepSeek-V4-Flash | 0.29 → 2.0 tok/s | 4 KB-aligned (layer, expert) blocks, O_DIRECT |
| HF experts_offload | Mac M5 32 GB | 121 GB model | 13.9 tok/s | runs next two layers' routers early to prefetch |
| Edge0 | Mac | 35B MoE | 3.5 → 6.4 tok/s with prediction | retrains the router; not drop-in |

Links: https://dev.to/anyesh/running-a-26b-moe-on-an-8-gb-jetson-by-streaming-experts-from-ssd-2jpf ·
https://github.com/drumih/turbo-fieldfare · https://github.com/leonickson1/Swiftlet ·
https://github.com/SharpAI/SwiftLM · https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/ ·
https://www.alphaxiv.org/abs/2609.18063

## Pitfalls others reported

- Remapped slot IDs must feed only the main matmul; scales and biases need
  real expert IDs. Getting this wrong fails silently.
- Too many slots starves the OS (Jetson: 32 fine, 64 not, on 8 GB).
- Speculative decoding / MTP gives no gain with streamed experts.
- App-level cache vs OS page cache: results conflict across projects.

## Must measure ourselves

- UFS 4.0 throughput for 1–4 MB random reads on the phone.
- O_DIRECT and io_uring availability from an adb-shell binary on Android 16.
- Gemma 4 expert popularity and adjacent-token reuse.
# Android build of llama.cpp and first smoke test (2026-12-02)

llama.cpp commit 111f429 (build b50), at `third_party/llama.cpp` (unmodified, gitignored). NDK 27.1.12297006, arm64-v8a, android-28, Release, static ggml, OpenMP via NDK `libomp.so`.
Phone: Nothing Phone (3), SM8735, Adreno 825, Android 16, not rooted.

## Commands

```
scripts/build-android.sh cpu       # -> build/android-cpu/bin/{llama-cli,llama-bench,llama-server}
scripts/build-android.sh opencl    # -> build/android-opencl/bin/...
scripts/push.sh cpu; scripts/push.sh opencl   # -> /data/local/tmp/gemma/<variant>/ (+ libomp.so)
```
Override the toolchain with `NDK_VERSION=...` or `ANDROID_NDK=/path`. Both variants built on the first try (~1 min each, M4 Pro).
CMake flags beyond the OPENCL.md ones: `-G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF`.

## OpenCL dependencies (no patches to llama.cpp)

The doc copies headers and the ICD loader into the NDK sysroot. I did not do that. Khronos `OpenCL-Headers` (669be0b) and `OpenCL-ICD-Loader` (59a8596) are cloned into `third_party/opencl/`; the loader is built for the NDK and installed to `third_party/opencl/install`. llama.cpp is pointed at them with `-DOpenCL_INCLUDE_DIR=... -DOpenCL_LIBRARY=...`. The script does this automatically. The built `libOpenCL.so` is only a link stub: the binary has `NEEDED libOpenCL.so`, and on the phone it resolves to the vendor's `/vendor/lib64/libOpenCL.so`, so nothing OpenCL-related is pushed.

## Workaround: libomp

Binaries have `NEEDED libomp.so`, which Android does not ship. `push.sh` pushes the NDK's aarch64 `libomp.so` next to the binaries. Run with `cd /data/local/tmp/gemma/<variant> && LD_LIBRARY_PATH=. ./llama-bench ...`.

## Model

`google/gemma-4-E4B-it-qat-q4_0-gguf` / `gemma-4-E4B_q4_0-it.gguf`, 5,154,941,280 bytes (4.79 GiB, 7.46 B params incl. per-layer embeddings), file type Q4_0. Local path `models/gemma-4-e4b-qat-q4_0/`; phone path `/data/local/tmp/gemma/models/`. (ggml-org, unsloth and bartowski also have E4B repos; the Google QAT one is the only Q4_0 QAT release.) The HF download was slow (about 2-4 MB/s, shared with another download); the adb push took 128 s.

## Smoke numbers (UN-CONTROLLED: single run, `-r 1`, no thermal or battery control, no cooldown, other apps unknown, phone idle on USB)

`llama-bench -p 64 -n 64 -r 1`:

| backend | config | pp64 t/s | tg64 t/s |
|---|---|---|---|
| CPU | 4 threads | 27.4 | 9.8 |
| CPU | 6 threads | 41.5 | 11.1 |
| OpenCL (Adreno 825) | -ngl 99 | 200.8 | 13.6 |

`llama-cli -ngl 99 -n 64 -st` (OpenCL, chat template, short prompt): prompt 54.5 t/s (tiny prompt, so not comparable to pp64), generation 12.9 t/s.

OpenCL: device `QUALCOMM Adreno(TM) 825 (OpenCL 3.0)` was accepted (listed as 7595 MiB, 6571 MiB free). Output was coherent: a correct two-sentence Rayleigh scattering explanation, no garbage.

## Notes for the benchmark harness

- Use `llama-bench` for numbers; `llama-cli` in this build is conversational by default (`-st` for single-turn, redirect stdin from /dev/null or it waits for input).
- OpenCL wins prompt processing by about 5x over 6 CPU threads, but decode is only about 20% faster (memory-bound); 6 threads beat 4 on CPU. 8 threads and the big/little core pinning are untested.
- `--list-devices` is a fast check that the GPU is visible.
