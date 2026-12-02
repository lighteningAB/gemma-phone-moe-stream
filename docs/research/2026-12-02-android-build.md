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
