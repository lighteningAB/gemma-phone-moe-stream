# NPU-S1 slice A: 4-row Q4_0 HVX kernel (patch 0023), A/B on the phone

Phone: SM8735 (Snapdragon 8s Gen 4), Hexagon v73, 16 GB. Model: gemma-4-E4B_q4_0-it.gguf.
Build: third_party/llama.cpp at patches/BASE + patches 0001-0023, CPU side built with
`scripts/build-android-htp.sh` in this folder (run in the toolchain container: `docker run --rm --platform linux/amd64 -v "$PWD:/repo" ghcr.io/snapdragon-toolchain/arm64-android:v0.8 bash /repo/results/npu-s1a-4row-20261221/scripts/build-android-htp.sh`), DSP side with `scripts/build-hexagon-skel.sh v73`.
Every run: `GGML_HEXAGON_NHMX=0` (HVX only), `--device HTP0 -ngl 99 --no-host`.
`GGML_HEXAGON_MM_X4=0` = stock 2-row kernel ("x2"), `=1` = 4-row kernel ("x4").

## Result in one line

Text is bit-identical, but in this tree the 4-row kernel is about 7% **slower**, so patch 0023 leaves it
off by default.

## Text (greedy, `--temp 0 --seed 1`), `text/`

| Prompt | Prompt tokens | Tokens generated | x2 vs x4 |
|---|---|---|---|
| prose-turn | 42 | 64 | same bytes |
| q-tides | 516 | 96 | same bytes |
| code-turn | 61 | 96 | same bytes |
| chat-doc | 2820 | 21 (model stopped) | same bytes |
| long-research-q | 2721 | 29 (model stopped) | same bytes |

## Speed, `bench/` (llama-bench `-p 512 -n 64 -r 1`, order alternated, shell cooled to 32.5 C before each run)

| Kernel | pp512 runs (t/s) | tg64 runs (t/s) |
|---|---|---|
| x2 (stock) | 73.76, 73.82, 73.58 | 16.43, 16.46, 16.49 |
| x4 | 68.51, 68.28, 68.61 | 16.41, 16.38, 16.69 |

Default after the change (no `GGML_HEXAGON_MM_X4` set): pp512 74.63 t/s, the same as stock.

## Profile, `profile/` (`GGML_HEXAGON_PROFILE=1`, long-cut600 = 495-token prompt)

MUL_MAT total 5947 ms (x2) vs 6463 ms (x4), +9%. The increase is about the same on every matmul shape.

## Why (from the disassembly of the v73 skel)

- x2 inner loop: 33 packets per k-tile for 2 rows. x4: 59 packets per k-tile for 4 rows, so fewer per row.
- But x4 spills 3 of its 4 f32 sums to the stack every k-tile (store at the end of the loop, load in the
  next iteration). Likely stalls there.
- Tried: no unroll of the inner loop (pp512 62.1), sums kept in the VTCM output rows (53.6), unpack first then
  row by row (same machine code as before). None beat x2.
- On b13565 the same change is faster (pp512 73.5 -> 77.9), because Q4_0 there uses packed tiles
  (2 k-tiles in 9 vectors) and a packed 32x4 kernel that adds in qf32. This tree has no packed tiles;
  they came upstream in ggml-org/llama.cpp#34650 ("add packed 1D weight DMA and valign kernels").
