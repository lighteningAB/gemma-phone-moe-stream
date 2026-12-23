# DRAFT: upstream llama.cpp pull request (not opened)

Draft only. Nothing here is posted to github.com/ggml-org. A person decides whether to open it.
Base for the PR: llama.cpp master (b13565 or newer), where Q4_0 HVX matmuls use the packed tiles.
The change was written and measured there (branch `hexagon-q4_0-32x4`), then ported to this engine's
older tree as `patches/0023-...` (off by default there, see "Plain tiles" below).

---

**Title:** hexagon: Q4_0 HVX matmul over four activation rows (packed tiles)

### What

The tiled HVX matmul (`hvx_mm_2d_tiled`, `hvx_mm_4d_tiled`) calls a kernel for two activation rows at a
time, and each call unpacks the 4-bit Q4_0 weights of every k-tile again. This PR adds a kernel for four
activation rows (`tiled_vec_dot_q4_0_32x4_packed`) that unpacks each k-tile once and uses it for four
rows. The loops use it when the weight type has one, then fall back to the 2-row and 1-row kernels for
the last rows.

Per row, the arithmetic is the same as the 2-row kernel: the same `vrmpy` products in the same order,
then the same scale multiply and accumulate. So the output is bit-identical.

### Why

Prompt reading on the NPU spends most of its time in Q4_0 matmuls. With four rows, the unpack work and
the weight loads per row go down, and the vector unit spends more of its time on `vrmpy`.

### Numbers

Snapdragon 8s Gen 4 (SM8735), Hexagon v73, Gemma 4 E4B Q4_0, `GGML_HEXAGON_NHMX=0` (HVX only; HMX gives
wrong text on this chip, see the separate issue), `--no-host`. `llama-bench`, 3 runs, phone cooled
between runs.

| | pp512 (t/s) | pp2048 (t/s) | tg64 (t/s) |
|---|---|---|---|
| master (2-row) | 73.5 | 65.7 | 17.0 |
| this PR (4-row) | 77.9 | 69.9 | 16.8 |

Profile of one 495-token prompt (`GGML_HEXAGON_PROFILE=1`): MUL_MAT time 6042 ms -> 5600 ms.

### Plain tiles: please keep the 4-row path to packed tiles only

The first version of this change also added a plain-tile kernel (`tiled_vec_dot_q4_0_32x4`), used when K
is not a multiple of 64. We ported the change to an older tree that has only plain tiles and measured
it there. The plain 4-row kernel is **slower** than the plain 2-row kernel:

| Older tree (b12928), plain tiles | pp512 (t/s), 3 cooled runs each |
|---|---|
| 2-row (stock) | 73.8, 73.8, 73.6 |
| 4-row | 68.5, 68.3, 68.6 |

MUL_MAT time went up about 9% on every matmul shape (5947 ms -> 6463 ms on the 495-token prompt).
The plain 4-row loop needs fewer instruction packets per row (59 per four rows vs 33 per two rows). But it
keeps four f32 sums plus the scale temporaries live, and the compiler spills three sums to the stack in
every k-tile. We tried a loop without unrolling (62.1 t/s), sums kept in the VTCM output rows (53.6 t/s),
and a row-by-row form (the compiler gave the same code). None beat the 2-row kernel. The packed kernel
adds its sums in qf32 and has fewer conversions, so it does not have this problem.

So the PR wires the 4-row kernel only for packed Q4_0 tiles. Plain tiles keep the 2-row kernel.

### How it was tested

- Greedy text, bit-identical: `llama-completion --temp 0 --seed 1`, `-ngl 99 --device HTP0 --no-host`,
  `GGML_HEXAGON_NHMX=0`, three prompts of 42 to 2820 tokens, 2-row vs 4-row: the same bytes. On the older
  tree, five prompts gave the same bytes (two of them generated 96 tokens).
- Speed: `llama-bench -p 512,2048 -n 64 -r 1`, three repeats, phone cooled to the same shell temperature
  before each run.
- Built with the `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` image (Hexagon SDK 6.7.0.0) for v73.
  v75, v79 and v81 also build; only v73 was run.

### Not covered

- Only Q4_0. Q8_0 and IQ4_NL have packed tiles too and could use the same pattern.
- Only v73 hardware was run.
