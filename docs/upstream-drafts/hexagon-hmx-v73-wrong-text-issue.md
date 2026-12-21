# DRAFT: upstream llama.cpp issue (not posted)

Draft only. Do not post from this repo's automation. A person decides whether to post it, and whether it
fits better as a comment on the existing issue ggml-org/llama.cpp#31645 ("Hexagon backend: garbage output
on HTP0 for Snapdragon 8s Gen 3 (Hexagon v73)"). That issue already reports that `GGML_HEXAGON_NHMX=0`
helps on one v73 phone. What this draft adds: a second v73 chip (SM8735), both HMX matmul modes, and the
finding that flash attention also uses HMX, so moving only the matmuls off HMX does not fix the text.

---

**Title:** Eval bug: ggml-hexagon: wrong text on SM8735 (Snapdragon 8s Gen 4, Hexagon v73) when HMX is on; flash attention also uses HMX, so `GGML_HEXAGON_MM_SELECT` alone is not enough

### Name and Version

- Phone: Snapdragon 8s Gen 4 (SM8735), Hexagon v73, 16 GB, Android 16.
- llama.cpp: official release b13565 (`llama-b13565-bin-android-arm64-snapdragon`). The same result with
  release b11099, so this is not new.
- Log line: `ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.`

### Problem description

With HMX on (the default), the text from HTP0 is wrong. With `GGML_HEXAGON_NHMX=0` (HVX only) the text
is correct. Both HMX matmul modes are wrong: int8 (W8A8, `GGML_HEXAGON_MM_SELECT=3`, the default) and fp16
(`GGML_HEXAGON_MM_SELECT=2`).

Setting `GGML_HEXAGON_MM_SELECT=1` (HVX matmul) does not fix it. Flash attention also runs on HMX by
default (`GGML_HEXAGON_FA_SELECT=3`), and HMX flash attention alone is enough to make the text wrong.

All runs: `llama-completion`, `--temp 0 --seed 1`, `-ngl 99 --device HTP0 --no-host` (`--no-host`
because host buffers fail to map on v73, see #33277).

**Granite 3.1 1B-A400M Q4_0, prompt "Explain to a curious teenager why the sky is blue…", 30 tokens**

| Environment | Matmul on | Flash attention on | Text |
|---|---|---|---|
| (CPU backend) | CPU | CPU | correct: "1. The sky appears blue during the day because of a process called Rayleigh scattering…" |
| default | HMX int8 | HMX int8 | wrong: ".\+ (, and,ya briefly,yaeby,rbrb,…" |
| `GGML_HEXAGON_NHMX=0` | HVX | HVX | correct, same text as the CPU |
| `MM_SELECT=1 FA_SELECT=1` | HVX | HVX | correct, same text as the CPU |
| `MM_SELECT=1 FA_SELECT=3` | HVX | HMX int8 | wrong: "-1/ar sesserobrebzerobrebs.bz…" |
| `MM_SELECT=0` | CPU | HMX int8 | wrong: "-30 and -1. But Producers and -5…" |
| `MM_SELECT=3 FA_SELECT=1` | HMX int8 | HVX | wrong: "and,and,and,and,…" |
| `MM_SELECT=2 FA_SELECT=1` | HMX fp16 | HVX | wrong: ", toeeeesee notificationrtlringtone…" |
| release b11099, default | HMX | HMX | wrong |
| release b11099, `GGML_HEXAGON_NHMX=0` | HVX | HVX | correct |

So the matmul on HMX (int8 or fp16) is wrong, and flash attention on HMX is wrong, each on its own.

**Gemma 4 E4B Q4_0, the same question as a Gemma chat turn, 64 tokens**

| Environment | Text |
|---|---|
| (CPU backend) | correct: "The sky looks blue because of something called "Rayleigh scattering."…" |
| `MM_SELECT=3` (default) | wrong: "ـ Q_Ob了tate-bye:W-bye:W-bye:W…" |
| `MM_SELECT=2` | wrong: "-bye:W-bye:W-bye:W…" |
| `MM_SELECT=1` | wrong: ", "and:W-bye:W-bye:W…" |
| `GGML_HEXAGON_NHMX=0` | correct: "The sky looks blue because of something called **Rayleigh scattering**…" |

On Gemma 4 E4B, `MM_SELECT=1` with flash attention moved to the CPU (`GGML_HEXAGON_OPFILTER='ROPE|FLASH_ATTN.*'`)
was still wrong in our runs. Only `GGML_HEXAGON_NHMX=0`, or both matmul and flash attention on the CPU, gave
correct text. So for users today the reliable workaround on these chips is `GGML_HEXAGON_NHMX=0`, not the
`*_SELECT` switches.

Things that did not change the result: `GGML_HEXAGON_OPFUSION=0`, `GGML_HEXAGON_OPLOWER=0`,
`GGML_HEXAGON_RT_REPACK=0`, `GGML_HEXAGON_OPPOLL=1 GGML_HEXAGON_OPBATCH=1`.
`GGML_HEXAGON_NHVX=1` did not fix it either (unlike the SM8550 report in #31645).

### Cost of the workaround

HVX only is still usable. Gemma 4 E4B Q4_0, `llama-bench`, 3 runs with the phone cooled between runs:
prompt 73.5 t/s (pp512), generation 17.0 t/s (tg). The prompt speed with HMX could not be compared,
because the HMX text is wrong.

### Suggestions

1. Turn HMX off by default on v73 until this is fixed, or at least on SM8735 / SM8635 (the 8s chips).
2. Document that flash attention also uses HMX, so `GGML_HEXAGON_MM_SELECT=1` alone does not avoid HMX;
   `GGML_HEXAGON_NHMX=0` does.
3. A test-backend-ops run on the device for MUL_MAT and FLASH_ATTN_EXT with HMX on would likely show it.
   We can run one if there is an easy way to get it on Android.

### Command line

```shell
cd /data/local/tmp/llama && LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. \
  GGML_HEXAGON_MM_SELECT=1 GGML_HEXAGON_FA_SELECT=3 \
  ./llama-completion -m granite-3.1-1b-a400m-instruct-Q4_0.gguf -f granite-sky.txt -n 30 -c 2048 \
    --temp 0 --seed 1 -no-cnv --no-display-prompt --device HTP0 -ngl 99 --no-host
```
