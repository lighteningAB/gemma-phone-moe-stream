# Small vs Big (demo-arena)

The same prompt goes to the dense 4B model (`gemma-4-E4B_q4_0-it`) and then to the 26B mixture of
experts (`gemma-4-26B_q4_0-it`), both on the phone. The answers stack, each with its tok/s, tokens,
seconds and the model-switch time; you vote which is better and a running tally stays on the phone.
The app shows the 4B is faster (a speed panel says by how much) and never says which answer wins.

**Main scenario.** Pick one of 8 challenges (Sisters, Change, Five words, No letter e, Empty list,
Knights, Planets, Strawberry) or write your own, tap **Run both**. The 4B runs first; the 26B panel
shows "Next in line", then "Switching models" with a live timer, then streams. When both are done:
the speed comparison, an answer key (where there is one), rule checks run by code (word count,
banned letter, planet order, empty-list guard), and the vote buttons.

Model names come from `listModels()` (first dense E4B, then the default MoE), with the names above as
fallback. Requests: greedy (`temperature 0`), thinking off, one shared system line asking for plain
text; prompts are 25-70 tokens (about 50-100 with the system line and template), `maxTokens` 30-140
per challenge, 180 for free input. A full challenge takes roughly 20-45 s on the phone.

## Launch

```
./gradlew :demo-arena:assembleDebug
adb install -r demo-arena/build/outputs/apk/debug/demo-arena-debug.apk
adb shell am start -n dev.moeflash.demo.arena/.MainActivity --ez fake true                     # canned run
adb shell am start -n dev.moeflash.demo.arena/.MainActivity --ez fake true --ez autorun true   # fake, no taps
adb shell am start -n dev.moeflash.demo.arena/.MainActivity --ez autorun true --ei challenge 4 # real engine
adb shell am start -n dev.moeflash.demo.arena/.MainActivity --es prompt_b64 "$(printf 'your prompt' | base64)"
```

Extras: `fake` (bool, read at activity creation; `am force-stop` to switch), `autorun` (bool, runs a
built-in challenge), `challenge` (int 0-7, default 0), `prompt_b64` (free prompt, runs at once).
Finished answers are logged under the tag `MoeDemo`. Fake-mode votes are stored apart from real ones.

## Not verified

Built with `assembleDebug` only; it has not been run on a phone or emulator (no device access while
it was written). Unchecked: the layout on a 6.7 inch screen in both themes, keyboard behaviour, the
real queue order of the two jobs (they are submitted back to back), and how the real models do on
the challenges. The fake answers are written by hand to look plausible; they are not model output.
