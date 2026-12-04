# demo-share: Margin, a share-sheet assistant

Margin puts Gemma 4 26B in every app's share sheet (`ACTION_SEND text/plain`) and text-selection menu
(`ACTION_PROCESS_TEXT`). A bottom sheet opens over the calling app with five actions: **Summarise**,
**Rewrite** (clearer, shorter, friendlier, formal), **Reply** draft, **Translate** (Spanish, French,
German, Japanese, Chinese, English) and **Explain**. The answer streams in; then **Copy**, **Share**
onward, or **Replace** (selection menu in an editable field: the text goes back to the calling app).
Input over ~350 tokens is cut at a sentence or word end, and a note on screen says so.
The status card shows queue position ("Another app is using Gemma · 1 ahead"), reading progress, live tok/s and a clock.
The footer names the model and gives the measured stats. No network permission; thinking is off.

Main scenario: the built-in sample email (office move, ~150 tokens) is summarised. In fake mode a
short job from "another app" runs first, so the sheet shows the queue, then reading, then writing.

```
./gradlew :demo-share:assembleDebug
adb install -r demo-share/build/outputs/apk/debug/demo-share-debug.apk
adb shell am start -n dev.moeflash.demo.share/.MainActivity --ez fake true      # sheet opens, full canned run
adb shell am start -n dev.moeflash.demo.share/.MainActivity --ez autorun true   # real engine, sample, Summarise
adb shell am start -n dev.moeflash.demo.share/.MainActivity                     # launcher: how-to, sample, paste box
adb shell am start -n dev.moeflash.demo.share/.ShareActivity --ez fake true --ez autorun true \
    --es action translate --es lang japanese                                    # sheet straight away
adb shell am start -a android.intent.action.SEND -t text/plain \
    -n dev.moeflash.demo.share/.ShareActivity --es android.intent.extra.TEXT hello   # as from a share sheet
```

Extras (MainActivity passes them on to the sheet): `fake` (bool), `autorun` (bool), `action`
(`summarise|rewrite|reply|translate|explain`), `tone` (`clearer|shorter|friendlier|formal`), `lang`
(`spanish|french|german|japanese|chinese|english`); ShareActivity also takes `text_b64` (base64 text).
Stop the app between fake and real runs: `adb shell am force-stop dev.moeflash.demo.share`.
Finished answers are logged under tag `MoeDemo` (`[share] done ...`).

Prompts: a ~35-token system line (only the text, no preamble, no markdown), a 15-40-token
instruction, then the text in triple quotes: at most ~430 prompt tokens. maxTokens 120 (summary) to
220 (rewrite, translate). Output is cleaned for display (markdown, "Here is..." lines, wrapping quotes).

Not verified: built only (`assembleDebug` succeeds). It was never run on a phone or emulator:
layout, light and dark theme, the sheet animation, keyboard insets, the PROCESS_TEXT result in a real
editor, the caller name ("From Chrome", which may be hidden by package visibility) and the real
model's output quality and timing are all unchecked.
