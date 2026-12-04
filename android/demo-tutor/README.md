# Step tutor (demo-tutor)

A problem goes in; Gemma 4 26B, running on the phone, works it out in a visible scratchpad, then
teaches it back one step at a time instead of dumping the answer. Each step has a hint, the working
(hidden until asked for) and a check question. Type an answer and the model marks it; ask it to
"explain differently" and it rewrites the step another way. Light theme is an exercise book, dark
theme is a chalkboard. Footer and chip show model, queue position, phase and tok/s throughout.

Main scenario: pick "Café order" (8 built-in problems: word problem, algebra, percentages, physics,
code bug, logic, probability, geometry) -> scratchpad thinks -> lesson streams in, step 1 usable while
later steps are still being written -> answer step 1 wrong, model marks it -> explain differently ->
show working, answer right -> next steps -> final answer.

Calls (all via demo-kit):
1. Plan: `thinking = true`, plain text, maxTokens 1000 (~150 prompt tokens). If thinking eats the
   budget and the plan is empty, it re-plans with thinking off. "Skip the scratchpad" cancels it.
2. Lesson: JSON schema (topic, 3-6 steps of title/hint/working/check/expected, answer), maxTokens 900,
   ~250-350 prompt tokens. Parsed incrementally while it streams.
3. Judge: JSON schema {verdict: correct|close|wrong, feedback}, maxTokens 96. Skipped when the answer
   obviously matches (same text, or the same single number), labelled "matched instantly".
4. Explain differently: plain streamed text, maxTokens 140.

```
cd android && ./gradlew :demo-tutor:assembleDebug
adb install -r demo-tutor/build/outputs/apk/debug/demo-tutor-debug.apk
adb shell am start -n dev.moeflash.demo.tutor/.MainActivity --ez fake true                  # canned, no engine
adb shell am start -n dev.moeflash.demo.tutor/.MainActivity --ez fake true --ez autorun true # canned, hands-free
adb shell am start -n dev.moeflash.demo.tutor/.MainActivity --ez autorun true                # real engine, hands-free
adb shell am force-stop dev.moeflash.demo.tutor     # needed before switching fake <-> real
```

Extras: `fake` (bool), `autorun` (bool), `sample` (int 0-7, default 0), `thinking` (bool, default
true), `problem_b64` (base64 problem text, starts at once). Logs: `adb logcat -s MoeDemo:*`.

Not verified: built only (assembleDebug succeeds); never run on a phone or emulator, so layout,
fake-mode timing, autorun pacing and every real-model behaviour (thinking length, JSON quality,
judge accuracy) are untested. Real-mode end-to-end with thinking is slow: roughly 1-2 min of
scratchpad plus about 1 min of lesson; step 1 appears well before the lesson finishes.
