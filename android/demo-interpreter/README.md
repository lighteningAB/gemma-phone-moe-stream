# demo-interpreter: Offline interpreter

Two people, one phone, no network. Each utterance is translated by Gemma 4 26B on the phone and
shown in large type for the other person. The bigger model adds three things a phrase app can't:
a **tone** control (casual / neutral / polite), a **"what they probably mean"** note on demand
(indirectness, politeness, custom), and a **phrase book** written for a situation you describe
(schema-constrained JSON: phrase, translation, pronunciation hint).

- **Talk**: conversation list, language "ticket" (12 languages, swap), tone, composer with a You/They toggle.
- **Face to face**: split screen; the top half is turned 180° for the person across the counter, and
  each half has its own mic and field and shows the other side's words already translated.
- **Phrase book**: describe a situation or pick one (allergy, pharmacy, train ticket...); finished
  phrases appear while the JSON is still streaming; speak one or put it in the conversation.
- Engine chip (model, queue, tok/s) in every screen; each bubble shows queue position, live tok/s and its stats.
- Speech: system `RecognizerIntent` (offline preferred) and `TextToSpeech`; no permissions. Missing
  recognizer or voice shows a snackbar and typing still works.

**Main scenario** (built in): an English-speaking traveller asks a Japanese pharmacist for headache
tablets (ibuprofen allergy), 4 turns in polite tone, then the note on the pharmacist's indirect
"better after a meal" answer.

```
./gradlew :demo-interpreter:assembleDebug
adb install -r demo-interpreter/build/outputs/apk/debug/demo-interpreter-debug.apk
P=dev.moeflash.demo.interpreter/.MainActivity
adb shell am start -n $P --ez fake true                       # fake: plays the scenario by itself
adb shell am start -n $P --ez fake true --ez autorun false    # fake, empty screen
adb shell am start -n $P --ez fake true --es screen face      # scenario in face-to-face mode
adb shell am start -n $P --ez fake true --es screen phrases   # phrase-book scenario (allergy)
adb shell am start -n $P --ez autorun true                    # real engine, same scenario
adb shell am start -n $P --es from en --es to fr --es say_b64 "$(printf 'Where is the station?' | base64)"
```

Extras: `fake`, `autorun` (bool), `screen` talk|face|phrases, `from`/`to` (en es fr de it pt ja zh ko ar hi th),
`tone` casual|neutral|polite, `situation_b64`, `say_b64` + `side` a|b. Stop the app between fake/real runs
(`am force-stop dev.moeflash.demo.interpreter`). Results are logged under tag `MoeDemo`.

**Not verified**: only compiled, never run (no phone or emulator was available to this build).
Layout, both themes, the rotated half, keyboard insets, speech in/out and real-model output quality
(translation staying on one line, JSON phrase quality, pronunciation hints) are untested.
