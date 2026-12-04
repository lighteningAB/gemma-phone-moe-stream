# Errand: offline phone agent

Type a plain request ("wake me at 6:40, remind me to call the dentist at lunch, add dinner with Sam on Friday 7pm at
Dishoom"). Gemma 4 26B, on the phone, plans 1-4 tool steps as schema-constrained JSON; each step becomes a card (alarm,
timer, calendar, text or email draft, map search, note). Nothing runs until you tap a card; intents never fire without a tap.
When every card is decided, the app (not the model) lists what really happened: saved here, opened in another app and not
confirmed, rehearsed, skipped, failed. No INTERNET permission, no dangerous permissions.

- **Date and time checks** (`Checks.kt`): the app recomputes the weekday of every date, compares it with weekdays, "today",
  "tomorrow" and day-month dates in the request, matches clock times against the times said ("half past nine tonight",
  "8 in the evening", "7pm"), flags times already past and timer lengths nobody said. A failed check marks the card
  "Check this"; nothing is silently accepted or rejected. Cards show the resolved weekday, date and "in N days".
  On the 60 scored items (`tools/demo-gap`), both models: 10 of 18 steps from wrong plans flagged, 0 of 98 from right plans
  (in-sample: the rules were tuned on this set).
- **Prompt**: today's weekday and date plus a 7-day table (MM-DD). 320-352 prompt tokens with the chat template for a
  one-line to three-step request (372 over New Year), counted with the Gemma 4 tokenizer; the old prompt was 249-281.
- **Same request on the small model**: after a plan, one tap plans the same prompt on Gemma 4 E4B (name from
  `engine.models()`, fallback `gemma-4-E4B_q4_0-it`, max 400 tokens since it indents JSON) and shows both plans as compact
  cards with missing steps and different tool / date / time / length / recipient highlighted, plus each model's time and
  tok/s. No verdict; only the code checks mark doubtful values, on both sides. Costs a model switch each way (3-5 s).
- **Waiting**: stage track (Engine, Read, Plan, Check), elapsed seconds, a reading estimate, skeleton cards that fill
  with the values as the JSON streams.
- **State**: run and both generations live in the kit's `EngineHolder`; the manifest also handles rotation, light/dark.

## Launch

```
./gradlew :demo-agent:assembleDebug
adb install -r demo-agent/build/outputs/apk/debug/demo-agent-debug.apk
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez fake true                        # fake, sample 0, rehearsal
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez fake true --ei sample 1 --ez compare true
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez autorun true --ei sample 3      # real engine
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --es request_b64 "$(printf 'Set a 7 minute tea timer' | base64)"
```

Extras: `fake`, `autorun` (default true in fake mode), `sample` 0-6, `request_b64`, `rehearse` (default true: an autorun
marks cards "Rehearsed · not run"), `compare` (autorun also runs the small model). Samples 1-4 are scored items where the
models differ (a14, a36, a43, a10; in a10 the 26B is the one a day off); in fake mode both plans are their recorded Mac
outputs with dates moved to this week, labelled as such. Log tag `MoeDemo` (plans, checks, final report).

## Not verified

Compiled only (`assembleDebug`). Not run on a phone or emulator after these changes: layout at 360 dp, dark theme,
the compare cards, skeletons, rotation/theme survival, model switching in the real service, whether the dated prompt
fixes the 26B's weekday slips. The intent hand-offs other than Calendar and Note were never tapped on a phone.
