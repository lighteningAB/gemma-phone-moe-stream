# Overnight batch

Leave the phone a pile of notes and come back to answers. The 26B model works through every note
on the phone, one at a time, from a foreground service. This app keeps at most two jobs in the
shared engine queue, so other apps' jobs still get a turn between notes.

**Main scenario.** Pick a pile (the built-in 40 invented notes, messages and clippings, or a text file
from the system picker, one note per blank-line-separated block). Pick a job: *Tag & summarise*,
*Action items* or *Sentiment & urgency*. Each one is a single JSON-schema call per note. Then press
Start. A ledger with one cell per note fills in. Next to it are notes per hour, the finish time, the
token count, the phone's thermal state, the live note with its JSON streaming in, and the next note's
queue position. You can pause, resume or cancel, and choose "Only while charging". The app backs off
and retries when the engine is gone and pauses itself when the phone reports severe heat. Results
are saved to app storage after each note and survive closing the activity. You can search them, open
a result to see its timings, and export everything as JSON through the share sheet.

```
./gradlew :demo-batch:assembleDebug
adb install -r demo-batch/build/outputs/apk/debug/demo-batch-debug.apk
adb shell am start -n dev.moeflash.demo.batch/.MainActivity --ez fake true --ez autorun true   # fake, starts at once
adb shell am start -n dev.moeflash.demo.batch/.MainActivity --ez autorun true --es job triage  # real engine
adb shell am force-stop dev.moeflash.demo.batch      # needed before switching between fake and real
```

| Extra | Meaning |
| --- | --- |
| `--ez fake true` | canned answers from the kit's FakeEngine at the 26B's speed, no engine service needed |
| `--ez autorun true` | starts a new batch over the sample pile right away, with no taps and no permission dialog |
| `--es job tags\|actions\|triage` | job for autorun (default `tags`) |
| `--ez charging true\|false` | sets "Only while charging" |

Fake mode starts a sample batch with 12 notes already done, so a screenshot shows results at once;
the rest stream live at ~8 tok/s (~12 s a note). Prompts: a system line plus the instruction (60-80
tokens), note last (cut at 640 chars, ~160 tokens). Answer limits 96 / 176 / 80 tokens; a retry gets
1.5x with temperature 0.4. Thinking is off.

**Not verified.** The app was built with Gradle and has never run on a phone, in fake or real mode.
Not checked yet: the layout, the dark theme, keyboard insets, starting the foreground service
(specialUse type) on Android 14+, the wake lock, the file import and the share sheet. The speed per
note on the real model and how well the 26B fills each schema are also unmeasured.
