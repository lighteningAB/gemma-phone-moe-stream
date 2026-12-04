# Errand: offline phone agent

Type a plain request ("wake me at 6:40 and remind me to call the dentist at lunch, and add dinner with
Sam on Friday 7pm at Dishoom"). Gemma 4 26B, on the phone, plans 1-4 tool steps as schema-constrained
JSON; each step becomes a card (alarm, timer, calendar, text draft, email draft, map search, note).
Nothing runs until you tap the card. Approved steps fire standard intents (`AlarmClock.ACTION_SET_ALARM`
/ `ACTION_SET_TIMER`, calendar insert, `ACTION_SENDTO` sms/mailto drafts, `geo:` search) or save a note
in app storage. When every card is done or skipped, the results go back to the model for a short
spoken-style reply: two model turns in total. No INTERNET permission, no dangerous permissions
(`SET_ALARM` is a normal permission).

Main scenario: built-in sample 0 above gives three cards (06:40 alarm, 12:30 dentist alarm, Friday 19:00
dinner event), then the reply. Turn 1 prompt is about 220 tokens (system 180 with today's date and
time and the tool list), the plan 60-120 tokens; turn 2 re-reads only the plan and the results
(about 150 tokens) and writes at most 90.

## Launch

```
./gradlew :demo-agent:assembleDebug
adb install -r demo-agent/build/outputs/apk/debug/demo-agent-debug.apk
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez fake true                    # fake engine, runs sample 0
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez fake true --ez autorun false # fake engine, idle screen
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez autorun true                 # real engine, sample 0
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --ez autorun true --ei sample 2
adb shell am start -n dev.moeflash.demo.agent/.MainActivity --es request_b64 "$(printf 'Set a 7 minute tea timer' | base64)"
```

Extras: `fake` (kit), `autorun` (default true in fake mode), `sample` 0-3, `request_b64` (implies
autorun), `rehearse` (default true): an autorun marks cards "Rehearsed · not run" instead of waiting
for taps, so turn 2 still runs; intents never fire without a tap ("Do it now" on a card runs it).
Use `--ez rehearse false` to have an autorun wait for taps. Switching fake/real needs `am force-stop`.
Plan JSON, step outcomes and the reply are logged under tag `MoeDemo`.

## Not verified

Built only (`assembleDebug` succeeds); never run on a phone or emulator, so layout, dark theme,
keyboard insets and the fake run are unseen. Untested on the real model: plan quality, date
arithmetic ("Friday" means next Friday), whether `anyOf` + `maxLength` in the schema converts cleanly
to a grammar in the service, and how each phone's Clock / Calendar / Messages apps take the intents.
