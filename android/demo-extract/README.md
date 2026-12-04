# Anything to JSON (demo-extract)

Paste or share messy text: a receipt, a party invite, a business card, a parcel email, a recipe.
Gemma 4 26B, running on the phone, names the type, fills a schema-constrained JSON record, and the
app shows it as a typed card (with a Card / JSON toggle). Every value is checked against the source
text and the calendar; doubtful ones get a yellow highlighter and a reason instead of being trusted.
Next step through other apps' insert screens, no dangerous permissions: add to calendar, add
contact, share an expense line, copy a tracking number, share a shopping list; plus share / copy JSON
and save to an in-app shelf (kept in app-private storage).

Main scenario: the built-in "Party invite" sample. Call 1 (grammar = the five type names, 4 tokens)
answers `event`; call 2 fills title, date, times, place, organiser, notes. The invite says
"Thursday 15th January" but 15 Jan 2027 is a Friday, so the date is flagged. Six samples ship in
the app (invite, café receipt, business card, dentist SMS with an ambiguous 08/12, parcel email,
recipe); all names, numbers and domains are invented (.example, UK drama phone ranges).

```
./gradlew :demo-extract:assembleDebug
adb install -r demo-extract/build/outputs/apk/debug/demo-extract-debug.apk
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez fake true                    # canned engine
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez fake true --ez autorun true  # runs the invite at once
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez autorun true                 # real engine
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez autorun true --ei sample 3 --es type event
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez autorun true --es text_b64 "$(printf 'text' | base64)"
```

Extras: `fake` (bool), `autorun` (bool), `sample` (0-5), `type` (receipt|event|contact|shipment|recipe;
skips detection), `text_b64`. Switching fake/real needs `am force-stop dev.moeflash.demo.extract`.
Shared text (ACTION_SEND text/plain) lands in the input box. Results are logged under tag `MoeDemo`.

Both calls share the system message and the quoted text, so with `cachePrompt` the fill call should
only read its task line. Input is capped at 1400 characters (about 350 tokens).

Not verified: this app was only compiled. It was never run on a phone or emulator, in fake or real
mode, so layout, dark theme, keyboard insets, the calendar / contacts intents and the real model's
output quality and timings are untested. Fonts are the system serif and monospace (no bundled fonts).
