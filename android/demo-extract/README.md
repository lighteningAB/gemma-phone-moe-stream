# Anything to JSON (demo-extract)

Messy text in (an invite, a receipt, a business card, a parcel email, a recipe), a typed record out.
Gemma 4 26B, on the phone, fills a schema-constrained JSON record shown as a card (Fields / JSON).
Code checks every value against the text and the calendar; doubtful ones get a yellow highlighter
and a reason in plain words. Next steps go through other apps' insert screens, no dangerous
permissions, no INTERNET: add to calendar, add contact, share an expense line, copy a tracking
number, share a shopping list; plus share / copy JSON and save to an in-app shelf.

- **Two entry points.** The launcher opens the full app (samples, input slip, shelf). Sharing text
  (ACTION_SEND) or picking "Turn into JSON" in the text-selection menu (ACTION_PROCESS_TEXT) opens
  `SheetActivity`, a compact sheet over the calling app that starts at once.
- **Type.** Keyword rules (`Detect.kt`) decide when one type clearly leads; only then is the model's
  detect call (about 11 s measured) skipped. Unsure text still goes to the model. "Change" re-fills as another type.
- **Waiting.** Stage 1 (type) and stage 2 (fields) with queue position, elapsed seconds and live
  tok/s; the card's fields fill in as the JSON streams (`Partial.kt`); the source text sits below.
- **Checks.** Weekday written next to that date, day/month order left open by "08/12" (unless a
  weekday settles it), no-year dates against the next occurrence, past dates for future events,
  overnight events, an order number given as tracking number, totals, phones, emails, grounding.
- **Same text on the small model.** After a record, runs the text on the E4B (first non-MoE model
  the engine lists, fallback `gemma-4-E4B_q4_0-it`) and lines the fields up: differences shaded,
  each side's flags, time and tok/s, the model-switch cost. In fake mode the "Book club" and
  "Order email" samples use real recorded 26B / E4B answers (results/demo-gap/examples.md), labelled
  so; other samples show a canned copy, labelled so.

```
./gradlew :demo-extract:assembleDebug
adb install -r demo-extract/build/outputs/apk/debug/demo-extract-debug.apk
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez fake true --ez autorun true
adb shell am start -n dev.moeflash.demo.extract/.MainActivity --ez autorun true --ei sample 6 --ez compare true
adb shell am start -n dev.moeflash.demo.extract/.SheetActivity --ez fake true --ei sample 7
```

Extras: `fake`, `autorun`, `sample` (0-7), `type` (receipt|event|contact|shipment|recipe; skips
detection), `text_b64`, `compare` (run the small model once the record is in). The sheet always
starts. State lives in the kit's retained holder: rotation and theme switches keep the record and
do not re-run autorun. Logs: tag `MoeDemo`; JSON only for samples and adb text, never shared text.

Not verified (compiled only, never run after these changes): every layout, both themes, the sheet
over another app and its two intent filters, styled shared text, the segmented toggle, the
streaming card, the rules' hit rate on real texts (no measurement; the samples were checked by
hand), the real saving from skipping detect (the fill must now read the whole prompt itself, so it
may be nearer 5 s than 11 s), the E4B comparison on the phone, the calendar / contacts hand-offs.
