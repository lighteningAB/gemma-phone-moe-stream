# demo-batch (Overnight batch) test notes (2026-12-04)

## Fake mode
- `--ez fake true` (setup screen) and `--ez fake true --ez autorun true`: batch starts with 12 of 40 done, ledger, live note, queue line, results list fill in; 40 of 40 "Finished". No crash or exception. Foreground service is up (`isForeground=true`, type specialUse) without the notification permission (not granted, no dialog on autorun).
- Reinstalling the APK mid-run killed the process; on reopening the run was shown as "Paused · 19 of 40" with "Resume · 21 left", and Resume finished it. State persistence works.
- Tapping a result expands it in place (timings line "17 s · 98 in · 28 out · 6.6 tok/s"); there is no separate detail screen, so Back leaves the app.
- Fault found and fixed: result rows scrolled under the status bar (fake-light-2b-results.png is before the fix; fake-dark-3b-results.png after).
- Not fixed: on the setup screen the "Start the batch" button is below the fold on first view (fake-light-1-idle.png); the title wraps to two lines when the engine chip is wide; dark theme is readable.

## Real mode (26B), job "Tag & summarise", sample pile
Before the run: MemAvailable 10.71 GB (model unloaded), battery 38.0 C.

- 9 notes done in total (8, pause, 1 more), then cancelled. 0 failed, every answer parsed.
- Speed: first note 20.1 s including a 3.0 s model load; 8 notes in 115 s wall (13:24:17 to 13:26:13), about 14.5 s per note (about 250 notes/hour). Decode 4.7-6.1 tok/s (38-58 tokens per note), prompt 11-15 tok/s; with `cachePrompt` only 40-51 of about 120 prompt tokens are read per note after the first.
- The app showed "134-179 notes/h" and "14 min left" for 32 notes. Its per-note time is measured from submit, and it keeps two jobs in the queue, so each note's time includes waiting behind the previous one; the pace shown is about half the real one.
- Output quality: good. Examples: note 1 tags `maintenance, appointment, boiler`, summary "A boiler engineer is scheduled to visit this Thursday between 8 and 12."; note 2 tags `roadmap, product-development, syncing`, "The team decided to remove offline mode from the March release and assigned follow-up tasks."; note 5 tags `transaction, declined-card, security`, "A payment of 42.00 on card 0000 was declined at an online store."; note 8 tags `bug-report, export-feature, urgent`. No garbled text.
- Close and reopen: Back (activity destroyed, launcher in front) after note 2; note 3 and 4 finished while it was closed (service log); reopening showed "4 of 40 · Working". It continues.
- Pause: stops after cancelling the note in flight (service log: job 19 `reason=cancelled` after 14 tokens) and shows "Paused · Resume · 32 left". Resume 7 minutes later redid that note in 5.7 s (the prompt was still cached: 2 of 109 tokens read) and went on.
- Cancel: both queued jobs cancelled at once, "Cancelled · 9 of 40", results kept, "New batch" offered. The "finish" field then reads "all done", which is wrong for a cancelled batch.
- Layout fault: the Pause / Cancel row sits below the live-note panel, whose height changes with every streamed line, so the buttons move by several hundred pixels while a note is written (two taps missed).
- Heat: battery went 38 -> 43 C in two minutes of back-to-back notes and peaked at 44 C after pausing; Android thermal status reached 3 (severe). The app's chip showed "hot" and "phone hot · 43°C". Cooling back to 38 C took 7 minutes with the phone idle on the charger. A 40-note batch would run hot throughout.

## Real mode, second input: job "Action items", 3 notes, then cancel
Battery 38.0 C before, 41.0 C after (55 s of work).
- Note 1: `[{"task":"Be home to let the boiler engineer in","owner":"me","due":"Thursday between 8 and 12"},{"task":"Open the side gate","owner":"me","due":"Thursday between 8 and 12"}]` (96 tokens, 5.93 tok/s).
- Note 2: three tasks; "Write the migration note" owner Dana, due Friday; "Check whether the old sync API can be switched off without breaking the tablet app" owner Leo; plus "Cut the offline mode from the March release" with no owner (120 tokens, 5.70 tok/s).
- Note 3 (a clipping): `{"actions": []}` (9 tokens). Correct.
- 3 notes in 55 s.

## Fixes
- `Ui.kt`: `statusBarsPadding()` on the list modifier instead of the status-bar inset inside `contentPadding`, so rows do not scroll under the status bar.

## Not tested
File import (system picker), Export JSON / share sheet, search, "Only while charging", the notification (permission not granted), the job "Sentiment & urgency", retries, the self-pause on severe heat (status 3 was reached only after pausing by hand), a full 40-note run.
