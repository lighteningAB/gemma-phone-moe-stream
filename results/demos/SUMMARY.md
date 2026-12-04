# Demo apps: on-phone test summary (2026-12-04)

One phone (Android 16, 1260x2800), engine service reinstalled from the current build, 26B MoE (default) and the dense 4B. Each app was run in fake mode (light and dark) and on the real model. Details, quoted outputs and screenshots are in `<app>/test-notes.md`.

| App | Fake mode OK? | Real mode OK? | Wall time, main scenario | Decode tok/s (26B) | Output quality | Faults | Fixes made |
| --- | --- | --- | --- | --- | --- | --- | --- |
| demo-arena | Yes, after fixes | Yes, 2 challenges | 23 s (4B then 26B, incl. two model loads) | 4.8-5.4 (4B: 9.8-10.5) | Both models correct on both prompts; 26B explains better | Order 4B then 26B honoured, switch times shown. Subtitle and one status line cut | Status-bar inset; dark-theme text colour |
| demo-agent | Yes, after fix | Yes, 3 runs | 51 s (plan 32 s, reply 16 s) | 4.7-5.9 | Plans parse and are right; "next Wednesday" correct; "Friday" on a Friday resolved to today; reply claims things were "set" after a rehearsal | Calendar hand-off stops at Google Calendar's account dialog; a theme switch drops the run | Dark-theme text colour; scroll to the end of the reply |
| demo-batch | Yes, after fix | Yes, 9 + 3 notes, then cancelled | 14.5 s per note (first note 20 s) | 4.7-6.5 | Tags, summaries and action items accurate | Pace and finish estimate about 2x too slow; Pause / Cancel buttons jump while a note streams; "finish: all done" after cancel; 38 -> 43 C in 2 minutes | Status-bar inset |
| demo-digest | Yes, after fixes | Yes, but sorting has errors | 183 s (25 notifications, 4 batches) | 5.0-5.3 | Most lines good; the two most urgent items were skipped and filed under "Can wait"; unrelated senders merged 3 times | 36 -> 44 C over the run; a theme switch drops the digest | Status-bar inset; dark-theme text colour |
| demo-share | Yes, after fix | Yes, incl. real share intent and queue check | 30 s (summary of the sample email) | 5.5-6.0 | Summary accurate; reply draft usable but invents answers and leaves "[time]" | Queue position shown and both jobs completed. Minor text clipping in the status card and footer | System bars were black bands over the sheet |
| demo-extract | Yes | Yes, 2 runs | 40 s (detect 11 s + fill 27 s) | 5.4-5.5 | All fields correct for the invite and for an own business card; date mismatch flagged | Contact hand-off stops at Google Contacts' account chooser; odd Card/JSON toggle; warning text says "Thursday or Sunday" | None |
| demo-interpreter | Yes | Yes: EN-JA, EN-FR, phrase book | 57 s (4 turns + note); 9-11 s per sentence | 5.9-7.6 | Translations correct both ways in both pairs; phrase book usable; the "what they mean" note is wrong | Minor clipped labels | None |
| demo-tutor | Yes, after fix | Partly: lesson without thinking works; the main scenario with thinking did not finish | Not finished: 147 s in the scratchpad (702 thought tokens, no plan) when stopped at 45 C. Without thinking: 68 s to a full 3-step lesson | 4.9 thinking, 5.8-6.4 otherwise | Lesson and judge correct on an own problem | Thinking path too slow and too hot for this phone; scratchpad token count under-reports | Dark-theme text colour |

Common findings
- Decode on the 26B was 4.7-6.5 tok/s in the apps (one 10-token answer at 7.6), below the 6-8 tok/s budget; the phone was at 38-45 C for almost all real runs.
- Heat limits everything: about one minute of generation adds 2-3 C, cooling on the charger is about 1 C per 1-3 minutes. Runs longer than about 2.5 minutes from 38 C pass 44-45 C (Android thermal status 3).
- Four of the eight apps had no root `Surface`, so text without an explicit colour was black in dark theme (fixed in arena, agent, digest, tutor; share, batch, extract and interpreter were already correct).
- Three apps put the status-bar inset on a scrolling item, so content scrolled under the status bar (fixed in arena, batch, digest).
