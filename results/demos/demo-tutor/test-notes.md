# demo-tutor (Step tutor) test notes (2026-12-04)

## Fake mode
- `--ez fake true` (compose screen) and `--ez fake true --ez autorun true` (Café order): scratchpad, plan, lesson streaming with step 1 usable, a wrong answer marked by the judge, "explain differently", the working, the remaining steps, final answer "3 muffins (and 5 coffees)". About 95 s. No crash or exception.
- While the lesson is still being written, a check of step 1 waits behind it: "Marking your answer · Waiting · 1 ahead (the lesson is still being written)" (fake-dark-2-stream.png).
- Fault found and fixed: in dark theme the screen title, the lesson title and the step titles were black on dark.
- Not fixed: the footer keeps the label of the last side call ("Explaining ·") after everything has finished; a long working line in the finished list is cut with "…"; after a live theme switch the status-bar icons keep the old theme's colour until the app restarts. The lesson state survives a theme switch.

## Real mode (26B)

Run 1, main scenario (`--ez autorun true`, Café order, thinking on). Before: MemAvailable 10.56 GB (model unloaded), battery 38.0 C.
- Did not finish. The scratchpad was still thinking after 147 s; the run was stopped by the tester when the battery reached 45.0 C (Android thermal status 3, severe). Service log at the stop: 173-token prompt at 18.1 tok/s, 703 generated tokens of which 702 thought tokens, 4.93 tok/s, no plan text yet, lesson not started.
- The thought text was on task but circular: it had the equation `2.50(m + 2) + 1.50m = 17` early, then went through checklists ("Under 80 words? Yes. Exactly in the form? Yes.") and "Self-Correction during drafting" and began redrafting the steps (real-1b-scratchpad-late.png).
- What happens to wait time: with thinking on, nothing but the scratchpad is shown for at least 2.5 minutes on this problem, and the budget is 1000 tokens (about 3.4 minutes at 4.9 tok/s) before the app would re-plan without thinking. "Skip the scratchpad, teach now" is offered the whole time (not tapped). The lesson and the first usable step come after that.
- The scratchpad header under-counts: it showed "~395 tokens · 141 s" when the engine had produced about 680 thought tokens.
- Heat: 38 -> 45 C in 2.5 minutes; the phone cannot run this scenario end to end from 38 C without passing 45 C.

Run 2, own problem (`problem_b64`, `--ez thinking false`). Before: MemAvailable 11.05 GB (model unloaded), battery 38.0 C; after: 41.0 C.
- Problem: "A train leaves at 09:15 and arrives at 11:40. The ticket costs 12p per minute of travel. How much does the ticket cost in pounds?"
- Finished. Lesson: 229-token prompt at 18.9 tok/s, 307 tokens at 5.75 tok/s, 3 steps; 68 s from start to the complete lesson including a 2.4 s model load. Step 1 was on screen and usable at about 40 s (real-2a-lesson-stream.png).
- Lesson "Time and Cost Conversion": 1) Calculate total travel time, "11:40 - 09:15 = 2 hours and 25 minutes."; 2) Calculate total cost in pence, "145 minutes * 12p = 1740p."; 3) Convert pence to pounds, "1740 / 100 = 17.40." Answer "17.40 pounds". Correct. Hints and check questions are sensible ("How many total minutes are in 2 hours and 25 minutes?").
- The hands-free walk-through answered all three checks with the expected answers; all were "Matched instantly, no model call". Whole run about 85 s.

Run 3, judge on the same lesson (typed by hand through adb). Battery 41 -> 40 C.
- "Go over it again", answer to step 1 changed to "150 minutes", Check. The judge took 14 s (160 of 167 prompt tokens at 18.5 tok/s, 34 tokens at 6.35 tok/s): verdict "wrong", feedback "You are very close, but it looks like you added a few extra minutes by mistake!". Correct verdict, usable feedback.
- Keyboard: the footer and the answer field stay above the keyboard (real-3a-keyboard.png).
- No errors, no garbled text.

## Fixes
- `MainActivity.kt`: root `Surface(color = background)` so unstyled text follows the theme in dark mode.

## Not tested
A complete lesson with thinking on, the automatic re-plan when thinking uses the whole budget, "Skip the scratchpad", "Explain differently" and "Show the working" on the real model, the other seven sample problems, a check made while the lesson is still streaming on the real model (queue wait).
