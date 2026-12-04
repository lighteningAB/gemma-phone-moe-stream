# demo-share (Margin) test notes (2026-12-04)

## Fake mode
- `MainActivity` (launcher page: how-to, sample, paste box), `MainActivity --ez fake true` (sheet opens over it: simulated queue "1 ahead of you (simulated)", reading, writing, summary, Copy / Share) and `ShareActivity --ez fake true --ez autorun true --es action translate --es lang japanese` (dark theme). No crash or exception.
- Fault found and fixed: with the sheet open, the status-bar and navigation-bar areas were solid black bands and the status icons disappeared (the sheet theme derives from the legacy `Theme.Translucent`).
- Remaining minor faults: in the waiting card the second text line wraps under the clock ("1 ahead of 0:02 / you"); the footer line is cut ("... streamed from flash · on ..."); the action chips row is cut at "Translate" (it scrolls sideways). Fake "Reading your text · about 246 tokens at ~15 per second" lasts about 3 s, not 16 s; the fake Japanese answer reports "8 tokens" (fake engine counting).
- Dark theme readable (fake-dark-3-done.png, fake-dark-1-idle-scrolled.png).

## Real mode (26B)
Run 1, main scenario (`MainActivity --ez autorun true`, sample email, Summarise). Before: MemAvailable 10.48 GB (model unloaded), battery 40.0 C.
- Finished. 29.6 s wall from submit to done, of which 2.7 s model load. Prompt 238 tokens at 18.9 tok/s, 78 tokens written at 5.51 tok/s.
- Output: "Movers arrive on Thursday 14 March at 8:00, so please pack desks by Wednesday evening and note that IT disconnects monitors at 16:00 on Wednesday. The new office on level 4, east wing, opens on Monday 18 March, with parking passes available at reception from Tuesday. Request extra crates or fragile packaging by Tuesday noon." Accurate against the email; it leaves out "take your laptop home" and that old passes stop on Friday.

Run 2, real share intent plus the queue check. MemAvailable 4.85 GB (26B loaded), battery 40.0 C before, 42.0 C after.
- demo-template was started first with a prompt (110 tokens max). 6.6 s later: `am start -a android.intent.action.SEND -t text/plain -n dev.moeflash.demo.share/.ShareActivity --ez autorun true --es action reply --es android.intent.extra.TEXT '<text>'` (the whole command quoted for the device shell, so the text keeps its spaces).
- Text: "Hi, the plumber can only come on Tuesday between 9 and 11 or Thursday after 3. Which one works for you? Also the landlord asks whether the kitchen tap still drips. Thanks, Maya"
- The sheet opened over demo-template, labelled "From Shell · ≈ 44 tokens", with "Waiting for the engine · Another app is using Gemma right now · 1 ahead of you" and the chip "Busy · 1 waiting" (real-2a-queued.png). Service log: template job queued at position 0, share job at position 1, share started when the template job finished (waited 13.0 s). Both completed: template 93 tokens at 5.47 tok/s, share 35 tokens at 5.97 tok/s (prompt 152 tokens at 17.3 tok/s).
- Wall time for the share job: 27.6 s from submit, 14.5 s of it its own run.
- Output: "Tuesday works best for me. Regarding the kitchen tap, it is still dripping slightly. I'll make sure I'm home by [time] to let them in." A usable draft, but it invents the answers (which day, that the tap still drips) and leaves a "[time]" placeholder.
- No errors, no garbled text.

## Fixes
- `res/values/themes.xml`: `android:windowDrawsSystemBarBackgrounds = true` in `Theme.Margin.Sheet`, so the system bars are transparent over the scrim instead of black.

## Not tested
The share sheet of a real third-party app and the text-selection menu (`PROCESS_TEXT`, Replace), Rewrite / Translate / Explain on the real model, Copy, Share onward, drag to dismiss, the paste box and keyboard, long input being cut at about 350 tokens.
