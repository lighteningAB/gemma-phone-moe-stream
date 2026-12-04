# demo-arena test notes (2026-12-04)

Phone: Android 16, 1260x2800, light theme by default. Engine service reinstalled from the current build first.

## Fake mode
- `--ez fake true` (idle) and `--ez fake true --ez autorun true`: runs 4B then 26B, speed panel, answer key, vote buttons. No crash, no exception in logcat.
- Faults found and fixed (see Fixes): page content scrolled under the status bar; in dark theme the headings "Your votes on this phone", "Pick a challenge" and the tally numbers were black on near-black.
- Remaining minor faults: the 26B panel subtitle is cut ("experts read fro..."); the long status line "Switching models: the 4B leaves memory, the ..." wraps to two lines and pushes the timer down (fake-dark-2-stream.png).
- A theme switch recreates the activity and the autorun intent fires again (the run restarts).

## Real mode
Before run 1: MemAvailable 10.57 GB (no model loaded), battery 34.0 C. Before run 2: 4.91 GB (the 26B was still loaded from run 1; the service unloaded it for the 4B), battery 35.0 C.

| Run | Model | Prompt tok (tok/s) | Decode tok (tok/s) | Load/switch | Run |
| --- | --- | --- | --- | --- | --- |
| 1 Sisters (challenge 0) | 4B | 72 (36.5) | 23 (9.76) | 3.4 s | 4.4 s |
| 1 | 26B | 76 (11.9) | 24 (4.79) | 3.9 s | 11.4 s |
| 2 free prompt (bat and ball) | 4B | 84 (34.2) | 31 (10.46) | 5.2 s | 5.4 s |
| 2 | 26B | 88 (13.0) | 48 (5.40) | 4.4 s | 15.7 s |

- Wall time, submit to both answers shown: run 1 23.1 s, run 2 30.7 s (service log timestamps).
- Order: service log shows the 4B job queued at position 0 and the 26B job at position 1 in both runs; the 4B ran first. Honoured.
- Switch times are shown per panel ("model switch 3.4 s" / "3.9 s") and in the speed panel ("The 26B also paid 3.9 s to switch models").
- Run 1 output. 4B: "2 / Alice's brothers have Alice and her sister as their sisters. Therefore, each brother has two sisters." 26B: "2. Alice and her sister are the only two females in the group. Therefore, any brother has exactly two sisters." Both correct (answer key: 2).
- Run 2 output. 4B: "0.05 dollars. The difference of one dollar between the bat and the ball, combined with their total cost, reveals the ball's price." (right number, empty explanation). 26B: "0.05 dollars. If the ball costs 0.05 dollars and the bat costs 1.05 dollars, the total is 1.10 dollars and the difference is exactly 1.00 dollar." Both correct; the 26B explanation is the useful one.
- Voting: tapped "26B better" after run 1; tally showed 26B 1, "Counted: 26B better." with Undo. That one real vote is left in the app's tally.
- 26B decode was 4.8-5.4 tok/s on these short answers right after a model switch (pool hit rate 0.75-0.80), below the 6-8 tok/s budget.
- No errors, no garbled text.

## Fixes
- `ArenaScreen.kt`: `statusBarsPadding()` moved from the scrolling header item to the root column, so scrolled content no longer draws under the status bar.
- `MainActivity.kt`: root `Surface(color = background)` around `ArenaScreen`, so text without an explicit colour follows the theme (was black in dark theme).

## Not tested
Typing a free prompt with the on-screen keyboard (only the `prompt_b64` extra), challenges 1-7, Stop, Reset, rule checks (word count, banned letter).
