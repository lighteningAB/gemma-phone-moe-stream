# Rule for the 4-token allowance, written before the first run (2026-12-23)

**Question.** The fix lets up to 4 tokens at the far end of the sliding window be missing. Does that change replies more
than the normal rounding differences of this engine do?

**Method** (`scripts/allowance.cpp`). For each text: a chat (text + question, a short reply, a second question). A fresh read of
it writes the reply, up to 64 words (tokens), always taking the first choice. Then the memory is set up as after a GPU prompt read,
with exactly 0, 1, 2, 3 or 4 tokens missing at the far end of the window; the rest of the chat is read, and the fresh
reply is fed in word by word. At each word: is the first choice still the fresh read's? If not, the gap is how far the new
choice is below the fresh read's best, in the fresh read's scores.

**Normal difference.** Two runs with 0 missing: "0a" set up as above, "0b" read in two pieces instead of one.
They differ from the fresh read by rounding only. G0 = the largest gap in either.

**Texts.** At least 10 ordinary ones per model, and 3 "opening" ones where the missing tokens are the chat's
first ones after the start token (the shortest chat the allowance applies to; the likeliest place for harm).

**The allowance fails** on a model if, for any of 1, 2, 3, 4 missing:

- A. a changed first choice has a gap above max(2 x G0, 0.1), or
- B. more first choices change than with 0a: one-sided sign test over the words where only one of the two changed, p < 0.05.

If it fails: stop, report, and do not open the PR. The average distance between the two word distributions (KL) is printed
too; it decides nothing.

**Note, same day, before any result was read.** The first E4B run was stopped after two and a half minutes for a thread limit on the Mac and its
output thrown away unread. Models run one at a time, on 4 threads while the limit holds and on 9 otherwise; within one test the count never changes.
The rule is unchanged.
