# 04 - Small against big: where the 26B beats the E4B on the demo tasks

Question: the demo apps (`android/demo-*`) are meant to show what a 26B model on a phone unlocks. Is there measured evidence that
the 4B model (Gemma 4 E4B) does worse on those tasks, and by how much? Both models QAT Q4_0, run on the Mac (M4 Pro, CPU build
`build/host-cpu/bin/llama-server`), one model process at a time, greedy (temperature 0, seed 1), thinking off. The phone was not used.

Short answer: a gap exists on general knowledge and reasoning (Part 1) and on the agent's date and time arithmetic and multi-step
plans. On extraction it is small (2 field points). On notification triage, short summaries, rewrites, reply drafts and single-sentence
translation no gap was measurable at these item counts.

## Method

- **Part 1**: the 290 scored items of note 02 (`tools/quality/tasks.py`: 200 four-choice, 60 GSM8K, 30 HumanEval executed), same
  prompts, grammar, token limits and scorers; the E4B run is new, the 26B side is the stored k=8 run (`tools/demo-gap/part1_e4b.py`).
- **Part 2**: five families of new items, one per demo app. System prompt, user-prompt layout, JSON schema or grammar and token limit
  are copied from each app's Kotlin source (`tools/demo-gap/items_*.py` name the file). Requests go through `/v1/chat/completions`, so the
  model's own chat template is applied to system + user messages with thinking disabled, as the phone service does. Reference clock for
  every item: Wednesday 2026-11-25 14:20. Items and gold answers were written for this note by a language model (the author of the
  note), with hard cases on purpose; all names and numbers are invented.
  - *agent* (60 requests): plan JSON. Right = same number of steps as the gold, every gold step matched by a different plan step with
    the right tool, exact time / date / minutes, right recipient, required keywords. 6 requests no tool can serve: the schema forces
    at least one step, so a plan passes when it is a single note or map step.
  - *extract* (51 texts: 11 events, 10 each of contacts, receipts, parcels, recipes): the app's two calls (classify with the grammar,
    then extract with the schema of the gold type). Score = fraction of gold fields right (302 fields; normalised match, exact dates
    and numbers, multiset of line prices). Fields with no single right answer are left out.
  - *digest* (36 batches of 8 = 288 notifications; gold 56 now / 63 today / 169 later): tier per notification. A notification the model
    does not return is filed under "later", as the app does. Also: recall on "now", unreturned notifications.
  - *interpreter* (40 utterances: English into Japanese, French, German, Spanish, 6 each; 4 each back into English; idioms, false
    friends, numbers, politeness): both outputs shown as A / B shuffled per item, rated for adequacy and register (1-5) before the key
    was opened. **One rater, and the rater is a language model.**
  - *share* (40 texts: 16 summarise, 12 rewrite, 12 reply): right = every gold key fact present (3 per summary, 5 per rewrite), no
    number that is not in the source, "shorter" under 75 % of the source; replies: no invented number.
- Statistics (`tools/demo-gap/stats.py`): difference = 26B - E4B on the same items; 95 % interval by paired bootstrap over items;
  p by exact McNemar for right / wrong scores, by a sign-flip permutation test for fractional scores.
- Two departures from the apps: the interpreter and share apps sample at temperature 0.2-0.6, here both models are greedy; the
  interpreter's stop string (newline) is applied after generation (first non-empty line).

## Part 1: the 290-item set

| set | n | E4B | 26B | 26B - E4B, points [95 % CI] | 26B only / E4B only right | McNemar p |
|---|---|---|---|---|---|---|
| multiple choice (MMLU + ARC) | 200 | 73.5 % [67.0, 79.1] | 87.5 % [82.2, 91.4] | +14.0 [+9.0, +19.5] | 31 / 3 | 8e-07 |
| - MMLU | 120 | 66.7 % | 83.3 % | +16.7 [+9.2, +24.2] | 23 / 3 | 9e-05 |
| - ARC-Challenge | 80 | 83.8 % | 93.8 % | +10.0 [+3.8, +17.5] | 8 / 0 | 0.008 |
| GSM8K | 60 | 86.7 % [75.8, 93.1] | 93.3 % [84.1, 97.4] | +6.7 [+1.7, +13.3] | 4 / 0 | 0.125 |
| HumanEval (executed) | 30 | 90.0 % [74.4, 96.5] | 96.7 % [83.3, 99.4] | +6.7 [0.0, +16.7] | 2 / 0 | 0.5 |
| all 290 | 290 | 77.9 % [72.8, 82.3] | 89.7 % [85.6, 92.7] | +11.7 [+7.9, +15.9] | 37 / 3 | 2e-08 |

**The multiple-choice harness could not be reused unchanged.** `tasks.py` prefills an empty thought channel
(`<|channel>thought\n<channel|>`) before the answer letter, because the 26B opens every reply that way. The E4B does not write
that channel; with the prefill it answers "A" on 194 of 200 questions (21.0 % right, below the 25 % of guessing). That number is a
format artefact and is not used. The row above gives each model the format it produces itself: no prefill for the E4B (answers
A 44 / B 41 / C 65 / D 50), prefill for the 26B (the published 87.5 %). The mirror
case holds: without the prefill the 26B answers "D" on 140 of 200 (27.5 %), because the one grammar-constrained token lands where it
wants to open the channel. So no single raw prompt gives parseable letters from both models; the per-model format is the only valid
comparison here, and it is not literally the same prompt suffix (same question text, same grammar, same one-token argmax).
GSM8K and HumanEval use free generation and needed no change; no E4B reply hit a token limit.

## Part 2: demo-task families (app token limits)

| family | n | score | E4B | 26B | 26B - E4B [95 % CI] | 26B better / E4B better | p |
|---|---|---|---|---|---|---|---|
| agent | 60 requests | plan right | 78.3 % (47) | 90.0 % (54) | +11.7 [+1.7, +21.7] | 9 / 2 | 0.065 |
| extract | 51 texts, 302 fields | fields right | 93.6 % | 95.8 % | +2.2 [+0.5, +4.1] | 7 / 1 | 0.022 |
| extract | 51 texts | all fields right | 82.4 % (42) | 94.1 % (48) | +11.8 [+2.0, +21.6] | 7 / 1 | 0.070 |
| digest | 36 batches, 288 notifications | tier right | 82.3 % (237) | 83.3 % (240) | +1.0 [-3.8, +5.9] | 10 / 11 batches | 0.78 |
| digest | 56 "now" notifications | recall on "now" | 55 / 56 | 55 / 56 | 0.0 [-4.2, +4.2] | 1 / 1 | 1.0 |
| interpreter | 40 utterances | adequacy 1-5, blind | 4.75 | 4.95 | +0.20 [0.00, +0.42] | 6 / 2 | 0.12 |
| interpreter | 40 utterances | register 1-5, blind | 4.92 | 4.97 | +0.05 [-0.05, +0.15] | 3 / 1 | 0.62 |
| share | 40 texts | facts kept, nothing invented | 95.0 % (38) | 100 % (40) | +5.0 [0.0, +12.5] | 2 / 0 | 0.5 |

Detail per family (`results/demo-gap/summary.json`, `results/demo-gap/examples.md` quotes every differing item):

- **agent**. By category: times and dates 13 / 20 against 18 / 20 (5 / 0, p = 0.06); 3-4 step plans 11 / 14 against 14 / 14;
  one-step plain requests 10 / 10 against 9 / 10; corrections 7 / 8 each; no-tool requests 4 / 6 each (both text Mum for "Call Mum"
  and set an 08:00 alarm for "do not disturb until 8am"). Right tools and step count regardless of fields: 55 against 58.
  E4B errors: "quarter to eight" -> 07:40; "half past nine tonight" -> 19:30; "8 in the evening" -> 19:00; "the Friday after next" ->
  2026-12-11 (gold 12-04) twice; a dropped `note` step in two 3-step requests; an email whose subject and body are the word "Text".
  26B errors: "Thursday" -> Friday 11-27 and "Friday" -> Saturday 11-28 (off by one day, twice); both models put "Wednesday" on
  today and "next Tuesday" on yesterday. If 2026-12-11 is also accepted for "the Friday after next", the E4B has 48 / 60.
- **extract**. E4B field errors: year not rolled over for a date with no year (2026-01-10 and 2026-07-14, both in the past; twice), an
  order number given as tracking number, "at our local depot, with you tomorrow" -> out_for_delivery, 20 + 60 + 12 minutes = 132, a fuel
  unit-price line listed as an item, OCR "1 1emon" -> "emon". 26B error: fax and direct line both copied into `phone`. Classification
  51 / 51 against 50 / 51. Two texts (a 5-line receipt with a discount, an 11-ingredient recipe) hit the app's token limit with
  **both** models and score 0; with the limit lifted they need 267 and 390 tokens (limits 220 and 320) and field accuracy is
  97.5 % against 99.7 % (same difference).
- **digest**. Tier accuracy is the same within 1 point, strict or lenient (87.8 % against 88.9 %); false "now" on plain "later"
  items: 2 against 1 of 169. What differs is the output size: the E4B writes indented JSON (379 tokens per batch on average) and hits
  the 380-token limit in 33 of 36 batches, leaving 52 notifications unreturned; the 26B writes compact JSON (297 tokens), hits the
  limit once and leaves 13 unreturned. The unreturned ones are the last, least urgent items and the app files them under "later", so
  the tier score barely moves, but they show as "not sorted" and lose their summary line. With the limit lifted to 1,024 tokens the
  E4B returns all but 3 notifications and the 26B still omits 13 from complete answers (9 / 1 batches, p = 0.02 in the E4B's favour):
  the 26B does not always follow "use every number exactly once".
- **interpreter**. 12 of 40 output pairs are identical. Adequacy below 4: E4B 4 items, 26B 0. The four: German "nach dem Essen des
  Spezialitäten des Koch" (ungrammatical), Spanish "voy a pasar el concierto" for "I'll pass on the concert", "he could use a cat's
  paw", and "I don'm completely lost." The 26B was rated 1 point lower on 3 items. All numbers, doses and false friends
  (constipado, passer un examen, halb sieben, embarrassed) were right in both.
- **share**. No invented number in any of the 80 outputs. The E4B left out one gold fact in 2 of 16 summaries (the coach's 9:15
  departure, the 8:15 drop-off); rewrites 12 / 12 each, replies 12 / 12 each with placeholders used (19 against 24) and no invented
  specifics.

Strongest "E4B wrong, 26B right" items:

| item | E4B | 26B |
|---|---|---|
| agent: "Remind me at half past nine tonight to put the bins out." | alarm 19:30 | alarm 21:30 |
| agent: "Note that the boiler pressure was 1.2 bar, email the landlord about it, and set a reminder for 9am tomorrow..." | email + alarm, no note | note + email + alarm |
| agent: "Text Olu that I can make it on Saturday. Actually don't text, email him instead." | email, subject "Text", body "Text" | email, body "I can make it on Saturday." |
| extract: "Sunday 10th Jan, 4pm" (today 2026-11-25) | date 2026-01-10 | date 2027-01-10 |
| extract: order confirmation with "Order no. 5520-7718", no tracking yet | tracking_number "5520-7718" | tracking_number "" |
| interpreter: "Ich verstehe nur Bahnhof." | "I don'm completely lost." | "I don't understand a thing." |

## Speed on the Mac (relative only)

| family | generated tokens E4B / 26B | wall time E4B / 26B, s | 26B time / E4B time |
|---|---|---|---|
| agent | 4,987 / 2,793 | 152 / 401 | x2.6 |
| extract | 7,691 / 7,689 | 235 / 855 | x3.6 |
| digest | 13,627 / 10,682 | 371 / 944 | x2.5 |
| interpreter | 637 / 638 | 27 / 140 | x5.1 |
| share | 2,646 / 2,539 | 80 / 294 | x3.7 |
| all five | 29,588 / 24,341 | 865 / 2,634 | x3.0 |

Decode 43-54 tok/s against 15-22 tok/s (x2.4-3.0); prompt reading about 270-290 tok/s against 38-65 tok/s (x4-7), which is why the
short-answer families have the largest ratio. The E4B spends 1.8 times (agent) and 1.3 times (digest) the tokens because it indents its JSON; on extract the totals are equal. Part 1:
GSM8K 15,020 against 10,666 generated tokens, HumanEval 8,417 against 8,556. Phone speeds are in `android/DEMO-GUIDE.md` (about 10
against 6-8 tok/s writing).

## What it means for each demo app

| app | measured gap | reading |
|---|---|---|
| demo-agent | +11.7 points plan-level (p = 0.065); +25 on time and date items | The clearest demo-task gap: clock phrases, relative dates, keeping all steps of a 3-4 step request. Not significant at 5 % with 60 items; the 26B also gets weekday dates wrong (4 of 60). |
| demo-extract | +2.2 field points (p = 0.02); +11.8 on "whole record right" (p = 0.07) | Small. It shows on year roll-over, picking the right number among several, and status wording, not on plain copying. |
| demo-digest | none on tiers (+1.0, CI -3.8 to +5.9) | No evidence the 26B triages better. The visible difference is the E4B overrunning 380 tokens with indented JSON; that is a formatting and limit matter. |
| demo-interpreter | +0.20 adequacy (p = 0.12) | Not significant; 4 visibly bad E4B sentences in 40 against 0. Single model rater. |
| demo-share | +5.0 points (2 / 0, p = 0.5) | No measurable gap on short summaries, rewrites and reply drafts. |
| chat, tutor, arena, batch | not tested | Part 1 (+11.7 points on 290 items, p = 2e-08; MMLU +16.7) is the closest evidence: knowledge and reasoning questions. |

## Limits

- Item counts are small (36-60 per family); intervals are wide and only Part 1 and the extract field score reach p < 0.05. No
  correction for the number of comparisons.
- The Part 2 items and gold answers were written by a language model and not reviewed by a person. Some gold choices are debatable
  ("the Friday after next", which three facts a summary must keep, a tier for a borderline notification). After the E4B run, three
  spellings were added to the share gold ("December 7th" for "7 Dec", "two spots", "third occurrence") and after the 26B run one
  ("18m"); no other gold was changed after seeing outputs.
- Translation: one rater, a language model, 40 sentences, four target languages; its Japanese judgement in particular is not checked.
- Mac, not phone: same GGUF files and grammar path, but the phone service was not exercised; speed ratios are Mac CPU only.
- One quantisation (QAT Q4_0) of each model; greedy decoding only (two apps sample in production).
- Part 1 compares against the stored 26B run rather than a fresh one; the multiple-choice format differs per model as described,
  and the letters were not cross-checked with a free-text answer format.
- The digest is scored on tiers only; the quality of the summary lines and suggested replies was not scored.
- The 6 no-tool agent requests have no clean right answer under a schema that forces one step.

## Reproduce

```
sh tools/demo-gap/run_all.sh        # builds items, runs E4B then 26B, scores; resumable
# rate results/demo-gap/interpreter/blind.md into ratings.json, then
python3 tools/demo-gap/judge.py score && python3 tools/demo-gap/examples.py
```
Raw replies: `results/demo-gap/raw/`, scores `results/demo-gap/scores/`, Part 1 `results/demo-gap/part1/`.
