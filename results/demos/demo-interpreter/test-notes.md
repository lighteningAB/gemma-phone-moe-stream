# demo-interpreter test notes (2026-12-04)

## Fake mode
- `--ez fake true --ez autorun false` (empty Talk screen), `--ez fake true` (pharmacy sample: 4 turns typed in and translated, then the "What they probably mean" note), `--es screen phrases` (phrase book, 4 phrases with pronunciation lines), `--es screen face` (split screen, top half rotated 180 degrees; dark theme). Light and dark readable, nothing under the system bars, no crash or exception. No fixes needed.
- Minor faults: the text next to the engine chip is cut when the chip grows ("Gemma 4 26B · MoE from fla..."); the footer stats line is cut at the right edge ("... waited 0.0"); in face-to-face mode the centre bar shows "Gemm...". Fake Japanese answers report "2 tokens" (fake engine counting).

## Real mode (26B)
Run 1, main scenario (`--ez autorun true`, EN <-> JA, polite). Before: MemAvailable 10.54 GB (model unloaded), battery 38.0 C; after: 40.0 C.
- Finished: 4 translations and the note in 56.8 s wall, including a 2.4 s model load and the sample's typing animation.

| Turn | Direction | Prompt evaluated/total | Tokens, tok/s | Output |
| --- | --- | --- | --- | --- |
| 1 | en->ja | 117/117 | 19, 5.86 | すみません、頭痛薬はありますか？イブプロフェンのアレルギーがあります。 |
| 2 | ja->en | 89/154 | 23, 5.95 | In that case, we have acetaminophen. Please take two tablets at a time, up to three times a day. |
| 3 | en->ja | 81/146 | 10, 7.55 | 空腹時に服用してもよろしいでしょうか？ |
| 4 | ja->en | 70/135 | 21, 6.94 | It is fine, but if possible, I believe it would be better to take it after a meal. |
| note | | 129/131 | 33, 6.44 | The speaker is politely suggesting a delay to avoid being a burden, using indirectness to soften a request. This reflects a cultural preference for avoiding direct confrontation or imposition. |

- The four translations are correct and in the polite register; each took 6-10 s. The note is poor: it talks about "suggesting a delay to avoid being a burden", which is not what the pharmacist's sentence means (a softened recommendation to take the tablets after eating).

Run 2, own sentences, EN <-> FR, neutral (`say_b64`, then `--es side b`). Battery 40-41 C.
- en->fr, 10.8 s: "Excuse me, is this seat taken? My train to Lyon leaves in ten minutes." -> "Excusez-moi, est-ce que cette place est prise ? Mon train pour Lyon part dans dix minutes." (23 tokens, 6.20 tok/s). Correct.
- fr->en, 8.7 s: "Non, allez-y. Mais attention, le train pour Lyon part de la voie 7 aujourd'hui, pas de la voie 3." -> "No, go ahead. But watch out, the train to Lyon leaves from platform 7 today, not platform 3." (25 tokens, 6.18 tok/s). Correct.

Run 3, phrase book with an own situation (`--ez autorun true --es screen phrases --es situation_b64`, EN -> FR). Battery 41 C before, 43 C after.
- Situation: "At a bike rental shop. I need a child seat and a helmet for one day, and I want to know when to bring the bike back."
- Finished, about 50 s: 152-token prompt at 18.4 tok/s, 254 tokens at 6.09 tok/s, 4 phrases parsed while streaming.
- Phrases: "I need a child seat and a helmet." -> "J'ai besoin d'un siège bébé et d'un casque." (Zhay buh-zwan dun see-ez beh-beh ay dun kask); "For one day, please." -> "Pour une journée, s'il vous plaît." (Poor oon zhoor-nay, seel voo pleh); "When should I bring the bike back?" -> "Quand dois-je rapporter le vélo ?" (Kahn dwah-zhuh ra-por-tay luh veh-lo?); a fourth below the fold. Usable; "siège bébé" is a baby seat rather than a child seat ("siège enfant").
- No errors, no garbled text in any run.

## Fixes
None.

## Not tested
Speech input and text-to-speech (mic and speaker buttons), face-to-face mode on the real model, casual tone, the language picker and swap, "Show in conversation", the "Meaning" button on a user-chosen bubble, typing with the keyboard, the other ten languages.
