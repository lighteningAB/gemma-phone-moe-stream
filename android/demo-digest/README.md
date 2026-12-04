# Digest: notification digest on the phone

Gemma 4 26B sorts a morning of notifications into **Needs you now**, **Today** and **Can wait**,
one line per item, merging conversations (five flat-chat messages become one line) and suggesting a
reply where someone asked something. Replies are copy-to-clipboard only. Nothing leaves the phone:
the app has no INTERNET permission, backups are off, and it never posts, dismisses or replies.

**Main scenario.** 25 built-in, invented notifications (family, a group chat, a declined card
payment, a dentist reminder, a parcel, newsletters, a sale). Tap *Sort 25 notifications*. They go to
the model in 4 batches of up to 7-8, each conversation kept in one batch. Lines appear as soon as the
model closes each JSON object; the line being written streams in italic. The dock shows one bar
segment per batch, queue position, and tok/s; the footer shows the engine's stats.

**My notifications.** Optional. *Allow notification access* opens Settings; the listener then copies
title, text, app and time into private storage (last 24 h, at most 80) and the newest 32 can be
sorted. *Forget them* deletes the file. Without access the sample set is used.

## Launch (`am force-stop dev.moeflash.demo.digest` before switching fake and real)
```
adb install -r demo-digest/build/outputs/apk/debug/demo-digest-debug.apk
adb shell am start -n dev.moeflash.demo.digest/.MainActivity --ez fake true                   # canned run, no engine
adb shell am start -n dev.moeflash.demo.digest/.MainActivity --ez fake true --ez autorun true  # starts by itself
adb shell am start -n dev.moeflash.demo.digest/.MainActivity --ez autorun true                 # real model, sample set
```

Extras: `fake`, `autorun` (sorts the sample set), `mine` (with autorun: collected notifications, if
access is granted), `batch_size` (2-8, default 8). Batches and the run are logged under tag `MoeDemo`.

## Model call
One request per batch: a system prompt (~170 tokens) naming the fields `ids`, `tier`
(now/today/later), `line` (at most 14 words) and `reply`, plus ~25 tokens per notification. About
350 tokens in, 150-250 out, `maxTokens` 60 + 40 per notification, temperature 0, `jsonSchema` for the
shape. The app checks ids (range, duplicates), tiers and empty lines; notifications the model skips
are filed under *Can wait* as they came, marked "left as it came".

## Not verified
Only compiled (assembleDebug); never run on a phone or emulator, fake or real. Layout, dark theme,
the listener, timings (a real run of 25 should take 3-4 min) and the model's sorting are unchecked.
Font: Newsreader, SIL Open Font License 1.1.
