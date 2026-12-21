# Writing a demo app

A demo app is one directory `android/demo-<name>/` that depends on `:demo-kit`. The kit gives it
an `Engine` (the engine service on the phone, or a fake that streams canned text) and a few Compose
building blocks. The service runs one job at a time for all apps; a second job waits in a queue.

Contract details and measurements: `docs/android-service.md`.

## Rules for parallel work

- Touch only your own `demo-<name>/` directory. Do not edit `settings.gradle.kts` (it includes every
  `demo-*` directory with a `build.gradle.kts`), `gradle/libs.versions.toml`, `client/`, `demo-kit/`
  or `engine-service/`. If the kit lacks something, write it in your app.
- Take dependencies from the kit. If you need another library, add it in your own
  `build.gradle.kts` with an explicit version.
- There is one phone. Develop and screenshot in fake mode; use the real model only when you hold
  the phone, and keep test generations short.

## Start from the template

```
cd android
cp -R demo-template demo-foo && rm -rf demo-foo/build
mv demo-foo/src/main/kotlin/dev/moeflash/demo/template demo-foo/src/main/kotlin/dev/moeflash/demo/foo
grep -rl 'demo\.template' demo-foo | xargs sed -i '' 's/demo\.template/demo.foo/g'     # macOS sed
```

That renames the namespace, the application id (`dev.moeflash.demo.foo`) and the Kotlin package.
Then change:

- `res/values/strings.xml`: the app name.
- `Theme.kt`: colours, and typography or shapes if you want them. The kit's composables read
  `MaterialTheme`, so this is where the app gets its own look.
- Launcher icon: `res/values/colors.xml` (`ic_launcher_background`, `ic_launcher_glyph`) and the
  paths in `res/drawable/ic_launcher_glyph.xml` (coloured icon) and
  `res/drawable/ic_launcher_monochrome.xml` (themed icon: one colour, shape carried by alpha only).
  Canvas 108 x 108, keep the drawing inside 21..87. `mipmap-anydpi-v26/ic_launcher*.xml` stay as
  they are.
- `MainActivity.kt`: your screen.

## Build, install, run

```
export ANDROID_HOME=...                          # Android SDK; JDK 17 on the PATH
cd android
./gradlew :demo-foo:assembleDebug
adb install -r demo-foo/build/outputs/apk/debug/demo-foo-debug.apk
adb shell am start -n dev.moeflash.demo.foo/.MainActivity --ez fake true      # canned text, no model
adb shell am start -n dev.moeflash.demo.foo/.MainActivity                      # real engine
```

- The fake/real choice is read when the activity is created. To switch, stop the app first:
  `adb shell am force-stop dev.moeflash.demo.foo`.
- The template also takes `--es prompt_b64 "$(printf 'your prompt' | base64)"` (submitted at once),
  `--es model <name>`, `--ei max_tokens N` and `--es fake_response_b64 ...` (the fake engine's
  answer). `--es prompt` works only for a single word, because the device shell splits the argument
  at spaces. Test hooks: `--ei finish_after_ms N` closes the activity after N ms and
  `--ei cancel_after_ms N` stops the generation N ms after the submit; in both cases the service log
  (`adb logcat -s MoeEngine`) must show the job ending with `reason=cancelled`.
- Real mode needs the `engine-service` app installed. It does not need `build-native.sh` unless you
  rebuild the service itself.
- Several agents can run `./gradlew :demo-<own>:assembleDebug` at the same time in the same
  checkout. Four at once were tested and all succeeded (9-18 s each). Each concurrent run starts its
  own Gradle daemon with up to 2 GB of heap, so do not start more than about six together on a
  24 GB machine. Build only your own module: `./gradlew assembleDebug` without a module name builds
  everybody's apps and fails if someone else's is mid-edit.

## Speed budget

Measured on the phone with the 26B model:

| | Speed |
| --- | --- |
| Reading a short prompt (CPU) | about 15 tokens/s (9-17 measured on short prompts) |
| Reading a long prompt (GPU, about 1,200 tokens or more) | about 65-85 tokens/s; 2,722 tokens: first token after 41 s (CPU only: 98-105 s) |
| Writing, phone cool | 6-8 tokens/s |
| Writing, phone hot | 5-6 tokens/s |
| First load of the model | 2.5 s |
| Switching between the 26B and the E4B | 3-5 s |
| E4B (dense 4B): prompt / writing | about 32 / 10 tokens/s |

A token is roughly three quarters of an English word. Where a person is waiting, keep the prompt
under about 400 tokens (27 s) and the output under about 200 tokens (25-40 s); shorter is better.
A 60-token prompt with an 80-token answer takes about 15 s. In a multi-turn chat with
`cachePrompt` (on by default) the earlier turns are not read again, except the last answer.
The context is 16,384 tokens by default (`EngineStatus.contextTokens`): prompt plus `maxTokens` must fit, or the
job fails. To stay inside it, drop old messages after the first one in big steps (for example down to half the
context): with `cachePrompt` the service keeps the rest of the chat in place and reads only the new tokens.

The service reads a long prompt on the GPU and writes the answer on the CPU. You do not choose this; the
service does, per prompt:

- Prompts under about 1,200 new tokens (after a reused `cachePrompt` prefix) stay on the CPU.
- A hot GPU (zone above 51 C) sends the prompt to the CPU. A second long prompt a few seconds after the
  first goes to the CPU; after about 15-20 s the GPU route returns. If the GPU gets too hot during the
  read, the CPU reads the rest: the answer still comes, later (59-75 s measured instead of 41 s).
- The first GPU prompt after the service is installed takes about 67 s (OpenCL compiles its kernels once).
- Writing speed is not slower after a GPU read (6.4-6.5 vs 5.9-6.2 tokens/s measured).
- The service's setting "GPU prompt reading" (Auto / Off) and the GPU expert file next to the model
  decide whether the GPU is used at all; see `docs/android-service.md`.

## Kit API

Package `dev.moeflash.demokit`.

| | |
| --- | --- |
| `retainedEngine()` (on a `ComponentActivity`) | an `EngineHolder` that survives rotation and theme switches: `engine`, `scope`, `generation(key)`, `retained(key) { }`, `awaitCoolEnough()`. It closes the engine when the activity finishes. Use this in new apps (see "Keeping work across rotation and theme switches") |
| `engineFor(activity)` | `FakeEngine` if the activity was started with `--ez fake true`, else `ServiceEngine`. You own it: call `close()` in `onDestroy`. `close()` cancels the engine's unfinished jobs in the service |
| `DemoSurface { }` | root of the screen, directly inside your theme: background and default text colour from `MaterialTheme`. Without it (or a `Scaffold` / `Surface`) text is black in dark theme |
| `Engine.generate(req): Flow<GenUpdate>` | `Queued(position)`, `Loading(model)`, `Started`, `Thought(text)`, `Token(text)`, `Done(stats)`. Cancel the collection to cancel the job. Fails with `EngineException` |
| `Engine.complete(req): String` | the whole answer |
| `Engine.completeJson(req, schema) { json -> T }` | answer constrained to a JSON schema, parsed with `org.json.JSONObject` |
| `Engine.models()`, `Engine.status()` | models on the phone; engine state |
| `GenRequest` | `messages` (use `system()`, `user()`, `assistant()`) or `rawPrompt`; `maxTokens`, `temperature`, `seed`, `stop`, `grammar`, `jsonSchema`, `cachePrompt`, `model`, `thinking`, `fakeResponse`, `fakeThought` |
| `rememberGeneration(engine)` | Compose state for one generation at a time: `start(req) { text, stats -> }`, `cancel()`, `reset()`, and the fields `phase`, `text`, `thought`, `queuePosition`, `stats`, `error`, `liveTps`, `isRunning` |
| `rememberEngineState(engine)` | `State<EngineState>`, refreshed every second |
| `EngineStatusChip(state)` | dot plus "Ready · 7.4 tok/s", "Loading model", "Generating", "Busy · 2 waiting"; adds "warm" / "hot" when the phone heats up |
| `StreamingText(text, streaming)` | text with a blinking cursor while it is being written |
| `GenerationStatusLine(gen)` | "Waiting · 2 ahead", "Loading model", "Reading the prompt", "Thinking", "Writing · 7.1 tok/s", or the error |
| `GenStatsFooter(stats)` | line 1: "7.4 tok/s · 86 tokens · 11.6 s"; line 2, only the parts that apply: "prompt 14.8 tok/s · waited 3.2 s · load 2.7 s · cut at limit". Items wrap whole, never cut. `showDetails = false` drops line 2 |
| `WrapItems(listOf(...))` | the footer's row for your own short items: joined by "·", wraps item by item |
| `modelLabel(name)`, `ModelChoice.label`, `modelDetail(choice)` | "Gemma 4 26B" / "Gemma 4 E4B" from the file name; "14.4 GB · from flash" / "5.2 GB · in memory". Use these instead of the raw model name where space is tight |
| `rememberThermalState()`, `thermalState(context)`, `awaitCoolEnough(context, maxStatus)` | thermal status and battery temperature of the phone; suspend until it is cool enough for the next job |
| `DemoLog.i / w / e`, `DemoLog.oneLine(text)`, `DemoLog.num(x)` | logging under the tag `MoeDemo` that cannot throw |
| `CancelButton(gen)` | enabled while the generation runs |
| `engineLabel`, `generationLabel`, `statsLabel`, `statsItems`, `statsDetailItems`, `heatLabel` | the same texts as plain strings, for your own widgets |

The composables take colours, shapes and text styles as parameters with defaults from
`MaterialTheme`. They hold no state.

What the text contains: `Token` carries only the answer. No special tokens, no channel markers, no
reasoning. With `thinking = true` the reasoning arrives separately as `Thought` (and counts towards
`maxTokens`). Markdown such as `**bold**` is common in answers; ask for plain text in the prompt if
you do not render it.

### Keeping work across rotation and theme switches

Android recreates the activity when the phone is rotated or the system theme changes. Everything in
`remember { }` and everything owned by the activity is lost, including a running generation. Keep
the engine, the generation and your state in the retained holder instead:

```kotlin
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val holder = retainedEngine()          // same instance after rotation; closed when the activity finishes
        setContent { AppTheme { DemoSurface { Screen(holder) } } }
    }                                          // no onDestroy: the holder closes the engine
}

@Composable
fun Screen(holder: EngineHolder) {
    val gen = holder.generation()                                             // keeps streaming
    val history = holder.retained("history") { mutableStateListOf<Msg>() }    // instead of remember { }
    var input by holder.retained("input") { mutableStateOf("") }
    // ... holder.engine, holder.scope.launch { } for your own calls
}
```

- `holder.scope` lives until the activity really finishes; then it is cancelled and every job of
  the engine that is still running or queued in the service is cancelled with it. Launch engine
  calls there, not in `rememberCoroutineScope()` or `LaunchedEffect`, which end at every recreation.
- Do not put the activity, a view or a composable lambda that captures them into `retained`.
- A callback passed to `gen.start(req) { answer, stats -> }` belongs to the screen that started it.
  Let it write to retained state (`history += assistant(answer)`), not to `remember` state.
- Read launch intent extras only when `savedInstanceState == null`, or a recreation submits the
  prompt a second time.
- The back gesture on the first screen does not finish the activity on current Android; the app
  goes to the background and its job keeps running. Jobs end when the activity finishes, when the
  process dies, or when you cancel them.

### Pausing while the phone is hot

```kotlin
holder.scope.launch {
    for (page in pages) {
        holder.awaitCoolEnough(onWaiting = { status = "Cooling down · ${it.label}" })   // thermal status <= light, battery <= 42 C
        results += holder.engine.complete(GenRequest(listOf(user(page)), maxTokens = 120))
    }
}
```

`rememberThermalState()` gives the same reading as Compose state (`status`, `batteryTempC`, `heat`,
`label`), refreshed every 5 s.

### Logging

`DemoLog.i("[foo] done gen=${stats.generatedTokens} text=${DemoLog.oneLine(answer)}")`. Build log
lines with string templates. Never call `String.format` (or `"...".format(...)`) on a string that
contains model output: a `%` in the answer throws. `DemoLog.num(x, decimals)` formats a number.
An exception thrown inside the `onDone` callback of `Generation.start` is logged and does not turn
a finished generation into an error.

### Streaming chat

The short form, with state in `remember` (lost on rotation; see above for the retained form):

```kotlin
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = engineFor(this)
        setContent { AppTheme { DemoSurface { Chat(engine) } } }
    }
    override fun onDestroy() { engine.close(); super.onDestroy() }
}

@Composable
fun Chat(engine: Engine) {
    val state by rememberEngineState(engine)
    val gen = rememberGeneration(engine)
    val history = remember { mutableStateListOf(system("You are brief. Plain text, no markdown.")) }
    var input by remember { mutableStateOf("") }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(16.dp)) {
        EngineStatusChip(state)
        history.drop(1).forEach { Text("${it.role}: ${it.content}") }
        if (gen.isRunning) StreamingText(gen.text, streaming = true)
        GenerationStatusLine(gen); GenStatsFooter(gen.stats)
        OutlinedTextField(input, { input = it }, Modifier.fillMaxWidth())
        Row {
            CancelButton(gen)
            Button(enabled = input.isNotBlank() && !gen.isRunning, onClick = {
                history += user(input); input = ""
                gen.start(GenRequest(messages = history.toList(), maxTokens = 160)) { answer, _ -> history += assistant(answer) }
            }) { Text("Send") }
        }
    }
}
```

### JSON-schema call

```kotlin
data class Dish(val name: String, val minutes: Int, val vegetarian: Boolean)

val schema = """{"type":"object","properties":{"name":{"type":"string"},"minutes":{"type":"integer"},
  "vegetarian":{"type":"boolean"}},"required":["name","minutes","vegetarian"],"additionalProperties":false}"""

suspend fun suggest(engine: Engine): Dish = engine.completeJson(
    GenRequest(
        messages = listOf(user("Suggest one quick dinner. Reply as JSON with name, minutes (integer) and vegetarian (boolean).")),
        maxTokens = 64, temperature = 0f,
        fakeResponse = """{"name":"Tomato pasta","minutes":15,"vegetarian":true}""",   // used in fake mode only
    ),
    schema,
) { o -> Dish(o.getString("name"), o.getInt("minutes"), o.getBoolean("vegetarian")) }
```

- The output is always one JSON value of that shape, with no code fence. The schema is not shown to
  the model, so name the fields in the prompt too.
- Give `maxTokens` room for the whole object. If it runs out, `completeJson` throws `EngineException`.
- The grammar fixes the shape, not the truth of the content. Use `enum` for closed choices and
  `minItems` / `maxItems` for lists.
- `grammar` takes a GBNF grammar instead (see llama.cpp's `grammars/README.md`). Keep character
  classes generous; a rule like `[a-z ]{10,60}` gave poor text.
- `completeJson` takes `onUpdate` if you want to show the JSON while it streams.

### Model selection

```kotlin
val models = engine.models()                       // name, moeFlash, sizeBytes, isDefault, loaded
val small = models.first { !it.moeFlash }.name     // "gemma-4-E4B_q4_0-it", dense 4B
val big = models.first { it.isDefault }.name       // "gemma-4-26B_q4_0-it", the 26B MoE
genA.start(GenRequest(listOf(user(q)), model = big))
genB.start(GenRequest(listOf(user(q)), model = small))   // waits for A, then the service switches models
```

- `model = null` means the default (the 26B). Only one model is in memory; a job for another model
  costs a 3-5 s switch, shown as `Phase.LOADING` and reported in `Stats.loadMs`.
- Jobs run in submit order. For a side-by-side arena, submit both and show the second as waiting;
  alternating models job by job pays the switch every time, so batch by model where you can.

### Fake mode

- `--ez fake true` selects `FakeEngine`: one job at a time, `Queued` -> `Loading` (on a model
  switch) -> `Started` -> tokens at 8 per second (12 for the E4B name) -> `Done` with stats.
- It answers with `GenRequest.fakeResponse`. Without one, a JSON-schema request gets a placeholder
  object built from the schema (`"sample name"`, `3`, `true`), a grammar request fails with a clear
  message, and anything else gets a default paragraph. Set `fakeResponse` on every request so that
  screenshots show realistic content. `fakeThought` is the reasoning shown for `thinking = true`.
- `stop` and `maxTokens` are honoured; `engine.models()` returns the 26B and the E4B.
- Token counts are estimates: a quarter of the characters, one per Chinese / Japanese / Korean
  character. The prompt is "read" at 15 tokens/s (prompt characters / 4 / 15 seconds, at most 6 s),
  so a long prompt shows a realistic "Reading the prompt" phase.
- `engine.isFake` is available if a screen needs to know.

## Errors to handle

- `EngineException` from `generate` / `complete` (`Generation` turns it into `Phase.ERROR` and
  `error`): engine service not installed, unknown model, prompt plus `maxTokens` over the context,
  a bad schema or grammar, the service's memory guard stopping the job ("memory guard: ..."), the
  service process dying ("engine service died"), the service not answering within 10 s ("engine
  service did not answer within 10 s ..."). After the last two the next call binds again, so
  "try again" is a valid button.
- `Stats.stopReason == "length"`: the answer was cut at `maxTokens`.
- A job that waits in the queue has no time limit; show `queuePosition` and offer cancel.
