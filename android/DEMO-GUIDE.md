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
  `--es model <name>` and `--ei max_tokens N`. `--es prompt` works only for a single word, because
  the device shell splits the argument at spaces.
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
| Reading the prompt | about 15 tokens/s (9-17 measured on short prompts) |
| Writing, phone cool | 6-8 tokens/s |
| Writing, phone hot | 5-6 tokens/s |
| First load of the model | 2.5 s |
| Switching between the 26B and the E4B | 3-5 s |
| E4B (dense 4B): prompt / writing | about 32 / 10 tokens/s |

A token is roughly three quarters of an English word. Where a person is waiting, keep the prompt
under about 400 tokens (27 s) and the output under about 200 tokens (25-40 s); shorter is better.
A 60-token prompt with an 80-token answer takes about 15 s. In a multi-turn chat with
`cachePrompt` (on by default) the earlier turns are not read again, except the last answer.
The context is 4096 tokens: prompt plus `maxTokens` must fit, or the job fails.

## Kit API

Package `dev.moeflash.demokit`.

| | |
| --- | --- |
| `engineFor(activity)` | `FakeEngine` if the activity was started with `--ez fake true`, else `ServiceEngine`. Call `close()` in `onDestroy` |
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
| `GenStatsFooter(stats)` | "7.4 tok/s · 86 tokens · prompt 14.8 tok/s · waited 0.3 s" |
| `CancelButton(gen)` | enabled while the generation runs |
| `engineLabel`, `generationLabel`, `statsLabel`, `heatLabel` | the same texts as plain strings, for your own widgets |

The composables take colours, shapes and text styles as parameters with defaults from
`MaterialTheme`. They hold no state.

What the text contains: `Token` carries only the answer. No special tokens, no channel markers, no
reasoning. With `thinking = true` the reasoning arrives separately as `Thought` (and counts towards
`maxTokens`). Markdown such as `**bold**` is common in answers; ask for plain text in the prompt if
you do not render it.

### Streaming chat

```kotlin
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        engine = engineFor(this)
        setContent { AppTheme { Chat(engine) } }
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
- `engine.isFake` is available if a screen needs to know.

## Errors to handle

- `EngineException` from `generate` / `complete` (`Generation` turns it into `Phase.ERROR` and
  `error`): engine service not installed, unknown model, prompt plus `maxTokens` over the context,
  a bad schema or grammar, the service's memory guard stopping the job ("memory guard: ..."), the
  service process dying.
- `Stats.stopReason == "length"`: the answer was cut at `maxTokens`.
- A job that waits in the queue has no time limit; show `queuePosition` and offer cancel.
