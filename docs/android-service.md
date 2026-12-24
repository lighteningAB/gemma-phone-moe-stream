# Android engine service

`android/` is one Gradle project (Kotlin, minSdk 34, arm64-v8a) that hosts the moe-flash engine
in an installable app and shares it with other apps through a bound service. Jobs from all
clients go into one FIFO queue and run one at a time.

![Launcher icons of the two apps](img/android-icons.png)

| Module | Package | What it is |
| --- | --- | --- |
| `engine-core` | `dev.moeflash.engine` (namespace `dev.moeflash.engine.core`) | Android library with the native engine, NPU libraries/policy/guard, `EngineHost`, `Settings` and private `EngineService` |
| `engine-service` | `dev.moeflash.engine` | Thin wrapper app over `engine-core`: status/settings screen and exported service |
| `client` | `dev.moeflash.client` | Android library: AIDL files and a coroutine wrapper. Other apps depend on this |
| `demo-chat` | `dev.moeflash.demo.chat` | Small multi-turn chat on top of `client` (plain views); also the adb test harness |
| `demo-kit` | `dev.moeflash.demokit` | Android library for demo apps: `Engine` abstraction (service or fake), Compose building blocks |
| `demo-template` | `dev.moeflash.demo.template` | Minimal Compose app on `demo-kit`; the starting point for new demo apps |

`settings.gradle.kts` includes every directory `android/demo-*` that has a `build.gradle.kts`.
Versions (AGP, Kotlin, Compose BOM, SDK levels) are in `android/gradle/libs.versions.toml`.
`android/DEMO-GUIDE.md` is the guide for writing a demo app.

## Architecture

```
demo-chat / any app          engine-service process
  MoeFlashClient  --AIDL-->  EngineService (foreground, specialUse)
  Flow<GenEvent>  <-oneway-    EngineHost: FIFO queue + one worker thread
                                 NativeEngine (JNI) -> libmoeflash_jni.so
                                   patched llama.cpp + engine/moe-flash + hybrid session
                                   (long prompts on the GPU via OpenCL when the policy says so, decode on the CPU)
```

- **Native library.** `android/build-native.sh` configures
  `engine-core/src/main/cpp/CMakeLists.txt` with the NDK toolchain (Release, the same options
  as `scripts/build-android.sh opencl` with `ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16`, tools off; `OPENCL=0` for a
  CPU-only library). That file adds `third_party/llama.cpp` as a
  subdirectory, so the engine sources come in through the existing `LLAMA_MOE_FLASH_DIR` wiring,
  and links everything statically into `libmoeflash_jni.so`. The script strips it and copies it,
  with the NDK's `libomp.so`, into `engine-core/src/main/jniLibs/arm64-v8a/` (not committed).
  Gradle only packages the result. A script was chosen over `externalNativeBuild` because Gradle
  would build a Debug variant of llama.cpp for debug APKs and keep one build tree per variant;
  the script gives one Release tree (about 0.8 GB) for every APK variant.
  The OpenCL backend is on, but ggml-opencl is linked against `opencl-loader.c` instead of `libOpenCL.so`: 36
  trampolines that `JNI_OnLoad` points at the vendor library (`dlopen("libOpenCL.so")`, all functions or none). The
  Hexagon NPU backend is also on by default (`HEXAGON=1`, `HEXAGON=0` to omit it): `libggml-htp-v73/v75/v79/v81.so`
  (built by `scripts/build-hexagon-skel.sh`) are copied into `jniLibs/arm64-v8a/`, and FastRPC (`libcdsprpc.so`) is
  opened at run time. The library has no `DT_NEEDED` entry for OpenCL or FastRPC (the script fails if it gets one), so
  it loads on a phone without them; without OpenCL, `clGetPlatformIDs` reports no platform and ggml registers no OpenCL
  device (every MoE prompt then stays on the CPU). The manifest declares `<uses-native-library android:name="libOpenCL.so"
  android:required="false"/>` and `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>`
  (API 31+: needed to open public vendor libraries). The MoE decode model never offloads (`n_gpu_layers` 0); a dense
  model loads with `-dev none` on the CPU or with `-dev HTP0 --no-host -fit off --load-mode mmap` (`n_gpu_layers` 999)
  on the NPU.
  The script also builds `moeflash-core-test`, a shell driver of the same native code (below).
- **JNI layer** (`moeflash_jni.cpp` over `moeflash-core.cpp`). `nativeLoad` builds the same flags the shell runs use
  (`-c 4096 -t N --moe-flash-mib N --moe-flash-policy lfu --moe-flash-direct
  --moe-flash-io-threads 4`, plus `--override-kv gemma4.expert_used_count=int:k` when k is not 8)
  and passes them through llama.cpp's own argument parser and `common_init_from_params`, so the
  configuration path is the one the command-line tools use. A MoE model is then loaded through
  `moe_hybrid_session::create()` (`engine/moe-flash/moe-hybrid.h`), the same session as `llama-moe-session`; it refuses
  to continue if the decode context came up without the engine. A dense model (pool size 0) loads with `-m -c -t -ngl 0
  -dev none` on the CPU, or `-dev HTP0 --no-host -fit off --load-mode mmap` (`n_gpu_layers` 999) on the NPU (layer
  weights and output head on HTP0, input embeddings mapped on the CPU), and the load is refused if the moe-flash engine
  came up anyway. `nativeModelInfo` reads a file's GGUF
  metadata without loading it; a model with `<architecture>.expert_count` above 0 is a MoE model.
  Other entry points: tokenise, apply the model's chat template, generate with per-piece callbacks
  for answer text and thought text, a cancel flag checked before every token, a load-abort flag
  checked by llama.cpp's load progress callback, engine statistics, and a storage read benchmark. Pool statistics are read through
  `llama_context::get_cparams().moe_flash->get_stats()`, which needs llama.cpp's private headers
  but no change to the engine or the patches.
- **GPU prompt reading** (MoE models). `nativeGenerate` hands the new part of the prompt (after a reused prefix) to
  `ingest()` in one call; the session's policy decides CPU or GPU (length threshold, GPU zone, MemAvailable) and the
  decode then runs on the CPU engine as before. This is the default since the merge of `gpu-experts`; the last
  CPU-only build is tag `cpu-only-v1`. Defaults: a prompt under about 1,221 new tokens stays on the CPU (the decode
  context exists from the load, so the break-even is later than the CLI's 1,036); a GPU zone above 51 C at routing,
  or no zone reading, sends it to the CPU too; the GPU reads in ubatches of 512 rows; decode is always on the CPU.
  Settings: "GPU prompt reading" Auto (default) / Off, and the expert
  file (empty = `<model stem>.experts-adreno-trans4ns.bin` next to the model, stem without `.gguf` and
  `.prepacked-*`; it must carry the integrity block, `tools/moe-gpupack stamp`). No readable file: one log line,
  every prompt on the CPU. The GPU zone is read by the session from `/sys/class/thermal` (no `gpu_temp_fn`, never a fixed value);
  if the app may not read it, long prompts stay on the CPU (one `moe-hybrid: GPU zone unknown` line). Heat stop as in
  the shell runs (95 C, 2 readings within 1 s, 100 ms sampler), predictive rule off, model G not preloaded.
  `ingest()` -4 (conversation lost after a GPU failure) and -5 (no decode context) end the job with `onError`; the
  service and the model stay up (after -4 the GPU stays off until the next load). `onTrimMemory` (in `EngineApp`)
  calls `release_gpu()` under the host lock (never from a destructor). `GGML_OPENCL_KERNEL_CACHE_DIR` = the app's
  `cacheDir/opencl-kernels`. The session's stderr lines go to logcat (tag `moeflash-native`). The status screen
  shows the setting, the loaded model's GPU state and the last prompt's route, ubatch, GPU rows and heat stop; the
  log has `job N prompt: ...`. AIDL is unchanged. The job's cancel flag is the session's `params.cancel_flag`: a cancel
  stops a GPU prompt read at the next CPU graph node (`ingest()` -7; the job ends `cancelled`, the rows read so far stay
  cached), and the session's memory guard (MemAvailable < 2.5 GB during the GPU part) ends the job with `onError`.
  Phone (gate 9): a client cancel 10 s into the GPU read stopped the graph 49-58 ms later and ended the job 1.9-2.2 s
  later (the hand-off to the decode context still runs); the next job worked. One line per GPU prompt
  (`moeflash-core: GPU part: N zone readings ...`) shows the heat stop's readings (about one per 102 ms in the app).
  The app reads the GPU zone from `/sys/class/thermal` (checked: `GPU zone 31-43 C` at routing, never unknown).
- **EngineHost.** One worker thread owns the model and is the only thread that loads, unloads or
  generates. Binder threads only add to or mark entries in the queue. The model is loaded on the
  first job (or from the activity) and stays loaded; an idle-unload timeout can be set (default
  off). At most one model is in memory: a job that names another model makes the worker unload the
  current one and load the requested one before the job starts.
- **Memory guard** (thread in `EngineHost`). While a job runs, a model is loading or a model is in
  memory, `MemAvailable` is read once a second (`MEM_GUARD_INTERVAL_MS`). Four consecutive samples
  (`MEM_GUARD_SAMPLES`) under 1 GB (`MEM_GUARD_FLOOR_KB`) stop the running job, abort a load in
  progress and unload the model. The stopped job ends with `onError("memory guard: ...")`, not with
  `onDone`. Before a dense model loads, `NpuPolicy.denseMemoryCheck` subtracts `per_layer_token_embd`
  (mapped from the file on both CPU and NPU; 2.3 GB on E4B) once from the file size and requires headroom:
  1.5 GB for an NPU load, 1.0 GB for a repacked CPU load, or 0 for a CPU load in the 8 GB profile
  (pool <= 1,536 MiB, where weights are not repacked and stay file-backed; NPU loads never use `-nr`).
- **Memory profiles** (`Settings`). Auto picks a preset from `MemTotal`: `>= 13 GiB` gives 16 GB
  (4,096 MiB pool, `k = 8`), `>= 9.5 GiB` gives 12 GB (2,048 MiB, `k = 6`), below gives 8 GB (1,024 MiB,
  `k = 6`). Installs that already saved a pool or `k` stay on Custom. Editing pool or `k` switches to Custom.
  This rule is separate from `NpuPolicy`'s RAM tiers (10.5 / 13.5 GiB). In the 8 GB profile (pool <= 1,536 MiB),
  MoE models use a Q2_K output head screen with 2,048 candidates cached in app storage (169 MB less memory,
  about 3.5% lower decode speed on Phone 3), and CPU dense loads pass `-nr` (`MOEFLASH_DENSE_NO_REPACK=1`).
  Prompt experts stream through a 16-slot ring (54 MB instead of the old 428 MB copy; ~375 MB less RAM).
  A real 8 GB phone has not been tested; in a Phone 3 memory-filler simulation, 26B ran at about 8.2 GB
  effective memory and was killed by `lmkd` at about 7.4 GB effective memory.
- **EngineService.** Exported, guarded by the permission
  `dev.moeflash.engine.permission.BIND_ENGINE`. On creation it starts itself as a foreground
  service of type `specialUse` with an ongoing notification, so the model outlives client
  bindings. The permission has protection level `normal`: any app that declares it gets it. That
  is acceptable for a demo only; a real deployment would use `signature` or check caller
  signatures.
- **Activity.** Status (loaded, queue, last tok/s, pool hit rate, RSS, MemAvailable, battery
  temperature, thermal status, GPU prompt state, neural chip state and NPU check result), settings
  (memory profile Auto/16/12/8 GB/Custom, pool MiB up to 4096, experts per token, threads, idle unload,
  model path, GPU prompt reading Auto/Off, Neural chip Auto/CPU/NPU), load/unload, "Re-run NPU check",
  a storage test and a test prompt that goes through the same AIDL client as other apps.

## Long chats: 8-bit chat state and in-place trimming

The chat state (llama.cpp's KV cache: what the model remembers of the tokens read so far) is stored as 8-bit
numbers (`q8_0`, with flash attention) by default for CPU and MoE loads (setting `chatState8bit`, `kvQ8` in
the preferences; toggle over adb with `--es action set --es chat_state auto|8bit|16bit`). For Gemma 4 26B that is
about half the memory per token of 16-bit storage, and next-token choices barely change (Mac, teacher-forced
chat KL 0.0083 vs 16-bit). The default context is therefore 16,384 tokens (about 0.33 GB of chat state,
less than 4,096 tokens took at 16 bits), the maximum 32,768 (about 0.5 GB). With the 8-bit state off the default
stays 4,096. The GPU prompt path's context uses the same 8-bit storage, because the chat state is handed between
the GPU and the CPU context as it is.

**A 16 GB phone that reads long prompts on the GPU keeps the 16-bit state and 4,096 tokens by default** (4,096 MiB pool and
an expert file for the GPU). 26B on Phone 3, a 2,740-token prompt on the GPU, two questions, one run each, same answers:

| Chat state | Context | Prompt tok/s | Reply tok/s |
| --- | --- | --- | --- |
| 16-bit (default here) | 4,096 | 59.9, 59.3 | 5.7, 6.1 |
| 8-bit | 16,384 | 38.1, 38.1 | 5.9, 6.6 |
| 16-bit | 16,384 | 53.2, 58.6 | 2.1, 4.9 |

For longer chats choose the 8-bit state: `--es chat_state 8bit`; `auto` goes back to the default.

**Neural chip (NPU) loads keep 16-bit chat state and the 4,096-token default context**, even when `chatState8bit`
is on. An explicit user context size still applies up to 8,192 tokens on the NPU. The first-load check's CPU
reference uses the same 16-bit state and context as the NPU side. If the NPU is refused, fails its check, or
falls back to the CPU, the CPU load uses the normal CPU settings (8-bit, 16k). `EngineStatus.contextTokens` and
`EngineStatus.chatState8bit` report what the loaded model actually uses.

When an app drops old messages to stay inside the context, the new prompt is the old one with a run of tokens cut
out, for example:

```
before:  [opener][old question 1][old answer 1][question 2][answer 2][question 3]
after:   [opener]                              [question 2][answer 2][question 3][answer 3][question 4]
```

With `cachePrompt` the service now removes the cut run from the chat state in place and keeps the tokens after it
where they are: only `[answer 3][question 4]` is read. Before, everything after the opener was read again, which at
40-64 prompt tokens/s on the phone costs minutes for a long chat. The kept tokens keep their old positions (a gap
where the cut was; Gemma 4's sliding-window cache cannot shift positions), and they were computed while the cut
text was still there, so they still carry a little of it. `GenStats.promptTokensCut` says how many tokens were cut
in place. Apps should drop old messages in big steps (for example down to half of `EngineStatus.contextTokens`),
so that trimming happens rarely. `MOEFLASH_TRIM=0` in the environment turns the cut off (prefix reuse only), for
A/B runs.

## AIDL contract

Files are in `android/client/src/main/aidl/dev/moeflash/engine/`.

```
interface IEngineService {
    long submit(in Request req, IResultCallback cb);   // returns the job id
    void cancel(long jobId);                           // only jobs of the calling app
    EngineStatus status();
    ModelInfo[] listModels();
}
oneway interface IResultCallback {
    void onQueued(long jobId, int position);  // jobs ahead, 0 = next; sent again when it changes
    void onStart(long jobId);                 // after the job's model is loaded
    void onToken(long jobId, String text);    // answer text only
    void onDone(long jobId, in GenStats stats);
    void onError(long jobId, String message);
    void onThought(long jobId, String text);  // only for requests with thinking = true
}
```

- `Request`: exactly one of `rawPrompt` (sent as is, special tokens parsed) and `messages`
  (role/content, formatted with the model's chat template); `maxTokens`, `temperature` (0 or less
  is greedy), `seed`, optional `stop` strings, optional `grammar` (GBNF) or `jsonSchema`
  (converted to a grammar; `grammar` wins), `cachePrompt` (reuse the context memory where the token
  prefix matches the previous job, and also the part after one cut-out run: see "Long chats" below), `model` (a `ModelInfo.name`; null = the default model),
  `thinking` (default false).
- `ModelInfo`: `name` (file name without `.gguf`), `path`, `moeFlash` (true: MoE model run through
  the engine and its pool; false: dense model held in memory), `sizeBytes`, `isDefault`, `loaded`.
  The service lists every `.gguf` in its `files/models/` directories and in
  `/data/local/tmp/gemma/models/`. Only listed models can be requested.
- `GenStats`: prompt and generated token counts, `thoughtTokens` (part of the generated count),
  prompt and decode tok/s (llama.cpp's own timings, the same numbers the shell runs report),
  `queueWaitMs` (submit until the worker took the job), `loadMs` (model unload/load done for this
  job, 0 if the model was already in memory), `runMs` (generation only), stop reason (`end`,
  `length`, `stop`, `cancelled`), pool hit rate of the job's decode steps (-1 for a dense model),
  process RSS, `model`.
- `EngineStatus`: loaded/loading, model name and path, `modelId` (the `ModelInfo.name`),
  `moeFlash`, queue length, current job id, last tok/s, pool hit rate, RSS and peak RSS,
  MemAvailable, the engine settings, battery temperature, thermal status, last error,
  `memoryGuardTrips`.
- Every job ends with exactly one `onDone` or `onError`. A cancelled job ends with
  `onDone(stopReason = "cancelled")`. A job stopped by the memory guard ends with `onError`. If the
  process that owns the callback dies, its running and queued jobs are cancelled.
- `submit` throws (`IllegalArgumentException` / `IllegalStateException`) for a request with both or
  neither of `rawPrompt` and `messages`, an unknown `model`, or a missing default model.

### What the caller receives as text

- `onToken` carries the answer only. Special tokens are never rendered. Gemma 4 puts reasoning
  between the tokens `<|channel>` and `<channel|>` (the block starts with the line `thought`); the
  JNI layer tracks those two tokens and keeps everything between them out of `onToken`. This holds
  for `messages` and for `rawPrompt`.
- `thinking = false` (default): the chat template is rendered with thinking disabled and any thought
  text the model still writes is dropped. In the runs below the model wrote none with `messages`.
  With a raw prompt that ends in `<|turn>model\n` it wrote an empty thought block (4 tokens), which
  is removed.
- `thinking = true`: the template enables thinking and the thought text arrives through
  `onThought`, before the answer. Thought tokens count towards `maxTokens`, so a small limit can be
  used up before the answer starts (128 tokens were not enough for one of the test questions).
- With `messages`, whitespace before the first visible character of the answer is removed.
- `grammar` / `jsonSchema`: the grammar applies from the first generated token, so the output is
  the bare JSON value or grammar sentence: no code fence, no thought block (`thinking` is ignored).
  The schema is not shown to the model; the prompt has to ask for the fields. If `maxTokens` ends
  the job first (`stopReason = "length"`), the JSON is incomplete.
- `stop`: generation ends before the first stop string; the string is not delivered
  (`stopReason = "stop"`). Stop strings are matched against the answer text only.

Client library:

```kotlin
val client = MoeFlashClient(context)
client.generate(chatRequest(listOf("user" to "Hello"))).collect { ev -> /* Queued, Started, Thought, Token, Done */ }
client.generateText(request).collect { piece -> ... }   // Flow<String>, answer text
val text = client.complete(request)                      // suspend
val status = client.status()
val models = client.listModels()                         // then chatRequest(..., model = models[i].name)
```

- Cancelling the collecting coroutine cancels the job, also when the cancellation arrives while
  the `submit` binder call is still in flight (the call is finished, then the job is cancelled).
- `close()` cancels every job submitted through this client that has not ended, then unbinds. The
  order relative to cancelling the app's coroutines does not matter. `outstandingJobs()` lists the
  ids. The client can be used again after `close()`. A job that is not cancelled keeps the queue
  busy for every other app, and the service only cleans up by itself when the client process dies,
  which closing an activity does not cause.
- Errors (engine error, memory guard, rejected request, service process died) end the flow with
  `EngineException`; `status()`, `listModels()` and `cancel()` throw it too when the service is dead.
- `connect()` (used by every call) waits at most 10 s (`CONNECT_TIMEOUT_MS`) for the service and
  then throws `EngineException("engine service did not answer within 10 s ...")`. The binding is
  dropped at that point, so the next call binds again from scratch. After the service app is
  reinstalled or force-stopped the old binding is dead; the client drops it and binds again on the
  next call, which starts the service again.
- The library's manifest adds the permission and the package-visibility `<queries>` entry to the
  app that uses it.

## Build and install

Requirements: JDK 17, Android SDK (platform 36, build-tools) and NDK 27.1.12297006 under
`$ANDROID_HOME`, CMake and Ninja, and `third_party/llama.cpp` prepared by
`scripts/apply-patches.sh`.

```
export ANDROID_HOME=...                      # SDK location
scripts/build-hexagon-skel.sh                # NPU skels (Docker; `colima start` on a Mac), or skip it and use HEXAGON=0 below
android/build-native.sh                      # -> engine-core/src/main/jniLibs/arm64-v8a/
cd android && ./gradlew :engine-service:assembleDebug :demo-chat:assembleDebug :demo-template:assembleDebug
adb install -r engine-service/build/outputs/apk/debug/engine-service-debug.apk   # first: it defines the permission
adb install -r demo-chat/build/outputs/apk/debug/demo-chat-debug.apk
adb install -r demo-template/build/outputs/apk/debug/demo-template-debug.apk
```

Model files are not in the APK. Every `.gguf` in the directories below can be requested by name
(`Request.model`). The default model is `gemma-4-26B_q4_0-it.gguf` (14.4 GB), looked for in this
order, unless a path is set in the settings:

1. `files/models/` in the app's internal storage (the supported location),
2. `files/models/` in the app-specific external directory (not recommended, see below),
3. `/data/local/tmp/gemma/models/` (development fallback: the file the shell benchmarks use).

```
adb push MODEL.gguf /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf
# option A, no second copy: stop here, the service reads the file in place
# option B, internal storage (debuggable build; 13 s on this phone), then remove the pushed file; copy to a temporary
# name and rename, so a loaded (mapped) copy is never overwritten in place:
adb shell "run-as dev.moeflash.engine sh -c 'mkdir -p files/models && cp /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf files/models/gemma-4-26B_q4_0-it.gguf.tmp && mv files/models/gemma-4-26B_q4_0-it.gguf.tmp files/models/gemma-4-26B_q4_0-it.gguf'"
```

adb hooks used for the measurements below (debuggable builds only: the activity is exported, so a release build
ignores them; the phone must be awake and unlocked):

```
adb shell am start -n dev.moeflash.engine/.MainActivity --es action load|unload|bench_storage|models|status
adb shell am start -n dev.moeflash.engine/.MainActivity --es action set [--es profile auto|16|12|8|custom] [--ei pool_mib N] [--es gpu_prompt auto|off] [--ei k K] [--es model_path P] [--es stage_path P] [--es dense_device auto|cpu|npu] [--es chat_state auto|8bit|16bit]
adb shell am start -n dev.moeflash.engine/.MainActivity --es npu_check rerun|clear      # also force_fail | off, --el npu_check_delay_ms N
adb shell am start -n dev.moeflash.engine/.MainActivity --es npu_crash_in check|load|unload|reply|off   # debug builds: the next such NPU step aborts the app (SIGABRT)
adb shell am start -n dev.moeflash.demo.chat/.ChatActivity --es prompt_b64 "$(base64 < bench/prompts/prose-turn.txt | tr -d '\n')" \
    --ez raw true --ei max_tokens 128 --ef temperature 0 --es tag run1
# more ChatActivity extras: --es model NAME, --es schema_b64 / grammar_b64 / stop_b64 (one stop string per line) /
#   system_b64, --ez thinking true, --ez reset true (forget the conversation). Without reset, a second
#   intent is the next turn of the same conversation. The answer is logged as "[tag] answer_b64=...".
# memory guard test override (debuggable builds, not persisted; floor_kb 0 = back to the constants):
adb shell am start -n dev.moeflash.engine/.MainActivity --es action mem_guard --el floor_kb 99000000 [--ei samples 1]
adb shell am start -n dev.moeflash.demo.chat/.SecondClientActivity --es prompt_b64 ... --es tag B   # second client process
adb logcat -s 'MoeEngine:*' 'MoeDemo:*' 'moeflash-jni:*' 'moeflash-native:*' 'llama:*'
```

Neural chip (dense models, the button of the same name): Auto picks the NPU on a 16 GB class phone (MemTotal 13.5 GiB
or more) with a Hexagon V73+ DSP and an NPU library for it in the APK (`v73`, `v75`, `v79`, `v81` are packaged; only
V73 on Nothing Phone (3) has been tested), else the CPU. On a 12 GB class phone (MemTotal
10.5 to 13.5 GiB) the NPU is opt-in because memory is tight: Auto picks the CPU and the screen says so. CPU and NPU
override the pick. Before the first NPU use per check key (device and DSP version, system and vendor fingerprints,
model file, native libraries, app build, check version), the load runs a check: the CPU's 16 greedy words for a fixed
189-token chat, then the NPU's scores for them, teacher forced as a reply is written (the chat in one batch, then one
decode step per word, so the decode path and its split-KV attention run too). Each CPU word must be the NPU's clear
top choice (no tie), or in its top 3 and at most 1.0 logit below the top. A pass keeps the NPU model; a fail is
remembered until the key changes or "Re-run NPU check".

Crashes on the NPU: a DSP fault aborts the whole app. So before every NPU step (the check's NPU part, an ordinary NPU
load, an NPU reply, the unload of an NPU model) the app saves a marker (SharedPreferences `npu_run`) and clears it when
the step ends. A marker that is still there at the next start means the app died in that step, and Android's exit record
of that process says how (`ApplicationExitInfo`, read on the engine's worker thread before any NPU step; records from
more than a minute before the marker belong to an earlier process with the same pid):
- a native crash (how a DSP fault ends the app; or a signal other than 9): the NPU is off for that key at once. The
  status line says "NPU off: the app crashed during an NPU reply (native crash, signal 6), <date>" and
  "To use the NPU again, tap Re-run NPU check." **To get the NPU back:** tap "Re-run NPU check" (it clears the check
  results and the crash records; a loaded dense model that the setting puts on the NPU reloads and checks at once,
  otherwise at the next load), or install a new app build or model file (a new key);
- a stop (low memory, signal 9, the user, an update): says nothing about the chip, so the NPU is tried again. In the
  check or a load, 2 stops in a row turn the NPU off too (a load that always runs out of memory must not repeat
  forever). A stop during a reply or an unload never turns it off (the memory guard unloads when memory is short);
- an unclear end (a Java crash, an ANR, no exit record at all, also a phone restart without one, as an NPU fault that
  takes the phone down would leave): maybe not the NPU, so 2 in a row in any step turn it off.
A step that ends normally resets its count. If the marker cannot be saved, the check ends without a verdict, a load
or a reply goes to the CPU for the rest of the process, and an unload frees the model anyway. Code: `NpuRunGuard.kt`,
`NpuPolicy.endKind` and `NpuPolicy.runEnd` (tests: `NpuRunGuardTest`). A check result from an older build that was
still "pending" is dropped, so that check runs again, now under the marker. Not covered: the DSP version query at
start (`nativeNpuArch`) has no marker. An NPU error
without a verdict, a short CPU reference, or an NPU load that fails after a passed check sends this process to the CPU
until the next Load, a settings change or a restart. Code: `NpuPolicy.kt` (tests in `src/test`),
`EngineHost.loadChecked`; margins and app runs: `results/npu-s1c-20261221/` and its `fix-round/`.

Memory on the NPU: the layer weights are copied into NPU memory. The embedding tables stay on the CPU side (E4B: 2.7 GiB)
and are mapped from the model file (`--load-mode mmap`), not copied, so Android can drop their pages and read them back;
a token reads one row of each table. On Phone 3 this leaves about 2.5 GB more MemAvailable than the private copy did.
MemAvailable counts those pages, but Android kills when *free* memory runs out, so it can kill the engine while several GB still
count as available, before the memory guard trips; the next use then loads the model again, on the NPU: a kill for
memory is a stop, not a crash (see Crashes on the NPU above; only 2 kills in a row in the check or a load turn the NPU off). Measured: another process taking
2.5 or 4 GiB within 1.0 or 2.5 s cost this load its model in 0 of 64 runs (private copy: 11 of 64, 10 by the memory guard and
1 killed). Bigger grabs (7 to 10 GiB) did get the engine killed, 9 times, once during a reply.
Replace a model file only after unloading, or copy the new one to another name and rename it: overwriting a mapped file in
place can crash the engine or give wrong text. The status line and log say how much is mapped; anything not mapped logs a warning.
Numbers: `results/npu-s2-map-20261222/`. Check from a shell: `moeflash-core-test -m E4B.gguf --pool 0 --device npu
--expect-mapped 2700 -f PROMPT` (exit 1 if fewer MiB of the file are mapped after the load).

GPU prompt path in the app: `bench/service-gpu-test.sh` (check, install, setup, long, short, trim, off, restore,
report) is the adb procedure with the expected log lines. The same native code runs from a shell without installing
the app: `moeflash-core-test` (pushed to `/data/local/tmp/gemma/svc-core/` with `libomp.so`), config
`bench/configs/service-core.json`, one id per `CONFIG=bench/configs/service-core.json bench/prod-run.sh <id>`.

## Running inside your app

An app can run the engine itself, so the person installs one app instead of two. The engine lives in the
`engine-core` library. The `engine-service` app is now a thin wrapper around it: a status screen plus an exported
service other apps can bind to.

Build the two libraries:

```bash
scripts/build-hexagon-skel.sh                # NPU skels (Docker), or HEXAGON=0 below
android/build-native.sh
cd android && ./gradlew :engine-core:assembleRelease :client:assembleRelease
# -> engine-core/build/outputs/aar/engine-core-release.aar  (engine, native + NPU libraries, EngineService)
# -> client/build/outputs/aar/client-release.aar            (the AIDL types and the Kotlin client)
```

In the app:

1. Add both AAR files, `org.jetbrains.kotlin:kotlin-stdlib` and `org.jetbrains.kotlinx:kotlinx-coroutines-android`.
   Remove any copied `dev.moeflash.engine` AIDL files: `client` provides them.
2. In the app's `build.gradle.kts`, keep native libraries extracted at install and leave the Hexagon ELF libraries
   unstripped so FastRPC can load `libggml-htp-v*.so` from `nativeLibraryDir`:

   ```kotlin
   packaging { jniLibs { useLegacyPackaging = true; keepDebugSymbols += "**/libggml-htp-*.so" } }
   ```
3. Give the service its own process, so a low-memory kill of the model leaves the app's screen open:

   ```xml
   <service android:name="dev.moeflash.engine.EngineService"
            android:process=":engine"
            tools:replace="android:process" tools:node="merge" />
   ```
4. Bind with an explicit intent to your own package:
   `Intent().setClassName(context.packageName, "dev.moeflash.engine.EngineService")`. The same
   `IEngineService` calls work as with the separate app.
5. Settings (profile, pool size, model path) are stored per app. With `EngineHost` in the `:engine` process, change
   them there: through a call on the service, or by starting the service with the values.

The memory guard, the in-place chat trim, the head screen cache (written to the app's files folder), the
8 GB profile, and the Hexagon NPU path (including `libcdsprpc.so` in the library manifest, first-load check,
crash guard, and 16-bit / 4k NPU chat state) behave the same as in the separate app.

## Measurements (Nothing Phone (3), Android 16, 2026-12-04)

These runs used the first service build: CPU only, without the dotprod/i8mm flags, before the GPU prompt path. They
are kept as the record of that build. The GPU prompt path in the app is in "GPU prompt path on the phone" below.

### Model storage

In-app read benchmark, same method as `tools/flash-bench`: 256 random 3 MiB reads at
non-page-aligned offsets with `O_DIRECT`. The app-private locations were measured on a 2 GiB
scratch file written and deleted by the test.

| Location | 1 thread | 4 threads | Note |
| --- | --- | --- | --- |
| Internal storage (`files/`, f2fs) | 2.00 GB/s | 4.19 GB/s | `O_DIRECT` works |
| `/data/local/tmp` model file, read in place by the app | 1.72 GB/s | 3.72 GB/s | `O_DIRECT` works; same range as the shell (1.6-3.9 GB/s) |
| App-specific external storage (FUSE path) | 15.8 GB/s | 27.8 GB/s | Not a flash speed: the open with `O_DIRECT` succeeds but reads are served from the page cache |

Choice: internal storage. Direct reads run at full speed there and the file is private to the
app. The external directory is rejected because the direct flag is not honoured through FUSE, so
expert reads would fill the page cache, which is the behaviour the engine was built to avoid. An
app can also read the file under `/data/local/tmp` in place, with direct reads at full speed;
this needs no copy, but relies on the platform letting apps read shell-owned files and on a file
any adb user can replace, so it is kept only as a development fallback.

The three runs below used the internal copy. Afterwards the internal copy was deleted and one more
run confirmed the in-place fallback, so the phone holds a single copy of the model again.

### Speed and memory in the app

Prompt `bench/prompts/prose-turn.txt` sent as a raw prompt from demo-chat, 128 tokens, greedy,
pool 4096 MiB, 8 experts, 6 threads. demo-chat was the foreground app, the service process was in
state bound-top with the default scheduling group (`/foreground` cpuset). The model was loaded
once (2.9 s) and stayed loaded for all three runs. Skin temperature (`shell_max`) before each run
was 27.7, 27.2 and 30.8 C.

| Run | Decode tok/s | Prompt tok/s (43 tokens) | Decode hit rate | RSS after run | Min MemAvailable |
| --- | --- | --- | --- | --- | --- |
| 1 | 7.80 | 12.57 | 0.894 | 7.66 GB (anon 6.01, file 1.64) | 4.73 GB |
| 2 | 8.03 | 15.52 | 0.931 | 7.66 GB | 4.72 GB |
| 3 | 7.75 | 15.02 | 0.932 | 7.66 GB | 4.95 GB |
| In place from `/data/local/tmp`, fresh load, skin 34.3 C | 7.45 | 12.76 | 0.894 | 7.62 GB (anon 6.00, file 1.61) | 4.88 GB |
| Shell, `results/final-cool-engine-*`, same prompt and settings | 7.67-7.79 | 12.1-12.3 | about 0.90 | 6.48 GB (anon 6.46, file 0.02) | |

- On 2026-12-04, decode speed in the app matched the cool shell runs of the same date (same build flags, 8 experts,
  short prompt). Run 1 is the like-for-like comparison,
  because each shell run is a fresh process; runs 2 and 3 start with a warm pool, which raises the
  hit rate and the prompt speed. The later shell speed work is not in this comparison. With the current build
  the app at k 6 decodes 15-25% below the shell (see the GPU section).
- RSS is about 1.1 GB higher than in the shell runs and is split differently. The shell engine
  runs used the OpenCL build with `-ngl 0`, where almost everything is anonymous memory. The app
  then used a CPU-only build: 6.0 GB anonymous plus 1.6 GB of file-backed pages, which is the size of the
  mapped core. The file-backed part can be dropped by the kernel under pressure. Why the anonymous
  part is not smaller by the same amount was not investigated, and the shell CPU build was not
  re-measured for comparison. The app now uses the OpenCL build; its RSS was not measured in the same way
  (MemAvailable stayed at 3.5 GB or more in the GPU runs below).
- The service survived every run. `dumpsys activity exit-info dev.moeflash.engine` lists only
  "package updated" exits caused by reinstalling during development. During the session lmkd
  killed one unrelated cached app (oom score 985) at the time of a model load and logged one
  "medium pressure, not killing" event. No kill, OOM or crash of the service or the clients.
  logcat was cleared between test phases, so kills of other apps in the cleared windows cannot be
  ruled out; the service's exit history is complete.

### Queue, cancel, client death

Two client processes of demo-chat (`ChatActivity` and `SecondClientActivity`, which runs in the
process `:second`), chat requests through the model's template:

- Queue: job 1 (client A) was submitted with no model loaded; the service loaded it and started.
  Job 2 (client B), submitted 3 s later, got `onQueued(position 1)`, waited 13.2 s, got
  `onQueued(0)` and `onStart` when job 1 finished, and completed.
- Cancel: client C cancelled its collection 9 s after submitting; the service logged the request
  and the job ended 130 ms later with `stopReason = cancelled` after 16 tokens.
- Client death: with job 4 running and job 5 queued, `am force-stop dev.moeflash.demo.chat`
  killed both client processes. The service logged both binder deaths, stopped job 4 within
  300 ms and dropped job 5 before it started. The service stayed up with the model loaded.

## Contract features on the phone (2026-12-04, second session)

Same phone, on USB, screen on. Default settings (26B, pool 4096 MiB, 8 experts, 6 threads, context
4096), greedy sampling, at most 128 tokens per job, all through `demo-chat` or `demo-template`.
Battery temperature rose from 29 C to 38 C over the session; the jobs are short (6 to 128 tokens),
so their tok/s are lower and noisier than the 128-token benchmark above: 26B decode was 5.6 to
8.1 tok/s, prompt 9.0 to 16.8 tok/s.

| Feature | Result | Evidence |
| --- | --- | --- |
| `messages` (chat template) | works | "What is the capital of France? Answer in one short sentence." -> `The capital of France is Paris.` 26 prompt tokens, 7 generated, 0 thought tokens, no markers in the text |
| `jsonSchema` | works | Same prompt with and without a schema (object with `city`, `country`, `population_millions`, `landmarks` of 2-3 strings). Without: a fenced json code block, 72 tokens, 8.09 tok/s. With: bare JSON, 66 tokens, 8.11 tok/s, accepted by Python's `json.load`: `{"city": "Tokyo", "country": "Japan", "population_millions": 14.0, "landmarks": ["Tokyo Skytree", "Senso-ji Temple", "Shibuya Crossing"]}` |
| `jsonSchema`, content quality | one odd value | A first run with a shorter prompt also parsed, but its third landmark was `"Shibuya Crossing de Crossing Shibuya"`. The grammar guarantees the shape, not the content |
| `grammar` (GBNF) | works | Grammar `root ::= verdict " \| " score " \| " reason`, verdict one of three words, score `[1-5] "/5"`, reason `[a-z ]{10,60} "."`. Output: `POSITIVE \| 3/5 \| thoughtful.` (13 tokens, 6.07 tok/s). It fits the grammar; the reason is poor, the lower-case-only rule left the model little room |
| `stop` | works | "Count from 1 to 20, separated by commas." with stop strings `, 8` and one that never matches -> `1, 2, 3, 4, 5, 6, 7`, `stopReason = stop`, 22 tokens |
| `thinking = true` | works | "What is 17 + 25? Reply with just the number." -> answer `42`; 65 generated tokens of which 61 thought tokens, delivered through `onThought` only. A harder question used all 128 tokens for thinking and returned an empty answer with `stopReason = length` |
| Raw prompt | works | Raw Gemma turn markers: the model wrote `<\|channel>`, 2 thought tokens, `<channel\|>`, then `Bonjour !`; only `Bonjour !` was delivered |
| `cachePrompt`, two turns | works, partly | System message plus question: turn 1 had 84 prompt tokens. Turn 2 had 147, of which 67 were evaluated (16.2 tok/s, 4.1 s instead of about 9 s). The reused part ends at the previous question: the template's generation prompt ends with an empty thought block that the rendered history does not contain, so the previous answer is read again every turn |
| Model per request | works | See below |
| Queue across models | works | Client A (26B, 64 tokens) running, client B (other process) asks for E4B 2 s later: B got `onQueued(1)`, then `onQueued(0)` when A finished, the service switched models in 3.65 s and B ran (`queueWaitMs` 10366, `loadMs` 3654) |
| Memory guard | works | See below |

### Model selection

`listModels()` on the phone (files in `/data/local/tmp/gemma/models/`, read in place):

| Name | Kind | Size |
| --- | --- | --- |
| `gemma-4-26B_q4_0-it` (default) | MoE, moe-flash | 14.44 GB |
| `gemma-4-26B-core-q4_0-gate_up_exps-q3_k-im` | MoE, moe-flash | 12.42 GB |
| `gemma-4-E4B_q4_0-it` | dense | 5.15 GB |

| Step | Time |
| --- | --- |
| Load 26B, nothing loaded before | 2.3, 2.4, 2.4, 2.7 s |
| 26B -> E4B (unload 0.4-0.5 s, then load) | 4.6, 4.0, 3.7 s |
| E4B -> 26B | 3.3, 2.8 s |
| E4B -> 26B Q3_K-experts variant | 3.3 s |
| 26B Q3_K variant -> 26B | 3.6 s |
| Unload alone | 0.36-0.54 s |

- E4B runs without the engine: `pool=0`, no pool statistics (`poolHitRate = -1`). Prompt 31.6 to
  34.0 tok/s, decode 10.2 tok/s (81 tokens), 10.5 (64 tokens), 10.5 (45 tokens). RSS 7.53 GB, of
  which 5.09 GB file-backed (the mapped model) and 2.43 GB anonymous; MemAvailable 8.4-8.6 GB while
  it is loaded (5.0 GB with the 26B loaded, 10.7-11.2 GB with nothing loaded).
- The Q3_K-experts variant loaded with 50 pool slots per layer (42 for Q4_0) and ran one 27-token
  job at 5.24 tok/s with the battery at 38 C. That is one short run, not a speed comparison.
- After every unload RSS fell to 0.22-0.28 GB, so the two models were never in memory together.

### Memory guard

Tested with the override hook (floor set to 99 GB so that every sample counts as low), not by
exhausting memory.

- During a job: 26B generating, override set while tokens were streaming. The guard tripped after
  4 samples (3.4 s after the override), the job stopped 114 ms later after 25 tokens, the model was
  unloaded in 544 ms (RSS 7.64 GB -> 0.28 GB) and the client received
  `onError("memory guard: MemAvailable stayed under 99000 MB for 4 samples (5052 MB now); job stopped and model unloaded")`.
- During a load: E4B load started, override with `samples 1`. The load was aborted 2.0 s after the
  first trip: llama.cpp calls the progress callback only once the tensor data is being read. The
  job ended with the same `onError`.
- The service process kept its pid through both tests. With the override removed, the next job
  loaded the 26B (2.4 s) and completed.
- Not tested: a real low-memory situation, so the 1 GB / 4 s values themselves are untested.

### demo-kit and demo-template

- `demo-template` with `--ez fake true`: canned text streamed at 8.0 tok/s, status chip, status line
  and stats footer shown; no service call.
- `demo-template` against the service: 26B answer (53 tokens, 6.07 tok/s, load 2.7 s), then the same
  prompt with `--es model gemma-4-E4B_q4_0-it` (45 tokens, 10.48 tok/s, load 4.0 s); the app showed
  "Loading model" during the switch.
- `Engine.completeJson` through the kit on the 26B returned a parsed object
  (`name=Caprese Avocado Toast, minutes=10, vegetarian=true`, 29 tokens); `stop = ["\n"]` returned
  `Red` for a three-line list.
- Gradle: four `./gradlew :demo-x:assembleDebug` runs started together in the same checkout (four
  copies of the template) all succeeded, in 13-18 s with `client` and `demo-kit` already built and
  in 9-12 s in a second trial with their build directories deleted first. Each concurrent run gets
  its own Gradle daemon (up to 2 GB heap each).

## Cancellation and reconnect on the phone (2026-12-04, third session)

`demo-template` (retained `EngineHolder`) and `demo-chat` as second client, 26B, battery 30-36 C.
The template's test hooks `finish_after_ms` and `cancel_after_ms` were used; times are from the
service log.

| Case | Result |
| --- | --- |
| Activity finished 6-9 s into a 128-token job (process stays alive) | `cancel requested` at the finish, job ended `cancelled` 40-130 ms later (3 runs) |
| Activity finished 0-300 ms after the intent, 10 starts | 10 jobs, each cancelled 0.4-0.7 s after its submit (the activity is destroyed about 0.4 s after `finish()`), none left |
| Collection cancelled 0-50 ms after the submit, 10 starts | 9 jobs submitted (the first cancel came before the service was bound), each cancelled before it produced a token (4-16 ms after `queued` where measured). With the submit call only wrapped in `NonCancellable`, a first attempt at the fix, the same test left every job in the queue: `withContext` still throws on return, so the id has to be taken out of the block and cancelled in a `finally` |
| Template job running, demo-chat job queued behind it, template finished | template job cancelled, the chat job started 4 ms later and completed |
| `am force-stop dev.moeflash.engine` while idle, then a prompt | the next call bound again and restarted the service; the job ran (load 2.4 s). No error is shown in this case |
| `am force-stop` of the service during a job | "engine service died" on screen within 1.5 s; the next prompt worked |
| Service process killed twice in a row (the system then postpones its restart by 30 minutes) | status and prompt failed with "engine service did not answer within 10 s" 10 s after the kill; the client dropped the binding, the next status poll bound again and started the service; the following prompt completed |
| Light -> dark switch 6 s into a 90-token job | the activity was recreated, the same job kept streaming into the new screen and finished (one job in the service log) |

## GPU prompt path on the phone (2026-12-16)

Same phone, on USB, screen on. Prompt `bench/prompts/long-research-q.txt` as a raw prompt from demo-chat (2,722
tokens), 64 tokens, greedy, through `bench/service-gpu-test.sh`. Every model step waited for battery <= 38 C.
TTFT = demo-chat `job started` to first token. Notes: `results/service-gate9-app/README.md` (gate 9) and
`results/service-gate10-app/README.md` (gate 10).

| Config | Route | TTFT s | Decode tok/s | n |
| --- | --- | --- | --- | --- |
| Service defaults (plain GGUF, k 8), cool start | GPU, 2,721 rows | 40.0-41.0 | 6.4-7.0 | 7 |
| same, GPU Off or zone hot | CPU | 98.4-105.1 | 5.9-6.2 | 3 |
| Prepacked, k 6, warm kernel cache | GPU | 43.0 | 5.60 | 1 |
| Prepacked, k 6, first GPU prompt after install | GPU | 67.1 (kernel build: model G 29.6 s) | 6.47 | 1 |
| Prepacked, k 6, GPU Off | CPU | 73.0 | 6.61 | 1 |
| Prepacked, k 6, 43-token prompt | CPU (short) | 2.66 | 11.37 | 1 |

- At the defaults the GPU reads the prompt at about 84 rows/s (2,721 rows in 32.0-32.5 s); the rest of the TTFT is
  the model G load (4.3-4.6 s with the kernel cache) and the hand-off to the decode context (about 2 s).
- Heat. Two warm starts (GPU zone 49.7 and 45.7 C at routing; the first 5.9 s after a GPU job) hit the heat stop at
  96.7 and 99.0 C, after 1,536 and 2,048 GPU rows; the CPU read the rest. TTFT 75.5 and 59.1 s, between the GPU and the CPU
  route. The zone fell to 62-67 C within 1-2 s of the stop. Cool starts: no stop. GPU zone over 105 C: 0 runs.
- Back to back: a long prompt 1.7 s after a GPU job found the zone at 61 C and went to the CPU (TTFT 98.4 s). After
  the battery gate (about 2 minutes) the next one went to the GPU again. After a GPU job the zone is back under
  51 C after about 15-20 s.
- Cancel 10 s into the GPU read (2 runs): the graph stopped 49-58 ms after the request, the job ended `cancelled`
  1.9-2.2 s after it (the hand-off still runs). The next job used the GPU and gave the same answer.
- Text: at k 8 the GPU answer was the same in every app run and in the shell; the CPU route gives a different
  answer (shell ids first differ at generated token 11-12). At k 6 GPU and CPU gave the same answer.
- 18 app jobs over both gates: no crash, the service stayed alive, 0 `GPU zone unknown` (sysfs readable from the
  app, about one reading per 102 ms), MemAvailable min 3.5 GB. CPU zone max 105-109 C on both routes, throttled in
  most runs.
- The same native code from a shell (`moeflash-core-test`, k 6 prepacked): TTFT 42.6 s, decode 7.55-7.64 tok/s.
  The app decoded 15-25% slower in this config (5.60-6.47). At k 8 the app (6.4-7.0) was 2-10% below the CLI
  `llama-moe-session` (7.07-7.17). Not explained.
- Not exercised in the app: the memory guard of the session (2.5 GB) and `onTrimMemory` -> `release_gpu()` under
  real pressure; a GPU failure (`ingest()` -4); a kernel build failure.

## Limitations

- One phone, phone on USB with the screen on. The 2026-12-04 sessions were cool and short; the GPU sessions of
  2026-12-16 added 18 long-prompt jobs at k 6 and k 8, including warm starts and back-to-back jobs; the NPU sessions of
  2026-12-21..23 tested Gemma 4 E4B on V73 (`results/npu-s1d-20261221/`, `results/npu-s2-map-20261222/`,
  `results/npu-crash-marker-20261223/`), still on USB. The unplugged battery test (`results/npu-battery-20261223/`) ran
  in the standalone `split-gate` test program, not the app. No sustained hot steady state, no runs with the screen off
  or in doze, and none with other real user apps competing for memory.
- Heat: the GPU route does not cool the CPU. The CPU zone reached 105-109 C on both routes. A warm start loses most
  of the GPU gain when the heat stop fires (TTFT 59-75 s instead of 41 s).
- The cancel flag is checked between tokens, for dense models between prompt batches, and during a MoE prompt read
  on the GPU (session abort callback). On the CPU route of a MoE prompt it is checked only between the decode
  context's batches of 2,048 rows (no abort callback there), so a long CPU prompt read still runs on for up to one
  batch.
- A kernel build failure in ggml-opencl calls `exit(1)` and ends the service process (about 300 call sites; not
  patched). `JNI_OnLoad` opens `libOpenCL.so` also when the setting is Off: ggml-opencl probes its devices once per
  process, so loading it later would leave the GPU off until the process restarts.
- Implemented but not exercised on the phone: the idle-unload timeout, the memory guard against real
  competing user apps (exercised with an override test and with a synthetic memory filler in
  `results/npu-s2-map-20261222/`), the session's GPU memory guard (MemAvailable < 2.5 GB during a GPU
  read; never triggered), the unload button and the
  activity's own prompt box (the dense-model size check was exercised at 5 GiB held in
  `results/npu-s1d-20261221/`, and load, unload and storage test were run through the adb hooks).
- NPU libraries for V75, V79, and V81 are packaged in the APK, but nothing has been run on those chips.
- Not exercised: `seed` and sampling at temperature above 0 with a grammar, grammars that allow
  special tokens, more than one stop string matching, `thinking` on the E4B, long conversations
  near the 4096-token context, a model switch while several jobs for different models are queued
  (each switch costs 3-5 s; jobs are not reordered to avoid switches).
- JSON-schema support is llama.cpp's `json_schema_to_grammar`; schema features it does not support
  fail the job with `onError("generate: bad JSON schema: ...")`. That error path was not triggered
  on the phone.
- If the first binding comes from an app that is not in the foreground, Android may refuse the
  foreground-service start; the service then runs as a plain bound service and can be killed when
  its clients go away.
- `normal` permission, no per-caller limits, one model in memory and one context (16,384 tokens by default,
  `EngineStatus.contextTokens`).
  Any client can make the service switch models. Settings apply at the next model load and are not
  exposed over AIDL.
- `cachePrompt` only helps when consecutive jobs share a token prefix (or a prefix and, after one cut, a run of 64+
  old tokens); interleaved clients evict
  each other's context, a model switch clears it, and the last answer of a chat is always read
  again (see the table above). `promptTps` is 0 when the whole prompt came from the cache.
- A load cannot be interrupted before llama.cpp's first progress callback (2 s into a 4 s load in
  the test).
- Activities do not start while the phone is asleep or locked, so the adb hooks need an awake
  phone. Both activities keep the screen on while visible.
- 66 JVM unit tests: 63 in `android/engine-core/src/test/` (`NpuPolicyTest`, `NpuRunGuardTest`) and 3 in
  `android/engine-service/src/test/` (`ScreenRulesTest`), run with
  `./gradlew :engine-core:testDebugUnitTest :engine-service:testDebugUnitTest`; no instrumented tests in the Gradle project.
