# Android engine service

`android/` is one Gradle project (Kotlin, minSdk 34, arm64-v8a) that hosts the moe-flash engine
in an installable app and shares it with other apps through a bound service. Jobs from all
clients go into one FIFO queue and run one at a time.

![Launcher icons of the two apps](img/android-icons.png)

| Module | Package | What it is |
| --- | --- | --- |
| `engine-service` | `dev.moeflash.engine` | App with the native engine, the foreground service and a status/settings screen |
| `client` | `dev.moeflash.client` | Android library: AIDL files and a coroutine wrapper. Other apps depend on this |
| `demo-chat` | `dev.moeflash.demo.chat` | Small multi-turn chat on top of `client` |

## Architecture

```
demo-chat / any app          engine-service process
  MoeFlashClient  --AIDL-->  EngineService (foreground, specialUse)
  Flow<GenEvent>  <-oneway-    EngineHost: FIFO queue + one worker thread
                                 NativeEngine (JNI) -> libmoeflash_jni.so
                                   patched llama.cpp + engine/moe-flash, CPU only
```

- **Native library.** `android/build-native.sh` configures
  `engine-service/src/main/cpp/CMakeLists.txt` with the NDK toolchain (Release, the same options
  as `scripts/build-android.sh cpu`, tools off). That file adds `third_party/llama.cpp` as a
  subdirectory, so the engine sources come in through the existing `LLAMA_MOE_FLASH_DIR` wiring,
  and links everything statically into `libmoeflash_jni.so`. The script strips it and copies it,
  with the NDK's `libomp.so`, into `engine-service/src/main/jniLibs/arm64-v8a/` (not committed).
  Gradle only packages the result. A script was chosen over `externalNativeBuild` because Gradle
  would build a Debug variant of llama.cpp for debug APKs and keep one build tree per variant;
  the script gives one Release tree (about 0.8 GB) for every APK variant.
  No OpenCL or Vulkan backend is configured and `n_gpu_layers` is forced to 0.
- **JNI layer** (`moeflash_jni.cpp`). `nativeLoad` builds the same flags the shell runs use
  (`-c 4096 -t N --moe-flash-mib N --moe-flash-policy lfu --moe-flash-direct
  --moe-flash-io-threads 4`, plus `--override-kv gemma4.expert_used_count=int:k` when k is not 8)
  and passes them through llama.cpp's own argument parser and `common_init_from_params`, so the
  configuration path is the one the command-line tools use. It refuses to continue if the context
  came up without the engine. Other entry points: tokenise, apply the model's chat template,
  generate with a per-piece callback, a cancel flag checked before every token, engine statistics,
  and a storage read benchmark. Pool statistics are read through
  `llama_context::get_cparams().moe_flash->get_stats()`, which needs llama.cpp's private headers
  but no change to the engine or the patches.
- **EngineHost.** One worker thread owns the model and is the only thread that loads, unloads or
  generates. Binder threads only add to or mark entries in the queue. The model is loaded on the
  first job (or from the activity) and stays loaded; an idle-unload timeout can be set (default
  off). A watchdog unloads the model if `MemAvailable` stays under 1.5 GB for about 6 s.
- **EngineService.** Exported, guarded by the permission
  `dev.moeflash.engine.permission.BIND_ENGINE`. On creation it starts itself as a foreground
  service of type `specialUse` with an ongoing notification, so the model outlives client
  bindings. The permission has protection level `normal`: any app that declares it gets it. That
  is acceptable for a demo only; a real deployment would use `signature` or check caller
  signatures.
- **Activity.** Status (loaded, queue, last tok/s, pool hit rate, RSS, MemAvailable, battery
  temperature, thermal status), settings (pool MiB up to 4096, experts per token, threads, idle
  unload, model path), load/unload, a storage test and a test prompt that goes through the same
  AIDL client as other apps.

## AIDL contract

Files are in `android/client/src/main/aidl/dev/moeflash/engine/`.

```
interface IEngineService {
    long submit(in Request req, IResultCallback cb);   // returns the job id
    void cancel(long jobId);                           // only jobs of the calling app
    EngineStatus status();
}
oneway interface IResultCallback {
    void onQueued(long jobId, int position);  // jobs ahead, 0 = next; sent again when it changes
    void onStart(long jobId);
    void onToken(long jobId, String text);
    void onDone(long jobId, in GenStats stats);
    void onError(long jobId, String message);
}
```

- `Request`: exactly one of `rawPrompt` (sent as is, special tokens parsed) and `messages`
  (role/content, formatted with the model's chat template); `maxTokens`, `temperature` (0 or less
  is greedy), `seed`, optional `stop` strings, optional `grammar` (GBNF) or `jsonSchema`
  (converted to a grammar), `cachePrompt` (reuse the context memory where the token prefix matches
  the previous job).
- `GenStats`: prompt and generated token counts, prompt and decode tok/s (llama.cpp's own
  timings, the same numbers the shell runs report), queue wait, run time, stop reason (`end`,
  `length`, `stop`, `cancelled`), pool hit rate of the job's decode steps, process RSS.
- `EngineStatus`: loaded/loading, model name and path, queue length, current job id, last tok/s,
  pool hit rate, RSS and peak RSS, MemAvailable, the engine settings, battery temperature, thermal
  status, last error.
- Every job ends with exactly one `onDone` or `onError`. A cancelled job ends with
  `onDone(stopReason = "cancelled")`. If the process that owns the callback dies, its running and
  queued jobs are cancelled.

Client library:

```kotlin
val client = MoeFlashClient(context)
client.generate(chatRequest(listOf("user" to "Hello"))).collect { ev -> /* Queued, Started, Token, Done */ }
client.generateText(request).collect { piece -> ... }   // Flow<String>
val text = client.complete(request)                      // suspend
val status = client.status()
```

Cancelling the collecting coroutine cancels the job. The library's manifest adds the permission
and the package-visibility `<queries>` entry to the app that uses it.

## Build and install

Requirements: JDK 17, Android SDK (platform 36, build-tools) and NDK 27.1.12297006 under
`$ANDROID_HOME`, CMake and Ninja, and `third_party/llama.cpp` prepared by
`scripts/apply-patches.sh`.

```
export ANDROID_HOME=...                      # SDK location
android/build-native.sh                      # -> engine-service/src/main/jniLibs/arm64-v8a/
cd android && ./gradlew :engine-service:assembleDebug :demo-chat:assembleDebug
adb install -r engine-service/build/outputs/apk/debug/engine-service-debug.apk   # first: it defines the permission
adb install -r demo-chat/build/outputs/apk/debug/demo-chat-debug.apk
```

Model file (14.4 GB, not in the APK). The service looks for `gemma-4-26B_q4_0-it.gguf` in this
order, unless a path is set in the settings:

1. `files/models/` in the app's internal storage (the supported location),
2. `files/models/` in the app-specific external directory (not recommended, see below),
3. `/data/local/tmp/gemma/models/` (development fallback: the file the shell benchmarks use).

```
adb push MODEL.gguf /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf
# option A, no second copy: stop here, the service reads the file in place
# option B, internal storage (debuggable build; 13 s on this phone), then remove the pushed file:
adb shell "run-as dev.moeflash.engine sh -c 'mkdir -p files/models && cp /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf files/models/'"
```

adb hooks used for the measurements below (the phone must be awake and unlocked):

```
adb shell am start -n dev.moeflash.engine/.MainActivity --es action load|unload|bench_storage
adb shell am start -n dev.moeflash.demo.chat/.ChatActivity --es prompt_b64 "$(base64 < bench/prompts/prose-turn.txt | tr -d '\n')" \
    --ez raw true --ei max_tokens 128 --ef temperature 0 --es tag run1
adb shell am start -n dev.moeflash.demo.chat/.SecondClientActivity --es prompt_b64 ... --es tag B   # second client process
adb logcat -s 'MoeEngine:*' 'MoeDemo:*'
```

## Measurements (Nothing Phone (3), Android 16, 2026-12-04)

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

- Decode speed in the app matches the cool shell runs. Run 1 is the like-for-like comparison,
  because each shell run is a fresh process; runs 2 and 3 start with a warm pool, which raises the
  hit rate and the prompt speed.
- RSS is about 1.1 GB higher than in the shell runs and is split differently. The shell engine
  runs used the OpenCL build with `-ngl 0`, where almost everything is anonymous memory. The app
  uses the CPU build: 6.0 GB anonymous plus 1.6 GB of file-backed pages, which is the size of the
  mapped core. The file-backed part can be dropped by the kernel under pressure. Why the anonymous
  part is not smaller by the same amount was not investigated, and the shell CPU build was not
  re-measured for comparison.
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

## Limitations

- One phone, one short session, phone on USB with the screen on, cool. No hot steady-state runs,
  no runs with the screen off or in doze, none with other heavy apps competing for memory, and
  only 8 experts per token was run in the app.
- The cancel flag is checked between tokens and between prompt batches. A long prompt batch (up to
  2048 tokens) cannot be interrupted. llama.cpp's abort callback was left unused because its
  interaction with the engine's pending reads is untested.
- Implemented but not exercised on the phone: the idle-unload timeout, the low-memory watchdog,
  grammar and JSON-schema requests, stop strings, the unload button and the activity's own prompt
  box (load from the activity and the storage test were run).
- If the first binding comes from an app that is not in the foreground, Android may refuse the
  foreground-service start; the service then runs as a plain bound service and can be killed when
  its clients go away.
- `normal` permission, no per-caller limits, one model and one context of 4096 tokens. Settings
  apply at the next model load and are not exposed over AIDL.
- Chat requests disable the template's thinking mode. Raw prompts are not post-processed, so the
  model's channel markers appear in the text.
- `cachePrompt` only helps when consecutive jobs share a token prefix; interleaved clients evict
  each other's context.
- Activities do not start while the phone is asleep or locked, so the adb hooks need an awake
  phone. Both activities keep the screen on while visible.
- No unit or instrumented tests in the Gradle project; verification was the on-phone procedure
  above.
