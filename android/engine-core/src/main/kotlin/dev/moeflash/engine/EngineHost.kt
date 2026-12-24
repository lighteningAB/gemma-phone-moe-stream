package dev.moeflash.engine

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.os.BatteryManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.provider.Settings.Global
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.time.LocalDate
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.concurrent.thread

/**
 * Owns the model. One worker thread loads, unloads and runs jobs strictly one at a time in
 * submit order. Everything else (binder threads, UI) only touches the queue under [lock].
 */
object EngineHost {
    const val TAG = "MoeEngine"

    // Memory guard: while a job runs, a model is loading or a model sits in memory, MemAvailable is
    // sampled every MEM_GUARD_INTERVAL_MS. MEM_GUARD_SAMPLES consecutive samples under
    // MEM_GUARD_FLOOR_KB stop the job (onError), abort a load in progress and unload the model.
    const val MEM_GUARD_FLOOR_KB = 1_000_000L
    const val MEM_GUARD_SAMPLES = 4
    const val MEM_GUARD_INTERVAL_MS = 1000L
    /** CPU repacked dense-model headroom (memory guard's floor); NPU uses [NpuPolicy.NPU_DENSE_HEADROOM_KB] */
    const val DENSE_HEADROOM_KB = NpuPolicy.CPU_DENSE_HEADROOM_KB
    /** pools up to this size mean a low-memory phone (the 8 GB profile): Q2_K head screen (native side) and CPU dense
     *  models without weight repacking */
    const val SMALL_POOL_MIB = NpuPolicy.SMALL_POOL_MIB
    /** the DSP version query (started at init) has this long from process start; later answers count as a timeout (CPU) */
    const val NPU_ARCH_TIMEOUT_MS = 10_000L
    /** the chat of the NPU first-load check (a change needs a new NpuPolicy.CHECK_VERSION). Long on purpose: with Gemma 4
     *  E4B's template it is 189 tokens, so the check's one-token decode steps run at 190..204 tokens of context and
     *  cross 192, where the NPU's flash attention switches to its split-KV path (4+ active 64-token KV blocks,
     *  htp/flash-attn-ops.c): both decode paths are checked. Same text as
     *  results/npu-s1c-20261221/fix-round/calib/check-prompt/long.txt (moeflash-core-test --check). */
    private val CHECK_ROLES = arrayOf("user")
    private val CHECK_TEXT = arrayOf(
        "Here are some notes for a short science lesson. Sunlight looks white, but it is a mix of all the " +
            "colours of the rainbow, from red light with long waves to violet light with short waves. On its way " +
            "to the ground, sunlight passes through the air, which is made of tiny molecules of nitrogen and " +
            "oxygen, much smaller than the waves of light. When light meets such small particles, some of it is " +
            "sent off in new directions; this is called scattering. Short waves are scattered much more strongly " +
            "than long waves, so blue and violet light is spread all over the sky, while red and yellow light " +
            "mostly goes straight on. Our eyes are more sensitive to blue than to violet, and some violet light " +
            "is absorbed high up in the atmosphere. At sunrise and sunset, light crosses much more air before it " +
            "reaches us. Using these notes, explain in a few sentences why the sky is blue.",
    )
    private const val MOE_WHY = "MoE model: CPU (and GPU prompt reading as set)"

    /** test overrides of the guard (debuggable builds, set from MainActivity's adb hook); 0 = use the constants */
    @Volatile var debugMemFloorKb = 0L
    @Volatile var debugMemSamples = 0
    /** debug hook (adb npu_check force_fail): the NPU check compares token 0 (<pad>) in place of each CPU word, so it fails */
    @Volatile var debugForceCheckFail = false
    /** debug hook (adb --el npu_check_delay_ms N): the check waits N ms at the start of its NPU part, after its crash
     *  marker is saved, so a test can kill the process there (a kill is a stop, not a crash; see [debugCrashIn]); 0 = off */
    @Volatile var debugCheckNpuDelayMs = 0L
    /** debug hook (adb npu_crash_in check|load|unload|reply): the next such NPU step aborts the process (SIGABRT, as a DSP
     *  fault does) after its crash marker is saved; null = off */
    @Volatile var debugCrashIn: NpuPhase? = null

    class Model(val name: String, val file: File, val moeFlash: Boolean)

    private class Job(val id: Long, val req: Request, val cb: IResultCallback, val uid: Int, val model: Model) {
        val submittedAt = SystemClock.elapsedRealtime()
        @Volatile var cancelled = false
        /** set by the memory guard: the job ends with onError(this) */
        @Volatile var memAbort: String? = null
        var death: IBinder.DeathRecipient? = null
    }

    private val lock = Object()
    private val queue = ArrayDeque<Job>()
    private val controls = ArrayDeque<() -> Unit>()
    private var current: Job? = null
    private var handle = 0L
    private var lastActive = SystemClock.elapsedRealtime()
    private val nextId = AtomicLong(1)

    @Volatile private var loading = false
    @Volatile private var modelName: String? = null
    @Volatile private var modelPath: String? = null
    @Volatile private var modelId: String? = null
    @Volatile private var loadedFlash = false
    @Volatile private var guardTrips = 0
    private val modelKind = HashMap<String, Boolean>() // "path|size|mtime" -> is a MoE model
    @Volatile private var lastError: String? = null
    @Volatile private var lastDecodeTps = 0.0
    @Volatile private var lastPromptTps = 0.0
    @Volatile private var hitRate = -1.0
    @Volatile private var loadedPool = 0
    @Volatile private var loadedK = 0
    @Volatile private var loadedCtx = 0
    @Volatile private var loadedKvQ8 = false
    @Volatile private var loadedThreads = 0
    @Volatile private var loadedDevice = NativeEngine.DEVICE_CPU // device the loaded model was asked for (dense: CPU or NPU)
    /** check key of the loaded NPU model: its replies run under a crash marker for it ("" = not on the NPU) */
    @Volatile private var loadedKey = ""
    /** GPU prompt reading of the loaded model (setting, expert file, session's answer) */
    @Volatile private var gpuInfo = ""
    /** how the last prompt was read: route, ubatch, GPU rows, heat stop */
    @Volatile private var lastRoute = ""
    /** where the loaded model runs and why ("NPU (auto: 16 GB, V73, check passed 2026-12-21)") */
    @Volatile private var deviceWhy = ""
    /** the NPU check of the loaded model (result), or its step while it runs */
    @Volatile private var checkLine = ""
    /** set by the memory guard when it aborts a load: the NPU check then records nothing */
    @Volatile private var loadAborted = false
    private val archDone = CountDownLatch(1)
    @Volatile private var archValue = 0
    private var archDeadline = 0L
    private val hashes = HashMap<String, String>() // "path|size|mtime|what" -> hex
    private lateinit var checks: SharedPreferences // NPU check results: key -> CheckRecord.encode()
    /** worker thread only. Check key -> why this process stays on the CPU for it although no failed check is remembered:
     *  an NPU load failed after a passed check, or the check ended without a verdict. Forgotten at the next explicit
     *  Load, a settings change, a re-run or cleared check, and at process exit. */
    private val npuSessionCpu = HashMap<String, String>()
    /** crash markers around every NPU step (check, load, reply); SharedPreferences "npu_run" */
    private lateinit var guard: NpuRunGuard

    private lateinit var app: Context
    lateinit var settings: Settings
        private set
    val listeners = CopyOnWriteArrayList<() -> Unit>()

    @Synchronized
    fun init(context: Context) {
        if (::app.isInitialized) return
        app = context.applicationContext
        // compiled OpenCL programs are cached here (ggml-opencl reads it when the GPU side starts); an app has no
        // usable default temp directory, without this the cache would be off
        runCatching { android.system.Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", File(app.cacheDir, "opencl-kernels").absolutePath, true) }
        settings = Settings(app)
        // memory pressure: the GPU-side model goes. Registered here so it works in whichever app and process hosts
        // the engine (the engine-service app, or an app's own ":engine" process)
        app.registerComponentCallbacks(object : android.content.ComponentCallbacks2 {
            override fun onTrimMemory(level: Int) = this@EngineHost.onTrimMemory(level)
            override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {}
            @Deprecated("Deprecated in Java") override fun onLowMemory() {}
        })
        checks = app.getSharedPreferences("npu_check", Context.MODE_PRIVATE)
        val runs = app.getSharedPreferences("npu_run", Context.MODE_PRIVATE)
        guard = NpuRunGuard(object : RunStore {
            override fun get(k: String) = runs.getString(k, null)
            override fun put(k: String, v: String?) = putAll(mapOf(k to v))
            override fun putAll(changes: Map<String, String?>) =
                runs.edit().apply { changes.forEach { (k, v) -> if (v == null) remove(k) else putString(k, v) } }.commit()
            override fun keys(): Set<String> = runs.all.keys.toSet()
        }, Process.myPid(), Global.getInt(app.contentResolver, Global.BOOT_COUNT, -1), System::currentTimeMillis, { LocalDate.now().toString() }) { Log.e(TAG, "NPU crash marker: $it") }
        // once per process, off the UI thread. A hung FastRPC call here costs the load *decision* at most
        // NPU_ARCH_TIMEOUT_MS (then: CPU), but this thread stays stuck inside ggml's one-time backend registry init
        // (the Hexagon backend asks the DSP for its version while the registry is built, under the registry's static
        // initialisation). Every load in this process needs that registry, CPU and MoE loads included, so they would
        // wait forever too: the timeout does not save them. Known limit, not handled yet (a fix would build the
        // registry without the Hexagon backend, or ask the DSP in a separate process first).
        archDeadline = SystemClock.elapsedRealtime() + NPU_ARCH_TIMEOUT_MS
        thread(name = "npu-arch", isDaemon = true) {
            archValue = runCatching { NativeEngine.nativeNpuArch() }.getOrDefault(0)
            archDone.countDown()
            Log.i(TAG, "neural chip: DSP Hexagon version v$archValue, MemTotal ${meminfoKb("MemTotal")} kB, NPU libraries ${packagedSkels().sorted()}")
        }
        thread(name = "moe-engine-worker", isDaemon = true) { settleNpuMarkers(); workerLoop() }
        thread(name = "moe-engine-memguard", isDaemon = true) { memoryGuardLoop() }
    }

    // ---- binder / UI side ----

    fun submit(req: Request, cb: IResultCallback, uid: Int): Long {
        require((req.rawPrompt != null) != (req.messages != null)) { "set exactly one of rawPrompt and messages" }
        val job = Job(nextId.getAndIncrement(), req, cb, uid, resolveModel(req.model))
        val death = IBinder.DeathRecipient {
            Log.i(TAG, "client of job ${job.id} died, cancelling")
            cancelJob(job)
        }
        job.death = death
        runCatching { cb.asBinder().linkToDeath(death, 0) }.onFailure { job.cancelled = true }
        val position: Int
        synchronized(lock) {
            position = queue.size + if (current != null) 1 else 0
            safe { cb.onQueued(job.id, position) } // oneway, sent before the worker can send onStart
            queue.addLast(job)
            lock.notifyAll()
        }
        Log.i(TAG, "job ${job.id} queued at position $position (uid $uid, model ${job.model.name})")
        changed()
        return job.id
    }

    fun cancel(jobId: Long, uid: Int) {
        val job = synchronized(lock) { current?.takeIf { it.id == jobId } ?: queue.firstOrNull { it.id == jobId } } ?: return
        if (job.uid != uid && uid != Process.myUid()) throw SecurityException("job $jobId belongs to another app")
        Log.i(TAG, "job $jobId cancel requested")
        cancelJob(job)
    }

    private fun cancelJob(job: Job) = synchronized(lock) {
        job.cancelled = true
        if (current === job && handle != 0L) NativeEngine.nativeSetCancel(handle, true)
    }

    /** explicit Load (button, adb): also forgets this process's NPU fallbacks, so an NPU that failed to load is tried again */
    fun requestLoad() = control { forgetSessionCpu("Load"); loadNow(resolveModel(null)) }

    /** a setting changed (Save, Neural chip button, adb set): this process's NPU fallbacks no longer apply */
    fun settingsChanged() = control { forgetSessionCpu("settings changed") }

    private fun forgetSessionCpu(why: String) {
        if (npuSessionCpu.isEmpty()) return
        npuSessionCpu.clear()
        Log.i(TAG, "NPU fallbacks of this process forgotten ($why)")
    }

    // ---- models ----

    /** Models the service can load. Reads GGUF metadata (cached per file) to tell MoE from dense. */
    fun models(): List<Model> = settings.modelFiles().map { f ->
        val key = "${f.path}|${f.length()}|${f.lastModified()}"
        val moe = synchronized(modelKind) { modelKind[key] } ?: run {
            val info = runCatching { NativeEngine.nativeModelInfo(f.path) }.getOrNull()
            ((info?.get(0) ?: 0) > 0).also { if (info != null) synchronized(modelKind) { modelKind[key] = it } }
        }
        Model(f.name.removeSuffix(".gguf"), f, moe)
    }

    /** null = default model; otherwise a name from [models] (".gguf" optional) or the path of one of them */
    private fun resolveModel(name: String?): Model {
        val all = models()
        if (name.isNullOrEmpty()) {
            val def = settings.resolveModel()
            return all.firstOrNull { it.file.path == def?.path }
                ?: throw IllegalStateException("default model not found; looked in " +
                    (if (settings.modelPath.isNotEmpty()) settings.modelPath else settings.candidates().joinToString()))
        }
        val key = name.removeSuffix(".gguf")
        return all.firstOrNull { it.name == key || it.file.path == name }
            ?: throw IllegalArgumentException("unknown model '$name'; available: ${all.joinToString { it.name }}")
    }

    fun listModels(): Array<ModelInfo> {
        val def = settings.resolveModel()?.path
        val loadedPath = if (synchronized(lock) { handle != 0L }) modelPath else null
        return models().map { m ->
            ModelInfo().apply {
                name = m.name; path = m.file.path; moeFlash = m.moeFlash; sizeBytes = m.file.length()
                isDefault = m.file.path == def; loaded = m.file.path == loadedPath
            }
        }.toTypedArray()
    }

    fun requestUnload() = control { unloadNow("requested") }

    /** Forgets every NPU check result. Re-runs the check now if a dense model is loaded (reload), else at the next load. */
    fun requestRecheck() = control {
        clearChecks()
        val path = modelPath
        val m = if (synchronized(lock) { handle != 0L } && path != null) models().firstOrNull { it.file.path == path && !it.moeFlash } else null
        // with no record, a load that would go to the NPU reloads and checks; a CPU one stays as it is
        if (m != null) loadNow(m) else checkLine = ""
    }

    /** Forgets every NPU check result (adb npu_check clear); on the worker thread, so never while a check runs. */
    fun requestClearChecks() = control { clearChecks() }

    /** worker thread: the remembered check results, crash records and this process's NPU fallbacks */
    private fun clearChecks() {
        checks.edit().clear().commit()
        guard.clear()
        npuSessionCpu.clear()
        checkLine = ""; changed() // the screen must not still show the forgotten result
        Log.i(TAG, "NPU check results cleared")
    }

    private fun control(block: () -> Unit) = synchronized(lock) { controls.addLast(block); lock.notifyAll() }

    fun status(): EngineStatus = EngineStatus().also { s ->
        synchronized(lock) {
            s.loaded = handle != 0L
            s.queueLength = queue.size
            s.currentJobId = current?.id ?: 0
        }
        s.loading = loading
        s.modelName = modelName
        s.modelPath = modelPath
        s.modelId = modelId
        s.moeFlash = s.loaded && loadedFlash
        s.memoryGuardTrips = guardTrips
        s.lastDecodeTps = lastDecodeTps
        s.lastPromptTps = lastPromptTps
        s.poolHitRate = hitRate
        s.rssKb = procStatusKb("VmRSS")
        s.peakRssKb = procStatusKb("VmHWM")
        s.memAvailableKb = memAvailableKb()
        s.poolMib = if (s.loaded) loadedPool else settings.poolMib
        s.expertsPerToken = if (s.loaded) loadedK else settings.expertsPerToken
        s.threads = if (s.loaded) loadedThreads else settings.threads
        s.contextTokens = if (s.loaded) loadedCtx else settings.contextTokens
        s.chatState8bit = if (s.loaded) loadedKvQ8 else settings.chatState8bit
        s.batteryTempC = batteryTempC()
        s.thermalStatus = app.getSystemService(PowerManager::class.java).currentThermalStatus
        s.lastError = lastError
    }

    // ---- worker thread ----

    /** First thing on the worker thread, before any NPU step of this process: how the last process ended, if it died
     *  in one ([NpuRunGuard.settle]); the screen then says when the NPU is off. */
    private fun settleNpuMarkers() {
        val am = app.getSystemService(ActivityManager::class.java)
        val lines = runCatching {
            guard.settle { pid ->
                runCatching { am.getHistoricalProcessExitReasons(null, pid, 0).map { ProcessEnd(it.reason, it.status, it.timestamp, it.description.orEmpty()) } }.getOrNull()
            }
        }.onFailure { Log.e(TAG, "NPU crash markers: settle failed", it) }.getOrDefault(emptyList())
        lines.forEach { Log.w(TAG, "NPU crash marker: $it") }
        lines.firstOrNull { "NPU off: " in it }?.let { checkLine = it.substringAfter("-> ") + ". ${NpuPolicy.NPU_BACK}"; changed() }
    }

    private fun workerLoop() {
        while (true) {
            var ctl: (() -> Unit)? = null
            var job: Job? = null
            synchronized(lock) {
                while (controls.isEmpty() && queue.isEmpty()) {
                    val idleMs = settings.idleUnloadMinutes * 60_000L
                    if (handle != 0L && idleMs > 0) {
                        val left = lastActive + idleMs - SystemClock.elapsedRealtime()
                        if (left <= 0) { ctl = { unloadNow("idle for ${settings.idleUnloadMinutes} min") }; break }
                        lock.wait(left)
                    } else {
                        lock.wait()
                    }
                }
                if (ctl == null) {
                    ctl = controls.removeFirstOrNull()
                    if (ctl == null) { job = queue.removeFirst(); current = job }
                }
            }
            if (ctl != null) {
                runCatching { ctl!!.invoke() }.onFailure { Log.e(TAG, "control failed", it) }
            } else {
                runJob(job!!)
            }
            changed()
        }
    }

    /** Makes [m] the model in memory, unloading another one first. Returns the time it took (0 if already loaded). */
    private fun loadNow(m: Model): Long {
        val s = settings
        // the neural chip setting applies to dense models only; a MoE model always loads as before (CPU + hybrid GPU)
        val d = if (m.moeFlash) null else decideDense(m)
        val device = if (d?.plan?.mode == DenseMode.NPU) NativeEngine.DEVICE_NPU else NativeEngine.DEVICE_CPU
        val check = d?.plan?.runCheck == true
        if (handle != 0L && modelPath == m.file.path && loadedDevice == device && !check) {
            if (d != null) { deviceWhy = d.plan.why; checkLine = d.checkText() } // the setting may have changed
            return 0
        }
        val t0 = SystemClock.elapsedRealtime()
        if (handle != 0L) unloadNow(if (modelPath == m.file.path) "switching ${m.name} to device $device" else "switching to ${m.name}")
        loading = true
        loadAborted = false
        modelId = m.name
        deviceWhy = d?.plan?.why ?: MOE_WHY
        changed()
        try {
            if (!m.moeFlash) {
                val sparseMib = runCatching { NativeEngine.nativeModelInfo(m.file.path) }.getOrNull()?.getOrNull(2) ?: 0
                val availKb = memAvailableKb()
                val mc = NpuPolicy.denseMemoryCheck(m.file.length(), sparseMib, device == NativeEngine.DEVICE_NPU, s.poolMib, availKb)
                if (!mc.fits) {
                    throw IllegalStateException("dense model ${m.name} (${mc.residentKb / 1000} MB resident + ${mc.headroomKb / 1000} MB headroom) does not fit: MemAvailable ${availKb / 1000} MB")
                }
            }
            // pool 0 = dense load without the engine
            val pool = if (m.moeFlash) s.poolMib else 0
            // GPU prompt reading (MoE models): the expert file in the GPU layout next to the model, unless set
            val stage = if (m.moeFlash && s.gpuPrompt) s.stageFileFor(m.file) else null
            val stageOk = stage != null && stage.isFile && stage.canRead()
            if (stage != null && !stageOk) Log.i(TAG, "GPU prompt reading: no expert file ${stage.path}; prompts stay on the CPU")
            // the engine's cache files (the 8 GB profile's head screen) go in the app's files directory
            android.system.Os.setenv("MOEFLASH_CACHE_DIR", app.filesDir.absolutePath, true)
            val cpuCfg = if (m.moeFlash) NpuPolicy.moeChatState(s.chatState8bitChoice, s.explicitContextTokens, stageOk, s.poolMib)
                else NpuPolicy.chatStateForLoad(forNpu = false, s.chatState8bit, s.explicitContextTokens)
            val npuCfg = NpuPolicy.chatStateForLoad(forNpu = true, s.chatState8bit, s.explicitContextTokens)
            fun setNoRepack(dev: Int) {
                val nr = !m.moeFlash && NpuPolicy.denseNoRepack(dev == NativeEngine.DEVICE_NPU, s.poolMib)
                android.system.Os.setenv("MOEFLASH_DENSE_NO_REPACK", if (nr) "1" else "0", true)
            }
            var why = deviceWhy
            var dev = device
            var cfg = if (device == NativeEngine.DEVICE_NPU) npuCfg else cpuCfg
            val h = if (check) {
                loadChecked(m, d!!).also { dev = it.second; cfg = it.third; why = decideDense(m).plan.why }.first
            } else try {
                fun load(): Long {
                    setNoRepack(device)
                    return NativeEngine.nativeLoad(m.file.path, pool, s.expertsPerToken, s.threads, cfg.contextTokens,
                        if (stageOk) NativeEngine.GPU_AUTO else NativeEngine.GPU_OFF, if (stageOk) stage!!.path else "", device, cfg.chatState8bit)
                }
                if (device == NativeEngine.DEVICE_NPU) guard.around(d!!.key, NpuPhase.LOAD) { crashTest(NpuPhase.LOAD); load() } else load()
            } catch (t: Throwable) {
                // a passed check does not make a failed NPU load fatal: this load goes to the CPU, and so do the next
                // ones of this process until an explicit Load, a settings change or a re-run check (npuSessionCpu)
                if (device != NativeEngine.DEVICE_NPU || loadAborted) throw t
                Log.e(TAG, "NPU load failed, loading on the CPU instead (until the next Load, a settings change or a restart): ${t.message}")
                npuSessionCpu[d!!.key] = "NPU load failed: ${t.message}"
                dev = NativeEngine.DEVICE_CPU
                cfg = cpuCfg
                why = decideDense(m).plan.why
                setNoRepack(dev)
                NativeEngine.nativeLoad(m.file.path, 0, s.expertsPerToken, s.threads, cfg.contextTokens, NativeEngine.GPU_OFF, "", dev, cfg.chatState8bit)
            }
            deviceWhy = why
            if (!check) checkLine = if (d == null) "" else if (dev != device) decideDense(m).checkText() else d.checkText()
            gpuInfo = when {
                !m.moeFlash -> "dense model, " + NativeEngine.nativeDevice(h)
                !s.gpuPrompt -> "Off"
                !stageOk -> "Auto, no expert file (${stage?.name}): CPU"
                else -> "Auto, " + NativeEngine.nativeGpuStatus(h)
            }
            lastRoute = ""
            if (m.moeFlash) Log.i(TAG, "GPU prompt reading: $gpuInfo; ${NativeEngine.nativeOpenclStatus()}")
            modelName = NativeEngine.nativeModelDesc(h)
            modelPath = m.file.path
            loadedFlash = m.moeFlash
            loadedPool = pool; loadedK = s.expertsPerToken; loadedThreads = s.threads; loadedDevice = dev
            loadedCtx = NativeEngine.nativeContextTokens(h); loadedKvQ8 = cfg.chatState8bit
            loadedKey = if (dev == NativeEngine.DEVICE_NPU) d!!.key else ""
            lastError = null
            hitRate = -1.0
            synchronized(lock) { handle = h; lastActive = SystemClock.elapsedRealtime() }
            val ms = SystemClock.elapsedRealtime() - t0
            Log.i(TAG, "model loaded in $ms ms (including any unload${if (check) " and the NPU check" else ""}): ${m.file.path} ${if (m.moeFlash) "moe-flash pool=$pool k=${s.expertsPerToken}" else "dense on " + NativeEngine.nativeDevice(h)} threads=${s.threads} rss=${procStatusKb("VmRSS")} kB memavail=${memAvailableKb()} kB; $why")
            return ms
        } catch (t: Throwable) {
            lastError = t.message
            modelId = null
            if (check) checkLine = "NPU check did not finish: ${t.message}"
            throw t
        } finally {
            loading = false
        }
    }

    // ---- neural chip: tier, setting, first-load check ----

    private class DenseDecision(val plan: DensePlan, val key: String, val keyText: String, val record: CheckRecord?, val sessionCpu: String?, val off: String? = null) {
        /** status line: why the NPU is off, the remembered check, or why this process stays on the CPU */
        fun checkText() = off?.let { NpuPolicy.NPU_BACK } ?: record?.let { "NPU check: ${it.summary()}" }
            ?: sessionCpu?.let { "NPU: $it (CPU until the next Load, a settings change or a restart)" } ?: ""
    }

    /** The DSP's Hexagon version; waits for the query until its deadline, then [NpuPolicy.ARCH_TIMEOUT]. */
    private fun npuArch(): Int =
        if (archDone.await((archDeadline - SystemClock.elapsedRealtime()).coerceAtLeast(0), TimeUnit.MILLISECONDS)) archValue else NpuPolicy.ARCH_TIMEOUT

    /** Hexagon versions with a DSP library in the app (libggml-htp-v73.so -> 73) */
    private fun packagedSkels(): Set<Int> = File(app.applicationInfo.nativeLibraryDir).list().orEmpty()
        .mapNotNull { Regex("libggml-htp-v(\\d+)\\.so").matchEntire(it)?.groupValues?.get(1)?.toInt() }.toSet()

    private fun decideDense(m: Model): DenseDecision {
        val setting = settings.neuralChip
        val arch = if (setting == NeuralChip.CPU) 0 else npuArch()
        val skels = packagedSkels()
        val tier = NpuPolicy.tier(meminfoKb("MemTotal"), arch, skels)
        val plan = NpuPolicy.plan(setting, tier, arch, skels, null)
        if (!plan.runCheck) return DenseDecision(plan, "", "", null, null)
        // a new key = a new check: other phone or DSP, system or vendor update (fingerprints; DSP firmware comes with
        // the vendor side), other model file, other native libraries, or another version of the check itself
        val parts = Build.getFingerprintedPartitions().sortedBy { it.name }.joinToString(" ") { "${it.name}=${it.fingerprint}" }
        val text = "check v${NpuPolicy.CHECK_VERSION} n${NpuPolicy.CHECK_TOKENS} m${NpuPolicy.MARGIN} k${NpuPolicy.TOP_K} " +
            "chat ${sha256 { it.update((CHECK_ROLES + CHECK_TEXT).joinToString("\u0000").toByteArray()) }.take(12)}; device ${Build.MANUFACTURER} ${Build.MODEL} ${Build.SOC_MODEL} v$arch " +
            "${Build.FINGERPRINT} [$parts]; model ${m.file.name} ${m.file.length()} " +
            "${hashOf(m.file, headTail = true)}; app ${app.packageManager.getPackageInfo(app.packageName, 0).longVersionCode} " +
            "${hashOf(File(app.applicationInfo.nativeLibraryDir, "libmoeflash_jni.so"))} ${hashOf(File(app.applicationInfo.nativeLibraryDir, "libggml-htp-v$arch.so"))}"
        val key = sha256 { it.update(text.toByteArray()) }.take(32)
        val rec = CheckRecord.decode(checks.getString(key, null))
        val sessionCpu = npuSessionCpu[key]
        val off = guard.off(key)
        return DenseDecision(NpuPolicy.plan(setting, tier, arch, skels, rec, sessionCpu, off), key, text, rec, sessionCpu, off)
    }

    /** First 16 hex digits of the SHA-256 of [f] (headTail: its first and last MiB only), cached per path, size and mtime. */
    private fun hashOf(f: File, headTail: Boolean = false): String = synchronized(hashes) {
        hashes.getOrPut("${f.path}|${f.length()}|${f.lastModified()}|$headTail") {
            runCatching {
                RandomAccessFile(f, "r").use { r ->
                    sha256 { md ->
                        val buf = ByteArray(1 shl 20)
                        val spans = if (headTail) listOf(0L, (r.length() - buf.size).coerceAtLeast(0)) else generateSequence(0L) { it + buf.size }.takeWhile { it < r.length() }.toList()
                        for (off in spans) { r.seek(off); val n = r.read(buf); if (n > 0) md.update(buf, 0, n) }
                    }.take(16)
                }
            }.getOrDefault("unreadable")
        }
    }

    private fun sha256(feed: (MessageDigest) -> Unit): String =
        MessageDigest.getInstance("SHA-256").also(feed).digest().joinToString("") { "%02x".format(it) }

    /** First-load check (worker thread, nothing in memory): the CPU's greedy words for CHECK_TEXT, then the NPU's scores
     *  for them, teacher forced as a reply is written: the prompt in one batch, then the CPU's words one decode step at
     *  a time. Never holds a CPU and an NPU copy at once. Returns the model to serve and its device: the NPU one on a
     *  pass, else a fresh CPU load. What is remembered under the decision's key:
     *  - a verdict (pass, or a fail: the judge says no) -> persistent;
     *  - nothing here while the NPU part runs, but a crash marker ([NpuRunGuard], phase CHECK): a DSP fault aborts the
     *    process, and the next start turns the leftover marker into "NPU off" (a crash) or a stop (low memory, the user),
     *    so Auto does not crash again at every start;
     *  - no verdict (an exception in the NPU load or scoring, or a CPU reference shorter than MIN_POSITIONS) -> nothing;
     *    the CPU for this process only ([npuSessionCpu]).
     *  A memory-guard trip at any stage stops the load (no CPU fallback either): the caller fails it as for memory. */
    private fun loadChecked(m: Model, d: DenseDecision): Triple<Long, Int, ChatStateConfig> {
        val s = settings
        val npuCfg = NpuPolicy.chatStateForLoad(forNpu = true, s.chatState8bit, s.explicitContextTokens)
        val cpuCfg = NpuPolicy.chatStateForLoad(forNpu = false, s.chatState8bit, s.explicitContextTokens)
        // each nativeLoad clears the native abort flag, so a guard trip between stages is only seen here
        fun stopIfGuardTripped() { if (loadAborted) throw IllegalStateException(lastError ?: "memory guard: load stopped") }
        fun load(dev: Int, cfg: ChatStateConfig): Long {
            stopIfGuardTripped()
            val nr = NpuPolicy.denseNoRepack(dev == NativeEngine.DEVICE_NPU, s.poolMib)
            android.system.Os.setenv("MOEFLASH_DENSE_NO_REPACK", if (nr) "1" else "0", true)
            return NativeEngine.nativeLoad(m.file.path, 0, s.expertsPerToken, s.threads, cfg.contextTokens, NativeEngine.GPU_OFF, "", dev, cfg.chatState8bit)
        }
        fun noVerdict(why: String): Triple<Long, Int, ChatStateConfig> {
            npuSessionCpu[d.key] = why
            checkLine = "NPU: $why (CPU until the next Load, a settings change or a restart)"
            Log.w(TAG, "NPU check: no verdict, CPU for this process: $why; key ${d.keyText}")
            return Triple(load(NativeEngine.DEVICE_CPU, cpuCfg), NativeEngine.DEVICE_CPU, cpuCfg)
        }
        val t0 = SystemClock.elapsedRealtime()
        checkLine = "NPU check running: CPU reference"; changed()
        val prompt: IntArray
        val ref: IntArray
        // CPU reference runs with the same chat state type and context as the NPU side (16-bit, 4k or clamped explicit)
        val hc = load(NativeEngine.DEVICE_CPU, npuCfg) // a failure here fails the load as any other; nothing is remembered
        try {
            prompt = NativeEngine.nativeChatTokens(hc, CHECK_ROLES, CHECK_TEXT.map { it.toByteArray() }.toTypedArray())
            ref = NativeEngine.nativeGreedy(hc, prompt, NpuPolicy.CHECK_TOKENS)
        } finally {
            NativeEngine.nativeUnload(hc)
        }
        val tCpu = SystemClock.elapsedRealtime() - t0
        stopIfGuardTripped()
        if (ref.size < NpuPolicy.MIN_POSITIONS) {
            return noVerdict("NPU check had no result: the CPU reference ended after ${ref.size} words (need ${NpuPolicy.MIN_POSITIONS})")
        }
        if (prompt.size + ref.size - 1 < NpuPolicy.MIN_CHECK_CONTEXT) {
            return noVerdict("NPU check had no result: the check reaches context ${prompt.size + ref.size - 1}, below ${NpuPolicy.MIN_CHECK_CONTEXT} (split-KV attention untested)")
        }
        val forced = debugForceCheckFail
        val compared = if (forced) IntArray(ref.size) else ref
        // from here to the verdict a DSP fault kills the process: the crash marker then tells the next start
        val delay = debugCheckNpuDelayMs
        var tNpu = 0L
        var hn = 0L
        var ps = emptyList<CheckPosition>()
        var tLoad = 0L
        val v = try {
            guard.around(d.key, NpuPhase.CHECK) {
                checkLine = "NPU check running: NPU load${if (delay > 0) " (debug delay $delay ms)" else ""}"; changed()
                Log.i(TAG, "NPU check: crash marker saved, NPU part starts${if (delay > 0) " after a debug delay of $delay ms" else ""} (CPU reference $tCpu ms)")
                if (delay > 0) Thread.sleep(delay)
                crashTest(NpuPhase.CHECK)
                tNpu = SystemClock.elapsedRealtime()
                hn = load(NativeEngine.DEVICE_NPU, npuCfg)
                tLoad = SystemClock.elapsedRealtime() - tNpu
                checkLine = "NPU check running: NPU scores"; changed()
                ps = NpuPolicy.positions(compared, NativeEngine.nativeScore(hn, prompt + compared, compared.size, NpuPolicy.TOP_K))
                NpuPolicy.judge(ps)
            }
        } catch (t: Throwable) {
            if (hn != 0L) unloadModel(hn, d.key)
            if (loadAborted) throw t // memory guard: not a check result, and no CPU load either
            return noVerdict("NPU check had no result: ${if (t is NoCrashProtection) "${t.message} (no NPU without it)" else t.message}")
        }
        val tScore = SystemClock.elapsedRealtime() - tNpu - tLoad
        val ms = SystemClock.elapsedRealtime() - t0
        val rec = CheckRecord(v.pass, LocalDate.now().toString(), v.maxGap, v.offTop, v.positions, ms, v.reason + if (forced) " (forced mismatch)" else "")
        checks.edit().putString(d.key, rec.encode()).commit()
        checkLine = "NPU check: ${rec.summary()}"
        Log.i(TAG, "NPU check ${if (v.pass) "PASS" else "FAIL"} in $ms ms (CPU reference $tCpu ms, NPU load $tLoad ms, NPU scores $tScore ms: " +
            "prompt ${prompt.size} tokens in one batch, then ${ps.size - 1} one-token decode steps at context ${prompt.size + 1}..${prompt.size + ps.size - 1}; ${ref.size} CPU words" +
            "${if (forced) ", forced mismatch" else ""}): max gap %.3f, %d of %d not the NPU's clear top choice, margin %.2f; per position id:rank:ties:gap %s%s; key %s"
                .format(v.maxGap, v.offTop, v.positions, NpuPolicy.MARGIN,
                    ps.joinToString(" ") { "%d:%d:%d:%.3f".format(it.cpuId, it.rank, it.ties, (it.topLogits.firstOrNull() ?: Float.NaN) - it.logit) },
                    if (v.reason.isEmpty()) "" else "; ${v.reason}", d.keyText))
        if (v.pass) return Triple(hn, NativeEngine.DEVICE_NPU, npuCfg)
        if (hn != 0L) unloadModel(hn, d.key)
        return Triple(load(NativeEngine.DEVICE_CPU, cpuCfg), NativeEngine.DEVICE_CPU, cpuCfg)
    }

    /** For the status screen: the setting, this phone's tier, where the loaded model runs, the check. */
    fun neuralChipStatus(): String = buildString {
        append("Neural chip: ${settings.neuralChip.label}")
        if (archDone.count == 0L) {
            val t = NpuPolicy.tier(meminfoKb("MemTotal"), archValue, packagedSkels())
            append(" (auto here: ${t.mode}, ${t.why})")
        } else {
            append(" (neural chip query running)")
        }
        if ((loading || synchronized(lock) { handle != 0L }) && deviceWhy.isNotEmpty()) append("\nloaded model: $deviceWhy")
        if (checkLine.isNotEmpty()) append("\n$checkLine")
    }

    /** Frees [h]; an NPU model ([key] not empty) under a crash marker, as closing its DSP session is DSP work. Without a
     *  saved marker it is freed anyway (there is nothing safer to do with it). */
    private fun unloadModel(h: Long, key: String) {
        if (key.isEmpty()) return NativeEngine.nativeUnload(h)
        try {
            guard.around(key, NpuPhase.UNLOAD) { crashTest(NpuPhase.UNLOAD); NativeEngine.nativeUnload(h) }
        } catch (e: NoCrashProtection) {
            Log.w(TAG, "${e.message}; unloading anyway")
            NativeEngine.nativeUnload(h)
        }
    }

    /** debug hook: aborts the process here if [debugCrashIn] is [p] (the caller has saved its crash marker) */
    private fun crashTest(p: NpuPhase) {
        if (debugCrashIn != p) return
        Log.w(TAG, "NPU crash test: aborting the process during ${p.label}")
        Process.sendSignal(Process.myPid(), 6) // SIGABRT, as abort() after a DSP fault
        Thread.sleep(10_000) // the signal lands a moment later: stay inside the step until it does (a quick unload would end first)
    }

    private fun unloadNow(why: String) {
        val h = synchronized(lock) { handle.also { handle = 0L } }
        if (h == 0L) return
        val key = loadedKey
        loadedKey = ""
        val t0 = SystemClock.elapsedRealtime()
        unloadModel(h, key)
        modelName = null; modelPath = null; modelId = null
        Log.i(TAG, "model unloaded ($why) in ${SystemClock.elapsedRealtime() - t0} ms, rss=${procStatusKb("VmRSS")} kB memavail=${memAvailableKb()} kB")
    }

    private fun runJob(job: Job) {
        val req = job.req
        val picked = SystemClock.elapsedRealtime()
        try {
            val loadMs = if (job.cancelled) 0 else loadNow(job.model)
            var h = synchronized(lock) {
                if (job.cancelled) 0L else handle.also { NativeEngine.nativeSetCancel(it, false) }
            }
            if (h == 0L) {
                if (failOnMemory(job)) return
                safe { job.cb.onDone(job.id, GenStats().apply { stopReason = "cancelled"; queueWaitMs = picked - job.submittedAt; this.loadMs = loadMs; model = job.model.name; rssKb = procStatusKb("VmRSS") }) }
                Log.i(TAG, "job ${job.id} cancelled before start")
                return
            }
            val started = SystemClock.elapsedRealtime()
            Log.i(TAG, "job ${job.id} start (waited ${picked - job.submittedAt} ms, load $loadMs ms, model ${job.model.name})")
            safe { job.cb.onStart(job.id) }
            val msgs = req.messages
            val npuKey = loadedKey
            fun generate() = NativeEngine.nativeGenerate(
                h,
                req.rawPrompt?.toByteArray(),
                msgs?.map { it.role }?.toTypedArray(),
                msgs?.map { it.content.toByteArray() }?.toTypedArray(),
                req.maxTokens, req.temperature, req.seed,
                req.stop?.map { it.toByteArray() }?.toTypedArray(),
                req.grammar?.toByteArray(), req.jsonSchema?.toByteArray(), req.cachePrompt, req.thinking,
                object : NativeEngine.TokenSink {
                    override fun onToken(utf8: ByteArray) = safe { job.cb.onToken(job.id, String(utf8)) }
                    override fun onThought(utf8: ByteArray) = safe { job.cb.onThought(job.id, String(utf8)) }
                },
            )
            // on the NPU a DSP fault aborts the process: the crash marker tells the next start (a memory kill does not count)
            val out = if (npuKey.isEmpty()) generate() else try {
                guard.around(npuKey, NpuPhase.REPLY) { crashTest(NpuPhase.REPLY); generate() }
            } catch (e: NoCrashProtection) {
                // no NPU without crash protection: this reply and the rest of this process go to the CPU
                Log.e(TAG, "job ${job.id}: ${e.message}; reloading on the CPU (until the next Load, a settings change or a restart)")
                npuSessionCpu[npuKey] = "NPU reply had no crash protection: ${e.message}"
                if (job.cancelled) throw IllegalStateException("cancelled")
                loadNow(job.model)
                h = synchronized(lock) { handle.also { NativeEngine.nativeSetCancel(it, job.cancelled) } }
                // a changed key (model file replaced) may have checked and loaded on the NPU again: still no protection
                check(h != 0L && loadedKey.isEmpty()) { "no CPU model after the NPU fallback" }
                generate()
            }
            val stats = GenStats().apply {
                promptTokens = out[0].toInt()
                promptTokensEvaluated = out[1].toInt()
                promptTps = if (out[2] > 0) out[1] * 1000.0 / out[2] else 0.0
                decodeTps = if (out[4] > 0) out[3] * 1000.0 / out[4] else 0.0
                generatedTokens = out[5].toInt()
                stopReason = arrayOf("end", "length", "stop", "cancelled")[out[6].toInt()]
                poolHitRate = if (out[7] + out[8] > 0) out[7] / (out[7] + out[8]) else -1.0
                thoughtTokens = out[9].toInt()
                promptTokensCut = out[19].toInt()
                queueWaitMs = picked - job.submittedAt
                this.loadMs = loadMs
                runMs = SystemClock.elapsedRealtime() - started
                model = job.model.name
                rssKb = procStatusKb("VmRSS")
            }
            if (stats.decodeTps > 0) lastDecodeTps = stats.decodeTps
            if (job.model.moeFlash) {
                lastRoute = routeText(out, NativeEngine.nativeLastWhy(h), stats.promptTokensEvaluated)
                Log.i(TAG, "job ${job.id} prompt: $lastRoute")
            }
            if (stats.promptTps > 0) lastPromptTps = stats.promptTps
            NativeEngine.nativeEngineStats(h).let { if (it[2] + it[3] > 0) hitRate = it[2] / (it[2] + it[3]) }
            Log.i(TAG, "job ${job.id} done: model=${stats.model} reason=${stats.stopReason} prompt=${stats.promptTokensEvaluated}/${stats.promptTokens} tok (cut ${stats.promptTokensCut} in place) " +
                "%.2f t/s, decode=${stats.generatedTokens} tok (${stats.thoughtTokens} thought) %.2f t/s, hit=%.3f, rss=${stats.rssKb} kB (anon ${procStatusKb("RssAnon")}, file ${procStatusKb("RssFile")}, peak ${procStatusKb("VmHWM")}), memavail=${memAvailableKb()} kB, batt=%.1f C"
                    .format(stats.promptTps, stats.decodeTps, stats.poolHitRate, batteryTempC()))
            if (failOnMemory(job)) return
            safe { job.cb.onDone(job.id, stats) }
        } catch (t: Throwable) {
            Log.e(TAG, "job ${job.id} failed", t)
            if (!failOnMemory(job)) safe { job.cb.onError(job.id, t.message ?: t.toString()) }
        } finally {
            val waiting: List<Job>
            synchronized(lock) {
                current = null
                lastActive = SystemClock.elapsedRealtime()
                waiting = queue.toList()
            }
            job.death?.let { d -> runCatching { job.cb.asBinder().unlinkToDeath(d, 0) } }
            waiting.forEachIndexed { i, j -> safe { j.cb.onQueued(j.id, i) } }
        }
    }

    /** out: nativeGenerate's result (moeflash-core.h, values 10-17) */
    private fun routeText(out: DoubleArray, why: String, nEval: Int): String =
        if (out[10] > 0) {
            "gpu, ubatch ${out[12].toInt()}, ${out[11].toInt()} of $nEval rows on the GPU, heat stop ${if (out[13] > 0) "yes" else "no"} " +
                "(GPU zone %.1f C at start, max %.1f C)".format(out[16], out[15])
        } else {
            "cpu ($why${if (out[14] > 0) ", GPU path failed" else ""}), threshold ${out[17].toInt()} tokens, GPU zone %.1f C".format(out[16])
        }

    /** For the status screen: setting, state of the loaded model, last prompt. */
    fun gpuStatus(): String = buildString {
        append("GPU prompt reading: ${if (settings.gpuPrompt) "Auto" else "Off"}")
        if (synchronized(lock) { handle != 0L } && gpuInfo.isNotEmpty()) append(" (loaded model: $gpuInfo)")
        if (lastRoute.isNotEmpty()) append("\nlast prompt: $lastRoute")
    }

    /** ComponentCallbacks2.onTrimMemory: frees the GPU-side model of the session (now, or when a prompt read in
     *  progress returns). Under [lock], so the handle cannot be unloaded meanwhile; the call does not wait for a prompt. */
    fun onTrimMemory(level: Int) = synchronized(lock) {
        if (handle != 0L && loadedFlash) {
            NativeEngine.nativeReleaseGpu(handle)
            Log.i(TAG, "onTrimMemory($level): GPU model released (after the running prompt, if one runs)")
        }
    }

    // ---- memory guard ----

    /** Worker thread: if the guard stopped this job, unload the model and end the job with onError. */
    private fun failOnMemory(job: Job): Boolean {
        val msg = job.memAbort ?: return false
        unloadNow("memory guard")
        Log.e(TAG, "job ${job.id} failed: $msg")
        safe { job.cb.onError(job.id, msg) }
        return true
    }

    private fun memoryGuardLoop() {
        var low = 0
        while (true) {
            Thread.sleep(MEM_GUARD_INTERVAL_MS)
            val active = synchronized(lock) { handle != 0L || current != null } || loading
            if (!active) { low = 0; continue }
            val floor = debugMemFloorKb.takeIf { it > 0 } ?: MEM_GUARD_FLOOR_KB
            val samples = debugMemSamples.takeIf { it > 0 } ?: MEM_GUARD_SAMPLES
            val avail = memAvailableKb()
            low = if (avail in 1 until floor) low + 1 else 0
            if (low < samples) continue
            low = 0
            guardTrips++
            val msg = "memory guard: MemAvailable stayed under ${floor / 1000} MB for $samples samples (${avail / 1000} MB now); job stopped and model unloaded"
            lastError = msg
            Log.e(TAG, msg)
            synchronized(lock) {
                current?.let { it.memAbort = msg; cancelJob(it) }
                if (loading) { loadAborted = true; NativeEngine.nativeAbortLoad() }
                // also covers a model that is loaded but idle; a no-op after failOnMemory
                controls.addFirst { unloadNow("memory guard") }
                lock.notifyAll()
            }
            changed()
        }
    }

    // ---- helpers ----

    private fun changed() = listeners.forEach { runCatching { it() } }

    private inline fun safe(block: () -> Unit) {
        try { block() } catch (t: Throwable) { Log.w(TAG, "callback failed: $t") }
    }

    fun procStatusKb(key: String): Long = runCatching {
        File("/proc/self/status").useLines { lines ->
            lines.firstOrNull { it.startsWith("$key:") }?.split(Regex("\\s+"))?.get(1)?.toLong() ?: 0L
        }
    }.getOrDefault(0L)

    fun memAvailableKb(): Long = meminfoKb("MemAvailable")

    fun meminfoKb(key: String): Long = runCatching {
        File("/proc/meminfo").useLines { lines ->
            lines.firstOrNull { it.startsWith("$key:") }?.split(Regex("\\s+"))?.get(1)?.toLong() ?: 0L
        }
    }.getOrDefault(0L)

    fun batteryTempC(): Float {
        val i = app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f
    }
}
