package dev.moeflash.engine

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.IBinder
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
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
    /** a dense model is refused if its resident part (the file minus its per-layer token embeddings, which are read
     *  one row per token and stay on flash) would leave less than this much MemAvailable: the memory guard's floor */
    const val DENSE_HEADROOM_KB = 1_000_000L
    /** pools up to this size mean a low-memory phone (the 8 GB profile): Q2_K head screen (native side) and dense
     *  models without weight repacking */
    const val SMALL_POOL_MIB = 1536

    /** test overrides of the guard (debuggable builds, set from MainActivity's adb hook); 0 = use the constants */
    @Volatile var debugMemFloorKb = 0L
    @Volatile var debugMemSamples = 0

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
    /** GPU prompt reading of the loaded model (setting, expert file, session's answer) */
    @Volatile private var gpuInfo = ""
    /** how the last prompt was read: route, ubatch, GPU rows, heat stop */
    @Volatile private var lastRoute = ""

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
        thread(name = "moe-engine-worker", isDaemon = true) { workerLoop() }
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

    fun requestLoad() = control { loadNow(resolveModel(null)) }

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
        if (handle != 0L && modelPath == m.file.path) return 0
        val t0 = SystemClock.elapsedRealtime()
        if (handle != 0L) unloadNow("switching to ${m.name}")
        val s = settings
        loading = true
        modelId = m.name
        changed()
        try {
            // 8 GB profile (small pool): dense weights are not repacked, they stay file-backed and need no headroom
            // beyond their own pages (the memory guard still watches MemAvailable while they are in use)
            val denseNoRepack = !m.moeFlash && s.poolMib <= SMALL_POOL_MIB
            android.system.Os.setenv("MOEFLASH_DENSE_NO_REPACK", if (denseNoRepack) "1" else "0", true)
            if (!m.moeFlash) {
                val sparseKb = (runCatching { NativeEngine.nativeModelInfo(m.file.path) }.getOrNull()?.getOrNull(2) ?: 0) * 1024L
                val residentKb = m.file.length() / 1024 - sparseKb
                if (residentKb + (if (denseNoRepack) 0L else DENSE_HEADROOM_KB) > memAvailableKb()) {
                    throw IllegalStateException("dense model ${m.name} (${residentKb / 1000} MB resident) does not fit: MemAvailable ${memAvailableKb() / 1000} MB")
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
            val h = NativeEngine.nativeLoad(m.file.path, pool, s.expertsPerToken, s.threads, s.contextTokens,
                if (stageOk) NativeEngine.GPU_AUTO else NativeEngine.GPU_OFF, if (stageOk) stage!!.path else "", s.chatState8bit)
            gpuInfo = when {
                !m.moeFlash -> "dense model, CPU"
                !s.gpuPrompt -> "Off"
                !stageOk -> "Auto, no expert file (${stage?.name}): CPU"
                else -> "Auto, " + NativeEngine.nativeGpuStatus(h)
            }
            lastRoute = ""
            if (m.moeFlash) Log.i(TAG, "GPU prompt reading: $gpuInfo; ${NativeEngine.nativeOpenclStatus()}")
            modelName = NativeEngine.nativeModelDesc(h)
            modelPath = m.file.path
            loadedFlash = m.moeFlash
            loadedPool = pool; loadedK = s.expertsPerToken; loadedThreads = s.threads
            loadedCtx = NativeEngine.nativeContextTokens(h); loadedKvQ8 = s.chatState8bit
            lastError = null
            hitRate = -1.0
            synchronized(lock) { handle = h; lastActive = SystemClock.elapsedRealtime() }
            val ms = SystemClock.elapsedRealtime() - t0
            Log.i(TAG, "model loaded in $ms ms (including any unload): ${m.file.path} ${if (m.moeFlash) "moe-flash pool=$pool k=${s.expertsPerToken}" else "dense"} threads=${s.threads} rss=${procStatusKb("VmRSS")} kB memavail=${memAvailableKb()} kB")
            return ms
        } catch (t: Throwable) {
            lastError = t.message
            modelId = null
            throw t
        } finally {
            loading = false
        }
    }

    private fun unloadNow(why: String) {
        val h = synchronized(lock) { handle.also { handle = 0L } }
        if (h == 0L) return
        val t0 = SystemClock.elapsedRealtime()
        NativeEngine.nativeUnload(h)
        modelName = null; modelPath = null; modelId = null
        Log.i(TAG, "model unloaded ($why) in ${SystemClock.elapsedRealtime() - t0} ms, rss=${procStatusKb("VmRSS")} kB memavail=${memAvailableKb()} kB")
    }

    private fun runJob(job: Job) {
        val req = job.req
        val picked = SystemClock.elapsedRealtime()
        try {
            val loadMs = if (job.cancelled) 0 else loadNow(job.model)
            val h = synchronized(lock) {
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
            val out = NativeEngine.nativeGenerate(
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
                if (loading) NativeEngine.nativeAbortLoad()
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

    fun memAvailableKb(): Long = runCatching {
        File("/proc/meminfo").useLines { lines ->
            lines.firstOrNull { it.startsWith("MemAvailable:") }?.split(Regex("\\s+"))?.get(1)?.toLong() ?: 0L
        }
    }.getOrDefault(0L)

    fun batteryTempC(): Float {
        val i = app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        return (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f
    }
}
