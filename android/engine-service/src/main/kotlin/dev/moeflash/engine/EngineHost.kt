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
    /** the job is stopped and the model unloaded when MemAvailable stays below this */
    private const val MEM_FLOOR_KB = 1_500_000L

    private class Job(val id: Long, val req: Request, val cb: IResultCallback, val uid: Int) {
        val submittedAt = SystemClock.elapsedRealtime()
        @Volatile var cancelled = false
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
    @Volatile private var lastError: String? = null
    @Volatile private var lastDecodeTps = 0.0
    @Volatile private var lastPromptTps = 0.0
    @Volatile private var hitRate = -1.0
    @Volatile private var loadedPool = 0
    @Volatile private var loadedK = 0
    @Volatile private var loadedThreads = 0

    private lateinit var app: Context
    lateinit var settings: Settings
        private set
    val listeners = CopyOnWriteArrayList<() -> Unit>()

    @Synchronized
    fun init(context: Context) {
        if (::app.isInitialized) return
        app = context.applicationContext
        settings = Settings(app)
        thread(name = "moe-engine-worker", isDaemon = true) { workerLoop() }
        thread(name = "moe-engine-watchdog", isDaemon = true) { watchdogLoop() }
    }

    // ---- binder / UI side ----

    fun submit(req: Request, cb: IResultCallback, uid: Int): Long {
        require((req.rawPrompt != null) != (req.messages != null)) { "set exactly one of rawPrompt and messages" }
        val job = Job(nextId.getAndIncrement(), req, cb, uid)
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
        Log.i(TAG, "job ${job.id} queued at position $position (uid $uid)")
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

    fun requestLoad() = control { loadNow() }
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
        s.lastDecodeTps = lastDecodeTps
        s.lastPromptTps = lastPromptTps
        s.poolHitRate = hitRate
        s.rssKb = procStatusKb("VmRSS")
        s.peakRssKb = procStatusKb("VmHWM")
        s.memAvailableKb = memAvailableKb()
        s.poolMib = if (s.loaded) loadedPool else settings.poolMib
        s.expertsPerToken = if (s.loaded) loadedK else settings.expertsPerToken
        s.threads = if (s.loaded) loadedThreads else settings.threads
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

    private fun loadNow() {
        if (handle != 0L) return
        val s = settings
        val file = s.resolveModel()
        if (file == null) {
            val msg = "model file not found; looked in " + (if (s.modelPath.isNotEmpty()) s.modelPath else s.candidates().joinToString())
            lastError = msg
            throw IllegalStateException(msg)
        }
        loading = true
        changed()
        val t0 = SystemClock.elapsedRealtime()
        try {
            val h = NativeEngine.nativeLoad(file.path, s.poolMib, s.expertsPerToken, s.threads, s.contextTokens)
            modelName = NativeEngine.nativeModelDesc(h)
            modelPath = file.path
            loadedPool = s.poolMib; loadedK = s.expertsPerToken; loadedThreads = s.threads
            lastError = null
            hitRate = -1.0
            synchronized(lock) { handle = h; lastActive = SystemClock.elapsedRealtime() }
            Log.i(TAG, "model loaded in ${SystemClock.elapsedRealtime() - t0} ms: ${file.path} pool=${s.poolMib} k=${s.expertsPerToken} threads=${s.threads} rss=${procStatusKb("VmRSS")} kB")
        } catch (t: Throwable) {
            lastError = t.message
            throw t
        } finally {
            loading = false
        }
    }

    private fun unloadNow(why: String) {
        val h = synchronized(lock) { handle.also { handle = 0L } }
        if (h == 0L) return
        NativeEngine.nativeUnload(h)
        modelName = null
        Log.i(TAG, "model unloaded ($why), rss=${procStatusKb("VmRSS")} kB")
    }

    private fun runJob(job: Job) {
        val req = job.req
        val started = SystemClock.elapsedRealtime()
        try {
            if (!job.cancelled) loadNow()
            val h = synchronized(lock) {
                if (job.cancelled) 0L else handle.also { NativeEngine.nativeSetCancel(it, false) }
            }
            if (h == 0L) {
                safe { job.cb.onDone(job.id, GenStats().apply { stopReason = "cancelled"; queueWaitMs = started - job.submittedAt; rssKb = procStatusKb("VmRSS") }) }
                Log.i(TAG, "job ${job.id} cancelled before start")
                return
            }
            Log.i(TAG, "job ${job.id} start (waited ${started - job.submittedAt} ms)")
            safe { job.cb.onStart(job.id) }
            val msgs = req.messages
            val out = NativeEngine.nativeGenerate(
                h,
                req.rawPrompt?.toByteArray(),
                msgs?.map { it.role }?.toTypedArray(),
                msgs?.map { it.content.toByteArray() }?.toTypedArray(),
                req.maxTokens, req.temperature, req.seed,
                req.stop?.map { it.toByteArray() }?.toTypedArray(),
                req.grammar?.toByteArray(), req.jsonSchema?.toByteArray(), req.cachePrompt,
            ) { bytes -> safe { job.cb.onToken(job.id, String(bytes)) } }
            val stats = GenStats().apply {
                promptTokens = out[0].toInt()
                promptTokensEvaluated = out[1].toInt()
                promptTps = if (out[2] > 0) out[1] * 1000.0 / out[2] else 0.0
                decodeTps = if (out[4] > 0) out[3] * 1000.0 / out[4] else 0.0
                generatedTokens = out[5].toInt()
                stopReason = arrayOf("end", "length", "stop", "cancelled")[out[6].toInt()]
                poolHitRate = if (out[7] + out[8] > 0) out[7] / (out[7] + out[8]) else -1.0
                queueWaitMs = started - job.submittedAt
                runMs = SystemClock.elapsedRealtime() - started
                rssKb = procStatusKb("VmRSS")
            }
            if (stats.decodeTps > 0) lastDecodeTps = stats.decodeTps
            if (stats.promptTps > 0) lastPromptTps = stats.promptTps
            NativeEngine.nativeEngineStats(h).let { if (it[2] + it[3] > 0) hitRate = it[2] / (it[2] + it[3]) }
            Log.i(TAG, "job ${job.id} done: reason=${stats.stopReason} prompt=${stats.promptTokensEvaluated}/${stats.promptTokens} tok " +
                "%.2f t/s, decode=${stats.generatedTokens} tok %.2f t/s, hit=%.3f, rss=${stats.rssKb} kB (anon ${procStatusKb("RssAnon")}, file ${procStatusKb("RssFile")}, peak ${procStatusKb("VmHWM")}), memavail=${memAvailableKb()} kB, batt=%.1f C"
                    .format(stats.promptTps, stats.decodeTps, stats.poolHitRate, batteryTempC()))
            safe { job.cb.onDone(job.id, stats) }
        } catch (t: Throwable) {
            Log.e(TAG, "job ${job.id} failed", t)
            safe { job.cb.onError(job.id, t.message ?: t.toString()) }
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

    // ---- memory watchdog ----

    private fun watchdogLoop() {
        var low = 0
        while (true) {
            Thread.sleep(2000)
            val busy = synchronized(lock) { handle != 0L } || loading
            if (!busy) { low = 0; continue }
            val avail = memAvailableKb()
            low = if (avail in 1 until MEM_FLOOR_KB) low + 1 else 0
            if (low >= 3) {
                low = 0
                lastError = "stopped: MemAvailable stayed below ${MEM_FLOOR_KB / 1000} MB ($avail kB)"
                Log.e(TAG, lastError!!)
                synchronized(lock) {
                    current?.let { cancelJob(it) }
                    controls.addFirst { unloadNow("low memory") }
                    lock.notifyAll()
                }
            }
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
