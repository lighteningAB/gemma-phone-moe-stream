package dev.moeflash.demo.batch

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.util.Log
import dev.moeflash.client.EngineException
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.GenUpdate
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.complete
import dev.moeflash.demokit.engineFor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

const val TAG = "MoeDemo"

enum class ItemStatus { PENDING, RUNNING, DONE, FAILED, SKIPPED }

data class Item(
    val id: Int,
    val text: String,
    /** index into [SAMPLE_PILE], -1 for imported notes */
    val sample: Int = -1,
    val status: ItemStatus = ItemStatus.PENDING,
    val result: JSONObject? = null,
    val error: String? = null,
    val attempts: Int = 0,
    /** submit to answer, including the wait in the shared queue */
    val ms: Long = 0,
    val promptTokens: Int = 0,
    val genTokens: Int = 0,
    val tps: Double = 0.0,
    val finishedAt: Long = 0,
)

data class Run(
    val job: JobType,
    val source: String,
    val createdAt: Long,
    val fake: Boolean,
    val items: List<Item>,
    val model: String? = null,
) {
    val done get() = items.count { it.status == ItemStatus.DONE }
    val failed get() = items.count { it.status == ItemStatus.FAILED }
    val left get() = items.count { it.status == ItemStatus.PENDING || it.status == ItemStatus.RUNNING }
    val tokens get() = items.sumOf { it.promptTokens + it.genTokens }

    /** average time per note over the last few finished ones; 0 until one has finished */
    val msPerItem: Long
        get() {
            val recent = items.filter { it.status == ItemStatus.DONE && it.ms > 0 }.sortedBy { it.finishedAt }.takeLast(8)
            return if (recent.isEmpty()) 0 else recent.sumOf { it.ms } / recent.size
        }
    val itemsPerHour get() = msPerItem.let { if (it > 0) 3_600_000.0 / it else 0.0 }
    val etaMs get() = msPerItem * left
}

enum class Control { IDLE, RUNNING, PAUSED, CANCELLED, DONE }

/** Why the runner is holding back instead of submitting the next note. */
sealed interface Wait {
    data object Charger : Wait
    data object Cooling : Wait
    data class Engine(val message: String, val untilMs: Long) : Wait
}

enum class LivePhase { QUEUED, LOADING, READING, WRITING }

data class Live(val phase: LivePhase, val position: Int = 0, val text: String = "", val tps: Double = 0.0)

data class BatchState(
    val run: Run? = null,
    val control: Control = Control.IDLE,
    val wait: Wait? = null,
    val live: Map<Int, Live> = emptyMap(),
    val onlyCharging: Boolean = false,
    val fake: Boolean = false,
    val lastStats: Stats? = null,
)

/**
 * Process-wide owner of the batch: the state the screen and the notification show, the file it is
 * saved to after every note, and the loop that feeds the engine. The loop runs while [BatchService]
 * is in the foreground; the activity only reads [state] and calls the controls.
 *
 * All state changes happen on the main thread.
 */
object BatchHub {
    /** Jobs this app keeps in the shared engine queue at once: one running, one waiting. */
    const val AHEAD = 2
    private const val MAX_ATTEMPTS = 3
    private const val FAKE_HEAD_START = 12

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val _state = MutableStateFlow(BatchState())
    val state: StateFlow<BatchState> = _state
    private var loop: Job? = null
    private var engine: Engine? = null
    private lateinit var app: Context
    private val saveLock = Mutex()
    private var loaded = false

    val loopActive get() = loop?.isActive == true

    /** Loads the saved run once per process and selects the fake or real engine. */
    fun init(context: Context, fake: Boolean) {
        app = context.applicationContext
        if (!loaded) {
            loaded = true
            val prefs = app.getSharedPreferences("batch", Context.MODE_PRIVATE)
            val run = runCatching { load() }.onFailure { Log.w(TAG, "[batch] saved run unreadable: ${it.message}") }.getOrNull()
            val fixed = run?.copy(items = run.items.map { if (it.status == ItemStatus.RUNNING) it.copy(status = ItemStatus.PENDING) else it })
            _state.value = BatchState(
                run = fixed,
                control = when {
                    fixed == null -> Control.IDLE
                    fixed.left > 0 -> Control.PAUSED
                    else -> Control.DONE
                },
                onlyCharging = prefs.getBoolean("only_charging", false),
            )
        }
        wantFake = fake
        ensureEngine()
    }

    private var wantFake = false

    /** The engine of a running batch stays; otherwise follow how the activity was last launched. */
    private fun ensureEngine() {
        if (!loopActive && (engine == null || engine?.isFake != wantFake)) {
            engine?.close()
            engine = engineFor(app, wantFake)
            _state.update { it.copy(fake = wantFake) }
        }
    }

    fun engine(): Engine = engine!!

    fun setOnlyCharging(on: Boolean) {
        app.getSharedPreferences("batch", Context.MODE_PRIVATE).edit().putBoolean("only_charging", on).apply()
        _state.update { it.copy(onlyCharging = on) }
    }

    /** Replaces the current run with a new one over [notes] and starts it. */
    fun startNew(context: Context, job: JobType, notes: List<String>, source: String, samples: Boolean) {
        cancelLoop()
        ensureEngine()
        val fake = _state.value.fake
        val now = System.currentTimeMillis()
        var items = notes.mapIndexed { i, t -> Item(id = i, text = t, sample = if (samples) i else -1) }
        if (fake && samples) {
            // Fake mode starts part-way through the night so the first screenshot already has results;
            // the rest stream live at the 26B's speed.
            items = items.mapIndexed { i, it ->
                if (i >= FAKE_HEAD_START) it else {
                    val r = job.validate(job.request(it.text, SAMPLE_PILE[i], 0).fakeResponse!!)
                    val gen = r.toString().length / 4
                    val ms = 9_000L + it.text.length * 35L + gen * 140L
                    it.copy(status = ItemStatus.DONE, result = r, ms = ms, promptTokens = 70 + it.text.length / 4,
                        genTokens = gen, tps = 6.6 + (i % 5) * 0.3, finishedAt = now - (FAKE_HEAD_START - i) * ms)
                }
            }
        }
        val run = Run(job, source, now, fake, items)
        _state.update { it.copy(run = run, control = Control.PAUSED, wait = null, live = emptyMap(), lastStats = null) }
        save()
        resume(context)
    }

    fun resume(context: Context) {
        val run = _state.value.run ?: return
        if (run.left == 0) return
        ensureEngine()
        _state.update { it.copy(control = Control.RUNNING) }
        BatchService.start(context, _state.value.fake)
    }

    /** Stops after cancelling the jobs in flight; they go back to the pile and run again on resume. */
    fun pause() {
        cancelLoop()
        _state.update { it.copy(control = if (it.run?.left == 0) Control.DONE else Control.PAUSED, wait = null) }
        save()
    }

    /** Ends the run: what is not done is marked skipped; results stay browsable and exportable. */
    fun cancel() {
        cancelLoop()
        _state.update { s ->
            s.copy(control = Control.CANCELLED, wait = null, run = s.run?.let { r ->
                r.copy(items = r.items.map { if (it.status == ItemStatus.PENDING || it.status == ItemStatus.RUNNING) it.copy(status = ItemStatus.SKIPPED) else it })
            })
        }
        save()
    }

    fun clear() {
        cancelLoop()
        _state.update { it.copy(run = null, control = Control.IDLE, wait = null, live = emptyMap(), lastStats = null) }
        runCatching { runFile().delete() }
    }

    /** Called by [BatchService] once it is in the foreground. */
    fun launchLoop(onEnd: () -> Unit) {
        if (loopActive) return
        val eng = engine ?: return
        val gen = ++loopGen
        loop = scope.launch {
            try {
                runLoop(eng, gen)
            } finally {
                // a loop replaced by a newer one (new batch, resume) leaves the state to it
                if (gen == loopGen) finishLoop()
                onEnd()
            }
        }
    }

    private var loopGen = 0

    private fun finishLoop() {
                _state.update { s ->
                    val r = s.run
                    s.copy(live = emptyMap(), wait = null, control = when {
                        s.control != Control.RUNNING -> s.control
                        r == null || r.left == 0 -> Control.DONE
                        else -> Control.PAUSED
                    })
                }
                save()
    }

    private fun cancelLoop() {
        loopGen++
        loop?.cancel()
        loop = null
        // jobs cancelled in flight go back to the pile
        _state.update { s ->
            s.copy(live = emptyMap(), run = s.run?.let { r ->
                r.copy(items = r.items.map { if (it.status == ItemStatus.RUNNING) it.copy(status = ItemStatus.PENDING) else it })
            })
        }
    }

    private suspend fun runLoop(eng: Engine, gen: Int) = coroutineScope {
        var inFlight = 0
        while (true) {
            if (!gatesOpen()) { delay(2_000); continue }
            val run = _state.value.run ?: break
            if (inFlight >= AHEAD) { delay(200); continue }
            val next = run.items.firstOrNull { it.status == ItemStatus.PENDING }
            if (next == null) {
                if (inFlight == 0) break
                delay(200); continue
            }
            updateItem(next.id) { it.copy(status = ItemStatus.RUNNING) }
            setLive(next.id, Live(LivePhase.QUEUED))
            inFlight++
            launch {
                try { process(eng, next, gen) } finally { inFlight-- }
            }
            delay(150) // let the first job reach the queue before the second
        }
    }

    /** Charger, thermal and engine-backoff checks; sets [BatchState.wait] while closed. */
    private fun gatesOpen(): Boolean {
        val s = _state.value
        val wait: Wait? = when {
            s.wait is Wait.Engine && System.currentTimeMillis() < s.wait.untilMs -> s.wait
            s.onlyCharging && !isCharging(app) -> Wait.Charger
            thermalStatus(app) >= PowerManager.THERMAL_STATUS_SEVERE -> Wait.Cooling
            else -> null
        }
        if (wait != s.wait) _state.update { it.copy(wait = wait) }
        return wait == null
    }

    private suspend fun process(eng: Engine, item: Item, gen: Int) {
        // a worker of a cancelled loop must not touch the state of the run that replaced it
        fun mine() = gen == loopGen
        val run = _state.value.run ?: return
        val sample = SAMPLE_PILE.getOrNull(item.sample)
        val req = run.job.request(item.text, sample, item.attempts)
        val t0 = System.currentTimeMillis()
        var stats: Stats? = null
        val sb = StringBuilder()
        var firstToken = 0L
        var pieces = 0
        try {
            eng.complete(req) { u ->
                when (u) {
                    is GenUpdate.Queued -> if (mine()) setLive(item.id, Live(LivePhase.QUEUED, u.position))
                    is GenUpdate.Loading -> if (mine()) setLive(item.id, Live(LivePhase.LOADING))
                    GenUpdate.Started -> if (mine()) setLive(item.id, Live(LivePhase.READING))
                    is GenUpdate.Token -> {
                        sb.append(u.text)
                        val now = System.nanoTime()
                        if (pieces++ == 0) firstToken = now
                        val tps = if (pieces > 1) (pieces - 1) * 1e9 / (now - firstToken) else 0.0
                        if (mine()) setLive(item.id, Live(LivePhase.WRITING, text = sb.toString(), tps = tps))
                    }
                    is GenUpdate.Done -> stats = u.stats
                    is GenUpdate.Thought -> {}
                }
            }
            val st = stats
            if (st?.stopReason == "cancelled") {
                // cancelled by the service (or its UI): back to the pile
                if (mine()) updateItem(item.id) { it.copy(status = ItemStatus.PENDING) }
                return
            }
            val result = try {
                run.job.validate(sb.toString())
            } catch (e: Exception) {
                val why = if (st?.stopReason == "length") "answer cut at the token limit" else "unusable answer (${e.message?.take(60)})"
                throw BadAnswer(why)
            }
            if (mine()) updateItem(item.id) {
                it.copy(status = ItemStatus.DONE, result = result, error = null, ms = System.currentTimeMillis() - t0,
                    promptTokens = st?.promptTokens ?: 0, genTokens = st?.generatedTokens ?: 0, tps = st?.decodeTps ?: 0.0,
                    finishedAt = System.currentTimeMillis())
            }
            if (mine()) _state.update { s -> s.copy(lastStats = st, run = s.run?.copy(model = st?.model ?: s.run.model)) }
            Log.i(TAG, "[batch] item=${item.id} ok ms=${System.currentTimeMillis() - t0} gen=${st?.generatedTokens} tps=${st?.decodeTps}")
        } catch (e: CancellationException) {
            if (mine()) updateItem(item.id) { if (it.status == ItemStatus.RUNNING) it.copy(status = ItemStatus.PENDING) else it }
            throw e
        } catch (e: BadAnswer) {
            if (mine()) fail(item, e.message ?: "unusable answer", countsAgainstItem = true)
        } catch (e: EngineException) {
            val msg = e.message ?: "engine error"
            // errors of the engine as a whole do not use up the note's attempts: wait and try again
            val engineWide = msg.contains("engine service") || msg.contains("memory guard") || msg.contains("load")
            if (mine()) {
                fail(item, msg, countsAgainstItem = !engineWide)
                if (engineWide) backoff(msg)
            }
        } catch (e: Exception) {
            if (mine()) fail(item, e.message ?: e.toString(), countsAgainstItem = true)
        } finally {
            if (mine()) { clearLive(item.id); save() }
        }
    }

    private var backoffStep = 0

    private fun backoff(msg: String) {
        val s = (5L shl backoffStep.coerceAtMost(5)).coerceAtMost(120)
        backoffStep++
        _state.update { it.copy(wait = Wait.Engine(msg, System.currentTimeMillis() + s * 1000)) }
    }

    private fun fail(item: Item, msg: String, countsAgainstItem: Boolean) {
        Log.w(TAG, "[batch] item=${item.id} error: $msg")
        updateItem(item.id) {
            val attempts = if (countsAgainstItem) it.attempts + 1 else it.attempts
            it.copy(status = if (attempts >= MAX_ATTEMPTS) ItemStatus.FAILED else ItemStatus.PENDING, attempts = attempts, error = msg)
        }
        if (countsAgainstItem) backoffStep = 0
    }

    private fun updateItem(id: Int, f: (Item) -> Item) {
        _state.update { s -> s.copy(run = s.run?.copy(items = s.run.items.map { if (it.id == id) f(it) else it })) }
        if (_state.value.run?.items?.firstOrNull { it.id == id }?.status == ItemStatus.DONE) backoffStep = 0
    }

    private fun setLive(id: Int, live: Live) = _state.update { it.copy(live = it.live + (id to live)) }
    private fun clearLive(id: Int) = _state.update { it.copy(live = it.live - id) }

    // --- storage: one JSON file in app storage, rewritten after every note ---

    private fun runFile() = File(app.filesDir, "batch-run.json")

    private fun save() {
        val run = _state.value.run ?: return
        scope.launch(Dispatchers.IO) {
            saveLock.withLock {
                val tmp = File(app.filesDir, "batch-run.json.tmp")
                tmp.writeText(toJson(run).toString())
                tmp.renameTo(runFile())
            }
        }
    }

    private fun load(): Run? {
        val f = runFile()
        if (!f.exists()) return null
        val o = JSONObject(f.readText())
        val arr = o.getJSONArray("items")
        val items = (0 until arr.length()).map { i ->
            val j = arr.getJSONObject(i)
            Item(
                id = j.getInt("id"), text = j.getString("text"), sample = j.optInt("sample", -1),
                status = runCatching { ItemStatus.valueOf(j.getString("status")) }.getOrDefault(ItemStatus.PENDING),
                result = j.optJSONObject("result"), error = j.optString("error").ifEmpty { null },
                attempts = j.optInt("attempts"), ms = j.optLong("ms"), promptTokens = j.optInt("prompt_tokens"),
                genTokens = j.optInt("gen_tokens"), tps = j.optDouble("tps", 0.0), finishedAt = j.optLong("finished_at"),
            )
        }
        return Run(JobType.of(o.optString("job")), o.optString("source"), o.optLong("created"), o.optBoolean("fake"), items,
            o.optString("model").ifEmpty { null })
    }

    fun toJson(run: Run): JSONObject = JSONObject()
        .put("job", run.job.key).put("source", run.source).put("created", run.createdAt).put("fake", run.fake)
        .put("model", run.model ?: "")
        .put("items", JSONArray(run.items.map { it.toJson() }))

    private fun Item.toJson() = JSONObject()
        .put("id", id).put("text", text).put("sample", sample).put("status", status.name)
        .put("result", result ?: JSONObject.NULL).put("error", error ?: "").put("attempts", attempts)
        .put("ms", ms).put("prompt_tokens", promptTokens).put("gen_tokens", genTokens).put("tps", tps)
        .put("finished_at", finishedAt)

    /** Writes the export file and returns it (for the share sheet). */
    suspend fun exportFile(context: Context): File? {
        val run = _state.value.run ?: return null
        return withContext(Dispatchers.IO) {
            val dir = File(context.cacheDir, "exports").apply { mkdirs() }
            val out = JSONObject()
                .put("app", "Overnight batch").put("job", run.job.key).put("job_title", run.job.title)
                .put("model", run.model ?: if (run.fake) "fake engine" else "").put("source", run.source)
                .put("created", run.createdAt).put("done", run.done).put("failed", run.failed).put("total", run.items.size)
                .put("items", JSONArray(run.items.map { i ->
                    JSONObject().put("id", i.id + 1).put("text", i.text).put("status", i.status.name.lowercase())
                        .put("result", i.result ?: JSONObject.NULL).put("error", i.error ?: JSONObject.NULL)
                        .put("seconds", i.ms / 1000.0).put("tokens", i.promptTokens + i.genTokens)
                }))
            File(dir, "overnight-batch-${run.job.key}.json").apply { writeText(out.toString(2)) }
        }
    }
}

fun isCharging(context: Context): Boolean {
    val i: Intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return false
    return i.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
}

fun thermalStatus(context: Context): Int =
    (context.getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus

fun thermalLabel(status: Int): String = when (status) {
    PowerManager.THERMAL_STATUS_NONE -> "cool"
    PowerManager.THERMAL_STATUS_LIGHT -> "mild"
    PowerManager.THERMAL_STATUS_MODERATE -> "warm"
    PowerManager.THERMAL_STATUS_SEVERE -> "hot"
    else -> "too hot"
}
