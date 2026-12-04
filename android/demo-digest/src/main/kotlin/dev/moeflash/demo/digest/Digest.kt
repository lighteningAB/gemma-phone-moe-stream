package dev.moeflash.demo.digest

import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.client.EngineException
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.GenUpdate
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// ---------------------------------------------------------------------------------------------
// Prompt and schema. One request per batch of up to 8 notifications: ~170 tokens of instructions
// plus ~25 per notification, so ~370 tokens in (about 25 s at 15 tok/s) and typically 150-250 out.

const val BATCH_SIZE = 8

private const val SYSTEM_PROMPT =
    "You sort a person's phone notifications into a short digest. Tiers: \"now\" = needs them within the hour " +
        "(a person waiting for an answer, a money problem, something starting soon); \"today\" = should be dealt " +
        "with today; \"later\" = can wait (promotions, newsletters, routine updates, receipts). Merge notifications " +
        "from the same conversation, or of the same kind, into one item. Answer as JSON: {\"items\": [{\"ids\": " +
        "[notification numbers], \"tier\": \"now\" or \"today\" or \"later\", \"line\": one plain sentence of at most " +
        "14 words, \"reply\": a short reply they could send, or \"\"}]}. Write a reply only when a person asked them " +
        "something. Use every number exactly once. Order items from most to least urgent. Plain text, no emoji."

/** Shape only; the model never sees it, the prompt names the fields. Ranges are checked in [itemsFrom]. */
val DIGEST_SCHEMA = """
{"type":"object","properties":{"items":{"type":"array","minItems":1,"maxItems":8,"items":{"type":"object",
"properties":{"ids":{"type":"array","minItems":1,"maxItems":8,"items":{"type":"integer"}},
"tier":{"type":"string","enum":["now","today","later"]},
"line":{"type":"string","maxLength":140},
"reply":{"type":"string","maxLength":120}},
"required":["ids","tier","line","reply"],"additionalProperties":false}}},
"required":["items"],"additionalProperties":false}
""".trimIndent().replace("\n", "")

private fun hhmm(t: Long) = SimpleDateFormat("HH:mm", Locale.UK).format(Date(t))

fun userPrompt(batch: List<Notif>, now: Long): String = buildString {
    append("It is ").append(SimpleDateFormat("EEEE HH:mm", Locale.UK).format(Date(now))).append(". Notifications:\n")
    batch.forEachIndexed { i, n ->
        val day = if (now - n.time > 18 * 3600_000L) "yesterday " else ""
        append(i + 1).append(". ").append(day).append(hhmm(n.time)).append(' ').append(n.app)
        if (n.title.isNotBlank()) append(" · ").append(n.title.take(60))
        if (n.text.isNotBlank()) append(": ").append(n.text.take(140))
        append('\n')
    }
}.trimEnd()

fun requestFor(batch: List<Notif>, now: Long) = GenRequest(
    messages = listOf(system(SYSTEM_PROMPT), user(userPrompt(batch, now))),
    maxTokens = 60 + 40 * batch.size,            // 380 for a full batch; a typical answer uses 150-250
    temperature = 0f,
    jsonSchema = DIGEST_SCHEMA,
    cachePrompt = true,                          // the system prompt is shared by every batch
    fakeResponse = Samples.fakeResponse(batch),
)

/** rough prompt size, for the progress estimate while the prompt is read */
fun promptTokenEstimate(batch: List<Notif>, now: Long) = (SYSTEM_PROMPT.length + userPrompt(batch, now).length) / 4 + 12

/**
 * Batches of at most [size], keeping each conversation (same app and title) in one batch so the
 * model can merge it. Conversations are ordered by their newest message.
 */
fun batches(notifs: List<Notif>, size: Int = BATCH_SIZE): List<List<Notif>> {
    val threads = notifs.groupBy { it.thread }.values
        .map { t -> t.sortedBy { it.time } }
        .sortedByDescending { t -> t.maxOf { it.time } }
    // even out the batches (25 -> 7+7+7+4, not 8+8+8+1) while a conversation may still fill a whole batch
    val n = notifs.size
    val target = if (n == 0) size else (n + (n + size - 1) / size - 1) / ((n + size - 1) / size)
    val out = mutableListOf<MutableList<Notif>>()
    var cur = mutableListOf<Notif>()
    for (t in threads) {
        for (piece in t.chunked(size)) {
            if (cur.isNotEmpty() && cur.size + piece.size > target) { out += cur; cur = mutableListOf() }
            cur += piece
        }
    }
    if (cur.isNotEmpty()) out += cur
    return out
}

// ---------------------------------------------------------------------------------------------
// Reading the answer, while it streams and at the end. The grammar fixes the shape, not the
// content: ids may be out of range or repeated, lines may be empty. Everything is checked here.

private fun cleanLine(s: String): String =
    s.replace(Regex("\\s+"), " ").trim().trim('"', '*', '-', ' ').take(160)

private fun cleanReply(s: String): String {
    val r = s.replace(Regex("\\s+"), " ").trim().trim('"', ' ').take(160)
    return if (r.lowercase().trimEnd('.') in setOf("", "none", "n/a", "na", "no reply", "-", "null")) "" else r
}

fun itemsFrom(objects: List<JSONObject>, batch: List<Notif>, batchIndex: Int, final: Boolean): List<DigestItem> {
    val used = HashSet<Int>()
    val items = mutableListOf<DigestItem>()
    for (o in objects) {
        val arr = o.optJSONArray("ids") ?: continue
        val ids = (0 until arr.length()).mapNotNull { arr.optInt(it, -1).takeIf { id -> id in 1..batch.size } }
            .filter { used.add(it) }
        if (ids.isEmpty()) continue
        val sources = ids.map { batch[it - 1] }
        val tier = Tier.parse(o.optString("tier")) ?: Tier.LATER
        val line = cleanLine(o.optString("line")).ifEmpty { sources.first().let { "${it.app}: ${it.title}".trim(' ', ':') } }
        items += DigestItem(tier, line, cleanReply(o.optString("reply")), sources, batch = batchIndex)
    }
    if (final) {
        // the model skipped these: file them under "can wait" as they are, marked as not sorted
        batch.forEachIndexed { i, n ->
            if ((i + 1) !in used) {
                val line = listOf(n.title, n.text).filter { it.isNotBlank() }.joinToString(": ").take(100)
                items += DigestItem(Tier.LATER, line.ifEmpty { n.app }, "", listOf(n), unsorted = true, batch = batchIndex)
            }
        }
    }
    return items
}

/** The complete objects inside the "items" array so far, and the in-progress object's raw tail. */
fun scanItems(text: String): Pair<List<JSONObject>, String> {
    val start = text.indexOf('[').takeIf { it >= 0 } ?: return emptyList<JSONObject>() to ""
    val done = mutableListOf<JSONObject>()
    var i = start + 1
    while (i < text.length) {
        while (i < text.length && (text[i].isWhitespace() || text[i] == ',')) i++
        if (i >= text.length || text[i] != '{') break
        var depth = 0; var inStr = false; var esc = false; var end = -1
        var j = i
        while (j < text.length) {
            val c = text[j]
            if (inStr) { if (esc) esc = false else if (c == '\\') esc = true else if (c == '"') inStr = false }
            else if (c == '"') inStr = true
            else if (c == '{') depth++
            else if (c == '}') { depth--; if (depth == 0) { end = j; break } }
            j++
        }
        if (end < 0) return done to text.substring(i)
        runCatching { JSONObject(text.substring(i, end + 1)) }.getOrNull()?.let { done += it }
        i = end + 1
    }
    return done to ""
}

/** The value of [field] in an unfinished JSON object, unescaped as far as it goes; null if not started. */
fun partialField(tail: String, field: String): String? {
    val m = Regex("\"$field\"\\s*:\\s*\"").find(tail) ?: return null
    val sb = StringBuilder()
    var i = m.range.last + 1
    while (i < tail.length) {
        val c = tail[i]
        if (c == '"') break
        if (c == '\\') {
            if (i + 1 >= tail.length) break
            when (val e = tail[i + 1]) {
                'n' -> sb.append(' '); 't' -> sb.append(' ')
                'u' -> { if (i + 6 > tail.length) break; tail.substring(i + 2, i + 6).toIntOrNull(16)?.let { sb.append(it.toChar()) }; i += 4 }
                else -> sb.append(e)
            }
            i += 2
        } else { sb.append(c); i++ }
    }
    return sb.toString()
}

// ---------------------------------------------------------------------------------------------

enum class RunPhase {
    IDLE, QUEUED, LOADING, READING, WRITING, DONE, STOPPED, ERROR;
    val running get() = this == QUEUED || this == LOADING || this == READING || this == WRITING
}

enum class BatchState { PENDING, RUNNING, DONE, FAILED }

/**
 * Runs the batches one after another through the engine and keeps the merged digest. Items appear
 * as soon as the model closes each JSON object, so the digest fills in line by line.
 */
@Stable
class DigestRun(private val engine: Engine, private val scope: CoroutineScope) {
    var notifs by mutableStateOf<List<Notif>>(emptyList()); private set
    var batches by mutableStateOf<List<List<Notif>>>(emptyList()); private set
    val batchState = mutableStateListOf<BatchState>()
    /** finished batches, merged */
    val items = mutableStateListOf<DigestItem>()
    /** items of the running batch, closed so far */
    var liveItems by mutableStateOf<List<DigestItem>>(emptyList()); private set
    var tickerLine by mutableStateOf(""); private set
    var tickerReply by mutableStateOf(""); private set

    var phase by mutableStateOf(RunPhase.IDLE); private set
    var current by mutableIntStateOf(-1); private set
    var queuePosition by mutableIntStateOf(0); private set
    var pieces by mutableIntStateOf(0); private set
    var liveTps by mutableStateOf(0.0); private set
    /** System.nanoTime() when the model started reading the current prompt */
    var readingSince by mutableLongStateOf(0L); private set
    var error by mutableStateOf<String?>(null); private set
    val stats = mutableStateListOf<Stats>()
    var startedAt by mutableLongStateOf(0L); private set
    var finishedAt by mutableLongStateOf(0L); private set
    private var now = 0L
    private var job: Job? = null

    val isRunning get() = phase.running
    val sortedCount get() = items.sumOf { it.sources.size } + liveItems.sumOf { it.sources.size }

    fun start(input: List<Notif>, batchSize: Int = BATCH_SIZE) {
        job?.cancel()
        now = System.currentTimeMillis()
        notifs = input
        batches = batches(input, batchSize)
        batchState.clear(); batchState.addAll(batches.map { BatchState.PENDING })
        items.clear(); stats.clear()
        startedAt = System.currentTimeMillis(); finishedAt = 0L
        runRemaining()
    }

    /** continue after a stop or an engine error with the batches not yet done */
    fun resume() {
        if (isRunning || batches.isEmpty()) return
        if (startedAt == 0L) startedAt = System.currentTimeMillis()
        runRemaining()
    }

    fun stop() {
        if (!isRunning) return
        job?.cancel()
        if (current in batchState.indices && batchState[current] == BatchState.RUNNING) batchState[current] = BatchState.PENDING
        clearLive(); phase = RunPhase.STOPPED
    }

    fun reset() {
        job?.cancel()
        notifs = emptyList(); batches = emptyList(); batchState.clear(); items.clear(); stats.clear()
        clearLive(); phase = RunPhase.IDLE; error = null; current = -1; startedAt = 0L; finishedAt = 0L
    }

    val remaining get() = batchState.count { it == BatchState.PENDING }

    private fun clearLive() { liveItems = emptyList(); tickerLine = ""; tickerReply = ""; pieces = 0; liveTps = 0.0 }

    private fun runRemaining() {
        error = null
        job = scope.launch {
            for (b in batches.indices) {
                if (batchState[b] != BatchState.PENDING) continue
                current = b
                batchState[b] = BatchState.RUNNING
                if (!runBatch(b)) return@launch
            }
            finishedAt = System.currentTimeMillis()
            phase = RunPhase.DONE
            current = -1
            Log.i("MoeDemo", "[digest] done batches=${batches.size} items=${items.size} " +
                "now=${items.count { it.tier == Tier.NOW }} today=${items.count { it.tier == Tier.TODAY }} " +
                "later=${items.count { it.tier == Tier.LATER }} unsorted=${items.count { it.unsorted }} " +
                "failed=${batchState.count { it == BatchState.FAILED }} ms=${finishedAt - startedAt} " +
                "decode_tps=%.2f".format(stats.map { it.decodeTps }.average().takeIf { !it.isNaN() } ?: 0.0))
        }
    }

    /** false = the run stops here (engine error or cancelled) */
    private suspend fun runBatch(b: Int): Boolean {
        val batch = batches[b]
        clearLive()
        phase = RunPhase.QUEUED; queuePosition = 0
        val text = StringBuilder()
        var firstAt = 0L
        var last: Stats? = null
        try {
            engine.generate(requestFor(batch, now)).collect { u ->
                when (u) {
                    is GenUpdate.Queued -> { queuePosition = u.position; phase = RunPhase.QUEUED }
                    is GenUpdate.Loading -> phase = RunPhase.LOADING
                    GenUpdate.Started -> { phase = RunPhase.READING; readingSince = System.nanoTime() }
                    is GenUpdate.Thought -> {}
                    is GenUpdate.Token -> {
                        text.append(u.text); phase = RunPhase.WRITING
                        val t = System.nanoTime()
                        if (pieces++ == 0) firstAt = t else liveTps = (pieces - 1) * 1e9 / (t - firstAt)
                        val (objs, tail) = scanItems(text.toString())
                        if (objs.size != liveItems.size) liveItems = itemsFrom(objs, batch, b, final = false)
                        tickerLine = partialField(tail, "line").orEmpty()
                        tickerReply = partialField(tail, "reply").orEmpty()
                    }
                    is GenUpdate.Done -> last = u.stats
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: EngineException) {
            batchState[b] = BatchState.PENDING
            clearLive(); error = e.message ?: "engine error"; phase = RunPhase.ERROR
            return false
        }
        val s = last
        if (s != null) stats += s
        if (s?.stopReason == "cancelled") {
            batchState[b] = BatchState.PENDING; clearLive(); phase = RunPhase.STOPPED
            return false
        }
        val parsed = runCatching { JSONObject(text.toString()).getJSONArray("items") }.getOrNull()
        val objs = parsed?.let { a -> (0 until a.length()).mapNotNull { a.optJSONObject(it) } }
            ?: scanItems(text.toString()).first          // cut at maxTokens: keep the objects that closed
        val got = itemsFrom(objs, batch, b, final = true)
        val sortedAny = got.any { !it.unsorted }
        items += got
        batchState[b] = if (sortedAny) BatchState.DONE else BatchState.FAILED
        Log.i("MoeDemo", "[digest] batch ${b + 1}/${batches.size} n=${batch.size} items=${got.size} " +
            "reason=${s?.stopReason} gen=${s?.generatedTokens} prompt=${s?.promptTokens} decode_tps=%.2f prompt_tps=%.2f"
                .format(s?.decodeTps ?: 0.0, s?.promptTps ?: 0.0))
        clearLive()
        return true
    }
}
