package dev.moeflash.demokit

import dev.moeflash.client.EngineException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.sync.Mutex
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToLong

/**
 * Stands in for the engine service so screens can be built and screenshotted without loading a
 * model. It behaves like the real one from the app's side: one job at a time (later jobs get
 * Queued positions), Queued -> Loading (on a model switch) -> Started -> Thought* -> Token* -> Done,
 * about 8 tokens/s for the big model and 12 for a dense one, stop strings and maxTokens honoured,
 * cancellation by cancelling the collection. Token counts are estimates ([estimateTokens]: a
 * quarter of the characters, one per CJK character), and the prompt is "read" at 15 tokens/s for
 * at most 6 s, so waits and the stats footer look like the real thing for long and non-Latin text.
 *
 * The answer is [GenRequest.fakeResponse]. Without one: a JSON-schema request gets a placeholder
 * object built from the schema, a grammar request fails (the fake cannot follow a grammar), and
 * anything else gets [defaultResponse].
 */
class FakeEngine(
    private val tokensPerSecond: Double = 8.0,
    private val denseTokensPerSecond: Double = 12.0,
    private val promptTokensPerSecond: Double = 15.0,
    private val defaultResponse: String = DEFAULT_RESPONSE,
) : Engine {
    override val isFake = true
    private val mutex = Mutex()
    @Volatile private var waiting = 0
    @Volatile private var busy = false
    @Volatile private var loading = false
    @Volatile private var loadedModel = MODELS[0].name
    @Volatile private var lastTps = 0.0
    @Volatile private var lastPromptTps = 0.0

    override fun generate(req: GenRequest): Flow<GenUpdate> = flow {
        require(req.messages.isEmpty() != (req.rawPrompt == null)) { "set exactly one of messages and rawPrompt" }
        val model = MODELS.firstOrNull { it.name == (req.model ?: MODELS[0].name) }
            ?: throw EngineException("unknown model '${req.model}'; available: ${MODELS.joinToString { it.name }}")
        val answer = req.fakeResponse
            ?: when {
                req.grammar != null -> throw EngineException("fake engine: a grammar request needs GenRequest.fakeResponse")
                req.jsonSchema != null -> sample(JSONObject(req.jsonSchema)).toString()
                else -> defaultResponse
            }
        val submitted = System.nanoTime()
        val ahead = synchronized(this@FakeEngine) { waiting++ }
        emit(GenUpdate.Queued(ahead))
        var locked = false
        try {
            mutex.lock()
            locked = true
            if (ahead > 0) emit(GenUpdate.Queued(0))
            busy = true
            val queueWait = (System.nanoTime() - submitted) / 1_000_000
            delay(250)
            var loadMs = 0L
            if (loadedModel != model.name) {
                loading = true
                emit(GenUpdate.Loading(model.name))
                loadMs = if (model.moeFlash) 3300 else 4600
                delay(loadMs)
                loadedModel = model.name
                loading = false
            }
            val started = System.nanoTime()
            emit(GenUpdate.Started)
            // 3 tokens per message for the turn markers of the chat template
            val promptTokens = (req.rawPrompt?.let { estimateTokens(it) } ?: req.messages.sumOf { estimateTokens(it.content) + 3 }).coerceAtLeast(8)
            val promptMs = (promptTokens * 1000 / promptTokensPerSecond).roundToLong()
            delay(promptMs.coerceAtMost(MAX_PROMPT_MS))

            val tps = if (model.moeFlash) tokensPerSecond else denseTokensPerSecond
            val stepMs = (1000 / tps).roundToLong()
            var budget = req.maxTokens.coerceAtLeast(1)
            var thoughtTokens = 0
            if (req.thinking && req.grammar == null && req.jsonSchema == null) {
                for (piece in pieces(req.fakeThought ?: DEFAULT_THOUGHT)) {
                    if (budget == 0) break
                    delay(stepMs); budget--; thoughtTokens++
                    emit(GenUpdate.Thought(piece))
                }
            }
            // stop strings cut the answer, maxTokens truncates it
            val cut = req.stop.filter { it.isNotEmpty() }.map { answer.indexOf(it) }.filter { it >= 0 }.minOrNull()
            val all = pieces(if (cut != null) answer.substring(0, cut) else answer)
            var sent = 0
            for (piece in all) {
                if (budget == 0) break
                delay(stepMs); budget--; sent++
                emit(GenUpdate.Token(piece))
            }
            val reason = if (sent < all.size) "length" else if (cut != null) "stop" else "end"
            lastTps = tps; lastPromptTps = promptTokensPerSecond
            emit(GenUpdate.Done(Stats(
                promptTokens = promptTokens, promptTokensEvaluated = promptTokens, generatedTokens = sent + thoughtTokens,
                thoughtTokens = thoughtTokens, promptTps = promptTokensPerSecond, decodeTps = tps, queueWaitMs = queueWait,
                loadMs = loadMs, runMs = (System.nanoTime() - started) / 1_000_000, stopReason = reason, model = model.name,
            )))
        } finally {
            synchronized(this@FakeEngine) { waiting-- }
            if (locked) { busy = false; loading = false; mutex.unlock() }
        }
    }

    override suspend fun status() = EngineState(
        fake = true, connected = true, loaded = true, loading = loading, modelId = loadedModel,
        moeFlash = MODELS.first { it.name == loadedModel }.moeFlash, busy = busy,
        queueLength = (waiting - 1).coerceAtLeast(0), lastDecodeTps = lastTps, lastPromptTps = lastPromptTps,
        batteryTempC = 31f, thermalStatus = 0, memAvailableMb = 5000,
    )

    override suspend fun models(): List<ModelChoice> = MODELS.map { it.copy(loaded = it.name == loadedModel) }

    override fun close() {}

    companion object {
        /** the same names the phone has, so model pickers look right in fake mode */
        val MODELS = listOf(
            ModelChoice("gemma-4-26B_q4_0-it", moeFlash = true, sizeBytes = 14_439_363_584, isDefault = true, loaded = true),
            ModelChoice("gemma-4-E4B_q4_0-it", moeFlash = false, sizeBytes = 5_154_941_280, isDefault = false, loaded = false),
        )
        const val DEFAULT_RESPONSE =
            "This is canned text from the fake engine. It arrives at about eight tokens per second, the speed of the " +
                "26B model on the phone, so layouts, scrolling and the stats footer can be checked without loading a model. " +
                "Pass GenRequest.fakeResponse to choose what appears here."
        const val DEFAULT_THOUGHT = "The request is simple. I will answer directly and keep it short."

        /** the fake prompt-reading phase never lasts longer than this */
        const val MAX_PROMPT_MS = 6000L

        /** Chinese, Japanese and Korean characters (and their punctuation): about one token each */
        fun isCjk(c: Char): Boolean = c.code in 0x2E80..0x9FFF || c.code in 0xAC00..0xD7AF || c.code in 0xF900..0xFAFF || c.code in 0xFF00..0xFFEF

        /** Rough token count: one per CJK character, one per four other characters. */
        fun estimateTokens(text: String): Int {
            val cjk = text.count { isCjk(it) }
            return cjk + (text.length - cjk + 3) / 4
        }

        /**
         * Token-sized pieces whose count is close to [estimateTokens]: a word (with its leading
         * space) is cut into chunks of about four characters, a CJK character is a piece of its own.
         */
        fun pieces(text: String): List<String> {
            val out = ArrayList<String>()
            val word = StringBuilder() // pending whitespace + non-CJK word
            fun flushWord() {
                if (word.isEmpty()) return
                val w = word.toString(); word.setLength(0)
                val n = ((w.trim().length + 2) / 4).coerceAtLeast(1)
                val size = (w.length + n - 1) / n
                var i = 0
                while (i < w.length) {
                    var end = (i + size).coerceAtMost(w.length)
                    if (end < w.length && Character.isLowSurrogate(w[end])) end++ // keep emoji whole
                    out += w.substring(i, end); i = end
                }
            }
            for (c in text) {
                when {
                    isCjk(c) -> {
                        // whitespace before a CJK character travels with it
                        if (word.isNotBlank()) { flushWord(); out += c.toString() } else { out += word.toString() + c; word.setLength(0) }
                    }
                    c.isWhitespace() -> { if (word.isNotBlank()) flushWord(); word.append(c) }
                    else -> word.append(c)
                }
            }
            if (word.isNotBlank()) flushWord() else if (word.isNotEmpty()) {
                if (out.isEmpty()) out += word.toString() else out[out.size - 1] = out.last() + word
            }
            return out
        }

        /** a placeholder value that fits a JSON schema (objects, arrays, enums, basic types) */
        fun sample(schema: JSONObject, name: String = "value"): Any {
            schema.optJSONArray("enum")?.let { if (it.length() > 0) return it.get(0) }
            if (schema.has("const")) return schema.get("const")
            return when (schema.optString("type", if (schema.has("properties")) "object" else "string")) {
                "object" -> JSONObject().also { o ->
                    val props = schema.optJSONObject("properties") ?: JSONObject()
                    for (k in props.keys()) o.put(k, sample(props.getJSONObject(k), k))
                }
                "array" -> JSONArray().also { a ->
                    val item = schema.optJSONObject("items") ?: JSONObject()
                    repeat(schema.optInt("minItems", 2).coerceIn(1, 4)) { i -> a.put(sample(item, "$name ${i + 1}")) }
                }
                "integer" -> schema.optInt("minimum", 3)
                "number" -> schema.optDouble("minimum", 4.2)
                "boolean" -> true
                "null" -> JSONObject.NULL
                else -> "sample $name"
            }
        }
    }
}
