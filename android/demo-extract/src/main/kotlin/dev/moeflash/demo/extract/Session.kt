package dev.moeflash.demo.extract

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.DemoLog
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import java.time.LocalDate

/** The small model's name when the engine cannot list its models. */
const val SMALL_MODEL_FALLBACK = "gemma-4-E4B_q4_0-it"

/** Logs under MoeDemo through the kit's DemoLog, which never throws and never formats the message. */
fun log(msg: String) = DemoLog.i("[extract] $msg")

/**
 * Everything a screen shows, parked in the kit's retained [dev.moeflash.demokit.EngineHolder] so a
 * theme switch or a rotation keeps the record and does not re-run autorun: the running jobs live in
 * the holder's scope. The full app and the sheet each have their own.
 */
class ExtractState(engine: Engine, scope: CoroutineScope, val shelf: Shelf) {
    val ex = Extraction(engine, scope)

    /** the launch intent was already acted on (autorun happens once, not on every recreate) */
    var intentHandled = false

    // desk state (full app)
    var screen by mutableStateOf(Screen.DESK)
    var input by mutableStateOf(SAMPLES[0].text)
    var inputLabel by mutableStateOf(SAMPLES[0].label)
    var chosen by mutableStateOf<DocType?>(null)
}

enum class Screen { DESK, WORK, SHELF }

/** How the type was settled. */
enum class TypeSource { CHOSEN, RULES, MODEL, CHANGED }

/**
 * One extraction: the type (chosen, found by the rules, or named by a short model call), then the
 * schema-constrained fill, then validation. Optionally the same text again on the small model.
 */
@Stable
class Extraction(private val engine: Engine, private val scope: CoroutineScope) {
    val classify = Generation(engine, scope)
    val fill = Generation(engine, scope)
    val small = Generation(engine, scope)

    var text by mutableStateOf(""); private set
    var label by mutableStateOf(""); private set
    var type by mutableStateOf<DocType?>(null); private set
    var typeSource by mutableStateOf(TypeSource.MODEL); private set
    var rules by mutableStateOf<RuleGuess?>(null); private set
    var record by mutableStateOf<Record?>(null); private set
    var problem by mutableStateOf<String?>(null); private set
    var raw by mutableStateOf(""); private set
    var classifyStats by mutableStateOf<Stats?>(null); private set
    var fromShelf by mutableStateOf(false); private set
    var startedAt by mutableLongStateOf(0L); private set
    var stepStartedAt by mutableLongStateOf(0L); private set
    /** the fill's own clock: queue + load + prompt + writing, measured here */
    var fillMs by mutableLongStateOf(0L); private set

    // the small-model comparison
    var smallModel by mutableStateOf<String?>(null); private set
    var smallRecord by mutableStateOf<Record?>(null); private set
    var smallProblem by mutableStateOf<String?>(null); private set
    var smallStartedAt by mutableLongStateOf(0L); private set
    var smallMs by mutableLongStateOf(0L); private set
    /** fake mode: the E4B answer is a recorded real one (true) or a canned copy (false) */
    var smallRecorded by mutableStateOf(false); private set
    /** fake mode with no recorded answer: the E4B side is a copy of the 26B answer */
    var smallFake by mutableStateOf(false); private set

    /** run the comparison by itself once the record is in (adb `--ez compare true`) */
    var compareWhenDone = false
    /** log the JSON (built-in samples and adb text only, never shared-in or typed text) */
    private var logContent = false

    val running get() = classify.isRunning || fill.isRunning
    val failed get() = classify.phase == Phase.ERROR || fill.phase == Phase.ERROR || problem != null
    val stopped get() = classify.phase == Phase.CANCELLED || fill.phase == Phase.CANCELLED
    val sample: Sample? get() = SAMPLES.firstOrNull { it.text == text }

    fun start(text: String, chosen: DocType?, label: String, logContent: Boolean = sampleOf(text) != null) {
        cancel(); classify.reset(); fill.reset(); resetSmall()
        this.text = text; this.label = label; this.logContent = logContent
        type = null; record = null; problem = null; raw = ""; classifyStats = null; fromShelf = false; fillMs = 0
        startedAt = System.currentTimeMillis(); stepStartedAt = startedAt
        val guess = detectByRules(text)
        rules = guess
        when {
            chosen != null -> { type = chosen; typeSource = TypeSource.CHOSEN; fill(chosen) }
            guess.sure -> {
                type = guess.type; typeSource = TypeSource.RULES
                log("type by rules=${guess.type!!.key} scores=${guess.scores.mapKeys { it.key.key }}")
                fill(guess.type!!)
            }
            else -> {
                typeSource = TypeSource.MODEL
                classify.start(classifyRequest(text, sample?.type ?: guessType(text))) { answer, stats ->
                    classifyStats = stats
                    val t = DocType.of(answer)
                    log("classify answer=$answer tokens=${stats.generatedTokens} prompt=${stats.promptTokens} run_ms=${stats.runMs} rules=${guess.scores.mapKeys { it.key.key }}")
                    if (t == null) problem = "The model answered \"$answer\" for the type. Pick the type yourself."
                    else { type = t; fill(t) }
                }
            }
        }
    }

    /** The person picked another type: drop the current fill and fill that type instead. */
    fun changeType(t: DocType) {
        if (t == type && (fill.isRunning || record != null)) return
        cancel(); fill.reset(); resetSmall()
        type = t; typeSource = TypeSource.CHANGED; record = null; problem = null; raw = ""
        fill(t)
    }

    private fun fill(t: DocType) {
        stepStartedAt = System.currentTimeMillis()
        val today = LocalDate.now()
        val fake = sample?.takeIf { it.type == t }?.fakeJson ?: fakeJsonFor(t)
        val src = text
        fill.start(extractRequest(t, src, today, fake)) { answer, stats ->
            fillMs = System.currentTimeMillis() - stepStartedAt
            raw = answer
            try {
                record = buildRecord(t, answer, src, today, stats.stopReason == "length")
            } catch (e: BadOutput) {
                problem = e.message
            }
            log("fill type=${t.key} by=${typeSource.name.lowercase()} reason=${stats.stopReason} gen=${stats.generatedTokens} prompt=${stats.promptTokens} " +
                "evaluated=${stats.promptTokensEvaluated} decode_tps=${DemoLog.num(stats.decodeTps)} wall_ms=$fillMs total_ms=${System.currentTimeMillis() - startedAt} " +
                "doubts=${record?.doubts} " + content(answer))
            if (compareWhenDone && record != null) { compareWhenDone = false; compare() }
        }
    }

    /** The same text, type and prompt on the small model, for a field-by-field comparison. */
    fun compare() {
        val t = type ?: return
        if (record == null || small.isRunning) return
        resetSmall()
        smallStartedAt = System.currentTimeMillis()
        val src = text
        val today = LocalDate.now()
        val recorded = sample?.takeIf { it.type == t }?.smallJson
        smallRecorded = engine.isFake && recorded != null
        smallFake = engine.isFake && recorded == null
        // fake mode without a recorded answer: the big model's own JSON, labelled as a canned copy
        val fakeAnswer = recorded ?: raw
        scope.launch {
            val name = runCatching { engine.models().firstOrNull { !it.moeFlash }?.name }.getOrNull() ?: SMALL_MODEL_FALLBACK
            smallModel = name
            small.start(extractRequest(t, src, today, fakeAnswer).copy(model = name)) { answer, stats ->
                smallMs = System.currentTimeMillis() - smallStartedAt
                try { smallRecord = buildRecord(t, answer, src, today, stats.stopReason == "length") } catch (e: BadOutput) { smallProblem = e.message }
                log("small model=$name gen=${stats.generatedTokens} load_ms=${stats.loadMs} decode_tps=${DemoLog.num(stats.decodeTps)} " +
                    "wall_ms=$smallMs doubts=${smallRecord?.doubts} " + content(answer))
            }
        }
    }

    /** the JSON only for samples and adb text; shared-in or typed text may be personal */
    private fun content(answer: String) = if (logContent) "json=" + DemoLog.oneLine(answer, 300) else "chars=${answer.length}"

    private fun resetSmall() {
        small.reset(); smallRecord = null; smallProblem = null; smallMs = 0; smallRecorded = false; smallFake = false
    }

    fun retry() { start(text, if (typeSource == TypeSource.CHOSEN || typeSource == TypeSource.CHANGED) type else null, label, logContent) }

    fun cancel() { classify.cancel(); fill.cancel(); small.cancel() }

    fun open(s: Saved) {
        cancel(); classify.reset(); fill.reset(); resetSmall()
        text = s.source; label = "Saved"; type = s.type; typeSource = TypeSource.CHOSEN; raw = s.json; problem = null
        classifyStats = null; fromShelf = true; rules = null; fillMs = 0
        record = try { buildRecord(s.type, s.json, s.source, LocalDate.now(), false) } catch (e: BadOutput) { problem = e.message; null }
    }
}

private fun sampleOf(text: String) = SAMPLES.firstOrNull { it.text == text }
