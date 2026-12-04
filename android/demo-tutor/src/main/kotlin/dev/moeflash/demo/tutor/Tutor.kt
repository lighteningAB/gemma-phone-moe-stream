package dev.moeflash.demo.tutor

import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import org.json.JSONObject

enum class Screen { COMPOSE, LESSON }
enum class SideKind { JUDGE, EXPLAIN }

/** What the person has done with one step. */
@Stable
class StepUi {
    var answer by mutableStateOf("")
    var verdict by mutableStateOf<Verdict?>(null)
    var workingShown by mutableStateOf(false)
    var expectedShown by mutableStateOf(false)
    var explanation by mutableStateOf<String?>(null)
}

/**
 * The lesson flow. Up to three generations:
 *  plan   thinking on, plain text: the scratchpad (thought stream) and a short plan with the answer
 *  lesson JSON schema, streamed and parsed step by step while it is written
 *  side   tiny calls on one step: judge an answer, or explain the step differently
 */
@Stable
class Tutor(
    val planGen: Generation,
    val lessonGen: Generation,
    val sideGen: Generation,
    private val scope: CoroutineScope,
    val fake: Boolean,
) {
    var screen by mutableStateOf(Screen.COMPOSE)
    var draft by mutableStateOf("")
    var thinkingOn by mutableStateOf(true)

    var problem by mutableStateOf(""); private set
    var sample by mutableStateOf<Sample?>(null); private set
    var usedThinking by mutableStateOf(false); private set
    var plan by mutableStateOf<String?>(null); private set
    var planNote by mutableStateOf<String?>(null); private set
    /** the scratchpad of the attempt that ran out of room, kept so it does not vanish */
    var thoughtKept by mutableStateOf(""); private set
    var thoughtTokens by mutableIntStateOf(0); private set
    var planSeconds by mutableStateOf(0.0); private set
    var lessonStarted by mutableStateOf(false); private set
    private var currentState = mutableIntStateOf(0)
    /** the furthest step the person has opened; steps up to here stay on screen */
    var reached by mutableIntStateOf(0); private set
    var current: Int
        get() = currentState.intValue
        set(v) { currentState.intValue = v; if (v > reached) reached = v }
    var finished by mutableStateOf(false)
    val stepUi = mutableStateListOf<StepUi>()
    var sideTarget by mutableStateOf<Pair<Int, SideKind>?>(null); private set
    /** which generation the footer reports */
    var lastGen by mutableStateOf<Generation?>(null); private set

    val lesson by derivedStateOf { parsePartialLesson(lessonGen.text) }
    val lessonWriting get() = lessonGen.isRunning
    val lessonFailed get() = (!lessonStarted && (planGen.phase == Phase.ERROR || planGen.phase == Phase.CANCELLED)) ||
        lessonGen.phase == Phase.ERROR ||
        (lessonGen.phase == Phase.DONE && lesson.steps.isEmpty()) ||
        (lessonGen.phase == Phase.CANCELLED && lesson.steps.isEmpty())

    private var planStartedAt = 0L
    /** canned output for fake mode: the sample's, or a labelled generic lesson for typed problems */
    private val canned: Sample? get() = sample ?: if (fake) FAKE_GENERIC else null

    fun start(text: String, s: Sample?) {
        planGen.reset(); lessonGen.reset(); sideGen.reset()
        problem = text.trim(); sample = s
        usedThinking = thinkingOn
        plan = null; planNote = null; thoughtKept = ""; thoughtTokens = 0; planSeconds = 0.0
        lessonStarted = false; current = 0; reached = 0; finished = false; stepUi.clear(); sideTarget = null
        screen = Screen.LESSON
        if (usedThinking) runPlan(thinking = true) else runLesson()
    }

    private fun runPlan(thinking: Boolean) {
        planStartedAt = System.nanoTime()
        lastGen = planGen
        planGen.start(planRequest(problem, thinking, canned)) { text, stats ->
            planSeconds = (System.nanoTime() - planStartedAt) / 1e9
            thoughtTokens += stats.thoughtTokens
            log("plan", stats.decodeTps, stats.generatedTokens, stats.stopReason, "thought=${stats.thoughtTokens} ${text.take(60)}")
            if (text.isBlank() && thinking) {
                // Thinking used the whole budget and no plan was written: plan again without it.
                thoughtKept = planGen.thought
                planNote = "The scratchpad filled the token budget before a plan was written, so the plan was made again without thinking."
                scope.launch { runPlan(thinking = false) }
            } else {
                plan = plainMath(text).ifBlank { null }
                scope.launch { runLesson() }
            }
        }
    }

    /** "Skip ahead": stop the scratchpad and teach from the problem alone. */
    fun skipPlan() {
        if (!planGen.isRunning) return
        thoughtKept = planGen.thought
        planGen.cancel()
        planNote = "Scratchpad stopped early; the lesson is written without a plan."
        runLesson()
    }

    fun runLesson() {
        lessonStarted = true
        lastGen = lessonGen
        lessonGen.start(lessonRequest(problem, plan, canned)) { text, stats ->
            log("lesson", stats.decodeTps, stats.generatedTokens, stats.stopReason, "steps=${parsePartialLesson(text).steps.size}")
        }
    }

    fun retryLesson() { if (!lessonGen.isRunning) { current = 0; reached = 0; finished = false; stepUi.clear(); runLesson() } }

    fun ui(i: Int): StepUi {
        while (stepUi.size <= i) stepUi += StepUi()
        return stepUi[i]
    }

    /** Advance; returns false when the next step has not been written yet. */
    fun next() {
        val n = lesson.steps.size
        if (current + 1 < n) current++
        else if (!lessonWriting) finished = true
    }

    fun check(i: Int) {
        val step = lesson.steps.getOrNull(i) ?: return
        val u = ui(i)
        val answer = u.answer.trim()
        if (answer.isEmpty()) return
        if (obviouslyCorrect(answer, step.expected)) {
            u.verdict = Verdict(VerdictKind.CORRECT, "Exactly: that matches the expected answer.", byModel = false)
            return
        }
        u.verdict = null
        sideTarget = i to SideKind.JUDGE
        lastGen = sideGen
        val fakeVerdict = if (answer.equals(canned?.wrongAnswer, ignoreCase = true) && i == 0)
            Verdict(VerdictKind.WRONG, canned!!.wrongFeedback, true)
        else Verdict(VerdictKind.CLOSE, "Nearly: compare your answer with the hint, one line at a time.", true)
        sideGen.start(judgeRequest(step, answer, fakeVerdict)) { text, stats ->
            log("judge", stats.decodeTps, stats.generatedTokens, stats.stopReason, text.take(120))
            val v = try { parseVerdict(JSONObject(text)) } catch (e: Exception) { null }
            u.verdict = v ?: Verdict(VerdictKind.CLOSE,
                "I could not read the marking this time. Compare with the working to see if you match.", byModel = false)
            if (v == null) u.workingShown = true
        }
    }

    fun explain(i: Int) {
        val step = lesson.steps.getOrNull(i) ?: return
        val s = canned
        val fake = if (s != null && i == 0) s.altExplain
            else "Another way in: ${step.hint.trimEnd('.')}. Then read the working as a sentence, left to right: ${step.working.lineSequence().first()}"
        ui(i).explanation = null
        sideTarget = i to SideKind.EXPLAIN
        lastGen = sideGen
        sideGen.start(explainRequest(problem, step, fake)) { text, stats ->
            log("explain", stats.decodeTps, stats.generatedTokens, stats.stopReason, text.take(60))
            ui(i).explanation = plainMath(text).ifBlank { null }
        }
    }

    fun cancelAll() { planGen.cancel(); lessonGen.cancel(); sideGen.cancel() }

    fun backToCompose() {
        planGen.reset(); lessonGen.reset(); sideGen.reset()
        sideTarget = null; lastGen = null
        screen = Screen.COMPOSE
    }

    /** The generation the footer should describe: whatever runs, else the last one used. */
    val footerGen: Generation?
        get() = listOf(sideGen, lessonGen, planGen).firstOrNull { it.isRunning } ?: lastGen

    private fun log(what: String, tps: Double, tokens: Int, reason: String, extra: String) {
        Log.i("MoeDemo", "[tutor] $what done tokens=$tokens decode_tps=${"%.2f".format(tps)} reason=$reason ${extra.replace('\n', ' ')}")
    }
}
