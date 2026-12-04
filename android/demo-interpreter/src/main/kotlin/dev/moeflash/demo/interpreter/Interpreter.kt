package dev.moeflash.demo.interpreter

import android.util.Log
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import dev.moeflash.client.EngineException
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.GenUpdate
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

private const val TAG = "MoeDemo"

/**
 * Live state of one engine job, like the kit's Generation but owned by a message bubble, so several
 * bubbles can each show their own progress (queue position, reading, writing speed, stats).
 */
@Stable
class LiveJob {
    var phase by mutableStateOf(Phase.IDLE); private set
    var text by mutableStateOf(""); private set
    var queuePosition by mutableIntStateOf(0); private set
    var liveTps by mutableDoubleStateOf(0.0); private set
    var stats by mutableStateOf<Stats?>(null); private set
    var error by mutableStateOf<String?>(null); private set
    var job: Job? = null

    val running get() = phase.running
    val finished get() = phase == Phase.DONE || phase == Phase.CANCELLED || phase == Phase.ERROR

    fun clear() { phase = Phase.IDLE; text = ""; queuePosition = 0; liveTps = 0.0; stats = null; error = null }

    fun fail(message: String) { error = message; phase = Phase.ERROR }

    /** Runs [req] to the end. Returns the answer, or null after an error or a cancel. */
    suspend fun run(engine: Engine, req: GenRequest, onStats: (Stats) -> Unit = {}): String? {
        clear()
        phase = Phase.QUEUED
        var pieces = 0
        var firstAt = 0L
        try {
            engine.generate(req).collect { u ->
                when (u) {
                    is GenUpdate.Queued -> { queuePosition = u.position; phase = Phase.QUEUED }
                    is GenUpdate.Loading -> phase = Phase.LOADING
                    GenUpdate.Started -> phase = Phase.PROMPT
                    is GenUpdate.Thought -> phase = Phase.THINKING
                    is GenUpdate.Token -> {
                        text += u.text; phase = Phase.ANSWERING
                        val now = System.nanoTime()
                        if (pieces++ == 0) firstAt = now else liveTps = (pieces - 1) * 1e9 / (now - firstAt)
                    }
                    is GenUpdate.Done -> {
                        stats = u.stats; onStats(u.stats)
                        phase = if (u.stats.stopReason == "cancelled") Phase.CANCELLED else Phase.DONE
                    }
                }
            }
        } catch (e: CancellationException) {
            if (phase.running) phase = Phase.CANCELLED
            throw e
        } catch (e: EngineException) {
            fail(friendlyError(e.message))
        } catch (e: IllegalArgumentException) {
            fail(e.message ?: "Bad request")
        }
        if (phase.running) phase = Phase.DONE // flow ended without Done (should not happen)
        return if (phase == Phase.DONE) text else null
    }
}

/** Short, actionable text for the errors a person can actually meet. */
fun friendlyError(raw: String?): String {
    val m = raw ?: return "The engine stopped unexpectedly. Try again."
    return when {
        m.contains("not installed", true) || m.contains("bind", true) || m.contains("not found", true) ->
            "The engine service isn't installed on this phone. Install engine-service, or launch with fake mode."
        m.contains("memory guard", true) -> "The phone ran low on memory and the engine paused this job. Try again in a moment."
        m.contains("context", true) -> "That message is too long for one turn. Try a shorter sentence."
        m.contains("JSON", true) -> "The phrase list came back incomplete. Try again, or describe the situation more briefly."
        else -> m
    }
}

/** One thing someone said, with its translation and the optional "what they mean" note. */
@Stable
class Utterance(
    val id: Long,
    val side: Side,
    val text: String,
    val from: Lang,
    val to: Lang,
    val tone: Tone,
    val previous: String?,
    /** set for phrases added from the phrase book: no model call needed */
    known: String? = null,
) {
    val translation = LiveJob()
    val note = LiveJob()
    var result by mutableStateOf(known)
    var waiting by mutableStateOf(known == null)
    var dropped = false

    /** text to show in the target language: final if there is one, else what has streamed so far */
    val shown: String get() = result ?: cleanTranslation(translation.text)
    val done get() = result != null
}

/**
 * The conversation: languages, tone, the list of utterances and a first-in first-out worker that
 * translates them one at a time (the engine service would queue them anyway; keeping our own queue
 * means one bubble at a time shows "next" instead of every bubble racing for the slot).
 */
@Stable
class Interpreter(val engine: Engine, private val scope: CoroutineScope) {
    var langA by mutableStateOf(Langs.EN)
    var langB by mutableStateOf(Langs.JA)
    var tone by mutableStateOf(Tone.POLITE)
    val messages = mutableStateListOf<Utterance>()
    var lastStats by mutableStateOf<Stats?>(null); private set
    /** the list-mode composer: hoisted so the sample run can type into it */
    var draft by mutableStateOf("")
    var draftSide by mutableStateOf(Side.A)

    private val queue = Channel<Utterance>(Channel.UNLIMITED)
    private var nextId = 1L

    init {
        scope.launch {
            for (u in queue) {
                if (u.dropped || u.done) continue
                val job = scope.launch { translate(u) }
                u.translation.job = job
                job.join()
            }
        }
    }

    fun lang(side: Side) = if (side == Side.A) langA else langB
    fun other(side: Side) = if (side == Side.A) Side.B else Side.A

    fun setLang(side: Side, l: Lang) {
        if (side == Side.A) { if (l == langB) langB = langA; langA = l } else { if (l == langA) langA = langB; langB = l }
    }

    fun swap() { val a = langA; langA = langB; langB = a }

    /** Adds a message from [side] and queues its translation. */
    fun say(side: Side, text: String): Utterance? {
        val t = text.trim().take(MAX_CHARS)
        if (t.isEmpty()) return null
        val u = Utterance(nextId++, side, t, lang(side), lang(other(side)), tone, messages.lastOrNull()?.text)
        messages += u
        queue.trySend(u)
        return u
    }

    /** A phrase-book line the traveller (side A) wants to show: the translation is already known. */
    fun addKnown(phrase: Phrase, mine: Lang, theirs: Lang) {
        messages += Utterance(nextId++, Side.A, phrase.phrase, mine, theirs, tone, null, known = phrase.translation)
    }

    private suspend fun translate(u: Utterance) {
        u.waiting = false
        val raw = u.translation.run(engine, Prompts.translate(u.text, u.from, u.to, u.tone, u.previous)) { lastStats = it }
            ?: return
        val clean = cleanTranslation(raw)
        if (clean.isEmpty()) {
            u.translation.fail("No translation came back. Tap retry.")
            return
        }
        u.result = clean
        val s = u.translation.stats
        Log.i(TAG, "[interpreter] translated ${u.from.code}->${u.to.code} tone=${u.tone.name.lowercase()} " +
            "gen=${s?.generatedTokens} decode_tps=%.2f prompt=${s?.promptTokens} text=%s".format(s?.decodeTps ?: 0.0, clean.take(80)))
    }

    fun cancel(u: Utterance) {
        if (u.waiting) { u.dropped = true; u.waiting = false; u.translation.fail("Not sent") ; return }
        u.translation.job?.cancel()
    }

    fun retry(u: Utterance) {
        if (u.done) return
        u.dropped = false
        u.translation.clear()
        u.waiting = true
        queue.trySend(u)
    }

    /** "What they probably mean": a short note for the listener, in the listener's language. */
    fun explain(u: Utterance) {
        val tr = u.result ?: return
        if (u.note.running) return
        u.note.job = scope.launch {
            val note = u.note.run(engine, Prompts.explain(u.text, tr, u.from, u.to)) { lastStats = it }
            if (note != null) Log.i(TAG, "[interpreter] note ${u.to.code} gen=${u.note.stats?.generatedTokens} text=${note.take(80)}")
        }
    }

    fun clear() {
        messages.forEach { it.dropped = true; it.translation.job?.cancel(); it.note.job?.cancel() }
        messages.clear()
    }

    suspend fun awaitTranslation(u: Utterance) {
        snapshotFlow { u.done || u.translation.phase == Phase.ERROR || u.translation.phase == Phase.CANCELLED }.first { it }
    }

    suspend fun awaitNote(u: Utterance) {
        snapshotFlow { u.note.finished }.first { it }
    }

    companion object { const val MAX_CHARS = 280 }
}

/** The phrase book: one situation in, four phrases out, read from the JSON as it streams. */
@Stable
class PhraseBook(private val engine: Engine, private val scope: CoroutineScope) {
    var situation by mutableStateOf("")
    val job = LiveJob()
    var final by mutableStateOf<List<Phrase>?>(null); private set
    var forPair by mutableStateOf<Pair<Lang, Lang>?>(null); private set

    val phrases: List<Phrase> get() = final ?: completedPhrases(job.text)

    fun generate(mine: Lang, theirs: Lang, tone: Tone) {
        val s = situation.trim()
        if (s.isEmpty() || job.running) return
        final = null
        forPair = mine to theirs
        job.job = scope.launch {
            val text = job.run(engine, Prompts.phrases(s, mine, theirs, tone)) ?: return@launch
            val list = completedPhrases(text)
            when {
                list.isEmpty() -> job.fail("The model didn't return usable phrases. Try describing the situation in a few words.")
                else -> {
                    final = list
                    Log.i(TAG, "[interpreter] phrases ${mine.code}->${theirs.code} n=${list.size} gen=${job.stats?.generatedTokens} " +
                        "first=${list.first().translation.take(60)}")
                }
            }
        }
    }

    fun cancel() { job.job?.cancel() }
}
