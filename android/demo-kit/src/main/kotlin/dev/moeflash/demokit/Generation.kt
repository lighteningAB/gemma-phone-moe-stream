package dev.moeflash.demokit

import androidx.compose.runtime.Composable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.State
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import dev.moeflash.client.EngineException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

enum class Phase {
    IDLE,
    /** waiting behind other jobs (see [Generation.queuePosition]) */
    QUEUED,
    /** the service is loading the model for this job */
    LOADING,
    /** the model is reading the prompt; nothing to show yet */
    PROMPT,
    THINKING,
    ANSWERING,
    DONE,
    CANCELLED,
    ERROR;

    val running get() = this == QUEUED || this == LOADING || this == PROMPT || this == THINKING || this == ANSWERING
}

/**
 * Compose state of one generation at a time: start it, read [text] while it streams, cancel it.
 * Create with [rememberGeneration]. All fields are snapshot state, so composables that read them
 * recompose as tokens arrive.
 */
@Stable
class Generation(private val engine: Engine, private val scope: CoroutineScope) {
    var phase by mutableStateOf(Phase.IDLE); private set
    /** the answer so far */
    var text by mutableStateOf(""); private set
    /** the model's reasoning so far (requests with thinking = true) */
    var thought by mutableStateOf(""); private set
    var queuePosition by mutableIntStateOf(0); private set
    /** set when the job ends normally or is cancelled by the service */
    var stats by mutableStateOf<Stats?>(null); private set
    var error by mutableStateOf<String?>(null); private set
    /** answer pieces received so far (roughly tokens) */
    var pieces by mutableIntStateOf(0); private set
    /** pieces per second since the first one; 0 until two have arrived */
    var liveTps by mutableStateOf(0.0); private set

    val isRunning get() = phase.running
    private var job: Job? = null

    /**
     * Cancels a running generation and starts [req]. [onDone] gets the full answer when it ends
     * normally. An exception thrown by [onDone] is logged (tag MoeDemo) and does not change the
     * phase: a finished generation stays [Phase.DONE].
     */
    fun start(req: GenRequest, onDone: (text: String, stats: Stats) -> Unit = { _, _ -> }) {
        job?.cancel()
        phase = Phase.QUEUED; text = ""; thought = ""; queuePosition = 0; stats = null; error = null; pieces = 0; liveTps = 0.0
        var firstAt = 0L
        job = scope.launch {
            try {
                engine.generate(req).collect { u ->
                    when (u) {
                        is GenUpdate.Queued -> { queuePosition = u.position; phase = Phase.QUEUED }
                        is GenUpdate.Loading -> phase = Phase.LOADING
                        GenUpdate.Started -> phase = Phase.PROMPT
                        is GenUpdate.Thought -> { thought += u.text; phase = Phase.THINKING }
                        is GenUpdate.Token -> {
                            text += u.text; phase = Phase.ANSWERING
                            val now = System.nanoTime()
                            if (pieces++ == 0) firstAt = now else liveTps = (pieces - 1) * 1e9 / (now - firstAt)
                        }
                        is GenUpdate.Done -> {
                            stats = u.stats
                            phase = if (u.stats.stopReason == "cancelled") Phase.CANCELLED else Phase.DONE
                            // The answer is complete whatever the app's callback does with it:
                            // a failure in there is the app's bug, not a failed generation.
                            if (phase == Phase.DONE) {
                                try {
                                    onDone(text, u.stats)
                                } catch (e: CancellationException) {
                                    throw e
                                } catch (e: Exception) {
                                    DemoLog.e("Generation: the onDone callback threw; the generation stays DONE", e)
                                }
                            }
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: EngineException) {
                error = e.message ?: "engine error"; phase = Phase.ERROR
            } catch (e: IllegalArgumentException) {
                error = e.message ?: "bad request"; phase = Phase.ERROR
            }
        }
    }

    /** Stops the running generation; the text received so far stays. */
    fun cancel() {
        if (!isRunning) return
        job?.cancel()
        phase = Phase.CANCELLED
    }

    /** Back to [Phase.IDLE] with everything cleared. */
    fun reset() {
        job?.cancel()
        phase = Phase.IDLE; text = ""; thought = ""; stats = null; error = null; pieces = 0; liveTps = 0.0
    }
}

/** A [Generation] tied to this composition: leaving the screen cancels the job. */
@Composable
fun rememberGeneration(engine: Engine): Generation {
    val scope = rememberCoroutineScope()
    return remember(engine) { Generation(engine, scope) }
}

/** Engine status, refreshed every [periodMs] while the composable is on screen. */
@Composable
fun rememberEngineState(engine: Engine, periodMs: Long = 1000): State<EngineState> =
    produceState(EngineState(fake = engine.isFake), engine, periodMs) {
        engine.statusFlow(periodMs).collect { value = it }
    }
