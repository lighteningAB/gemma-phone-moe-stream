package dev.moeflash.demokit

import android.app.Activity
import android.content.Context
import dev.moeflash.client.EngineException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONObject

/** One chat message. Roles: "system", "user", "assistant". */
data class Msg(val role: String, val content: String)

fun system(text: String) = Msg("system", text)
fun user(text: String) = Msg("user", text)
fun assistant(text: String) = Msg("assistant", text)

/**
 * One generation request. Set [messages] (formatted with the model's chat template) or [rawPrompt].
 *
 * Speed budget on the phone: the prompt is read at about 15 tokens/s and the answer written at 6-8
 * tokens/s (5-6 when the phone is hot). Where a person is waiting, keep the prompt under ~400 tokens
 * and [maxTokens] under ~200.
 */
data class GenRequest(
    val messages: List<Msg> = emptyList(),
    val rawPrompt: String? = null,
    val maxTokens: Int = 200,
    /** 0 or less = greedy */
    val temperature: Float = 0.7f,
    /** negative = random */
    val seed: Int = -1,
    /** generation ends before the first of these strings; the string itself is not delivered */
    val stop: List<String> = emptyList(),
    /** GBNF grammar; wins over [jsonSchema] */
    val grammar: String? = null,
    /** JSON schema; the answer is then exactly one JSON value that fits it (if maxTokens is enough to finish it) */
    val jsonSchema: String? = null,
    /** reuse the context of the previous job where the token prefix matches (multi-turn chat) */
    val cachePrompt: Boolean = true,
    /** a [ModelChoice.name]; null = the service's default model (the 26B MoE) */
    val model: String? = null,
    /** let the model reason first; the reasoning arrives as [GenUpdate.Thought], never inside [GenUpdate.Token] */
    val thinking: Boolean = false,
    /** what [FakeEngine] answers; ignored by the real engine. Required in fake mode for [grammar] requests. */
    val fakeResponse: String? = null,
    /** what [FakeEngine] "thinks" when [thinking] is set */
    val fakeThought: String? = null,
)

data class Stats(
    val promptTokens: Int,
    /** less than [promptTokens] when a cached prefix was reused */
    val promptTokensEvaluated: Int,
    /** includes [thoughtTokens] */
    val generatedTokens: Int,
    val thoughtTokens: Int,
    /** 0 when the whole prompt came from the cache */
    val promptTps: Double,
    val decodeTps: Double,
    val queueWaitMs: Long,
    /** time spent loading or switching the model for this job; 0 if it was already loaded */
    val loadMs: Long,
    val runMs: Long,
    /** "end", "length" (maxTokens reached), "stop" (a stop string) or "cancelled" */
    val stopReason: String,
    val model: String?,
)

/** Order: Queued (repeated when the position changes), optionally Loading, Started, Thought* / Token*, Done. */
sealed interface GenUpdate {
    /** jobs ahead of this one; 0 = next */
    data class Queued(val position: Int) : GenUpdate
    /** the service is loading the model this job needs */
    data class Loading(val model: String?) : GenUpdate
    /** the model starts reading the prompt */
    data object Started : GenUpdate
    data class Thought(val text: String) : GenUpdate
    /** answer text only: no markers, no thought text */
    data class Token(val text: String) : GenUpdate
    data class Done(val stats: Stats) : GenUpdate
}

enum class Heat { COOL, WARM, HOT }

data class EngineState(
    val fake: Boolean = false,
    /** false until the first answer from the service */
    val connected: Boolean = false,
    val loaded: Boolean = false,
    val loading: Boolean = false,
    val modelId: String? = null,
    val moeFlash: Boolean = false,
    /** a job is running */
    val busy: Boolean = false,
    /** jobs waiting behind the running one */
    val queueLength: Int = 0,
    val lastDecodeTps: Double = 0.0,
    val lastPromptTps: Double = 0.0,
    val batteryTempC: Float = 0f,
    /** PowerManager.THERMAL_STATUS_* */
    val thermalStatus: Int = 0,
    val memAvailableMb: Long = 0,
    val error: String? = null,
) {
    val heat: Heat
        get() = when {
            thermalStatus >= 3 || batteryTempC >= 43f -> Heat.HOT
            thermalStatus >= 1 || batteryTempC >= 38f -> Heat.WARM
            else -> Heat.COOL
        }
}

data class ModelChoice(
    /** pass as [GenRequest.model] */
    val name: String,
    /** true: the big MoE model streamed from flash; false: a dense model held in memory */
    val moeFlash: Boolean,
    val sizeBytes: Long,
    val isDefault: Boolean,
    val loaded: Boolean,
)

/**
 * What a demo app talks to. Two implementations: [ServiceEngine] (the installed engine service,
 * one job at a time across all apps) and [FakeEngine] (canned text, no model). Get one with
 * [engineFor]. Failures arrive as [EngineException] from the flow or the suspend call.
 */
interface Engine : AutoCloseable {
    val isFake: Boolean
    /** Cold flow: collecting submits the job, cancelling the collection cancels it. */
    fun generate(req: GenRequest): Flow<GenUpdate>
    suspend fun status(): EngineState
    suspend fun models(): List<ModelChoice>
}

/** Intent extra that selects the fake engine: `adb shell am start -n <pkg>/<activity> --ez fake true` */
const val EXTRA_FAKE = "fake"

/** The fake engine if the activity was started with `--ez fake true`, else the real service. */
fun engineFor(activity: Activity): Engine =
    if (activity.intent?.getBooleanExtra(EXTRA_FAKE, false) == true) FakeEngine() else ServiceEngine(activity)

fun engineFor(context: Context, fake: Boolean): Engine = if (fake) FakeEngine() else ServiceEngine(context)

/** The whole answer as one string. [onUpdate] sees every event (queue position, tokens, stats). */
suspend fun Engine.complete(req: GenRequest, onUpdate: (GenUpdate) -> Unit = {}): String {
    val sb = StringBuilder()
    generate(req).collect { u ->
        if (u is GenUpdate.Token) sb.append(u.text)
        onUpdate(u)
    }
    return sb.toString()
}

/**
 * Runs [req] with its output constrained to [schema] (a JSON schema whose root is an object) and
 * returns [parser] applied to the parsed object. The schema is not shown to the model: describe the
 * wanted fields in the prompt as well. Throws [EngineException] if the output is not complete JSON,
 * which happens when maxTokens is too small for the object.
 */
suspend fun <T> Engine.completeJson(
    req: GenRequest,
    schema: String,
    onUpdate: (GenUpdate) -> Unit = {},
    parser: (JSONObject) -> T,
): T {
    val text = complete(req.copy(jsonSchema = schema, grammar = null, thinking = false), onUpdate)
    val obj = try {
        JSONObject(text)
    } catch (e: Exception) {
        throw EngineException("model output is not complete JSON (raise maxTokens?): ${text.take(200)}")
    }
    return try {
        parser(obj)
    } catch (e: Exception) {
        throw EngineException("JSON did not have the expected shape: ${e.message}")
    }
}

/** Polls [Engine.status]; errors become an [EngineState] with [EngineState.error] set. */
fun Engine.statusFlow(periodMs: Long = 1000): Flow<EngineState> = flow {
    while (true) {
        emit(try { status() } catch (e: EngineException) { EngineState(fake = isFake, error = e.message) })
        delay(periodMs)
    }
}
