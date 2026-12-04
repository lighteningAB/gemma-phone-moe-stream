package dev.moeflash.demokit

import android.content.Context
import dev.moeflash.client.GenEvent
import dev.moeflash.client.MoeFlashClient
import dev.moeflash.engine.ChatMessage
import dev.moeflash.engine.Request
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.launch

/** [Engine] backed by the installed engine service (package dev.moeflash.engine). */
class ServiceEngine(context: Context) : Engine {
    /** the underlying AIDL client, for anything the kit does not cover */
    val client = MoeFlashClient(context)
    override val isFake = false

    override fun generate(req: GenRequest): Flow<GenUpdate> = channelFlow {
        require(req.messages.isEmpty() != (req.rawPrompt == null)) { "set exactly one of messages and rawPrompt" }
        var started = false
        var jobId = 0L
        // While the job is next in line the service may be loading its model: report that.
        val poll = launch {
            var told = false
            while (!started) {
                delay(400)
                val s = runCatching { client.status() }.getOrNull() ?: continue
                if (!started && !told && s.loading && s.currentJobId == jobId) { told = true; send(GenUpdate.Loading(s.modelId)) }
            }
        }
        client.generate(req.toRequest()).collect { ev ->
            when (ev) {
                is GenEvent.Queued -> { jobId = ev.jobId; send(GenUpdate.Queued(ev.position)) }
                is GenEvent.Started -> { started = true; poll.cancel(); send(GenUpdate.Started) }
                is GenEvent.Thought -> send(GenUpdate.Thought(ev.text))
                is GenEvent.Token -> send(GenUpdate.Token(ev.text))
                is GenEvent.Done -> {
                    val s = ev.stats
                    send(GenUpdate.Done(Stats(
                        promptTokens = s.promptTokens, promptTokensEvaluated = s.promptTokensEvaluated,
                        generatedTokens = s.generatedTokens, thoughtTokens = s.thoughtTokens,
                        promptTps = s.promptTps, decodeTps = s.decodeTps, queueWaitMs = s.queueWaitMs,
                        loadMs = s.loadMs, runMs = s.runMs, stopReason = s.stopReason, model = s.model,
                    )))
                }
            }
        }
        poll.cancel()
    }

    override suspend fun status(): EngineState {
        val s = client.status()
        return EngineState(
            fake = false, connected = true, loaded = s.loaded, loading = s.loading, modelId = s.modelId,
            moeFlash = s.moeFlash, busy = s.currentJobId != 0L, queueLength = s.queueLength,
            lastDecodeTps = s.lastDecodeTps, lastPromptTps = s.lastPromptTps, batteryTempC = s.batteryTempC,
            thermalStatus = s.thermalStatus, memAvailableMb = s.memAvailableKb / 1024, error = s.lastError,
        )
    }

    override suspend fun models(): List<ModelChoice> =
        client.listModels().map { ModelChoice(it.name, it.moeFlash, it.sizeBytes, it.isDefault, it.loaded) }

    override fun close() = client.close()

    private fun GenRequest.toRequest() = Request().also { r ->
        r.rawPrompt = rawPrompt
        r.messages = if (rawPrompt != null) null else messages.map { m -> ChatMessage().apply { role = m.role; content = m.content } }.toTypedArray()
        r.maxTokens = maxTokens
        r.temperature = temperature
        r.seed = seed
        r.stop = stop.takeIf { it.isNotEmpty() }?.toTypedArray()
        r.grammar = grammar
        r.jsonSchema = jsonSchema
        r.cachePrompt = cachePrompt
        r.model = model
        r.thinking = thinking
    }
}
