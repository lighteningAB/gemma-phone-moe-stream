package dev.moeflash.client

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import dev.moeflash.engine.ChatMessage
import dev.moeflash.engine.EngineStatus
import dev.moeflash.engine.GenStats
import dev.moeflash.engine.IEngineService
import dev.moeflash.engine.IResultCallback
import dev.moeflash.engine.ModelInfo
import dev.moeflash.engine.Request
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.withContext

class EngineException(message: String) : Exception(message)

sealed interface GenEvent {
    /** position = jobs ahead of this one (0 = next). Sent at submit and when the position changes. */
    data class Queued(val jobId: Long, val position: Int) : GenEvent
    data class Started(val jobId: Long) : GenEvent
    /** Answer text only: no channel markers, no special tokens, no thought text. */
    data class Token(val text: String) : GenEvent
    /** Text of the model's thought channel; only for requests with thinking = true. */
    data class Thought(val text: String) : GenEvent
    data class Done(val stats: GenStats) : GenEvent
}

/** [model]: a ModelInfo.name from [MoeFlashClient.listModels]; null = the service's default model. */
fun chatRequest(messages: List<Pair<String, String>>, maxTokens: Int = 256, temperature: Float = 0.7f, model: String? = null) = Request().apply {
    this.messages = messages.map { (r, c) -> ChatMessage().apply { role = r; content = c } }.toTypedArray()
    this.maxTokens = maxTokens
    this.temperature = temperature
    this.model = model
    cachePrompt = true
}

fun rawRequest(prompt: String, maxTokens: Int = 256, temperature: Float = 0.7f, model: String? = null) = Request().apply {
    rawPrompt = prompt
    this.maxTokens = maxTokens
    this.temperature = temperature
    this.model = model
}

/**
 * Client for the moe-flash engine service (package dev.moeflash.engine). Binds on first use.
 * Any number of clients and apps can submit at once; the service runs the jobs one at a time.
 */
class MoeFlashClient(context: Context) : AutoCloseable {
    private val app = context.applicationContext
    private var pending: CompletableDeferred<IEngineService>? = null
    private var bound = false

    private val conn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
            synchronized(this@MoeFlashClient) { pending }?.complete(IEngineService.Stub.asInterface(binder))
        }
        override fun onServiceDisconnected(name: ComponentName) {
            // the service process died: the next call waits for the system to reconnect
            synchronized(this@MoeFlashClient) { pending = CompletableDeferred() }
        }
        override fun onBindingDied(name: ComponentName) {
            // the service app was reinstalled or removed: this binding never comes back. Drop it so
            // the next call binds again, and fail whoever is waiting on it.
            synchronized(this@MoeFlashClient) {
                if (bound) runCatching { app.unbindService(this) }
                bound = false
                pending?.completeExceptionally(EngineException("engine service was updated or removed; try again"))
                pending = null
            }
        }
        override fun onNullBinding(name: ComponentName) {
            synchronized(this@MoeFlashClient) { pending }?.completeExceptionally(EngineException("engine service refused the binding"))
        }
    }

    /** Binds to the service if needed and returns its interface. */
    suspend fun connect(): IEngineService {
        val d = synchronized(this) {
            pending ?: CompletableDeferred<IEngineService>().also {
                pending = it
                val intent = Intent(ACTION_BIND).setPackage(ENGINE_PACKAGE)
                bound = app.bindService(intent, conn, Context.BIND_AUTO_CREATE)
                if (!bound) {
                    pending = null
                    it.completeExceptionally(EngineException("engine service not installed or binding not permitted"))
                }
            }
        }
        return d.await()
    }

    /**
     * Submits a request and streams its events. The flow ends after [GenEvent.Done] and throws
     * [EngineException] on an engine error (including a job stopped by the service's memory guard, a
     * rejected request and a service that died). Cancelling the collection cancels the job.
     */
    fun generate(req: Request): Flow<GenEvent> = callbackFlow {
        val svc = connect()
        var finished = false
        val cb = object : IResultCallback.Stub() {
            override fun onQueued(jobId: Long, position: Int) { trySend(GenEvent.Queued(jobId, position)) }
            override fun onStart(jobId: Long) { trySend(GenEvent.Started(jobId)) }
            override fun onToken(jobId: Long, text: String) { trySend(GenEvent.Token(text)) }
            override fun onDone(jobId: Long, stats: GenStats) { finished = true; trySend(GenEvent.Done(stats)); close() }
            override fun onError(jobId: Long, message: String) { finished = true; close(EngineException(message)) }
            override fun onThought(jobId: Long, text: String) { trySend(GenEvent.Thought(text)) }
        }
        // a rejected request (unknown model, both rawPrompt and messages) throws here
        // no callback arrives if the service process dies: end the flow instead of waiting forever
        val death = IBinder.DeathRecipient { if (!finished) close(EngineException("engine service died")) }
        runCatching { svc.asBinder().linkToDeath(death, 0) }.onFailure { throw EngineException("engine service died") }
        val id = try {
            withContext(Dispatchers.IO) { svc.submit(req, cb) }
        } catch (e: CancellationException) {
            throw e
        } catch (e: RuntimeException) {
            throw EngineException(e.message ?: e.toString())
        }
        awaitClose {
            runCatching { svc.asBinder().unlinkToDeath(death, 0) }
            if (!finished) runCatching { svc.cancel(id) }
        }
    }.buffer(Channel.UNLIMITED)

    /** Answer text pieces only. */
    fun generateText(req: Request): Flow<String> = generate(req).filterIsInstance<GenEvent.Token>().map { it.text }

    /** The whole answer. */
    suspend fun complete(req: Request): String = generateText(req).toList().joinToString("")

    suspend fun cancel(jobId: Long) = withContext(Dispatchers.IO) { connect().cancel(jobId) }

    suspend fun status(): EngineStatus = withContext(Dispatchers.IO) { connect().status() }

    /** Models the service can load; pass [ModelInfo.name] as Request.model. */
    suspend fun listModels(): List<ModelInfo> = withContext(Dispatchers.IO) { connect().listModels().toList() }

    override fun close() {
        synchronized(this) {
            if (bound) runCatching { app.unbindService(conn) }
            bound = false
            pending = null
        }
    }

    companion object {
        const val ENGINE_PACKAGE = "dev.moeflash.engine"
        const val ACTION_BIND = "dev.moeflash.engine.BIND"
        const val PERMISSION = "dev.moeflash.engine.permission.BIND_ENGINE"
    }
}
