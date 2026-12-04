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
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.filterIsInstance
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.ConcurrentHashMap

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
    /** jobs submitted through this client that have not ended, with the binder they were submitted on */
    private val outstanding = ConcurrentHashMap<Long, IEngineService>()
    /** incremented by [close]; a submit that returns after a close cancels its own job */
    @Volatile private var closeCount = 0

    private val conn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) {
            val svc = IEngineService.Stub.asInterface(binder)
            synchronized(this@MoeFlashClient) {
                // a reconnect after the service process was restarted brings a new binder
                val p = pending
                if (p != null && !p.complete(svc)) pending = CompletableDeferred(svc)
            }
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

    /**
     * Binds to the service if needed and returns its interface. Throws [EngineException] if the
     * service is not installed or does not answer within [CONNECT_TIMEOUT_MS] (it was stopped, or
     * its app is gone); the binding is then dropped, so the next call binds again from scratch.
     */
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
        return withTimeoutOrNull(CONNECT_TIMEOUT_MS) { d.await() } ?: run {
            synchronized(this) {
                // only if nobody replaced the binding in the meantime
                if (pending === d) {
                    if (bound) runCatching { app.unbindService(conn) }
                    bound = false
                    pending = null
                }
            }
            throw EngineException("engine service did not answer within ${CONNECT_TIMEOUT_MS / 1000} s; is the engine app installed and running?")
        }
    }

    /**
     * Submits a request and streams its events. The flow ends after [GenEvent.Done] and throws
     * [EngineException] on an engine error (including a job stopped by the service's memory guard, a
     * rejected request and a service that died or cannot be reached). Cancelling the collection
     * cancels the job, also when the cancellation arrives while the submit call is still in flight.
     * [close] cancels every job of this client that has not ended.
     */
    fun generate(req: Request): Flow<GenEvent> = callbackFlow {
        val svc = connect()
        val done = java.util.concurrent.atomic.AtomicBoolean(false)
        val cb = object : IResultCallback.Stub() {
            override fun onQueued(jobId: Long, position: Int) { trySend(GenEvent.Queued(jobId, position)) }
            override fun onStart(jobId: Long) { trySend(GenEvent.Started(jobId)) }
            override fun onToken(jobId: Long, text: String) { trySend(GenEvent.Token(text)) }
            override fun onDone(jobId: Long, stats: GenStats) { done.set(true); outstanding.remove(jobId); trySend(GenEvent.Done(stats)); close() }
            override fun onError(jobId: Long, message: String) { done.set(true); outstanding.remove(jobId); close(EngineException(message)) }
            override fun onThought(jobId: Long, text: String) { trySend(GenEvent.Thought(text)) }
        }
        // a rejected request (unknown model, both rawPrompt and messages) throws here
        // no callback arrives if the service process dies: end the flow instead of waiting forever
        val death = IBinder.DeathRecipient { if (!done.get()) close(EngineException("engine service died")) }
        runCatching { svc.asBinder().linkToDeath(death, 0) }.onFailure { throw EngineException("engine service died") }
        val closesBefore = closeCount
        val jobId = java.util.concurrent.atomic.AtomicLong(0) // 0 = not submitted (service ids start at 1)
        try {
            try {
                // The block is not cancellable, so the binder call always finishes and stores the
                // id. withContext itself still throws CancellationException afterwards if the
                // collector was cancelled meanwhile; the finally below then cancels the job, which
                // would otherwise run to the end with nobody listening.
                withContext(NonCancellable + Dispatchers.IO) {
                    val id = svc.submit(req, cb)
                    jobId.set(id)
                    if (!done.get()) outstanding[id] = svc
                    if (done.get()) outstanding.remove(id) // onDone/onError arrived between the two lines above
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) { // rejected request; RemoteException when the service is dead
                throw EngineException(e.message ?: e.toString())
            }
            // close() ran while the submit was in flight and could not know this job
            if (closeCount != closesBefore && !done.get()) runCatching { svc.cancel(jobId.get()) }
            awaitClose()
        } finally {
            runCatching { svc.asBinder().unlinkToDeath(death, 0) }
            val id = jobId.get()
            if (id != 0L) {
                outstanding.remove(id)
                if (!done.get()) runCatching { svc.cancel(id) }
            }
        }
    }.buffer(Channel.UNLIMITED)

    /** Answer text pieces only. */
    fun generateText(req: Request): Flow<String> = generate(req).filterIsInstance<GenEvent.Token>().map { it.text }

    /** The whole answer. */
    suspend fun complete(req: Request): String = generateText(req).toList().joinToString("")

    suspend fun cancel(jobId: Long) = call { it.cancel(jobId) }

    suspend fun status(): EngineStatus = call { it.status() }

    /** Models the service can load; pass [ModelInfo.name] as Request.model. */
    suspend fun listModels(): List<ModelInfo> = call { it.listModels().toList() }

    /** One binder call; a dead or unreachable service becomes an [EngineException]. */
    private suspend fun <T> call(block: (IEngineService) -> T): T = withContext(Dispatchers.IO) {
        val svc = connect()
        try {
            block(svc)
        } catch (e: android.os.RemoteException) {
            throw EngineException("engine service died")
        }
    }

    /** Ids of the jobs submitted through this client that have not ended yet. */
    fun outstandingJobs(): Set<Long> = outstanding.keys.toSet()

    /**
     * Cancels every job of this client that has not ended, then unbinds. Call it when the screen
     * that owns the client goes away; the order relative to cancelling your coroutines does not
     * matter. The client can be used again afterwards (it binds again on the next call).
     */
    override fun close() {
        closeCount++
        // before unbinding: a job left running here would block every other app until it ends
        for ((id, svc) in outstanding) {
            if (outstanding.remove(id) != null) runCatching { svc.cancel(id) }
        }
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
        /** how long [connect] waits for the service before it fails */
        const val CONNECT_TIMEOUT_MS = 10_000L
    }
}
