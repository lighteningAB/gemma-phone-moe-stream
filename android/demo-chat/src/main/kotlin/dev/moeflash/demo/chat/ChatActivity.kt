package dev.moeflash.demo.chat

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.util.Log
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.moeflash.client.GenEvent
import dev.moeflash.client.MoeFlashClient
import dev.moeflash.client.chatRequest
import dev.moeflash.client.rawRequest
import dev.moeflash.engine.Request
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Minimal multi-turn chat on top of the client library.
 *
 * adb hooks (extras): prompt_b64 (base64 UTF-8 text), raw (send as raw prompt instead of a chat
 * turn), max_tokens, temperature, cancel_after_ms (cancel that long after submitting), tag (log label),
 * model (ModelInfo.name), schema_b64 (JSON schema), grammar_b64 (GBNF), stop_b64 (stop strings, one per
 * line), thinking (boolean), system_b64 (system message), reset (boolean: forget the conversation first).
 * Events are logged under the logcat tag MoeDemo; the full answer as base64 in the "done" line.
 */
open class ChatActivity : Activity() {
    private val scope = CoroutineScope(Dispatchers.Main + SupervisorJob())
    private lateinit var client: MoeFlashClient
    private lateinit var transcript: TextView
    private lateinit var info: TextView
    private lateinit var scroll: ScrollView
    private val history = ArrayList<Pair<String, String>>()
    private var running: Job? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        client = MoeFlashClient(this)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 32, 32, 32) }
        info = TextView(this).apply { textSize = 12f; text = "Ready" }
        root.addView(info)
        transcript = TextView(this).apply { textSize = 15f; setTextIsSelectable(true) }
        scroll = ScrollView(this).apply { addView(transcript, MATCH_PARENT, WRAP_CONTENT) }
        root.addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
        val row = LinearLayout(this)
        val input = EditText(this).apply { hint = "Message"; maxLines = 4 }
        row.addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        row.addView(Button(this).apply {
            text = "Send"
            setOnClickListener {
                val t = input.text.toString().trim()
                if (t.isNotEmpty() && running?.isActive != true) { input.setText(""); sendChat(t, 512, 0.7f) }
            }
        })
        row.addView(Button(this).apply { text = "Stop"; setOnClickListener { running?.cancel() } })
        root.addView(row)
        setContentView(root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        handleExtras(intent)
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); handleExtras(intent) }

    private fun handleExtras(intent: Intent?) {
        val b64 = intent?.getStringExtra("prompt_b64") ?: return
        val text = String(Base64.decode(b64, Base64.DEFAULT))
        val maxTokens = intent.getIntExtra("max_tokens", 128)
        val temp = intent.getFloatExtra("temperature", 0f)
        val cancelAfter = intent.getIntExtra("cancel_after_ms", 0)
        val tag = intent.getStringExtra("tag") ?: "auto"
        fun b64(key: String) = intent.getStringExtra(key)?.let { String(Base64.decode(it, Base64.DEFAULT)) }
        val extra: Request.() -> Unit = {
            model = intent.getStringExtra("model")
            jsonSchema = b64("schema_b64")
            grammar = b64("grammar_b64")
            stop = b64("stop_b64")?.lines()?.filter { it.isNotEmpty() }?.toTypedArray()
            thinking = intent.getBooleanExtra("thinking", false)
        }
        running?.cancel()
        if (intent.getBooleanExtra("reset", false)) history.clear()
        if (intent.getBooleanExtra("raw", false)) {
            transcript.append("[raw prompt, ${text.length} chars]\n\nModel: ")
            run(rawRequest(text, maxTokens, temp).apply(extra), tag, null)
        } else {
            b64("system_b64")?.let { if (history.isEmpty()) history += "system" to it }
            sendChat(text, maxTokens, temp, tag, extra)
        }
        if (cancelAfter > 0) {
            val job = running
            scope.launch { delay(cancelAfter.toLong()); Log.i(TAG, "[$tag] cancelling from the client"); job?.cancel() }
        }
    }

    private fun sendChat(text: String, maxTokens: Int, temp: Float, tag: String = "chat", extra: Request.() -> Unit = {}) {
        history += "user" to text
        transcript.append("You: $text\n\nModel: ")
        run(chatRequest(history, maxTokens, temp).apply(extra), tag, history.size)
    }

    private fun run(req: Request, tag: String, historyAt: Int?) {
        running = scope.launch {
            val answer = StringBuilder()
            val thought = StringBuilder()
            var tokens = 0
            var startedAt = 0L
            try {
                client.generate(req).collect { ev ->
                    when (ev) {
                        is GenEvent.Queued -> {
                            info.text = if (ev.position == 0) "Job ${ev.jobId}: next in line" else "Job ${ev.jobId}: waiting, ${ev.position} ahead in the queue"
                            Log.i(TAG, "[$tag] job ${ev.jobId} queued, position ${ev.position}")
                        }
                        is GenEvent.Started -> {
                            startedAt = System.nanoTime()
                            info.text = "Job ${ev.jobId}: reading the prompt"
                            Log.i(TAG, "[$tag] job ${ev.jobId} started")
                        }
                        is GenEvent.Token -> {
                            if (tokens++ == 0) Log.i(TAG, "[$tag] first token")
                            answer.append(ev.text)
                            transcript.append(ev.text)
                            info.text = "Generating, %.1f s".format((System.nanoTime() - startedAt) / 1e9)
                            scroll.post { scroll.fullScroll(ScrollView.FOCUS_DOWN) }
                        }
                        is GenEvent.Thought -> {
                            thought.append(ev.text)
                            info.text = "Thinking, %.1f s".format((System.nanoTime() - startedAt) / 1e9)
                        }
                        is GenEvent.Done -> {
                            val s = ev.stats
                            info.text = "%.2f tok/s (%d tokens, prompt %.1f tok/s, waited %.1f s, %s)".format(
                                s.decodeTps, s.generatedTokens, s.promptTps, s.queueWaitMs / 1000.0, s.stopReason)
                            Log.i(TAG, "[$tag] done reason=${s.stopReason} gen=${s.generatedTokens} decode_tps=%.2f prompt_tps=%.2f prompt_tokens=${s.promptTokensEvaluated}/${s.promptTokens} wait_ms=${s.queueWaitMs} run_ms=${s.runMs} hit=%.3f rss_kb=${s.rssKb} model=${s.model} load_ms=${s.loadMs} thought_tokens=${s.thoughtTokens} text=${answer.toString().take(60).replace('\n', ' ')}"
                                .format(s.decodeTps, s.promptTps, s.poolHitRate))
                            Log.i(TAG, "[$tag] answer_b64=${Base64.encodeToString(answer.toString().toByteArray(), Base64.NO_WRAP)}")
                            if (thought.isNotEmpty()) Log.i(TAG, "[$tag] thought_b64=${Base64.encodeToString(thought.toString().toByteArray(), Base64.NO_WRAP)}")
                        }
                    }
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                info.text = "Stopped"
                Log.i(TAG, "[$tag] collection cancelled after $tokens pieces")
                throw e
            } catch (e: Exception) {
                info.text = "Error: ${e.message}"
                Log.e(TAG, "[$tag] error: ${e.message}")
            } finally {
                transcript.append("\n\n")
                if (historyAt != null && history.size == historyAt) {
                    if (answer.isNotEmpty()) history += "assistant" to answer.toString() else history.removeAt(history.size - 1)
                }
            }
        }
    }

    override fun onDestroy() { scope.cancel(); client.close(); super.onDestroy() }

    companion object { const val TAG = "MoeDemo" }
}

/** Runs in the process ":second", see the manifest. */
class SecondClientActivity : ChatActivity()
