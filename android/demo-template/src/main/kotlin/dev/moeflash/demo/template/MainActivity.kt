package dev.moeflash.demo.template

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.CancelButton
import dev.moeflash.demokit.DemoLog
import dev.moeflash.demokit.DemoSurface
import dev.moeflash.demokit.EngineHolder
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.GenStatsFooter
import dev.moeflash.demokit.GenerationStatusLine
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.retainedEngine
import dev.moeflash.demokit.user
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * One prompt box, one streamed answer.
 *
 * adb: am start -n dev.moeflash.demo.template/.MainActivity [--ez fake true]
 *        [--es prompt "text" | --es prompt_b64 <base64>] [--es model <name>] [--ei max_tokens N]
 *        [--es fake_response_b64 <base64>] [--ei finish_after_ms N] [--ei cancel_after_ms N]
 * `--ez fake true` uses the canned-text engine (no model, no service needed). A prompt extra is
 * submitted at once; `fake_response_b64` is what the fake engine answers to it. The finished answer is logged under the tag MoeDemo. `finish_after_ms` closes
 * the activity N ms after the intent arrived, `cancel_after_ms` stops the generation N ms after it was
 * submitted (0 = while the submit call is in flight); test hooks: the job must end as cancelled.
 *
 * The engine, the generation and the input text live in an [EngineHolder], so they survive
 * rotation and a light/dark switch; the holder closes the engine when the activity finishes.
 */
class MainActivity : ComponentActivity() {
    /** a prompt handed in by intent, consumed by the screen */
    private var autoPrompt by mutableStateOf<AutoPrompt?>(null)

    data class AutoPrompt(val text: String, val model: String?, val maxTokens: Int, val cancelAfterMs: Int = -1, val fakeResponse: String? = null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val holder = retainedEngine() // fake engine with --ez fake true, else the engine service
        if (savedInstanceState == null) readIntent(intent) // not again after a configuration change
        setContent {
            AppTheme {
                DemoSurface {
                    PromptScreen(holder, autoPrompt) { autoPrompt = null }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        val finishAfter = intent.getIntExtra("finish_after_ms", -1)
        if (finishAfter >= 0) window.decorView.postDelayed({ finish() }, finishAfter.toLong())
        val text = intent.getStringExtra("prompt")
            ?: intent.getStringExtra("prompt_b64")?.let { String(Base64.decode(it, Base64.DEFAULT)) }
            ?: return
        autoPrompt = AutoPrompt(text, intent.getStringExtra("model"), intent.getIntExtra("max_tokens", 200), intent.getIntExtra("cancel_after_ms", -1),
            intent.getStringExtra("fake_response_b64")?.let { String(Base64.decode(it, Base64.DEFAULT)) })
    }
}

@Composable
fun PromptScreen(holder: EngineHolder, autoPrompt: MainActivity.AutoPrompt?, onAutoPromptTaken: () -> Unit) {
    val engineState by rememberEngineState(holder.engine)
    val gen = holder.generation()                                     // keeps streaming across recreation
    var input by holder.retained("input") { mutableStateOf("") }      // `remember` would lose it

    fun send(text: String, model: String? = null, maxTokens: Int = 200, fakeResponse: String? = null) {
        gen.start(GenRequest(messages = listOf(user(text)), maxTokens = maxTokens, model = model, fakeResponse = fakeResponse)) { answer, stats ->
            // DemoLog never treats the message as a format string, so a '%' in the answer is harmless
            DemoLog.i("[template] done model=${stats.model} reason=${stats.stopReason} gen=${stats.generatedTokens} " +
                "decode_tps=${DemoLog.num(stats.decodeTps)} prompt_tps=${DemoLog.num(stats.promptTps)} " +
                "wait_ms=${stats.queueWaitMs} load_ms=${stats.loadMs} text=${DemoLog.oneLine(answer)}")
        }
    }
    LaunchedEffect(autoPrompt) {
        autoPrompt?.let {
            input = it.text; send(it.text, it.model, it.maxTokens, it.fakeResponse)
            // in the holder's scope: this effect is cancelled as soon as the prompt is taken
            if (it.cancelAfterMs >= 0) holder.scope.launch { delay(it.cancelAfterMs.toLong()); gen.cancel() }
            onAutoPromptTaken()
        }
    }

    Scaffold { insets ->
        Column(
            Modifier.fillMaxSize().padding(insets).imePadding().padding(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Ask the phone", style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                EngineStatusChip(engineState)
            }
            Column(Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState())) {
                StreamingText(gen.text, streaming = gen.isRunning, style = MaterialTheme.typography.bodyLarge)
            }
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                GenerationStatusLine(gen)
                GenStatsFooter(gen.stats)
            }
            OutlinedTextField(
                value = input, onValueChange = { input = it },
                modifier = Modifier.fillMaxWidth(), placeholder = { Text("Type a question") }, maxLines = 4,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                Spacer(Modifier.weight(1f))
                CancelButton(gen)
                Button(onClick = { send(input.trim()) }, enabled = input.isNotBlank() && !gen.isRunning) { Text("Ask") }
            }
        }
    }
}
