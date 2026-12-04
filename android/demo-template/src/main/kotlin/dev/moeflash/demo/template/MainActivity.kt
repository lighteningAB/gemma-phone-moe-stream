package dev.moeflash.demo.template

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.util.Log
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
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.CancelButton
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.GenStatsFooter
import dev.moeflash.demokit.GenerationStatusLine
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import dev.moeflash.demokit.user

/**
 * One prompt box, one streamed answer.
 *
 * adb: am start -n dev.moeflash.demo.template/.MainActivity [--ez fake true]
 *        [--es prompt "text" | --es prompt_b64 <base64>] [--es model <name>] [--ei max_tokens N]
 * `--ez fake true` uses the canned-text engine (no model, no service needed). A prompt extra is
 * submitted at once. The finished answer is logged under the tag MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    /** a prompt handed in by intent, consumed by the screen */
    private var autoPrompt by mutableStateOf<AutoPrompt?>(null)

    data class AutoPrompt(val text: String, val model: String?, val maxTokens: Int)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this) // fake engine with --ez fake true, else the engine service
        readIntent(intent)
        setContent {
            AppTheme {
                PromptScreen(engine, autoPrompt) { autoPrompt = null }
            }
        }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        val text = intent.getStringExtra("prompt")
            ?: intent.getStringExtra("prompt_b64")?.let { String(Base64.decode(it, Base64.DEFAULT)) }
            ?: return
        autoPrompt = AutoPrompt(text, intent.getStringExtra("model"), intent.getIntExtra("max_tokens", 200))
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}

@Composable
fun PromptScreen(engine: Engine, autoPrompt: MainActivity.AutoPrompt?, onAutoPromptTaken: () -> Unit) {
    val engineState by rememberEngineState(engine)
    val gen = rememberGeneration(engine)
    var input by remember { mutableStateOf("") }

    fun send(text: String, model: String? = null, maxTokens: Int = 200) {
        gen.start(GenRequest(messages = listOf(user(text)), maxTokens = maxTokens, model = model)) { answer, stats ->
            Log.i("MoeDemo", "[template] done model=${stats.model} reason=${stats.stopReason} gen=${stats.generatedTokens} " +
                "decode_tps=%.2f prompt_tps=%.2f wait_ms=${stats.queueWaitMs} load_ms=${stats.loadMs} text=${answer.take(80).replace('\n', ' ')}"
                    .format(stats.decodeTps, stats.promptTps))
        }
    }
    LaunchedEffect(autoPrompt) {
        autoPrompt?.let { input = it.text; send(it.text, it.model, it.maxTokens); onAutoPromptTaken() }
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
