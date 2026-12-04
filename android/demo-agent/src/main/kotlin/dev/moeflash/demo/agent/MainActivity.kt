package dev.moeflash.demo.agent

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.engineFor

/**
 * Errand: an offline phone agent. The person types a request; Gemma plans tool steps as JSON;
 * each step becomes a card the person confirms; approved steps run as standard intents; the
 * results go back to the model for a short reply (two model turns at most).
 *
 * adb: am start -n dev.moeflash.demo.agent/.MainActivity
 *   --ez fake true        canned engine, no model needed (also turns autorun on unless --ez autorun false)
 *   --ez autorun true     run a request at once without tapping (sample 0 unless told otherwise)
 *   --ei sample N         which built-in request autorun uses (0-3)
 *   --es request_b64 B64  autorun this request instead (base64 UTF-8)
 *   --ez rehearse BOOL    autorun marks cards "rehearsed" instead of waiting for taps, so turn 2 runs
 *                         (default: same as autorun). Intents are never fired without a tap.
 * Log tag: MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private var autorun by mutableStateOf<AutoRun?>(null)

    data class AutoRun(val request: String, val sample: Int?, val rehearse: Boolean, val nonce: Long = System.nanoTime())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this)
        if (savedInstanceState == null) readIntent(intent, first = true)
        setContent {
            AppTheme {
                // Root Surface sets the default text colour (unstyled Text was black in dark theme).
                androidx.compose.material3.Surface(color = androidx.compose.material3.MaterialTheme.colorScheme.background) {
                    AgentScreen(engine, autorun) { autorun = null }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        readIntent(intent, first = false)
    }

    private fun readIntent(intent: Intent?, first: Boolean) {
        intent ?: return
        val fake = engine.isFake
        val custom = intent.getStringExtra("request_b64")?.let {
            try { String(Base64.decode(it, Base64.DEFAULT), Charsets.UTF_8).trim() } catch (e: IllegalArgumentException) { null }
        }?.takeIf { it.isNotEmpty() }
        val run = intent.getBooleanExtra("autorun", (fake && first) || custom != null)
        if (!run) return
        val rehearse = intent.getBooleanExtra("rehearse", true)
        val idx = intent.getIntExtra("sample", 0).coerceIn(0, Agent.samples.lastIndex)
        autorun = if (custom != null) AutoRun(custom, null, rehearse) else AutoRun(Agent.samples[idx].request, idx, rehearse)
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}
