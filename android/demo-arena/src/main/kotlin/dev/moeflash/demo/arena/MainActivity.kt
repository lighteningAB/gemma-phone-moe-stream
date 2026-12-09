package dev.moeflash.demo.arena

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
 * Small vs Big: one prompt, the 4B answers first, then the 26B, side by side; the person votes.
 *
 * adb: am start -n dev.moeflash.demo.arena/.MainActivity
 *        [--ez fake true]        canned answers, simulated timing, no engine needed
 *        [--ez autorun true]     run a built-in challenge at once (with --ei challenge N, 0-7, default 0)
 *        [--es prompt_b64 <b64>] run your own prompt at once
 *        [--ei max_tokens N]     token limit for your own prompt (default 180)
 * Finished answers are logged under the tag MoeDemo, and written whole to files/answer_small.txt and
 * files/answer_big.txt (readable with run-as on a debug build).
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private lateinit var tally: Tally
    private var autoRun by mutableStateOf<AutoRun?>(null)

    /** A run requested by intent: a built-in challenge by index, or a free prompt. */
    data class AutoRun(val challenge: Int, val prompt: String?, val maxTokens: Int = 180, val nonce: Long = System.nanoTime())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this)
        tally = Tally(this, engine.isFake)
        readIntent(intent)
        setContent {
            AppTheme {
                // Root Surface sets the default text colour (unstyled Text was black in dark theme).
                androidx.compose.material3.Surface(color = androidx.compose.material3.MaterialTheme.colorScheme.background) {
                    ArenaScreen(engine, tally, autoRun) { autoRun = null }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); setIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        val prompt = intent.getStringExtra("prompt_b64")?.let {
            runCatching { String(Base64.decode(it, Base64.DEFAULT)).trim() }.getOrNull()
        }?.takeIf { it.isNotEmpty() }
        val auto = intent.getBooleanExtra("autorun", false)
        if (prompt == null && !auto) return
        val index = intent.getIntExtra("challenge", 0).coerceIn(0, CHALLENGES.lastIndex)
        autoRun = AutoRun(index, prompt, intent.getIntExtra("max_tokens", 180).coerceIn(16, 4096))
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}
