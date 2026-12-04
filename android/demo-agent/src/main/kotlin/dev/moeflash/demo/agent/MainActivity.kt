package dev.moeflash.demo.agent

import android.content.Intent
import android.content.res.Configuration
import android.os.Bundle
import android.util.Base64
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.DemoSurface
import dev.moeflash.demokit.EngineHolder
import dev.moeflash.demokit.retainedEngine

/**
 * Errand: an offline phone agent. The person types a request; Gemma plans tool steps as JSON;
 * each step becomes a card the person confirms; approved steps run as standard intents; the
 * app lists what really happened to each card (no second model turn). A comparison control runs the
 * same request on the 4B model and shows both plans side by side.
 *
 * adb: am start -n dev.moeflash.demo.agent/.MainActivity
 *   --ez fake true        canned engine, no model needed (also turns autorun on unless --ez autorun false)
 *   --ez autorun true     run a request at once without tapping (sample 0 unless told otherwise)
 *   --ei sample N         which built-in request autorun uses (0-3)
 *   --es request_b64 B64  autorun this request instead (base64 UTF-8)
 *   --ez rehearse BOOL    autorun marks cards "rehearsed" instead of waiting for taps, so turn 2 runs
 *                         (default true). Intents are never fired without a tap.
 *   --ez compare BOOL     autorun also plans the request on the small model afterwards (default false)
 * A run survives rotation and theme switches twice over: the manifest handles those changes in place, and the
 * run and both generations live in the kit's EngineHolder for anything that still recreates the activity.
 * Log tag: MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var holder: EngineHolder
    private var autorun by mutableStateOf<AutoRun?>(null)

    data class AutoRun(val request: String, val sample: Int?, val rehearse: Boolean, val compare: Boolean, val nonce: Long = System.nanoTime())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        holder = retainedEngine()   // engine, generations and the run survive a recreated activity
        if (savedInstanceState == null) readIntent(intent, first = true)
        setContent {
            AppTheme {
                // kit root surface: theme background and default text colour (plain Text was black in dark theme)
                DemoSurface { AgentScreen(holder, autorun) { autorun = null } }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        readIntent(intent, first = false)
    }

    private fun readIntent(intent: Intent?, first: Boolean) {
        intent ?: return
        val fake = holder.engine.isFake
        val custom = intent.getStringExtra("request_b64")?.let {
            try { String(Base64.decode(it, Base64.DEFAULT), Charsets.UTF_8).trim() } catch (e: IllegalArgumentException) { null }
        }?.takeIf { it.isNotEmpty() }
        val run = intent.getBooleanExtra("autorun", (fake && first) || custom != null)
        if (!run) return
        val rehearse = intent.getBooleanExtra("rehearse", true)
        val compare = intent.getBooleanExtra("compare", false)
        val idx = intent.getIntExtra("sample", 0).coerceIn(0, Agent.samples.lastIndex)
        autorun = if (custom != null) AutoRun(custom, null, rehearse, compare) else AutoRun(Agent.samples[idx].request, idx, rehearse, compare)
    }

    /** Rotation and light/dark are handled in place (manifest configChanges), so the screen does not even blink. */
    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        enableEdgeToEdge()   // system bar icons follow the new light/dark theme
    }

    // no engine.close() here: the holder closes it when the activity really finishes
}
