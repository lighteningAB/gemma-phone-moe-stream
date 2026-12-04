package dev.moeflash.demo.tutor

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
 * Step tutor: a problem goes in, a lesson comes out one step at a time.
 *
 * adb: am start -n dev.moeflash.demo.tutor/.MainActivity [--ez fake true] [--ez autorun true]
 *        [--ei sample 0..7] [--es problem_b64 <base64>] [--ez thinking false]
 * `--ez fake true` plays canned output (no engine needed). `--ez autorun true` runs the main scenario
 * without tapping: sample problem, scratchpad, lesson, a wrong answer marked by the model, an
 * explanation, then the remaining steps. Results are logged under the tag MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private var autorun by mutableStateOf<AutoRun?>(null)

    data class AutoRun(val sample: Int, val problem: String?, val thinking: Boolean, val id: Long = System.nanoTime())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this)
        readIntent(intent)
        setContent {
            AppTheme {
                // Root Surface sets the default text colour (unstyled Text was black in dark theme).
                androidx.compose.material3.Surface(color = androidx.compose.material3.MaterialTheme.colorScheme.background) {
                    TutorScreen(engine, autorun) { autorun = null }
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        val problem = intent.getStringExtra("problem_b64")?.let {
            runCatching { String(Base64.decode(it, Base64.DEFAULT)) }.getOrNull()
        }
        if (!intent.getBooleanExtra("autorun", false) && problem == null) return
        autorun = AutoRun(
            sample = intent.getIntExtra("sample", 0).coerceIn(0, SAMPLES.lastIndex),
            problem = problem?.takeIf { it.isNotBlank() },
            thinking = intent.getBooleanExtra("thinking", true),
        )
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}
