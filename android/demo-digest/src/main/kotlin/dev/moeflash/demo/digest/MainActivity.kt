package dev.moeflash.demo.digest

import android.content.Intent
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.engineFor

/**
 * Notification digest: the 26B model sorts a morning of notifications into "needs you now",
 * "today" and "can wait", with one line each and a reply to copy where someone asked something.
 *
 * adb: am start -n dev.moeflash.demo.digest/.MainActivity [--ez fake true] [--ez autorun true]
 *        [--ez mine true] [--ei batch_size N]
 * `fake` uses the canned engine, `autorun` starts sorting the built-in sample morning at once
 * (`mine` sorts collected notifications instead, if access was granted). Results are logged under
 * the tag MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    /** bumped by each autorun intent; the screen starts a run when it changes */
    private var autorunToken by mutableIntStateOf(0)
    private var autorunMine by mutableStateOf(false)
    private var batchSize by mutableIntStateOf(BATCH_SIZE)
    private var access by mutableStateOf(false)
    private var collected by mutableStateOf<List<Notif>>(emptyList())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this)
        access = DigestListener.hasAccess(this)
        collected = NotificationStore.load(this)
        readIntent(intent, autorun = savedInstanceState == null)
        setContent {
            AppTheme {
                // Root Surface sets the default text colour (unstyled Text was black in dark theme).
                androidx.compose.material3.Surface(color = androidx.compose.material3.MaterialTheme.colorScheme.background) {
                DigestScreen(
                    engine = engine,
                    access = access,
                    collected = collected,
                    autorunToken = autorunToken,
                    autorunMine = autorunMine,
                    batchSize = batchSize,
                    onForgetCollected = { NotificationStore.clear(this); collected = emptyList() },
                    onReloadCollected = { collected = NotificationStore.load(this) },
                )
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        access = DigestListener.hasAccess(this)
        collected = NotificationStore.load(this)
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?, autorun: Boolean = true) {
        intent ?: return
        batchSize = intent.getIntExtra("batch_size", BATCH_SIZE).coerceIn(2, 8)
        if (autorun && intent.getBooleanExtra("autorun", false)) {
            autorunMine = intent.getBooleanExtra("mine", false)
            autorunToken++
        }
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}
