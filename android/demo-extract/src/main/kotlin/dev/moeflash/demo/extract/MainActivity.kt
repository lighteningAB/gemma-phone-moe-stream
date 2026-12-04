package dev.moeflash.demo.extract

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import dev.moeflash.demokit.DemoSurface
import dev.moeflash.demokit.EXTRA_FAKE
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.retainedEngine
import dev.moeflash.demokit.rememberEngineState

/**
 * Anything to JSON, the full app: samples, the input slip, the record, the saved shelf.
 * Shared text and the text-selection menu open [SheetActivity] instead, over the calling app.
 *
 * adb: am start -n dev.moeflash.demo.extract/.MainActivity [--ez fake true] [--ez autorun true]
 *        [--ei sample 0..7] [--es type receipt|event|contact|shipment|recipe] [--es text_b64 <base64>]
 *        [--ez compare true]
 * `autorun` starts at once with sample 0 (or the given sample / text); the type comes from the
 * rules, or the model when they are unsure, unless `type` is set. `compare` then runs the same text
 * on the small model. Autorun happens once per launch, not again on rotation or a theme switch.
 */
class MainActivity : ComponentActivity() {
    private lateinit var vm: ExtractState
    private lateinit var engine: Engine

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // the kit's retained holder: the engine, the jobs and this state survive rotation and theme switches
        val fake = intent.getBooleanExtra(EXTRA_FAKE, false)
        val holder = retainedEngine { engineFor(applicationContext, fake) }
        engine = holder.engine
        vm = holder.retained("extract") { ExtractState(holder.engine, holder.scope, Shelf.get(this)) }
        if (!vm.intentHandled) { vm.intentHandled = true; readIntent(intent) }
        setContent { AppTheme { DemoSurface { App(vm, engine) } } }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); setIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent) {
        val type = intent.getStringExtra("type")?.let { DocType.of(it) }
        val autorun = intent.getBooleanExtra("autorun", false)
        val b64 = intent.getStringExtra("text_b64")?.let { runCatching { String(Base64.decode(it, Base64.DEFAULT)) }.getOrNull() }
        val (text, label) = when {
            !b64.isNullOrBlank() -> b64 to "Your text"
            autorun || intent.hasExtra("sample") -> SAMPLES[intent.getIntExtra("sample", 0).coerceIn(0, SAMPLES.size - 1)].let { it.text to it.label }
            else -> return
        }
        vm.input = text; vm.inputLabel = label; vm.chosen = type
        if (autorun) {
            vm.ex.compareWhenDone = intent.getBooleanExtra("compare", false)
            vm.ex.start(text.trim(), type, label, logContent = true)
            vm.screen = Screen.WORK
        } else vm.screen = Screen.DESK
    }
}

@Composable
fun App(vm: ExtractState, engine: Engine) {
    val engineState by rememberEngineState(engine)
    val ex = vm.ex
    val shelf = vm.shelf

    BackHandler(enabled = vm.screen != Screen.DESK) {
        if (vm.screen == Screen.WORK) ex.cancel()
        vm.screen = if (vm.screen == Screen.WORK && ex.fromShelf) Screen.SHELF else Screen.DESK
    }

    when (vm.screen) {
        Screen.DESK -> DeskScreen(
            engineState = engineState, input = vm.input, chosen = vm.chosen, savedCount = shelf.items.size, sampleLabel = vm.inputLabel,
            onInput = { vm.input = it; vm.inputLabel = SAMPLES.firstOrNull { s -> s.text == it }?.label ?: "Your text" },
            onSample = { s -> vm.input = s.text; vm.inputLabel = s.label },
            onChoose = { vm.chosen = it },
            onExtract = { ex.start(vm.input.trim(), vm.chosen, vm.inputLabel); vm.screen = Screen.WORK },
            onShelf = { vm.screen = Screen.SHELF },
        )
        Screen.WORK -> WorkScreen(
            engineState = engineState, ex = ex, shelf = shelf,
            onBack = { ex.cancel(); vm.screen = if (ex.fromShelf) Screen.SHELF else Screen.DESK },
        )
        Screen.SHELF -> ShelfScreen(
            shelf = shelf, onBack = { vm.screen = Screen.DESK },
            onOpen = { ex.open(it); vm.screen = Screen.WORK },
        )
    }
}
