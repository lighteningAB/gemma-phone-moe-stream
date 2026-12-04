package dev.moeflash.demo.extract

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import java.time.LocalDate

/**
 * Anything to JSON: messy text in, a typed, validated record out.
 *
 * adb: am start -n dev.moeflash.demo.extract/.MainActivity [--ez fake true] [--ez autorun true]
 *        [--ei sample 0..5] [--es type receipt|event|contact|shipment|recipe] [--es text_b64 <base64>]
 * `autorun` starts at once with sample 0 (or the given sample / text), auto-detecting the type unless
 * `type` is set. Shared text (ACTION_SEND) lands in the input box. Results are logged under MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private lateinit var shelf: Shelf
    private var incoming by mutableStateOf<Incoming?>(null)

    data class Incoming(val text: String, val label: String, val type: DocType?, val autorun: Boolean)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        engine = engineFor(this)
        shelf = Shelf(this)
        readIntent(intent)
        setContent { AppTheme { App(engine, shelf, incoming) { incoming = null } } }
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); setIntent(intent); readIntent(intent) }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        val type = intent.getStringExtra("type")?.let { DocType.of(it) }
        val autorun = intent.getBooleanExtra("autorun", false)
        val shared = if (intent.action == Intent.ACTION_SEND) intent.getStringExtra(Intent.EXTRA_TEXT) else null
        val b64 = intent.getStringExtra("text_b64")?.let { runCatching { String(Base64.decode(it, Base64.DEFAULT)) }.getOrNull() }
        incoming = when {
            shared != null -> Incoming(shared, "Shared text", type, autorun)
            b64 != null -> Incoming(b64, "Your text", type, autorun)
            autorun || intent.hasExtra("sample") -> {
                val s = SAMPLES[intent.getIntExtra("sample", 0).coerceIn(0, SAMPLES.size - 1)]
                Incoming(s.text, s.label, type, autorun)
            }
            else -> null
        }
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }
}

/** One extraction: optional type detection, then the schema-constrained fill, then validation. */
@Stable
class Extraction(val classify: Generation, val fill: Generation) {
    var text by mutableStateOf(""); private set
    var label by mutableStateOf(""); private set
    var chosen by mutableStateOf<DocType?>(null); private set
    var type by mutableStateOf<DocType?>(null); private set
    var record by mutableStateOf<Record?>(null); private set
    var problem by mutableStateOf<String?>(null); private set
    var raw by mutableStateOf(""); private set
    var classifyStats by mutableStateOf<Stats?>(null); private set
    var fromShelf by mutableStateOf(false); private set
    var startedAt by mutableLongStateOf(0L); private set
    var stepStartedAt by mutableLongStateOf(0L); private set

    val running get() = classify.isRunning || fill.isRunning
    val failed get() = classify.phase == Phase.ERROR || fill.phase == Phase.ERROR || problem != null
    val stopped get() = classify.phase == Phase.CANCELLED || fill.phase == Phase.CANCELLED

    fun start(text: String, chosen: DocType?, label: String) {
        this.text = text; this.label = label; this.chosen = chosen
        type = null; record = null; problem = null; raw = ""; classifyStats = null; fromShelf = false
        startedAt = System.currentTimeMillis(); stepStartedAt = startedAt
        classify.reset(); fill.reset()
        val sample = SAMPLES.firstOrNull { it.text == text }
        if (chosen != null) { type = chosen; fill(chosen, sample); return }
        classify.start(classifyRequest(text, sample?.type ?: guessType(text))) { answer, stats ->
            classifyStats = stats
            val t = DocType.of(answer)
            Log.i("MoeDemo", "[extract] classify answer=$answer tokens=${stats.generatedTokens} prompt=${stats.promptTokens} run_ms=${stats.runMs}")
            if (t == null) problem = "The model answered \"$answer\" for the type. Pick the type yourself and try again."
            else { type = t; fill(t, sample) }
        }
    }

    private fun fill(t: DocType, sample: Sample?) {
        stepStartedAt = System.currentTimeMillis()
        val today = LocalDate.now()
        val fake = sample?.takeIf { it.type == t }?.fakeJson ?: fakeJsonFor(t)
        val src = text
        fill.start(extractRequest(t, src, today, fake)) { answer, stats ->
            raw = answer
            try {
                record = buildRecord(t, answer, src, today, stats.stopReason == "length")
            } catch (e: BadOutput) {
                problem = e.message
            }
            Log.i("MoeDemo", "[extract] fill type=${t.key} reason=${stats.stopReason} gen=${stats.generatedTokens} " +
                "prompt=${stats.promptTokens} evaluated=${stats.promptTokensEvaluated} decode_tps=%.2f doubts=%s json=%s"
                    .format(stats.decodeTps, record?.doubts.toString(), answer.replace('\n', ' ').take(300)))
        }
    }

    fun retry() { start(text, chosen, label) }

    fun cancel() { classify.cancel(); fill.cancel() }

    fun open(s: Saved) {
        cancel(); classify.reset(); fill.reset()
        text = s.source; label = "Saved"; chosen = s.type; type = s.type; raw = s.json; problem = null
        classifyStats = null; fromShelf = true
        record = try { buildRecord(s.type, s.json, s.source, LocalDate.now(), false) } catch (e: BadOutput) { problem = e.message; null }
    }
}

enum class Screen { DESK, WORK, SHELF }

@Composable
fun App(engine: Engine, shelf: Shelf, incoming: MainActivity.Incoming?, onIncomingTaken: () -> Unit) {
    val engineState by rememberEngineState(engine)
    val classify = rememberGeneration(engine)
    val fill = rememberGeneration(engine)
    val ex = remember(engine) { Extraction(classify, fill) }
    var screen by remember { mutableStateOf(Screen.DESK) }
    var input by remember { mutableStateOf(SAMPLES[0].text) }
    var inputLabel by remember { mutableStateOf(SAMPLES[0].label) }
    var chosen by remember { mutableStateOf<DocType?>(null) }

    LaunchedEffect(incoming) {
        val inc = incoming ?: return@LaunchedEffect
        input = inc.text; inputLabel = inc.label; chosen = inc.type
        if (inc.autorun) { ex.start(inc.text, inc.type, inc.label); screen = Screen.WORK } else screen = Screen.DESK
        onIncomingTaken()
    }

    BackHandler(enabled = screen != Screen.DESK) {
        if (screen == Screen.WORK) ex.cancel()
        screen = if (screen == Screen.WORK && ex.fromShelf) Screen.SHELF else Screen.DESK
    }

    when (screen) {
        Screen.DESK -> DeskScreen(
            engineState = engineState, input = input, chosen = chosen, savedCount = shelf.items.size, sampleLabel = inputLabel,
            onInput = { input = it; inputLabel = SAMPLES.firstOrNull { s -> s.text == it }?.label ?: "Your text" },
            onSample = { s -> input = s.text; inputLabel = s.label },
            onChoose = { chosen = it },
            onExtract = { ex.start(input.trim(), chosen, inputLabel); screen = Screen.WORK },
            onShelf = { screen = Screen.SHELF },
        )
        Screen.WORK -> WorkScreen(
            engineState = engineState, ex = ex, shelf = shelf,
            onBack = { ex.cancel(); screen = if (ex.fromShelf) Screen.SHELF else Screen.DESK },
        )
        Screen.SHELF -> ShelfScreen(
            shelf = shelf, onBack = { screen = Screen.DESK },
            onOpen = { ex.open(it); screen = Screen.WORK },
        )
    }
}
