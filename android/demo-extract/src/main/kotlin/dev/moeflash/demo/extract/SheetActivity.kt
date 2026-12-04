package dev.moeflash.demo.extract

import android.content.Intent
import android.os.Bundle
import android.util.Base64
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EXTRA_FAKE
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.retainedEngine
import dev.moeflash.demokit.rememberEngineState
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/**
 * The compact sheet over the calling app, for text shared to the app (ACTION_SEND text/plain) or
 * picked from the text-selection menu (ACTION_PROCESS_TEXT). It starts at once: type, fields as
 * they stream, the card, its next step. Nothing is handed to another app without a tap.
 *
 * adb: am start -n dev.moeflash.demo.extract/.SheetActivity [--ez fake true] [--ei sample 0..7 | --es text_b64 <base64>]
 *        [--es type <type>] [--ez compare true]
 */
class SheetActivity : ComponentActivity() {
    private lateinit var vm: ExtractState
    private lateinit var engine: Engine
    private var source by mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        overrideActivityTransition(OVERRIDE_TRANSITION_OPEN, 0, 0)
        overrideActivityTransition(OVERRIDE_TRANSITION_CLOSE, 0, 0)
        // the kit's retained holder: the engine, the jobs and this state survive rotation and theme switches
        val fake = intent.getBooleanExtra(EXTRA_FAKE, false)
        val holder = retainedEngine { engineFor(applicationContext, fake) }
        engine = holder.engine
        vm = holder.retained("extract") { ExtractState(holder.engine, holder.scope, Shelf.get(this)) }
        source = callerLabel()
        if (!vm.intentHandled) { vm.intentHandled = true; start(intent) }
        setContent { AppTheme { Sheet(vm, engine, source, onClose = { finish() }, onOpenApp = ::openApp) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent); setIntent(intent); source = callerLabel(); start(intent)
    }

    private fun start(i: Intent) {
        val (text, fromAdb) = readText(i)
        val sample = SAMPLES.firstOrNull { it.text == text }
        vm.ex.compareWhenDone = i.getBooleanExtra("compare", false)
        vm.ex.start(text.trim(), i.getStringExtra("type")?.let { DocType.of(it) }, sample?.label ?: "Shared text",
            logContent = sample != null || fromAdb)
    }

    /** The text, as a CharSequence first: styled text (bold, links) arrives as a Spanned, not a String. */
    private fun readText(i: Intent): Pair<String, Boolean> {
        when (i.action) {
            Intent.ACTION_PROCESS_TEXT -> i.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()?.takeIf { it.isNotBlank() }?.let { return it to false }
            Intent.ACTION_SEND -> i.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()?.takeIf { it.isNotBlank() }?.let { t ->
                val subject = i.getCharSequenceExtra(Intent.EXTRA_SUBJECT)?.toString()
                return (if (!subject.isNullOrBlank() && !t.contains(subject)) "$subject\n$t" else t) to false
            }
        }
        i.getStringExtra("text_b64")?.let { runCatching { String(Base64.decode(it, Base64.DEFAULT)) }.getOrNull() }
            ?.takeIf { it.isNotBlank() }?.let { return it to true }
        return SAMPLES[i.getIntExtra("sample", 0).coerceIn(0, SAMPLES.size - 1)].text to true
    }

    /** "From Chrome" when the caller can be named; package visibility may hide it, then null. */
    private fun callerLabel(): String? {
        val pkg = referrer?.takeIf { it.scheme == "android-app" }?.host ?: callingPackage ?: return null
        if (pkg == packageName) return null
        return runCatching { "From " + packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg, 0)) }.getOrNull()
    }

    private fun openApp() {
        startActivity(Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        finish()
    }
}

@Composable
private fun Sheet(vm: ExtractState, engine: Engine, source: String?, onClose: () -> Unit, onOpenApp: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val engineState by rememberEngineState(engine)
    val scope = rememberCoroutineScope()
    val snack = remember { SnackbarHostState() }
    fun say(msg: String?) { if (msg != null) scope.launch { snack.currentSnackbarData?.dismiss(); snack.showSnackbar(msg) } }

    var shown by remember { mutableStateOf(false) }
    val dragY = remember { Animatable(0f) }
    fun close() {
        if (!shown) return
        vm.ex.cancel()
        shown = false
        scope.launch { delay(230); onClose() }
    }
    BackHandler { close() }
    LaunchedEffect(Unit) { shown = true }

    val scrim by animateFloatAsState(if (shown) 0.42f else 0f, tween(260), label = "scrim")
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val maxSheet = maxHeight * 0.9f
        Box(
            Modifier.fillMaxSize().background(cs.scrim.copy(alpha = scrim))
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { close() }
                .semantics { contentDescription = "Close" },
        )
        AnimatedVisibility(
            visible = shown,
            modifier = Modifier.align(Alignment.BottomCenter).statusBarsPadding(),
            enter = slideInVertically(tween(340)) { it } + fadeIn(tween(200)),
            exit = slideOutVertically(tween(220)) { it } + fadeOut(tween(220)),
        ) {
            val dismissPx = with(LocalDensity.current) { 120.dp.toPx() }
            Surface(
                modifier = Modifier.fillMaxWidth().heightIn(max = maxSheet)
                    .offset { IntOffset(0, dragY.value.roundToInt()) }
                    .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {},
                shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
                color = cs.background,
                shadowElevation = 12.dp,
            ) {
                Box {
                    Column(Modifier.navigationBarsPadding()) {
                        Column(
                            Modifier.fillMaxWidth().draggable(
                                orientation = Orientation.Vertical,
                                state = rememberDraggableState { d -> scope.launch { dragY.snapTo((dragY.value + d).coerceAtLeast(0f)) } },
                                onDragStopped = { v -> if (dragY.value > dismissPx || v > 2500f) close() else dragY.animateTo(0f) },
                            ),
                        ) {
                            Box(Modifier.padding(top = 10.dp).align(Alignment.CenterHorizontally).size(36.dp, 4.dp).background(cs.outlineVariant, CircleShape))
                            Row(Modifier.fillMaxWidth().padding(start = 20.dp, end = 6.dp, top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text("Turn into JSON", style = MaterialTheme.typography.titleLarge, maxLines = 1)
                                    Text(listOfNotNull(source, "on this phone").joinToString(" · "),
                                        style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant, maxLines = 1)
                                }
                                IconButton(onClick = ::close) { Icon(Glyphs.Close, "Close", tint = cs.onSurfaceVariant) }
                            }
                            // on its own line: beside the title, "Ready · 7.1 tok/s · warm" squeezed the title onto two lines
                            EngineBadge(engineState, Modifier.padding(start = 20.dp, top = 6.dp))
                        }
                        Column(
                            Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp).padding(top = 10.dp, bottom = 12.dp),
                            verticalArrangement = Arrangement.spacedBy(14.dp),
                        ) {
                            ExtractionPane(vm.ex, engineState, vm.shelf, savedWhere = "Saved to the shelf in Anything to JSON", say = ::say)
                            androidx.compose.material3.TextButton(onClick = onOpenApp) { Text("Open Anything to JSON") }
                        }
                    }
                    SnackbarHost(snack, Modifier.align(Alignment.BottomCenter).navigationBarsPadding())
                }
            }
        }
    }
}
