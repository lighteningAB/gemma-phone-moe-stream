package dev.moeflash.demo.share

import android.os.SystemClock
import android.util.Log
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenStatsFooter
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@Composable
fun ShareSheet(
    engine: Engine,
    incoming: Incoming,
    autoRun: AutoRun?,
    simulateOtherApp: Boolean,
    onClose: () -> Unit,
    onCopy: (String) -> Unit,
    onShare: (String) -> Unit,
    onReplace: ((String) -> Unit)?,
) {
    val engineState by rememberEngineState(engine)
    val gen = rememberGeneration(engine)
    val scope = rememberCoroutineScope()
    val clipped = remember(incoming.raw) { clip(incoming.raw) }

    var selected by remember { mutableStateOf<Action?>(null) }
    var tone by remember { mutableStateOf(autoRun?.tone ?: Tone.CLEARER) }
    var lang by remember { mutableStateOf(autoRun?.lang ?: Lang.SPANISH) }
    // what the shown result was made with (the chips may have moved on)
    var ran by remember { mutableStateOf<Triple<Action, Tone, Lang>?>(null) }
    var runStartedAt by remember { mutableLongStateOf(0L) }

    var shown by remember { mutableStateOf(false) }
    val dragY = remember { Animatable(0f) }
    fun close() {
        if (!shown) return
        gen.cancel()
        shown = false
        scope.launch { delay(230); onClose() }
    }
    BackHandler { close() }

    fun run(a: Action) {
        selected = a
        ran = Triple(a, tone, lang)
        runStartedAt = SystemClock.elapsedRealtime()
        val req = buildRequest(a, tone, lang, clipped.text, incoming.isSample)
        gen.start(req) { text, stats ->
            Log.i("MoeDemo", "[share] done action=${a.id} model=${stats.model} reason=${stats.stopReason} gen=${stats.generatedTokens} " +
                "prompt=${stats.promptTokens} decode_tps=%.2f prompt_tps=%.2f wait_ms=${stats.queueWaitMs} text=%s"
                    .format(stats.decodeTps, stats.promptTps, text.take(80).replace('\n', ' ')))
        }
    }

    LaunchedEffect(Unit) {
        shown = true
        if (autoRun != null) {
            if (simulateOtherApp) {
                // fake mode: a short job from "another app" goes first, so the queue shows on screen
                launch { runCatching { engine.generate(otherAppRequest()).collect {} } }
                delay(350)
            } else delay(450)
            run(autoRun.action)
        }
    }

    val scrimAlpha by animateFloatAsState(if (shown) 0.42f else 0f, tween(260), label = "scrim")
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val maxSheet = maxHeight * 0.92f
        Box(
            Modifier.fillMaxSize()
                .background(MaterialTheme.colorScheme.scrim.copy(alpha = scrimAlpha))
                .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) { close() }
                .semantics { contentDescription = "Close Margin" },
        )
        AnimatedVisibility(
            visible = shown,
            modifier = Modifier.align(Alignment.BottomCenter).statusBarsPadding(),
            enter = slideInVertically(tween(340)) { it } + fadeIn(tween(200)),
            exit = slideOutVertically(tween(220)) { it } + fadeOut(tween(220)),
        ) {
            val density = LocalDensity.current
            val dismissPx = with(density) { 120.dp.toPx() }
            Surface(
                modifier = Modifier.fillMaxWidth().heightIn(max = maxSheet)
                    .offset { IntOffset(0, dragY.value.roundToInt()) }
                    // swallow taps so they do not reach the scrim
                    .clickable(interactionSource = remember { MutableInteractionSource() }, indication = null) {},
                shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
                color = MaterialTheme.colorScheme.surface,
                shadowElevation = 12.dp,
            ) {
                Column(Modifier.navigationBarsPadding().imePadding()) {
                    // header: the drag area
                    Column(
                        Modifier.fillMaxWidth().draggable(
                            orientation = Orientation.Vertical,
                            state = rememberDraggableState { d -> scope.launch { dragY.snapTo((dragY.value + d).coerceAtLeast(0f)) } },
                            onDragStopped = { v ->
                                if (dragY.value > dismissPx || v > 2500f) close() else dragY.animateTo(0f)
                            },
                        ),
                    ) {
                        Box(
                            Modifier.padding(top = 10.dp).align(Alignment.CenterHorizontally).size(36.dp, 4.dp)
                                .background(MaterialTheme.colorScheme.outlineVariant, CircleShape),
                        )
                        SheetHeader(engineState, onClose = ::close)
                    }
                    val scroll = rememberScrollState()
                    LaunchedEffect(gen.text.length) {
                        if (gen.isRunning && gen.text.isNotEmpty()) scroll.animateScrollTo(scroll.maxValue)
                    }
                    Column(
                        Modifier.weight(1f, fill = false).verticalScroll(scroll).padding(horizontal = 20.dp),
                        verticalArrangement = Arrangement.spacedBy(16.dp),
                    ) {
                        SourceBlock(incoming, clipped)
                        ActionPicker(
                            selected = selected, tone = tone, lang = lang,
                            onAction = { run(it) },
                            onTone = { tone = it; run(Action.REWRITE) },
                            onLang = { lang = it; run(Action.TRANSLATE) },
                        )
                        ResultArea(gen, ran, clipped, engineState, engine.isFake, runStartedAt)
                        Spacer(Modifier.height(4.dp))
                    }
                    BottomBar(
                        gen = gen,
                        text = cleanOutput(gen.text, finished = true),
                        onStop = gen::cancel,
                        onRetry = { ran?.let { (a, t, l) -> tone = t; lang = l; run(a) } },
                        onCopy = onCopy, onShare = onShare, onReplace = onReplace,
                    )
                    EngineFooter(engineState, gen)
                }
            }
        }
    }
}

@Composable
private fun SheetHeader(state: EngineState, onClose: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().padding(start = 20.dp, end = 8.dp, top = 6.dp, bottom = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Wordmark()
        Spacer(Modifier.weight(1f))
        EngineStatusChip(
            state,
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        IconButton(onClick = onClose) { Icon(MarginIcons.Close, contentDescription = "Close", Modifier.size(20.dp)) }
    }
}

@Composable
fun Wordmark(big: Boolean = false) {
    Row(verticalAlignment = Alignment.Bottom) {
        Text(
            "Margin",
            style = if (big) MaterialTheme.typography.displaySmall else MaterialTheme.typography.titleLarge,
            color = MaterialTheme.colorScheme.onSurface,
        )
        CaretMark(
            MaterialTheme.colorScheme.primary,
            Modifier.padding(start = if (big) 4.dp else 2.dp, bottom = if (big) 9.dp else 5.dp),
            size = if (big) 18.dp else 11.dp,
        )
    }
}

@Composable
private fun SourceBlock(incoming: Incoming, clipped: Clipped) {
    var expanded by remember { mutableStateOf(false) }
    var overflows by remember { mutableStateOf(false) }
    Surface(color = MaterialTheme.colorScheme.surfaceContainer, shape = RoundedCornerShape(18.dp)) {
        Column(Modifier.fillMaxWidth().animateContentSize().padding(start = 16.dp, end = 16.dp, top = 12.dp, bottom = 10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    incoming.source ?: if (incoming.editable) "Selected text" else "Shared text",
                    style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.weight(1f))
                Text(
                    "≈ ${clipped.tokens} tokens",
                    style = MaterialTheme.typography.labelMedium.copy(fontFeatureSettings = "tnum"),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.height(6.dp))
            Text(
                clipped.text,
                style = QuoteStyle, color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.86f),
                maxLines = if (expanded) Int.MAX_VALUE else 4, overflow = TextOverflow.Ellipsis,
                onTextLayout = { if (!expanded) overflows = it.hasVisualOverflow },
            )
            if (overflows || expanded) {
                TextButton(
                    onClick = { expanded = !expanded },
                    contentPadding = PaddingValues(horizontal = 0.dp, vertical = 0.dp),
                ) { Text(if (expanded) "Show less" else "Show all", style = MaterialTheme.typography.labelLarge) }
            }
            if (clipped.truncated) {
                Text(
                    "Long text: Margin reads the first ${"%,d".format(clipped.text.length)} of ${"%,d".format(clipped.originalChars)} " +
                        "characters (about $TOKEN_BUDGET tokens), so the answer starts within half a minute.",
                    style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(top = 4.dp),
                )
            }
        }
    }
}

@Composable
private fun ActionPicker(
    selected: Action?, tone: Tone, lang: Lang,
    onAction: (Action) -> Unit, onTone: (Tone) -> Unit, onLang: (Lang) -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Action.entries.forEach { a -> Pill(a.label, a == selected, primary = true) { onAction(a) } }
        }
        AnimatedVisibility(selected == Action.REWRITE, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
            OptionRow(Tone.entries.map { it.label }, Tone.entries.indexOf(tone)) { onTone(Tone.entries[it]) }
        }
        AnimatedVisibility(selected == Action.TRANSLATE, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
            OptionRow(Lang.entries.map { it.label }, Lang.entries.indexOf(lang)) { onLang(Lang.entries[it]) }
        }
    }
}

@Composable
private fun OptionRow(labels: List<String>, selectedIndex: Int, onPick: (Int) -> Unit) {
    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        labels.forEachIndexed { i, l -> Pill(l, i == selectedIndex, primary = false) { onPick(i) } }
    }
}

@Composable
private fun Pill(label: String, selected: Boolean, primary: Boolean, onClick: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val container = when {
        selected && primary -> cs.primary
        selected -> cs.primaryContainer
        primary -> cs.surfaceContainerHigh
        else -> cs.surface
    }
    val content = when {
        selected && primary -> cs.onPrimary
        selected -> cs.onPrimaryContainer
        else -> cs.onSurface
    }
    Surface(
        onClick = onClick,
        shape = CircleShape,
        color = container,
        contentColor = content,
        border = if (!primary && !selected) androidx.compose.foundation.BorderStroke(1.dp, cs.outlineVariant) else null,
    ) {
        Box(Modifier.heightIn(min = if (primary) 42.dp else 36.dp).padding(horizontal = if (primary) 18.dp else 14.dp), contentAlignment = Alignment.Center) {
            Text(label, style = if (primary) MaterialTheme.typography.labelLarge else MaterialTheme.typography.labelMedium)
        }
    }
}

// -------------------------------------------------------------------------------------------------

@Composable
private fun ResultArea(
    gen: Generation,
    ran: Triple<Action, Tone, Lang>?,
    clipped: Clipped,
    engineState: EngineState,
    fake: Boolean,
    runStartedAt: Long,
) {
    if (ran == null || gen.phase == Phase.IDLE) {
        IdleHint(clipped, engineState)
        return
    }
    val (a, t, l) = ran
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(resultTitle(a, t, l), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
        val shownText = cleanOutput(gen.text, finished = !gen.isRunning)
        if (shownText.isNotEmpty() || gen.phase == Phase.ANSWERING) {
            StreamingText(
                shownText, streaming = gen.isRunning,
                style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurface,
            )
        } else if (gen.phase == Phase.DONE) {
            Text("No text came back. Tap ${a.label} to try again.", style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        val promptTokens = remember(a, t, l, clipped) { promptTokenEstimate(a, t, l, clipped.text) }
        WorkStatus(gen, promptTokens, fake, runStartedAt)
    }
}

private fun promptTokenEstimate(a: Action, t: Tone, l: Lang, text: String): Int =
    buildRequest(a, t, l, text, false).messages.sumOf { estimateTokens(it.content) + 4 } + 6

@Composable
private fun IdleHint(clipped: Clipped, engineState: EngineState) {
    val p = promptTokenEstimate(Action.SUMMARISE, Tone.CLEARER, Lang.SPANISH, clipped.text)
    val lo = (p / 15.0 + Action.SUMMARISE.maxTokens * 0.45 / 8).roundToInt()
    val hi = (p / 15.0 + Action.SUMMARISE.maxTokens / 6.0).roundToInt()
    Column(verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 2.dp)) {
        Text("What should Margin do with it?", style = MaterialTheme.typography.headlineSmall, color = MaterialTheme.colorScheme.onSurface)
        Text(
            "Gemma 4 26B reads it here on the phone, and nothing is uploaded. A summary takes about $lo–$hi s; " +
                "the words appear as they are written.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        if (engineState.busy) {
            Text(
                "Another app is using the engine right now. Your request will wait its turn.",
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary,
            )
        }
    }
}

/** Never a frozen spinner: what the engine is doing, a clock, and progress where it can be known. */
@Composable
private fun WorkStatus(gen: Generation, promptTokens: Int, fake: Boolean, runStartedAt: Long) {
    var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    var phaseStartedAt by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    LaunchedEffect(gen.phase) { phaseStartedAt = SystemClock.elapsedRealtime() }
    LaunchedEffect(gen.isRunning) {
        while (gen.isRunning) { now = SystemClock.elapsedRealtime(); delay(100) }
        now = SystemClock.elapsedRealtime()
    }
    if (!gen.isRunning) {
        if (gen.phase == Phase.ERROR) {
            Text(friendlyError(gen.error), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
        } else if (gen.phase == Phase.CANCELLED && gen.stats == null) {
            Text("Stopped.", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        return
    }
    val elapsed = (now - runStartedAt).coerceAtLeast(0) / 1000
    val inPhase = (now - phaseStartedAt).coerceAtLeast(0) / 1000.0
    val (title, detail) = when (gen.phase) {
        Phase.QUEUED -> if (gen.queuePosition > 0) {
            "Waiting for the engine" to
                "Another app is using Gemma right now · ${gen.queuePosition} ahead of you" + if (fake) " (simulated)" else ""
        } else "Starting" to "Your request is next"
        Phase.LOADING -> "Loading the model" to "Bringing Gemma 4 26B into memory, a few seconds"
        Phase.PROMPT -> "Reading your text" to "about $promptTokens tokens at ~15 per second"
        Phase.THINKING -> "Thinking" to ""
        else -> "Writing" to (if (gen.liveTps > 0) "%.1f tok/s · %d tokens so far".format(gen.liveTps, gen.pieces) else "first words")
    }
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, shape = RoundedCornerShape(14.dp)) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(title, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurface)
                    if (detail.isNotEmpty()) {
                        Text(detail, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                Text(
                    "%d:%02d".format(elapsed / 60, elapsed % 60),
                    style = MaterialTheme.typography.labelLarge.copy(fontFeatureSettings = "tnum"),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            val track = MaterialTheme.colorScheme.outlineVariant
            when (gen.phase) {
                Phase.PROMPT -> {
                    val expected = (promptTokens / 15.0).coerceAtLeast(1.0)
                    LinearProgressIndicator(
                        progress = { (inPhase / expected).toFloat().coerceIn(0.02f, 0.96f) },
                        modifier = Modifier.fillMaxWidth(), trackColor = track,
                    )
                }
                Phase.ANSWERING -> {}
                else -> LinearProgressIndicator(Modifier.fillMaxWidth(), trackColor = track)
            }
        }
    }
}

private fun friendlyError(e: String?): String {
    val m = e ?: "Something went wrong."
    return when {
        m.contains("not installed", true) || m.contains("refused the binding", true) ->
            "The engine service is not installed on this phone. Install engine-service, or open Margin in fake mode to see a canned run."
        m.contains("memory guard", true) -> "The phone ran short of memory, so the engine stopped this job. Close a heavy app and try again."
        m.contains("died", true) || m.contains("updated or removed", true) -> "The engine restarted while working. Try again."
        else -> m
    }
}

@Composable
private fun BottomBar(
    gen: Generation,
    text: String,
    onStop: () -> Unit,
    onRetry: () -> Unit,
    onCopy: (String) -> Unit,
    onShare: (String) -> Unit,
    onReplace: ((String) -> Unit)?,
) {
    val hasResult = !gen.isRunning && text.isNotBlank() && (gen.phase == Phase.DONE || gen.phase == Phase.CANCELLED)
    val show = gen.isRunning || hasResult || gen.phase == Phase.ERROR
    AnimatedVisibility(show, enter = fadeIn() + expandVertically(), exit = fadeOut() + shrinkVertically()) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            when {
                gen.isRunning -> {
                    Spacer(Modifier.weight(1f))
                    OutlinedButton(onClick = onStop) { IconLabel(MarginIcons.Stop, "Stop") }
                }
                gen.phase == Phase.ERROR -> {
                    Spacer(Modifier.weight(1f))
                    Button(onClick = onRetry) { IconLabel(MarginIcons.Retry, "Try again") }
                }
                else -> {
                    var copied by remember { mutableStateOf(false) }
                    LaunchedEffect(copied) { if (copied) { delay(1600); copied = false } }
                    val copy = @Composable { IconLabel(if (copied) MarginIcons.Check else MarginIcons.Copy, if (copied) "Copied" else "Copy") }
                    if (onReplace != null) FilledTonalButton(onClick = { onCopy(text); copied = true }) { copy() }
                    else Button(onClick = { onCopy(text); copied = true }) { copy() }
                    OutlinedButton(onClick = { onShare(text) }) { IconLabel(MarginIcons.Share, "Share") }
                    Spacer(Modifier.weight(1f))
                    if (onReplace != null) Button(onClick = { onReplace(text) }) { IconLabel(MarginIcons.Replace, "Replace") }
                }
            }
        }
    }
}

@Composable
private fun IconLabel(icon: ImageVector, label: String) {
    Icon(icon, contentDescription = null, Modifier.size(18.dp))
    Spacer(Modifier.width(8.dp))
    Text(label)
}

fun prettyModel(name: String?): String = when {
    name == null -> "Gemma 4 26B"
    name.contains("26B", true) -> "Gemma 4 26B"
    name.contains("E4B", true) -> "Gemma 4 E4B"
    else -> name
}

/** Honest engine line: which model, that it runs here, and the last job's measured numbers. */
@Composable
private fun EngineFooter(state: EngineState, gen: Generation) {
    Column(
        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLow)
            .padding(horizontal = 20.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(MarginIcons.Lock, contentDescription = null, Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.width(6.dp))
            val model = prettyModel(gen.stats?.model ?: state.modelId)
            val kind = if (state.modelId == null || state.moeFlash || model.contains("26B")) "mixture of experts, streamed from flash" else "dense"
            Text(
                "$model · $kind · on this phone",
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
        }
        val stats = gen.stats
        if (stats != null) {
            GenStatsFooter(stats, style = MaterialTheme.typography.labelSmall.copy(fontFeatureSettings = "tnum"))
        }
    }
}
