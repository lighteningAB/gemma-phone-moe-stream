package dev.moeflash.demo.extract

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.generationLabel
import dev.moeflash.demokit.statsLabel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@Composable
fun WorkScreen(engineState: EngineState, ex: Extraction, shelf: Shelf, onBack: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val snack = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val context = LocalContext.current
    fun say(msg: String?) { if (msg != null) scope.launch { snack.currentSnackbarData?.dismiss(); snack.showSnackbar(msg) } }

    // a clock for "Reading the text · 9 s" so a long prompt never looks frozen
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(ex.running) { while (ex.running) { now = System.currentTimeMillis(); delay(250) } }

    Scaffold(containerColor = cs.background, snackbarHost = { SnackbarHost(snack) }) { insets ->
        Column(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets)) {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 16.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onBack) { Icon(Glyphs.Back, "Back", tint = cs.onSurface) }
                Text(ex.label, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f), maxLines = 1)
                EngineBadge(engineState)
            }
            Column(
                Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 20.dp).padding(bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                if (!ex.fromShelf) Pipeline(ex, now)

                val rec = ex.record
                when {
                    rec != null -> RecordView(
                        rec, ex.raw, saved = shelf.contains(ex.raw),
                        onAction = { say(nextAction(rec).run(context)) },
                        onSave = {
                            if (!shelf.contains(ex.raw)) { shelf.add(Saved(rec.type, ex.raw, ex.text, System.currentTimeMillis())); say("Saved to the shelf") }
                        },
                        onShare = { say(context.shareText("${rec.title} (JSON)", prettyJson(rec.json))) },
                        onCopy = { say(context.copy("JSON", prettyJson(rec.json))) },
                    )
                    ex.failed -> Problem(
                        message = ex.problem ?: ex.fill.error ?: ex.classify.error ?: "Something went wrong.",
                        raw = ex.raw.ifBlank { ex.fill.text }, onRetry = ex::retry,
                    )
                    ex.running || ex.stopped -> {
                        LiveJson(ex)
                        if (ex.stopped) Button(onClick = ex::retry) { Text("Start again") }
                    }
                }
                if (!ex.fromShelf) EngineFooter(ex, engineState)
                SourceText(ex.text)
            }
        }
    }
}

/** Two steps, each with its live state: detect the type (unless chosen), then fill the fields. */
@Composable
private fun Pipeline(ex: Extraction, now: Long) {
    val cs = MaterialTheme.colorScheme
    Paper(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
            val detectDone = ex.type != null
            Step(
                icon = Glyphs.Auto, title = if (ex.chosen != null) "Type chosen" else "Detect type",
                active = ex.classify.isRunning, done = detectDone,
                detail = when {
                    ex.chosen != null -> ex.chosen!!.label
                    detectDone -> "${ex.type!!.label} · ${secs(ex.classifyStats?.runMs ?: 0)}"
                    ex.classify.isRunning -> stepLabel(ex.classify, now - ex.startedAt)
                    ex.classify.phase == Phase.CANCELLED -> "Stopped"
                    ex.classify.phase == Phase.ERROR -> "Failed"
                    else -> "Waiting"
                },
            )
            HorizontalDivider(Modifier.padding(vertical = 8.dp), color = cs.outlineVariant)
            Step(
                icon = Glyphs.Braces, title = "Fill the fields",
                active = ex.fill.isRunning, done = ex.record != null,
                detail = when {
                    ex.record != null -> ex.record!!.doubts.let { if (it == 0) "Checked" else "$it to check" }
                    ex.fill.isRunning -> stepLabel(ex.fill, now - ex.stepStartedAt)
                    ex.fill.phase == Phase.CANCELLED -> "Stopped"
                    ex.fill.phase == Phase.ERROR || ex.problem != null -> "Failed"
                    else -> "Next"
                },
            )
            if (ex.running) {
                Row(Modifier.padding(top = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    LinearProgressIndicator(Modifier.weight(1f).height(3.dp), color = cs.primary, trackColor = cs.outlineVariant)
                    TextButton(onClick = ex::cancel, modifier = Modifier.padding(start = 8.dp)) { Text("Stop") }
                }
            }
        }
    }
}

private fun stepLabel(g: Generation, elapsedMs: Long): String {
    val base = when (g.phase) {
        Phase.PROMPT -> "Reading the text"
        else -> generationLabel(g)
    }
    return if (g.phase == Phase.PROMPT || g.phase == Phase.QUEUED || g.phase == Phase.LOADING) "$base · ${elapsedMs / 1000} s" else base
}

private fun secs(ms: Long) = "%.1f s".format(ms / 1000.0)

@Composable
private fun Step(icon: ImageVector, title: String, active: Boolean, done: Boolean, detail: String) {
    val cs = MaterialTheme.colorScheme
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            Modifier.size(30.dp).background(
                when { done -> cs.primary; active -> cs.primaryContainer; else -> cs.surfaceContainerHigh }, CircleShape,
            ),
            contentAlignment = Alignment.Center,
        ) {
            Icon(if (done) Glyphs.Check else icon, null, Modifier.size(16.dp),
                tint = when { done -> cs.onPrimary; active -> cs.onPrimaryContainer; else -> cs.onSurfaceVariant })
        }
        Text(title, style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(start = 12.dp).weight(1f),
            color = if (done || active) cs.onSurface else cs.onSurfaceVariant)
        Text(detail, style = MaterialTheme.typography.labelMedium, color = if (active) cs.primary else cs.onSurfaceVariant, maxLines = 1)
    }
}

/** The JSON as the model writes it, coloured, with a cursor. */
@Composable
private fun LiveJson(ex: Extraction) {
    val cs = MaterialTheme.colorScheme
    Surface(shape = TornSlipShape(), color = LocalDesk.current.slip, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 24.dp).heightIn(min = 160.dp)) {
            Text(
                when {
                    ex.fill.text.isNotEmpty() -> "Written so far"
                    ex.type == null -> "Working out what this is"
                    else -> "The ${ex.type!!.label.lowercase()} fields come next"
                },
                style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))
            if (ex.fill.text.isEmpty()) {
                Text(
                    if (ex.type == null) "One short call names the type: receipt, event, contact, shipment or recipe."
                    else "The model reads the text once more (most of it comes from the cache), then writes the JSON here.",
                    style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant,
                )
            } else {
                val blink by rememberInfiniteTransition(label = "cursor").animateFloat(
                    1f, 0.1f, infiniteRepeatable(tween(520), RepeatMode.Reverse), label = "cursorAlpha")
                val colored = jsonColored(ex.fill.text)
                Text(
                    if (!ex.fill.isRunning) colored else buildAnnotatedString {
                        append(colored); withStyle(SpanStyle(color = cs.primary.copy(alpha = blink))) { append("▍") }
                    },
                    style = MonoBody,
                )
            }
        }
    }
}

@Composable
private fun Problem(message: String, raw: String, onRetry: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    Paper(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Glyphs.Flag, null, Modifier.size(20.dp), tint = cs.error)
                Text("No usable record", style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(start = 10.dp))
            }
            Text(message, style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
            if (raw.isNotBlank()) Text(jsonColored(raw.take(600)), style = MonoBody,
                modifier = Modifier.fillMaxWidth().background(LocalDesk.current.slip, RoundedCornerShape(10.dp)).padding(12.dp))
            Button(onClick = onRetry) { Text("Try again") }
        }
    }
}

@Composable
private fun EngineFooter(ex: Extraction, state: EngineState) {
    val cs = MaterialTheme.colorScheme
    val lines = buildList {
        val model = ex.fill.stats?.model ?: state.modelId
        if (model != null) add(model + if (state.fake) " · fake engine, canned answer" else " · on this phone")
        ex.classifyStats?.let { add("Detect: ${it.generatedTokens} tokens · ${it.promptTokens}-token prompt · ${secs(it.runMs + it.queueWaitMs)}") }
        ex.fill.stats?.let { s ->
            add("Fill: " + statsLabel(s))
            if (s.promptTokensEvaluated < s.promptTokens)
                add("Prompt cache: read ${s.promptTokensEvaluated} of ${s.promptTokens} tokens, the rest reused from the detect call")
        }
    }
    if (lines.isEmpty()) return
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        lines.forEachIndexed { i, l ->
            Text(l, style = if (i == 0) MaterialTheme.typography.labelMedium.copy(fontFamily = Mono) else MaterialTheme.typography.labelSmall,
                color = cs.onSurfaceVariant)
        }
    }
}

@Composable
private fun SourceText(text: String) {
    val cs = MaterialTheme.colorScheme
    var open by remember { androidx.compose.runtime.mutableStateOf(false) }
    Column {
        TextButton(onClick = { open = !open }, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) {
            Text(if (open) "Hide the original text" else "Show the original text", style = MaterialTheme.typography.labelLarge)
        }
        if (open) Text(
            text, style = MonoBody, color = cs.onSurface,
            modifier = Modifier.fillMaxWidth().background(LocalDesk.current.slip, RoundedCornerShape(12.dp)).padding(14.dp),
        )
    }
}

// ------------------------------------------------------------------ the record card

@Composable
fun RecordView(
    r: Record, raw: String, saved: Boolean,
    onAction: () -> Unit, onSave: () -> Unit, onShare: () -> Unit, onCopy: () -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    var showJson by remember(raw) { androidx.compose.runtime.mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Paper(Modifier.fillMaxWidth()) {
            // header
            Row(Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp), verticalAlignment = Alignment.Top) {
                TypeTile(r.type)
                Column(Modifier.padding(start = 12.dp).weight(1f)) {
                    Text(r.title, style = MaterialTheme.typography.titleLarge)
                    if (r.subtitle.isNotBlank()) Text(r.subtitle, style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                }
            }
            Row(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Pill(r.type.label, cs.surfaceContainerHigh, cs.onSurfaceVariant)
                Spacer(Modifier.width(8.dp))
                if (r.doubts == 0) Pill("Matches the text", cs.primaryContainer, cs.onPrimaryContainer, icon = Glyphs.Check)
                else Pill(if (r.doubts == 1) "1 field to check" else "${r.doubts} fields to check",
                    LocalDesk.current.highlight, cs.onSurface, icon = Glyphs.Flag)
                Spacer(Modifier.weight(1f))
                ViewToggle(showJson) { showJson = it }
            }
            HorizontalDivider(color = cs.outlineVariant)
            AnimatedContent(showJson, transitionSpec = { fadeIn(tween(180)) togetherWith fadeOut(tween(120)) }, label = "view") { json ->
                if (json) Text(jsonColored(prettyJson(r.json)), style = MonoBody, modifier = Modifier.fillMaxWidth().padding(16.dp))
                else Column(Modifier.padding(bottom = 6.dp)) {
                    r.notes.forEach { NoteLine(it, Modifier.padding(start = 16.dp, end = 16.dp, top = 12.dp)) }
                    if (r.shipStep != -1) ShipTrack(r.shipStep, Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 4.dp))
                    r.fields.forEachIndexed { i, f ->
                        FieldRow(f)
                        if (i < r.fields.lastIndex) HorizontalDivider(Modifier.padding(horizontal = 16.dp), color = cs.outlineVariant.copy(alpha = 0.6f))
                    }
                    r.blocks.forEach { BlockView(it) }
                }
            }
        }
        val action = nextAction(r)
        Button(onClick = onAction, enabled = action.enabledReason == null, modifier = Modifier.fillMaxWidth().height(52.dp)) {
            Icon(Glyphs.of(r.type), null, Modifier.size(20.dp)); Spacer(Modifier.width(10.dp))
            Text(action.label, style = MaterialTheme.typography.titleMedium)
        }
        if (action.enabledReason != null) Text(action.enabledReason, style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SmallAction(if (saved) "Saved" else "Save", if (saved) Glyphs.Check else Glyphs.Save, Modifier.weight(1f), enabled = !saved, onClick = onSave)
            SmallAction("Share", Glyphs.Share, Modifier.weight(1f), onClick = onShare)
            SmallAction("Copy JSON", Glyphs.Copy, Modifier.weight(1.2f), onClick = onCopy)
        }
    }
}

@Composable
private fun SmallAction(label: String, icon: ImageVector, modifier: Modifier, enabled: Boolean = true, onClick: () -> Unit) {
    OutlinedButton(onClick = onClick, enabled = enabled, modifier = modifier.height(44.dp),
        contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 8.dp)) {
        Icon(icon, null, Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text(label, maxLines = 1)
    }
}

/** Card / JSON switch: two glyph buttons in one rounded track. */
@Composable
private fun ViewToggle(json: Boolean, onChange: (Boolean) -> Unit) {
    val cs = MaterialTheme.colorScheme
    Row(Modifier.background(cs.surfaceContainerHigh, CircleShape).padding(3.dp)) {
        listOf(false to Glyphs.Card, true to Glyphs.Braces).forEach { (isJson, icon) ->
            val on = json == isJson
            IconButton(
                onClick = { onChange(isJson) },
                modifier = Modifier.size(width = 44.dp, height = 36.dp).background(if (on) cs.surfaceContainerLowest else cs.surfaceContainerHigh, CircleShape),
            ) {
                Icon(icon, if (isJson) "Show JSON" else "Show card", Modifier.size(18.dp), tint = if (on) cs.primary else cs.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun FieldRow(f: Field) {
    val cs = MaterialTheme.colorScheme
    val desk = LocalDesk.current
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 11.dp)) {
        Text(f.label, style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant, modifier = Modifier.width(96.dp).padding(top = 2.dp))
        Column(Modifier.weight(1f)) {
            if (f.value.isBlank()) Text("Not in the text", style = MaterialTheme.typography.bodyMedium, color = cs.outline)
            else Text(
                f.value,
                style = if (f.kind == Kind.CODE) MaterialTheme.typography.bodyLarge.copy(fontFamily = Mono) else MaterialTheme.typography.bodyLarge,
                modifier = Modifier.highlighter(desk.highlight, f.issue != null),
            )
            if (f.issue != null) NoteLine(f.issue, Modifier.padding(top = 6.dp))
        }
    }
}

@Composable
private fun NoteLine(text: String, modifier: Modifier = Modifier) {
    Row(modifier, verticalAlignment = Alignment.Top) {
        Icon(Glyphs.Flag, null, Modifier.padding(top = 1.dp).size(14.dp), tint = LocalDesk.current.onHighlightNote)
        Text(text, style = MaterialTheme.typography.labelMedium, color = LocalDesk.current.onHighlightNote, modifier = Modifier.padding(start = 6.dp))
    }
}

@Composable
private fun BlockView(b: Block) {
    val cs = MaterialTheme.colorScheme
    Column(Modifier.fillMaxWidth().padding(top = 10.dp)) {
        HorizontalDivider(color = cs.outlineVariant)
        Text(b.label, style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(start = 16.dp, top = 14.dp, bottom = 6.dp))
        b.lines.forEach { l ->
            Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 5.dp), verticalAlignment = Alignment.Top) {
                when (b.style) {
                    BlockStyle.PRICES -> {
                        Text(l.left, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                        Text(l.right, style = MaterialTheme.typography.bodyMedium.copy(fontFamily = Mono))
                    }
                    BlockStyle.AMOUNTS -> {
                        Text(l.left, style = MaterialTheme.typography.bodyMedium, color = cs.primary, fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.width(84.dp))
                        Text(l.right, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                    }
                    BlockStyle.STEPS -> {
                        Box(Modifier.size(24.dp).background(cs.primaryContainer, CircleShape), contentAlignment = Alignment.Center) {
                            Text(l.left, style = MaterialTheme.typography.labelMedium, color = cs.onPrimaryContainer)
                        }
                        Text(l.right, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(start = 12.dp, top = 2.dp).weight(1f))
                    }
                }
            }
        }
        if (b.footer != null) Text(b.footer, style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant,
            modifier = Modifier.padding(start = 16.dp, top = 6.dp, bottom = 8.dp))
        if (b.issue != null) NoteLine(b.issue, Modifier.padding(horizontal = 16.dp, vertical = 6.dp))
    }
}

/** Parcel progress: ordered → delivered as five stops, the current one labelled. */
@Composable
private fun ShipTrack(step: Int, modifier: Modifier = Modifier) {
    val cs = MaterialTheme.colorScheme
    if (step == -2) { NoteLine("The carrier reports a problem with this delivery.", modifier); return }
    Column(modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            SHIP_STEPS.indices.forEach { i ->
                val reached = i <= step
                Box(Modifier.size(if (i == step) 14.dp else 10.dp).background(if (reached) cs.primary else cs.outlineVariant, CircleShape))
                if (i < SHIP_STEPS.lastIndex) Box(Modifier.weight(1f).height(3.dp).background(if (i < step) cs.primary else cs.outlineVariant))
            }
        }
        Row(Modifier.fillMaxWidth().padding(top = 6.dp)) {
            Text("Ordered", style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
            Spacer(Modifier.weight(1f))
            if (step in 1 until SHIP_STEPS.lastIndex)
                Text(statusLabel(SHIP_STEPS[step]), style = MaterialTheme.typography.labelMedium, color = cs.primary, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.weight(1f))
            Text("Delivered", style = MaterialTheme.typography.labelSmall, color = if (step == SHIP_STEPS.lastIndex) cs.primary else cs.onSurfaceVariant)
        }
    }
}
