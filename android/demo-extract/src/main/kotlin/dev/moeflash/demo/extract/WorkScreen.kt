package dev.moeflash.demo.extract

import android.content.Context
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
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
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.DemoLog
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.Heat
import dev.moeflash.demokit.WrapItems
import dev.moeflash.demokit.rememberThermalState
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** The full app's work screen: top bar, then the shared [ExtractionPane]. */
@Composable
fun WorkScreen(engineState: EngineState, ex: Extraction, shelf: Shelf, onBack: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val snack = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    fun say(msg: String?) { if (msg != null) scope.launch { snack.currentSnackbarData?.dismiss(); snack.showSnackbar(msg) } }

    Scaffold(containerColor = cs.background, snackbarHost = { SnackbarHost(snack) }) { insets ->
        Column(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets)) {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 16.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onBack) { Icon(Glyphs.Back, "Back", tint = cs.onSurface) }
                Text(ex.label, style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f), maxLines = 1)
                EngineBadge(engineState)
            }
            Column(
                Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 20.dp).padding(top = 8.dp, bottom = 24.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                ExtractionPane(ex, engineState, shelf, savedWhere = "Saved to the shelf", say = ::say)
            }
        }
    }
}

/**
 * Everything about one extraction, shared by the full app and the sheet: the type (with a way to
 * change it), the fields filling in while the model writes, the finished card with its next step,
 * the small-model comparison, the timings, and the text it came from.
 */
@Composable
fun ExtractionPane(ex: Extraction, engineState: EngineState, shelf: Shelf, savedWhere: String, say: (String?) -> Unit) {
    val context = LocalContext.current
    // one clock for the elapsed seconds, so a long prompt never looks frozen
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    val ticking = ex.running || ex.small.isRunning
    LaunchedEffect(ticking) { while (ticking) { now = System.currentTimeMillis(); delay(250) } }

    if (!ex.fromShelf) TypeStage(ex, now)

    val rec = ex.record
    when {
        rec != null -> {
            RecordView(
                rec, ex.raw, saved = shelf.contains(ex.raw),
                onAction = { say(nextAction(rec).run(context)) },
                onSave = {
                    if (!shelf.contains(ex.raw)) { shelf.add(Saved(rec.type, ex.raw, ex.text, System.currentTimeMillis())); say(savedWhere) }
                },
                onShare = { say(context.shareText("${rec.title} (JSON)", prettyJson(rec.json))) },
                onCopy = { say(context.copy("JSON", prettyJson(rec.json))) },
            )
            CompareSection(ex, now)
        }
        ex.failed -> Problem(
            message = ex.problem ?: ex.fill.error ?: ex.classify.error ?: "Something went wrong.",
            raw = ex.raw.ifBlank { ex.fill.text }, onRetry = ex::retry,
        )
        ex.type != null && (ex.fill.isRunning || ex.stopped) -> FieldsStage(ex, now)
    }
    if (!ex.fromShelf) EngineFooter(ex, engineState)
    SourceSlip(ex.text, startOpen = rec == null && !ex.failed)
}

// ------------------------------------------------------------------ waiting: the two stages

/** Stage 1: what kind of text this is, how that was decided, and a way to change it. */
@Composable
private fun TypeStage(ex: Extraction, now: Long) {
    val cs = MaterialTheme.colorScheme
    var picking by rememberSaveable { mutableStateOf(false) }
    val t = ex.type
    Paper(Modifier.fillMaxWidth().animateContentSize()) {
        Row(Modifier.padding(start = 14.dp, end = 6.dp, top = 10.dp, bottom = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            StageMark(1, active = ex.classify.isRunning, done = t != null)
            Column(Modifier.padding(start = 12.dp).weight(1f)) {
                Text(if (t == null) "Working out the type" else t.label, style = MaterialTheme.typography.titleSmall)
                Text(
                    when {
                        t == null && ex.classify.isRunning -> "Model call · " + phaseLine(ex.classify, now - ex.startedAt)
                        t == null && ex.classify.phase == Phase.CANCELLED -> "Stopped"
                        t == null -> "Pick the type below"
                        ex.typeSource == TypeSource.RULES -> "Found from " + cueList(ex.rules?.cues.orEmpty().take(3)) + " · no model call"
                        ex.typeSource == TypeSource.MODEL -> "Named by the model · " + secs(ex.classifyStats?.let { it.runMs + it.queueWaitMs } ?: 0)
                        ex.typeSource == TypeSource.CHANGED -> "Changed by you"
                        else -> "Chosen by you"
                    },
                    style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant, maxLines = 2,
                )
            }
            if (ex.classify.isRunning) TextButton(onClick = ex::cancel) { Text("Stop") }
            else TextButton(onClick = { picking = !picking }) { Text(if (picking) "Done" else "Change") }
        }
        AnimatedVisibility(picking || (t == null && !ex.classify.isRunning)) {
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(start = 14.dp, end = 14.dp, bottom = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                DocType.entries.forEach { d ->
                    FilterChip(
                        selected = d == t, onClick = { picking = false; ex.changeType(d) },
                        label = { Text(d.label) }, leadingIcon = { Icon(Glyphs.of(d), null, Modifier.size(18.dp)) },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = cs.primary, selectedLabelColor = cs.onPrimary, selectedLeadingIconColor = cs.onPrimary,
                            iconColor = cs.onSurfaceVariant,
                        ),
                    )
                }
            }
        }
    }
}

/** Stage 2: the card's fields, empty at first, filled in as the JSON streams. */
@Composable
private fun FieldsStage(ex: Extraction, now: Long) {
    val cs = MaterialTheme.colorScheme
    val t = ex.type ?: return
    val partial = remember(ex.fill.text) { partialFields(ex.fill.text) }
    val writingKey = partial.entries.lastOrNull { !it.value.done }?.key
    Paper(Modifier.fillMaxWidth()) {
        Row(Modifier.padding(start = 14.dp, end = 6.dp, top = 10.dp, bottom = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            StageMark(2, active = ex.fill.isRunning, done = false)
            Column(Modifier.padding(start = 12.dp).weight(1f)) {
                Text("Filling the ${t.label.lowercase()} fields", style = MaterialTheme.typography.titleSmall)
                Text(
                    if (ex.fill.isRunning) phaseLine(ex.fill, now - ex.stepStartedAt) + phaseHint(ex.fill) else "Stopped",
                    style = MaterialTheme.typography.labelMedium, color = if (ex.fill.isRunning) cs.primary else cs.onSurfaceVariant, maxLines = 2,
                )
            }
            if (ex.fill.isRunning) TextButton(onClick = ex::cancel) { Text("Stop") }
            else TextButton(onClick = ex::retry) { Text("Start again") }
        }
        HorizontalDivider(color = cs.outlineVariant)
        val blink by rememberInfiniteTransition(label = "cursor").animateFloat(
            1f, 0.15f, infiniteRepeatable(tween(520), RepeatMode.Reverse), label = "cursorAlpha")
        Column(Modifier.padding(vertical = 4.dp)) {
            t.streamFields.forEachIndexed { i, (key, label) ->
                val p = partial[key]
                Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 9.dp)) {
                    Text(label, style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant, modifier = Modifier.width(96.dp).padding(top = 2.dp))
                    val shown = when {
                        p == null -> ""
                        p.count >= 0 -> if (p.count == 0 && !p.done) "" else if (p.done) plural(p.count, "entry", "entries") else "${p.count} so far"
                        else -> p.text.trim('"')
                    }
                    val writing = key == writingKey && ex.fill.isRunning
                    Text(
                        buildAnnotatedString {
                            if (shown.isEmpty() && !writing) withStyle(SpanStyle(color = cs.outline)) { append(if (p?.done == true) "Not in the text" else "·  ·  ·") }
                            else append(shown)
                            if (writing) withStyle(SpanStyle(color = cs.primary.copy(alpha = blink))) { append("▍") }
                        },
                        style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f),
                    )
                }
                if (i < t.streamFields.lastIndex) HorizontalDivider(Modifier.padding(horizontal = 16.dp), color = cs.outlineVariant.copy(alpha = 0.6f))
            }
        }
    }
}

/** Numbered stage mark: a check once done. */
@Composable
private fun StageMark(n: Int, active: Boolean, done: Boolean) {
    val cs = MaterialTheme.colorScheme
    Box(
        Modifier.size(30.dp).background(when { done -> cs.primary; active -> cs.primaryContainer; else -> cs.surfaceContainerHigh }, CircleShape),
        contentAlignment = Alignment.Center,
    ) {
        when {
            done -> Icon(Glyphs.Check, null, Modifier.size(16.dp), tint = cs.onPrimary)
            active -> CircularProgressIndicator(Modifier.size(18.dp), color = cs.onPrimaryContainer, strokeWidth = 2.dp, trackColor = cs.primaryContainer)
            else -> Text("$n", style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant)
        }
    }
}

/** "Waiting for the engine · 1 job ahead · 4 s", "Reading the text · 9 s", "Writing · 5.4 tok/s · 14 s" */
fun phaseLine(g: Generation, elapsedMs: Long): String {
    val what = when (g.phase) {
        Phase.QUEUED -> if (g.queuePosition > 0) "Waiting for the engine · ${plural(g.queuePosition, "job")} ahead" else "Starting"
        Phase.LOADING -> "Loading the model"
        Phase.PROMPT -> "Reading the text"
        Phase.THINKING -> "Thinking"
        Phase.ANSWERING -> if (g.liveTps > 0) "Writing · ${DemoLog.num(g.liveTps, 1)} tok/s" else "Writing"
        Phase.DONE -> "Done"
        Phase.CANCELLED -> "Stopped"
        Phase.ERROR -> g.error ?: "Failed"
        Phase.IDLE -> "Starting"
    }
    return "$what · ${elapsedMs.coerceAtLeast(0) / 1000} s"
}

/** A plain-words reason for the longest silent part of the wait. */
private fun phaseHint(g: Generation): String = when (g.phase) {
    Phase.QUEUED -> if (g.queuePosition > 0) " (another app's job runs first)" else ""
    Phase.LOADING -> " (once, 3-5 s)"
    Phase.PROMPT -> " (about 15 words a second)"
    else -> ""
}

fun secs(ms: Long) = "${DemoLog.num(ms / 1000.0, 1)} s"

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

/** Where the time went: one row per step, each wrapping as whole items on a narrow screen. */
@Composable
private fun EngineFooter(ex: Extraction, state: EngineState) {
    val cs = MaterialTheme.colorScheme
    val thermal by rememberThermalState()
    val rows = buildList {
        val model = ex.fill.stats?.model ?: state.modelId
        if (model != null) add(listOfNotNull(model, if (state.fake) "fake engine, canned answer" else "on this phone",
            thermal.label.takeIf { thermal.heat != Heat.COOL }))
        when (ex.typeSource) {
            TypeSource.RULES -> if (ex.type != null) add(listOf("Type: from keywords", "no model call"))
            TypeSource.MODEL -> ex.classifyStats?.let {
                add(listOf("Type: model call", plural(it.generatedTokens, "token"), "${it.promptTokens}-token prompt", secs(it.runMs + it.queueWaitMs)))
            }
            else -> {}
        }
        ex.fill.stats?.let { s ->
            add(listOf("Fields:") + statsParts(s) + listOfNotNull(if (ex.fillMs > 0) secs(ex.fillMs) else null))
            if (ex.typeSource == TypeSource.MODEL && s.promptTokensEvaluated < s.promptTokens)
                add(listOf("Prompt cache: read ${s.promptTokensEvaluated} of ${s.promptTokens} tokens", "the rest reused from the type call"))
        }
    }
    if (rows.isEmpty()) return
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        rows.forEachIndexed { i, items ->
            WrapItems(items, style = if (i == 0) MaterialTheme.typography.labelMedium.copy(fontFamily = Mono) else MaterialTheme.typography.labelSmall,
                color = cs.onSurfaceVariant)
        }
    }
}

/** "5.4 tok/s", "107 tokens" ("1 token"), "prompt 17.1 tok/s", "waited 3.0 s", "model switch 2.8 s", "cut at the limit" */
fun statsParts(s: Stats): List<String> = buildList {
    add("${DemoLog.num(s.decodeTps, 1)} tok/s")
    add(plural(s.generatedTokens, "token"))
    if (s.promptTps > 0) add("prompt ${DemoLog.num(s.promptTps, 1)} tok/s")
    if (s.queueWaitMs >= 500) add("waited ${secs(s.queueWaitMs)}")
    if (s.loadMs > 0) add("model switch ${secs(s.loadMs)}")
    if (s.stopReason == "length") add("cut at the limit")
}

/** The text the record came from, on its torn slip. Open while the model works, folded once done. */
@Composable
private fun SourceSlip(text: String, startOpen: Boolean) {
    val cs = MaterialTheme.colorScheme
    var open by remember(startOpen) { mutableStateOf(startOpen) }
    Column {
        if (!startOpen) TextButton(onClick = { open = !open }, contentPadding = PaddingValues(0.dp)) {
            Text(if (open) "Hide the original text" else "Show the original text", style = MaterialTheme.typography.labelLarge)
        }
        if (open || startOpen) Slip(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(start = 16.dp, end = 16.dp, top = 12.dp, bottom = 22.dp)) {
                Text("The text", style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant)
                HorizontalDivider(Modifier.padding(vertical = 8.dp), color = cs.outlineVariant)
                Text(text.take(MAX_INPUT_CHARS), style = MonoBody, color = cs.onSurface)
                if (text.length > MAX_INPUT_CHARS) Text("Only the first $MAX_INPUT_CHARS characters are read.",
                    style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant, modifier = Modifier.padding(top = 8.dp))
            }
        }
    }
}

// ------------------------------------------------------------------ the record card

@Composable
fun RecordView(
    r: Record, raw: String, saved: Boolean,
    onAction: () -> Unit, onSave: () -> Unit, onShare: () -> Unit, onCopy: () -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    var showJson by rememberSaveable(raw) { mutableStateOf(false) }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Paper(Modifier.fillMaxWidth()) {
            Row(Modifier.padding(start = 16.dp, end = 16.dp, top = 16.dp), verticalAlignment = Alignment.Top) {
                TypeTile(r.type)
                Column(Modifier.padding(start = 12.dp).weight(1f)) {
                    Text(r.title, style = MaterialTheme.typography.titleLarge)
                    if (r.subtitle.isNotBlank()) Text(r.subtitle, style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.weight(1f)) {
                    if (r.doubts == 0) Pill("Matches the text", cs.primaryContainer, cs.onPrimaryContainer, icon = Glyphs.Check)
                    else Pill(plural(r.doubts, "field") + " to check", LocalDesk.current.highlight, cs.onSurface, icon = Glyphs.Flag)
                }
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
        val hint = action.enabledReason ?: action.note
        if (hint != null) Text(hint, style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SmallAction(if (saved) "Saved" else "Save", if (saved) Glyphs.Check else Glyphs.Save, Modifier.weight(1f), enabled = !saved, onClick = onSave)
            SmallAction("Share", Glyphs.Share, Modifier.weight(1f), onClick = onShare)
            SmallAction("Copy JSON", Glyphs.Copy, Modifier.weight(1.2f), onClick = onCopy)
        }
    }
}

@Composable
private fun SmallAction(label: String, icon: ImageVector, modifier: Modifier, enabled: Boolean = true, onClick: () -> Unit) {
    OutlinedButton(onClick = onClick, enabled = enabled, modifier = modifier.height(44.dp), contentPadding = PaddingValues(horizontal = 8.dp)) {
        Icon(icon, null, Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text(label, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

/** Fields / JSON: a two-segment control with equal halves and a clear selected state. */
@Composable
private fun ViewToggle(json: Boolean, onChange: (Boolean) -> Unit) {
    val cs = MaterialTheme.colorScheme
    SingleChoiceSegmentedButtonRow(Modifier.height(36.dp)) {
        listOf(false to "Fields", true to "JSON").forEachIndexed { i, (isJson, label) ->
            SegmentedButton(
                selected = json == isJson,
                onClick = { onChange(isJson) },
                shape = SegmentedButtonDefaults.itemShape(i, 2),
                icon = {},
                colors = SegmentedButtonDefaults.colors(
                    activeContainerColor = cs.primaryContainer, activeContentColor = cs.onPrimaryContainer, activeBorderColor = cs.outline,
                    inactiveContainerColor = cs.surfaceContainerLowest, inactiveContentColor = cs.onSurfaceVariant, inactiveBorderColor = cs.outline,
                ),
                // 88 dp with 8 dp padding: at 76 / 14 the labels were cut to "Fiel" and "JSO" on a 360 dp phone
                contentPadding = PaddingValues(horizontal = 8.dp),
                modifier = Modifier.width(88.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(if (isJson) Glyphs.Braces else Glyphs.Card, null, Modifier.size(15.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(label, style = MaterialTheme.typography.labelLarge, maxLines = 1, softWrap = false)
                }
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
fun NoteLine(text: String, modifier: Modifier = Modifier) {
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
            Text("Ordered", style = MaterialTheme.typography.labelSmall, color = if (step == 0) cs.primary else cs.onSurfaceVariant)
            Spacer(Modifier.weight(1f))
            if (step in 1 until SHIP_STEPS.lastIndex)
                Text(statusLabel(SHIP_STEPS[step]), style = MaterialTheme.typography.labelMedium, color = cs.primary, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.weight(1f))
            Text("Delivered", style = MaterialTheme.typography.labelSmall, color = if (step == SHIP_STEPS.lastIndex) cs.primary else cs.onSurfaceVariant)
        }
    }
}
