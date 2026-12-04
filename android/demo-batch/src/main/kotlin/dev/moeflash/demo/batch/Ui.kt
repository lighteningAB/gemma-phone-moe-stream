package dev.moeflash.demo.batch

import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.statsLabel
import org.json.JSONObject
import kotlin.math.ceil

private val Gutter = 20.dp

@Composable
fun BatchScreen(state: BatchState, engine: Engine, imported: Imported?, actions: ScreenActions) {
    val engineState by rememberEngineState(engine)
    val ctx = LocalContext.current
    val thermal by produceState(0) { while (true) { value = thermalStatus(ctx); kotlinx.coroutines.delay(3_000) } }
    var query by rememberSaveable { mutableStateOf("") }
    var failedOnly by rememberSaveable { mutableStateOf(false) }
    val run = state.run

    Surface(color = MaterialTheme.colorScheme.background, modifier = Modifier.fillMaxSize()) {
        LazyColumn(
            modifier = Modifier.fillMaxSize().statusBarsPadding().imePadding(), // keep scrolled rows out of the status bar
            contentPadding = WindowInsets.safeDrawing.asPaddingValues().let {
                PaddingValues(top = 8.dp, bottom = it.calculateBottomPadding() + 24.dp)
            },
        ) {
            item(key = "header") { Header(engineState) }
            if (run == null) {
                item(key = "setup") { SetupPanel(state, imported, actions) }
            } else {
                item(key = "ledger") { LedgerPanel(state, run, engineState, thermal, actions) }
                val shown = run.items.filter { it.status == ItemStatus.DONE || it.status == ItemStatus.FAILED }
                item(key = "results-head") {
                    ResultsHeader(run, shown.size, query, { query = it }, failedOnly, { failedOnly = it }, actions.export)
                }
                val q = query.trim().lowercase()
                val filtered = shown.filter { i ->
                    (!failedOnly || i.status == ItemStatus.FAILED) &&
                        (q.isEmpty() || i.text.lowercase().contains(q) || run.job.searchText(i.result).contains(q))
                }
                if (shown.isEmpty()) {
                    item(key = "empty") { Quiet("Answers appear here as each note is finished.") }
                } else if (filtered.isEmpty()) {
                    item(key = "nomatch") { Quiet("Nothing matches “${query.trim()}”.") }
                }
                items(filtered, key = { "item-${it.id}" }) { ResultRow(run.job, it) }
            }
        }
    }
}

@Composable
private fun Header(engineState: EngineState) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = Gutter, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Glyphs.Moon, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(8.dp))
        Text("Overnight batch", style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
        EngineStatusChip(
            engineState,
            showHeat = false,
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            busyColor = LocalLedger.current.cellRunning,
            idleColor = LocalLedger.current.cellDone,
            textStyle = MeasureStyle.copy(fontSize = 11.sp),
        )
    }
}

// ---------------------------------------------------------------- setup

@Composable
private fun SetupPanel(state: BatchState, imported: Imported?, actions: ScreenActions) {
    var job by rememberSaveable { mutableStateOf(JobType.TAGS) }
    val useImport = imported != null && imported.notes.isNotEmpty()
    val notes = if (useImport) imported!!.notes else SAMPLE_PILE.map { it.text }
    Column(Modifier.padding(horizontal = Gutter), verticalArrangement = Arrangement.spacedBy(20.dp)) {
        Text(
            "Leave the phone a pile of notes. Come back to answers.",
            style = MaterialTheme.typography.headlineSmall,
            modifier = Modifier.padding(top = 12.dp),
        )
        Text(
            "A 26-billion-parameter model reads every note on this phone, one at a time, while other apps " +
                "still get their turn. Nothing leaves the device.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        Section("The pile") {
            Choice(
                selected = !useImport, icon = Glyphs.Pile,
                title = "Sample pile", detail = "40 notes, messages and clippings",
                onClick = actions.dropImport,
            )
            Choice(
                selected = useImport, icon = Glyphs.File,
                title = if (useImport) imported!!.name else "Import a text file",
                detail = when {
                    imported?.problem != null -> imported.problem
                    useImport -> "${imported!!.notes.size} notes · tap to pick another"
                    else -> "One note per block, blocks separated by a blank line"
                },
                detailColor = if (imported?.problem != null) MaterialTheme.colorScheme.error else null,
                onClick = actions.pickFile,
            )
        }

        Section("The job") {
            JobType.entries.forEach { j ->
                Choice(selected = job == j, icon = null, title = j.title, detail = j.blurb, onClick = { job = j })
            }
        }

        ChargingRow(state.onlyCharging, actions.onlyCharging)

        val perNote = estimateMs(job, notes)
        Text(
            "${notes.size} notes · about ${durationLabel(perNote * notes.size)} at the 26B's pace " +
                "(~${perNote / 1000} s a note, one or two in the shared queue at a time)",
            style = MeasureStyle, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Button(
            onClick = { actions.start(job, if (useImport) imported else null) },
            modifier = Modifier.fillMaxWidth().height(52.dp),
            shape = MaterialTheme.shapes.medium,
        ) {
            Icon(Glyphs.Play, null, Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text("Start the batch", style = MaterialTheme.typography.titleMedium)
        }
    }
}

/** Prompt at ~15 tok/s, answer at ~7 tok/s, plus a little overhead per job. */
private fun estimateMs(job: JobType, notes: List<String>): Long {
    if (notes.isEmpty()) return 0
    val avgChars = notes.sumOf { minOf(it.length, JobType.MAX_NOTE_CHARS) } / notes.size
    val prompt = 110 + avgChars / 4
    val out = when (job) { JobType.TAGS -> 40; JobType.ACTIONS -> 60; JobType.TRIAGE -> 35 }
    return (prompt * 1000L / 15) + (out * 1000L / 7) + 1500
}

@Composable
private fun Section(title: String, content: @Composable () -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, style = MaterialTheme.typography.titleMedium)
        content()
    }
}

@Composable
private fun Choice(
    selected: Boolean,
    icon: ImageVector?,
    title: String,
    detail: String,
    onClick: () -> Unit,
    detailColor: Color? = null,
) {
    val c = MaterialTheme.colorScheme
    Row(
        Modifier.fillMaxWidth()
            .border(BorderStroke(if (selected) 1.5.dp else 1.dp, if (selected) c.primary else c.outlineVariant), MaterialTheme.shapes.medium)
            .background(if (selected) c.primaryContainer.copy(alpha = 0.35f) else Color.Transparent, MaterialTheme.shapes.medium)
            .selectable(selected = selected, role = Role.RadioButton, onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, null, tint = if (selected) c.primary else c.onSurfaceVariant, modifier = Modifier.size(20.dp))
        } else {
            RadioButton(selected = selected, onClick = null, modifier = Modifier.size(20.dp))
        }
        Spacer(Modifier.width(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(detail, style = MaterialTheme.typography.bodySmall, color = detailColor ?: c.onSurfaceVariant)
        }
    }
}

@Composable
private fun ChargingRow(on: Boolean, set: (Boolean) -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable(role = Role.Switch) { set(!on) }.padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Glyphs.Bolt, null, tint = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size(18.dp))
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text("Only while charging", style = MaterialTheme.typography.bodyLarge)
            Text("Holds the next note until the phone is plugged in", style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = on, onCheckedChange = null)
    }
}

// ---------------------------------------------------------------- the run

@Composable
private fun LedgerPanel(state: BatchState, run: Run, engineState: EngineState, thermal: Int, actions: ScreenActions) {
    val c = MaterialTheme.colorScheme
    Column(Modifier.padding(horizontal = Gutter).animateContentSize(), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        Spacer(Modifier.height(4.dp))
        // the count, ledger style
        Row(verticalAlignment = Alignment.Bottom) {
            Text("${run.done}", style = MaterialTheme.typography.displayMedium.copy(fontFeatureSettings = "lnum, tnum"))
            Text(
                " of ${run.items.size}",
                style = MaterialTheme.typography.headlineSmall, color = c.onSurfaceVariant,
                modifier = Modifier.padding(bottom = 6.dp),
            )
            Spacer(Modifier.weight(1f))
            Column(horizontalAlignment = Alignment.End, modifier = Modifier.padding(bottom = 6.dp)) {
                Text(controlLabel(state), style = MaterialTheme.typography.titleMedium, color = controlColor(state))
                Text("${run.job.title} · ${run.source}", style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant,
                    maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.widthIn(max = 200.dp))
            }
        }

        Ledger(run, state.live.keys)

        Measures(run, state, engineState, thermal)

        state.wait?.let { WaitNote(it) }

        // what the engine is doing right now: the running note and the one waiting behind it
        state.live.entries.sortedBy { if (it.value.phase == LivePhase.QUEUED) 1 else 0 }.forEach { (id, live) ->
            run.items.firstOrNull { it.id == id }?.let { LiveCard(it, live) }
        }

        state.lastStats?.let {
            Text("last note: " + statsLabel(it), style = MeasureStyle.copy(fontSize = 11.sp), color = c.onSurfaceVariant)
        }

        Controls(state, run, actions)
        if (state.control == Control.RUNNING || state.control == Control.PAUSED) ChargingRow(state.onlyCharging, actions.onlyCharging)
        HorizontalDivider(color = c.outlineVariant, modifier = Modifier.padding(top = 4.dp))
    }
}

private fun controlLabel(s: BatchState): String = when (s.control) {
    Control.RUNNING -> when (s.wait) {
        Wait.Charger -> "Waiting for charger"
        Wait.Cooling -> "Cooling down"
        is Wait.Engine -> "Engine away"
        null -> "Working"
    }
    Control.PAUSED -> "Paused"
    Control.CANCELLED -> "Cancelled"
    Control.DONE -> "Finished"
    Control.IDLE -> ""
}

@Composable
private fun controlColor(s: BatchState): Color = when {
    s.control == Control.RUNNING && s.wait == null -> LocalLedger.current.cellRunning
    s.control == Control.DONE -> MaterialTheme.colorScheme.secondary
    else -> MaterialTheme.colorScheme.onSurfaceVariant
}

/**
 * One cell per note, in pile order: empty, in progress (pulsing lamp amber), finished (moonlight;
 * for the triage job, coloured by urgency; for action items, dim when the note had none), failed.
 */
@Composable
private fun Ledger(run: Run, live: Set<Int>) {
    val l = LocalLedger.current
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(
        0.35f, 1f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "pulseAlpha")
    val n = run.items.size
    val cols = when { n <= 40 -> 10; n <= 120 -> 20; else -> 30 }
    val rows = ceil(n / cols.toFloat()).toInt().coerceAtLeast(1)
    val gapDp = if (cols <= 10) 5.dp else 3.dp
    val desc = "${run.done} of $n notes done, ${run.failed} failed"
    Canvas(
        Modifier.fillMaxWidth()
            .height(((if (cols <= 10) 22 else if (cols <= 20) 14 else 9) * rows + (rows - 1) * gapDp.value).dp)
            .semantics { contentDescription = desc },
    ) {
        val gap = gapDp.toPx()
        val cell = (size.width - gap * (cols - 1)) / cols
        val h = (size.height - gap * (rows - 1)) / rows
        val r = CornerRadius(minOf(cell, h) * 0.22f)
        run.items.forEachIndexed { i, item ->
            val x = (i % cols) * (cell + gap)
            val y = (i / cols) * (h + gap)
            val tl = Offset(x, y)
            val sz = Size(cell, h)
            when {
                item.id in live || item.status == ItemStatus.RUNNING -> drawRoundRect(l.cellRunning.copy(alpha = pulse), tl, sz, r)
                item.status == ItemStatus.DONE -> drawRoundRect(doneColor(run.job, item.result, l), tl, sz, r)
                item.status == ItemStatus.FAILED -> {
                    drawRoundRect(l.cellEmpty, tl, sz, r)
                    drawRoundRect(l.cellFailed, tl + Offset(1f, 1f), Size(cell - 2f, h - 2f), r, style = Stroke(2.dp.toPx()))
                }
                item.status == ItemStatus.SKIPPED -> drawRoundRect(l.cellEmpty.copy(alpha = 0.45f), tl, sz, r)
                else -> drawRoundRect(l.cellEmpty, tl, sz, r)
            }
        }
    }
}

private fun doneColor(job: JobType, result: JSONObject?, l: LedgerColors): Color = when (job) {
    JobType.TRIAGE -> when (result?.optString("urgency")) { "high" -> l.high; "medium" -> l.medium; else -> l.cellDone.copy(alpha = 0.55f) }
    JobType.ACTIONS -> if ((result?.optJSONArray("actions")?.length() ?: 0) > 0) l.cellDone else l.cellDone.copy(alpha = 0.4f)
    JobType.TAGS -> l.cellDone
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Measures(run: Run, state: BatchState, engineState: EngineState, thermal: Int) {
    val running = state.control == Control.RUNNING
    val left = run.left
    val heat = buildString {
        append(thermalLabel(thermal))
        if (engineState.batteryTempC > 0f) append(" · %.0f°C".format(engineState.batteryTempC))
    }
    val cells = listOf(
        "pace" to if (run.itemsPerHour > 0) "%.0f notes/h".format(run.itemsPerHour) else "measuring",
        "finish" to when {
            left == 0 -> "all done"
            run.msPerItem == 0L -> "after first note"
            running -> "≈ ${clockIn(run.etaMs)} · ${durationLabel(run.etaMs)}"
            else -> "${durationLabel(run.etaMs)} left"
        },
        "tokens" to "${formatTokens(run.tokens)} read + written",
        "phone" to heat,
    )
    FlowRow(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(0.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
        maxItemsInEachRow = 2,
    ) {
        cells.forEach { (k, v) ->
            Column(Modifier.weight(1f)) {
                Text(k, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Text(v, style = MeasureStyle.copy(fontSize = 13.sp), maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
    }
    if (run.failed > 0) {
        Text("${run.failed} note${if (run.failed == 1) "" else "s"} failed after three tries; see the results below.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
    }
}

@Composable
private fun WaitNote(w: Wait) {
    val (title, body) = when (w) {
        Wait.Charger -> "Waiting for the charger" to "The next note starts when the phone is plugged in."
        Wait.Cooling -> "Letting the phone cool" to "The phone reports severe heat. The batch continues once it settles."
        is Wait.Engine -> {
            val secs by produceState(0L, w.untilMs) {
                while (true) { value = ((w.untilMs - System.currentTimeMillis()) / 1000).coerceAtLeast(0); kotlinx.coroutines.delay(1_000) }
            }
            "Engine unavailable" to "${w.message}. " +
                (if (secs > 0) "Trying again in $secs s" else "Trying again now") + "; finished notes are kept."
        }
    }
    Surface(color = MaterialTheme.colorScheme.surfaceContainerHigh, shape = MaterialTheme.shapes.medium) {
        Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            Text(body, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun LiveCard(item: Item, live: Live) {
    val c = MaterialTheme.colorScheme
    val l = LocalLedger.current
    val label = when (live.phase) {
        LivePhase.QUEUED -> if (live.position > 0) "In the shared queue · ${live.position} ahead" else "Next in line"
        LivePhase.LOADING -> "Engine is loading the model"
        LivePhase.READING -> "Reading note ${item.id + 1}"
        LivePhase.WRITING -> if (live.tps > 0) "Writing · %.1f tok/s".format(live.tps) else "Writing"
    }
    val active = live.phase != LivePhase.QUEUED
    Surface(
        color = if (active) c.surfaceContainer else Color.Transparent,
        shape = MaterialTheme.shapes.medium,
        border = if (active) null else BorderStroke(1.dp, c.outlineVariant),
    ) {
        Column(Modifier.fillMaxWidth().padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(7.dp).background(if (active) l.cellRunning else c.outline, CircleShape))
                Spacer(Modifier.width(8.dp))
                Text(label, style = MeasureStyle, color = if (active) c.onSurface else c.onSurfaceVariant, modifier = Modifier.weight(1f))
                Text("#%02d".format(item.id + 1), style = MeasureStyle, color = c.onSurfaceVariant)
            }
            Text(item.text, style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant,
                maxLines = if (active) 3 else 1, overflow = TextOverflow.Ellipsis)
            if (live.phase == LivePhase.WRITING) {
                StreamingText(live.text, streaming = true, style = MeasureStyle.copy(fontSize = 11.sp), color = c.onSurface,
                    cursorColor = l.cellRunning)
            }
        }
    }
}

@Composable
private fun Controls(state: BatchState, run: Run, actions: ScreenActions) {
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
        when (state.control) {
            Control.RUNNING -> {
                Button(onClick = actions.pause, shape = MaterialTheme.shapes.medium) {
                    Icon(Glyphs.Pause, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Pause")
                }
                OutlinedButton(onClick = actions.cancel, shape = MaterialTheme.shapes.medium) {
                    Icon(Glyphs.Stop, null, Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text("Cancel")
                }
            }
            Control.PAUSED -> {
                Button(onClick = actions.resume, shape = MaterialTheme.shapes.medium) {
                    Icon(Glyphs.Play, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text("Resume · ${run.left} left")
                }
                OutlinedButton(onClick = actions.cancel, shape = MaterialTheme.shapes.medium) { Text("Cancel") }
            }
            Control.DONE, Control.CANCELLED, Control.IDLE -> {
                Button(onClick = actions.clear, shape = MaterialTheme.shapes.medium,
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.secondary,
                        contentColor = MaterialTheme.colorScheme.onSecondary)) { Text("New batch") }
                Text(if (state.control == Control.DONE) "Results stay until you start another." else "Finished notes are kept below.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

// ---------------------------------------------------------------- results

@Composable
private fun ResultsHeader(
    run: Run, count: Int, query: String, setQuery: (String) -> Unit,
    failedOnly: Boolean, setFailedOnly: (Boolean) -> Unit, export: () -> Unit,
) {
    val c = MaterialTheme.colorScheme
    Column(Modifier.padding(horizontal = Gutter).padding(top = 20.dp, bottom = 8.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Results", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.width(8.dp))
            Text("$count", style = MeasureStyle, color = c.onSurfaceVariant)
            Spacer(Modifier.weight(1f))
            TextButton(onClick = export, enabled = count > 0) {
                Icon(Glyphs.Share, null, Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text("Export JSON")
            }
        }
        if (count > 0) {
            OutlinedTextField(
                value = query, onValueChange = setQuery, singleLine = true,
                modifier = Modifier.fillMaxWidth(),
                placeholder = { Text(searchHint(run.job)) },
                leadingIcon = { Icon(Glyphs.Search, null, Modifier.size(20.dp)) },
                trailingIcon = if (query.isNotEmpty()) {
                    { IconButton(onClick = { setQuery("") }) { Icon(Glyphs.Close, "Clear search", Modifier.size(18.dp)) } }
                } else null,
                shape = MaterialTheme.shapes.medium,
                colors = OutlinedTextFieldDefaults.colors(unfocusedBorderColor = c.outlineVariant),
            )
            if (run.failed > 0) {
                FilterChip(
                    selected = failedOnly, onClick = { setFailedOnly(!failedOnly) },
                    label = { Text("Failed only · ${run.failed}") },
                    colors = FilterChipDefaults.filterChipColors(selectedContainerColor = c.errorContainerSafe()),
                )
            }
        }
    }
}

@Composable
private fun androidx.compose.material3.ColorScheme.errorContainerSafe() = error.copy(alpha = 0.15f)

private fun searchHint(job: JobType) = when (job) {
    JobType.TAGS -> "Search notes, tags, summaries"
    JobType.ACTIONS -> "Search notes, tasks, owners"
    JobType.TRIAGE -> "Search notes, or try “high”"
}

@Composable
private fun ResultRow(job: JobType, item: Item) {
    var open by rememberSaveable(item.id) { mutableStateOf(false) }
    val c = MaterialTheme.colorScheme
    Column(
        Modifier.fillMaxWidth().clickable { open = !open }.padding(horizontal = Gutter, vertical = 12.dp).animateContentSize(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(verticalAlignment = Alignment.Top) {
            Text("%02d".format(item.id + 1), style = MeasureStyle, color = c.onSurfaceVariant, modifier = Modifier.width(30.dp).padding(top = 2.dp))
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (item.status == ItemStatus.FAILED) {
                    Text("Could not process: ${item.error ?: "unknown error"}", style = MaterialTheme.typography.bodyMedium, color = c.error)
                } else {
                    ResultBody(job, item.result)
                }
                Text(item.text, style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant,
                    maxLines = if (open) Int.MAX_VALUE else 2, overflow = TextOverflow.Ellipsis)
                if (open) {
                    val meta = buildList {
                        if (item.ms > 0) add("%.0f s".format(item.ms / 1000.0))
                        if (item.promptTokens + item.genTokens > 0) add("${item.promptTokens} in · ${item.genTokens} out")
                        if (item.tps > 0) add("%.1f tok/s".format(item.tps))
                        if (item.attempts > 0) add("${item.attempts + if (item.status == ItemStatus.DONE) 1 else 0} tries")
                    }.joinToString(" · ")
                    if (meta.isNotEmpty()) Text(meta, style = MeasureStyle.copy(fontSize = 11.sp), color = c.onSurfaceVariant)
                }
            }
        }
    }
    HorizontalDivider(color = c.outlineVariant.copy(alpha = 0.6f), modifier = Modifier.padding(start = Gutter + 30.dp, end = Gutter))
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ResultBody(job: JobType, r: JSONObject?) {
    val c = MaterialTheme.colorScheme
    val l = LocalLedger.current
    if (r == null) return
    when (job) {
        JobType.TAGS -> {
            Text(r.optString("summary"), style = MaterialTheme.typography.bodyLarge)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                r.optJSONArray("tags")?.strings()?.forEach { t ->
                    Text(t, style = MaterialTheme.typography.labelMedium, color = c.secondary,
                        modifier = Modifier.background(c.secondaryContainer.copy(alpha = 0.55f), RoundedCornerShape(4.dp))
                            .padding(horizontal = 7.dp, vertical = 2.dp))
                }
            }
        }
        JobType.ACTIONS -> {
            val arr = r.optJSONArray("actions")
            if (arr == null || arr.length() == 0) {
                Text("No actions in this note", style = MaterialTheme.typography.bodyMedium, color = c.onSurfaceVariant)
            } else for (i in 0 until arr.length()) {
                val a = arr.getJSONObject(i)
                Row(verticalAlignment = Alignment.Top) {
                    Box(Modifier.padding(top = 5.dp).size(11.dp).border(1.5.dp, c.primary, RoundedCornerShape(3.dp)))
                    Spacer(Modifier.width(10.dp))
                    Column {
                        Text(a.optString("task"), style = MaterialTheme.typography.bodyLarge)
                        val who = listOf(a.optString("owner"), a.optString("due")).filter { it.isNotBlank() }
                        if (who.isNotEmpty()) Text(
                            buildAnnotatedString {
                                if (a.optString("owner").isNotBlank()) withStyle(SpanStyle(fontWeight = FontWeight.Medium)) { append(a.optString("owner")) }
                                if (a.optString("owner").isNotBlank() && a.optString("due").isNotBlank()) append("  ·  ")
                                if (a.optString("due").isNotBlank()) append("due ${a.optString("due")}")
                            },
                            style = MaterialTheme.typography.bodySmall, color = c.onSurfaceVariant,
                        )
                    }
                }
            }
        }
        JobType.TRIAGE -> {
            val u = r.optString("urgency")
            val s = r.optString("sentiment")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                val uc = when (u) { "high" -> l.high; "medium" -> l.medium; else -> l.low }
                Text(u.uppercase(), style = MeasureStyle.copy(fontSize = 11.sp, fontWeight = FontWeight.Bold), color = uc,
                    modifier = Modifier.border(1.dp, uc, RoundedCornerShape(4.dp)).padding(horizontal = 6.dp, vertical = 1.dp))
                val sc = when (s) { "positive" -> l.positive; "negative" -> l.negative; else -> c.onSurfaceVariant }
                Text(s, style = MaterialTheme.typography.labelLarge, color = sc)
            }
            if (r.optString("reason").isNotBlank()) Text(r.optString("reason"), style = MaterialTheme.typography.bodyLarge)
        }
    }
}

@Composable
private fun Quiet(text: String) {
    Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(horizontal = Gutter, vertical = 16.dp))
}
