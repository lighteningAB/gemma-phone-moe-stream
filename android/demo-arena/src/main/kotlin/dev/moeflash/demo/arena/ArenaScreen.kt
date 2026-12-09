package dev.moeflash.demo.arena

import android.os.SystemClock
import android.util.Log
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.generationLabel
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import kotlinx.coroutines.delay

const val FALLBACK_SMALL = "gemma-4-E4B_q4_0-it"
const val FALLBACK_BIG = "gemma-4-26B_q4_0-it"

private enum class Corner { SMALL, BIG }

@Composable
fun ArenaScreen(engine: Engine, tally: Tally, autoRun: MainActivity.AutoRun?, onAutoRunTaken: () -> Unit) {
    val engineState by rememberEngineState(engine)
    val small = rememberGeneration(engine)
    val big = rememberGeneration(engine)

    // Model names from the service; the known names are the fallback.
    var smallName by remember { mutableStateOf(FALLBACK_SMALL) }
    var bigName by remember { mutableStateOf(FALLBACK_BIG) }
    var modelsChecked by remember { mutableStateOf(false) }
    var modelNote by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(engine) {
        try {
            val models = engine.models()
            models.firstOrNull { !it.moeFlash && it.name.contains("E4B", ignoreCase = true) }
                ?.let { smallName = it.name }
                ?: models.firstOrNull { !it.moeFlash }?.let { smallName = it.name }
                ?: run { modelNote = "No small dense model listed on this phone; the 4B run will fail." }
            (models.firstOrNull { it.isDefault && it.moeFlash } ?: models.firstOrNull { it.moeFlash })?.let { bigName = it.name }
        } catch (e: Exception) {
            modelNote = "Could not list models (${e.message ?: "engine unavailable"}); using the default names."
        }
        modelsChecked = true
    }

    var selected by remember { mutableIntStateOf(0) } // index into CHALLENGES, or -1 for free input
    var customText by remember { mutableStateOf("") }
    var current by remember { mutableStateOf<Challenge?>(null) } // the challenge of the last run, frozen
    var vote by remember { mutableStateOf<Vote?>(null) }
    var runStartedAt by remember { mutableLongStateOf(0L) }
    var confirmReset by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()
    val context = androidx.compose.ui.platform.LocalContext.current

    val running = small.isRunning || big.isRunning
    var now by remember { mutableLongStateOf(SystemClock.elapsedRealtime()) }
    LaunchedEffect(running) { while (running) { now = SystemClock.elapsedRealtime(); delay(200) } }

    fun request(ch: Challenge, corner: Corner) = GenRequest(
        messages = listOf(system(SYSTEM_PROMPT), user(ch.prompt)),
        maxTokens = ch.maxTokens,
        temperature = 0f, // greedy: both models get the same, repeatable treatment
        model = if (corner == Corner.SMALL) smallName else bigName,
        thinking = false,
        fakeResponse = if (corner == Corner.SMALL) ch.fakeSmall else ch.fakeBig,
    )

    fun log(corner: Corner, text: String, s: Stats) = runCatching {
        java.io.File(context.filesDir, "answer_${corner.name.lowercase()}.txt").writeText(text)
    }.let { Log.i(
        "MoeDemo",
        "[arena] ${corner.name.lowercase()} model=${s.model} reason=${s.stopReason} gen=${s.generatedTokens} " +
            "decode_tps=%.2f prompt_tps=%.2f wait_ms=${s.queueWaitMs} load_ms=${s.loadMs} run_ms=${s.runMs} text=%s"
                .format(s.decodeTps, s.promptTps, text.take(80).replace('\n', ' ')),
    ) }

    fun run(ch: Challenge) {
        current = ch; vote = null
        runStartedAt = SystemClock.elapsedRealtime(); now = runStartedAt
        // Submitted in this order: the service runs them in turn, the 4B first, then it switches to the 26B.
        small.start(request(ch, Corner.SMALL)) { t, s -> log(Corner.SMALL, t, s) }
        big.start(request(ch, Corner.BIG)) { t, s -> log(Corner.BIG, t, s) }
    }

    fun stop() { small.cancel(); big.cancel() }

    val chosen: Challenge? = if (selected >= 0) CHALLENGES[selected] else customText.trim().takeIf { it.isNotEmpty() }?.let(::customChallenge)

    LaunchedEffect(autoRun, modelsChecked) {
        val a = autoRun ?: return@LaunchedEffect
        if (!modelsChecked) return@LaunchedEffect
        if (a.prompt != null) { selected = -1; customText = a.prompt; run(customChallenge(a.prompt).copy(maxTokens = a.maxTokens)) }
        else { selected = a.challenge; run(CHALLENGES[a.challenge]) }
        onAutoRunTaken()
    }

    val bothDone = current != null && small.phase == Phase.DONE && big.phase == Phase.DONE
    // Bring the answers into view on start, and the verdict once both are in.
    LaunchedEffect(current, runStartedAt) { if (current != null) listState.animateScrollToItem(2) }
    LaunchedEffect(bothDone) { if (bothDone) { delay(300); listState.animateScrollToItem(4) } }

    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).statusBarsPadding()) {
        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            item("header") {
                Header(engine.isFake, engineState, tally.counts, modelNote, onReset = { confirmReset = true })
            }
            item("picker") {
                Picker(
                    selected = selected, onSelect = { selected = it }, customText = customText,
                    onCustom = { customText = it }, enabled = !running,
                )
            }
            item("small") {
                AnswerPanel(
                    corner = Corner.SMALL, modelName = smallName, gen = small, other = big, challenge = current,
                    now = now, runStartedAt = runStartedAt,
                )
            }
            item("big") {
                AnswerPanel(
                    corner = Corner.BIG, modelName = bigName, gen = big, other = small, challenge = current,
                    now = now, runStartedAt = runStartedAt,
                )
            }
            item("verdict") {
                AnimatedVisibility(bothDone, enter = fadeIn(tween(300)) + expandVertically(tween(300))) {
                    val ch = current
                    val ss = small.stats; val bs = big.stats
                    if (ch != null && ss != null && bs != null) {
                        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
                            TaleOfTheTape(ss, bs)
                            VoteCard(
                                challenge = ch, vote = vote,
                                onVote = { v -> vote?.let(tally::remove); tally.add(v); vote = v },
                                onUndo = { vote?.let(tally::remove); vote = null },
                            )
                        }
                    }
                }
            }
        }
        BottomBar(
            small = small, big = big, maxTokens = current?.maxTokens ?: 200, running = running, bothDone = bothDone, voted = vote != null,
            canRun = chosen != null, now = now, runStartedAt = runStartedAt,
            onRun = { chosen?.let(::run) }, onStop = ::stop,
        )
    }

    if (confirmReset) {
        AlertDialog(
            onDismissRequest = { confirmReset = false },
            title = { Text("Reset the tally?") },
            text = { Text("This clears the ${tally.counts.total} votes stored on this phone. It cannot be undone.") },
            confirmButton = { TextButton(onClick = { tally.reset(); confirmReset = false }) { Text("Reset") } },
            dismissButton = { TextButton(onClick = { confirmReset = false }) { Text("Keep") } },
        )
    }
}

// ---------------------------------------------------------------- header and tally

@Composable
private fun Header(fake: Boolean, state: dev.moeflash.demokit.EngineState, counts: Counts, modelNote: String?, onReset: () -> Unit) {
    val c = LocalCorners.current
    Column(Modifier.padding(top = 12.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.Bottom) {
                    Text("Small", style = MaterialTheme.typography.headlineMedium, color = c.small)
                    Text(" vs ", style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Normal),
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(bottom = 2.dp))
                    Text("Big", style = MaterialTheme.typography.headlineMedium, color = c.big)
                }
                Text(
                    "Same prompt, two Gemma models, both on this phone.",
                    style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            EngineStatusChip(
                state, showHeat = true,
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                busyColor = c.big, idleColor = c.small,
                textStyle = MaterialTheme.typography.labelSmall,
            )
            state.modelId?.let {
                Text(
                    "in memory: ${shortName(it)}", style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
            }
        }
        if (fake) Note("Fake mode: canned answers and simulated timing. No model is running.")
        modelNote?.let { Note(it) }
        TallyBar(counts, onReset)
    }
}

@Composable
private fun Note(text: String) {
    Text(
        text,
        modifier = Modifier.fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.small)
            .padding(horizontal = 10.dp, vertical = 8.dp),
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

/** Running tally as one proportional beam: teal for the 4B, grey for ties, ember for the 26B. */
@Composable
private fun TallyBar(counts: Counts, onReset: () -> Unit) {
    val c = LocalCorners.current
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Your votes on this phone", style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f))
            if (counts.total > 0) {
                TextButton(onClick = onReset, contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)) {
                    Text("Reset", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
        val shape = RoundedCornerShape(5.dp)
        Row(
            Modifier.fillMaxWidth().height(10.dp).background(MaterialTheme.colorScheme.surfaceVariant, shape).clip(shape)
                .semantics { contentDescription = "4B ${counts.small}, tie ${counts.tie}, 26B ${counts.big}, both wrong ${counts.neither}" },
        ) {
            if (counts.total > 0) {
                listOf(counts.small to c.small, counts.tie to c.tie, counts.big to c.big, counts.neither to c.rule)
                    .filter { it.first > 0 }
                    .forEach { (n, col) -> Box(Modifier.weight(n.toFloat()).fillMaxHeight().background(col)) }
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            LegendItem("4B", counts.small, c.small)
            LegendItem("Tie", counts.tie, c.tie)
            LegendItem("26B", counts.big, c.big)
            LegendItem("Both wrong", counts.neither, c.rule)
        }
    }
}

@Composable
private fun LegendItem(label: String, n: Int, color: Color) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        Box(Modifier.size(8.dp).background(color, CircleShape))
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text("$n", style = MaterialTheme.typography.labelMedium.copy(fontFamily = Figures, fontWeight = FontWeight.Bold))
    }
}

// ---------------------------------------------------------------- challenge picker

@Composable
private fun Picker(selected: Int, onSelect: (Int) -> Unit, customText: String, onCustom: (String) -> Unit, enabled: Boolean) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Text("Pick a challenge", style = MaterialTheme.typography.titleSmall)
        LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp), contentPadding = PaddingValues(end = 8.dp)) {
            itemsIndexed(CHALLENGES, key = { _, ch -> ch.id }) { i, ch ->
                ArenaChip(ch.title, selected == i, enabled) { onSelect(i) }
            }
            item("custom") { ArenaChip("Your own", selected == -1, enabled) { onSelect(-1) } }
        }
        Surface(
            color = MaterialTheme.colorScheme.surfaceContainer, shape = MaterialTheme.shapes.large,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (selected >= 0) {
                    val ch = CHALLENGES[selected]
                    Text(ch.kind, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(ch.prompt, style = MaterialTheme.typography.bodyLarge)
                } else {
                    Text("Free input", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    OutlinedTextField(
                        value = customText, onValueChange = { onCustom(it.take(600)) }, enabled = enabled,
                        modifier = Modifier.fillMaxWidth(), minLines = 2, maxLines = 6,
                        placeholder = { Text("Ask something where size might matter") },
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = MaterialTheme.colorScheme.onSurface,
                            cursorColor = MaterialTheme.colorScheme.onSurface,
                        ),
                    )
                    Text(
                        "Short prompts keep the wait short: both models read it, then write up to 180 tokens each.",
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun ArenaChip(label: String, selected: Boolean, enabled: Boolean, onClick: () -> Unit) {
    FilterChip(
        selected = selected, onClick = onClick, enabled = enabled, label = { Text(label) },
        shape = MaterialTheme.shapes.small,
        colors = FilterChipDefaults.filterChipColors(
            selectedContainerColor = MaterialTheme.colorScheme.primary,
            selectedLabelColor = MaterialTheme.colorScheme.onPrimary,
        ),
    )
}

// ---------------------------------------------------------------- answer panels

@Composable
private fun AnswerPanel(
    corner: Corner, modelName: String, gen: Generation, other: Generation, challenge: Challenge?,
    now: Long, runStartedAt: Long,
) {
    val c = LocalCorners.current
    val accent = if (corner == Corner.SMALL) c.small else c.big
    val tint = if (corner == Corner.SMALL) c.smallTint else c.bigTint
    val isBig = corner == Corner.BIG
    // Since when the panel is in its current phase, for the elapsed counters.
    val phaseSince = remember(gen.phase) { SystemClock.elapsedRealtime() }
    val switching = isBig && (gen.phase == Phase.LOADING ||
        (gen.phase == Phase.QUEUED && gen.queuePosition == 0 && !other.isRunning && other.phase != Phase.IDLE))
            || (!isBig && gen.phase == Phase.LOADING)

    Surface(
        shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(1.dp, if (gen.isRunning) accent else MaterialTheme.colorScheme.outlineVariant),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column {
            // Corner header: a weight sized to the model, its name, what it is.
            Row(
                Modifier.fillMaxWidth().background(tint).padding(horizontal = 14.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Weight(if (isBig) 30.dp else 14.dp, accent, Modifier.width(30.dp))
                Column(Modifier.weight(1f)) {
                    Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(if (isBig) "26B" else "4B", style = MaterialTheme.typography.titleLarge, color = accent)
                        Text(
                            if (isBig) "mixture of experts · experts read from flash" else "dense · held in RAM",
                            style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(bottom = 3.dp), maxLines = 1, overflow = TextOverflow.Ellipsis,
                        )
                    }
                    Text(modelName, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                Text(if (isBig) "2nd" else "1st", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }

            Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                val status = panelStatus(gen, isBig, other, switching)
                when {
                    gen.phase == Phase.IDLE -> Text(
                        if (isBig) "Answers second, after the model switch." else "Answers first.",
                        style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    gen.text.isEmpty() && gen.isRunning -> WaitingBlock(
                        status = status, seconds = (now - phaseSince) / 1000.0, totalSeconds = (now - runStartedAt) / 1000.0,
                        accent = accent, switching = switching, isBig = isBig,
                    )
                    else -> {
                        val shown = cleanAnswer(gen.text)
                        dev.moeflash.demokit.StreamingText(
                            if (shown.isEmpty() && !gen.isRunning) "(no answer)" else shown,
                            streaming = gen.isRunning,
                            style = if (challenge?.code == true)
                                MaterialTheme.typography.bodyMedium.copy(fontFamily = Figures)
                            else MaterialTheme.typography.bodyLarge,
                            cursorColor = accent,
                        )
                    }
                }
                if (gen.phase == Phase.ERROR) {
                    Text(gen.error ?: "Error", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
                }
                if (gen.phase == Phase.ANSWERING) {
                    Text(status, style = MaterialTheme.typography.labelSmall, color = accent)
                }
                if (gen.phase == Phase.CANCELLED) {
                    Text("Stopped", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                val ch = challenge
                if (gen.phase == Phase.DONE && ch?.check != null) {
                    val r = ch.check.invoke(cleanAnswer(gen.text))
                    CheckLine(r)
                }
                gen.stats?.let { StatsRow(it, accent) }
            }
        }
    }
}

private fun panelStatus(g: Generation, isBig: Boolean, other: Generation, switching: Boolean): String = when {
    switching && isBig -> "Switching models: the 4B leaves memory, the 26B loads"
    switching -> "Loading the 4B: the 26B leaves memory"
    g.phase == Phase.QUEUED && isBig && other.isRunning && g.queuePosition <= 1 -> "Next in line, after the 4B"
    g.phase == Phase.QUEUED && g.queuePosition > 0 -> "Waiting for other apps · ${g.queuePosition} ahead"
    else -> generationLabel(g)
}

@Composable
private fun WaitingBlock(status: String, seconds: Double, totalSeconds: Double, accent: Color, switching: Boolean, isBig: Boolean) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(status, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
            Text("%.1f s".format(seconds), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        LinearProgressIndicator(
            modifier = Modifier.fillMaxWidth().height(3.dp), color = accent,
            trackColor = MaterialTheme.colorScheme.surfaceVariant, strokeCap = StrokeCap.Round,
        )
        if (switching && isBig) {
            Text(
                "Only one model fits in memory. The 26B keeps its shared core in RAM and streams its experts from flash; the switch takes 3 to 5 s.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        } else if (isBig && totalSeconds > 0) {
            Text(
                "The 4B goes first. This panel starts when it finishes.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun CheckLine(r: Check) {
    val color = if (r.passed) LocalCorners.current.small else MaterialTheme.colorScheme.error
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Canvas(Modifier.size(16.dp)) {
            val w = size.width
            drawCircle(color, radius = w / 2, style = Stroke(1.5.dp.toPx()))
            val sw = 1.8.dp.toPx()
            if (r.passed) {
                drawLine(color, Offset(w * .28f, w * .52f), Offset(w * .44f, w * .68f), sw, StrokeCap.Round)
                drawLine(color, Offset(w * .44f, w * .68f), Offset(w * .74f, w * .34f), sw, StrokeCap.Round)
            } else {
                drawLine(color, Offset(w * .33f, w * .33f), Offset(w * .67f, w * .67f), sw, StrokeCap.Round)
                drawLine(color, Offset(w * .67f, w * .33f), Offset(w * .33f, w * .67f), sw, StrokeCap.Round)
            }
        }
        Text("Rule check: ${r.note}", style = MaterialTheme.typography.labelMedium, color = color)
    }
}

/** tok/s, tokens and seconds for one answer, plus the fine print (prompt speed, wait, switch, cut). */
@Composable
private fun StatsRow(s: Stats, accent: Color) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
            Figure("%.1f".format(s.decodeTps), "tok/s", accent)
            Figure("${s.generatedTokens}", "tokens", accent)
            Figure("%.1f".format(s.runMs / 1000.0), "s answering", accent)
        }
        val fine = buildList {
            if (s.promptTps > 0) add("prompt %.1f tok/s".format(s.promptTps))
            add("waited %.1f s".format(s.queueWaitMs / 1000.0))
            if (s.loadMs > 0) add("model switch %.1f s".format(s.loadMs / 1000.0))
            if (s.stopReason == "length") add("cut at the token limit")
            if (s.stopReason == "cancelled") add("stopped")
        }.joinToString(" · ")
        Text(fine, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun Figure(value: String, unit: String, accent: Color) {
    Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(value, style = MaterialTheme.typography.titleMedium.copy(fontFamily = Figures, fontWeight = FontWeight.Bold), color = accent)
        Text(unit, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(bottom = 2.dp))
    }
}

/** A disc sized to the model: the subject of the app in one mark. */
@Composable
private fun Weight(diameter: Dp, color: Color, modifier: Modifier = Modifier) {
    Box(modifier, contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.size(diameter).background(color, CircleShape))
    }
}

// ---------------------------------------------------------------- verdict

/** Honest speed comparison: the 4B is faster, and this says by how much. */
@Composable
private fun TaleOfTheTape(s: Stats, b: Stats) {
    val c = LocalCorners.current
    Surface(color = MaterialTheme.colorScheme.surfaceContainer, shape = MaterialTheme.shapes.large, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("Speed", style = MaterialTheme.typography.titleSmall)
            Text(speedSentence(s, b), style = MaterialTheme.typography.bodyMedium)
            PairBar("Writing speed", s.decodeTps, b.decodeTps, "%.1f tok/s", c.small, c.big)
            PairBar("Time answering", s.runMs / 1000.0, b.runMs / 1000.0, "%.1f s", c.small, c.big)
            PairBar("Answer length", s.generatedTokens.toDouble(), b.generatedTokens.toDouble(), "%.0f tok", c.small, c.big)
            Text(
                "Faster is not the question below. Judge the answers.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private fun speedSentence(s: Stats, b: Stats): String {
    if (s.decodeTps <= 0 || b.decodeTps <= 0) return "Speed figures are missing for one of the answers."
    val ratio = s.decodeTps / b.decodeTps
    val gap = (b.runMs - s.runMs) / 1000.0
    val speed = if (ratio >= 1.05) "The 4B wrote %.1f times as fast".format(ratio)
    else if (ratio <= 0.95) "The 26B wrote %.1f times as fast".format(1 / ratio)
    else "Both wrote at about the same speed"
    val time = when {
        gap > 0.5 -> " and finished %.1f s sooner".format(gap)
        gap < -0.5 -> ", but the 26B finished %.1f s sooner".format(-gap)
        else -> ""
    }
    val switch = if (b.loadMs > 0) " The 26B also paid %.1f s to switch models.".format(b.loadMs / 1000.0) else ""
    return "$speed$time.$switch"
}

@Composable
private fun PairBar(label: String, a: Double, b: Double, fmt: String, ca: Color, cb: Color) {
    val max = maxOf(a, b, 1e-6)
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        BarLine("4B", a / max, fmt.format(a), ca)
        BarLine("26B", b / max, fmt.format(b), cb)
    }
}

@Composable
private fun BarLine(tag: String, fraction: Double, value: String, color: Color) {
    val f by animateFloatAsState(fraction.toFloat().coerceIn(0.02f, 1f), tween(700), label = "bar")
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(tag, style = MaterialTheme.typography.labelSmall, modifier = Modifier.width(30.dp))
        Box(Modifier.weight(1f).height(8.dp)) {
            Box(Modifier.fillMaxWidth(f).fillMaxHeight().background(color, RoundedCornerShape(4.dp)))
        }
        Text(value, style = MaterialTheme.typography.labelSmall, modifier = Modifier.width(72.dp), maxLines = 1)
    }
}

@Composable
private fun VoteCard(challenge: Challenge, vote: Vote?, onVote: (Vote) -> Unit, onUndo: () -> Unit) {
    val c = LocalCorners.current
    Surface(
        shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant), modifier = Modifier.fillMaxWidth(),
    ) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("Which answer is better?", style = MaterialTheme.typography.titleLarge)
            challenge.key?.let {
                Text("Answer key: $it", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (vote == null) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    VoteButton("4B better", c.small, c.onSmall, Modifier.weight(1f)) { onVote(Vote.SMALL) }
                    VoteButton("26B better", c.big, c.onBig, Modifier.weight(1f)) { onVote(Vote.BIG) }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { onVote(Vote.TIE) }, modifier = Modifier.weight(1f), shape = MaterialTheme.shapes.medium) { Text("Tie") }
                    OutlinedButton(onClick = { onVote(Vote.NEITHER) }, modifier = Modifier.weight(1f), shape = MaterialTheme.shapes.medium) { Text("Both wrong") }
                }
            } else {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Counted: ${vote.label}.", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                    TextButton(onClick = onUndo) { Text("Undo", color = MaterialTheme.colorScheme.onSurface) }
                }
                Text("Pick another challenge, or write your own.", style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun VoteButton(label: String, color: Color, onColor: Color, modifier: Modifier, onClick: () -> Unit) {
    Button(
        onClick = onClick, modifier = modifier, shape = MaterialTheme.shapes.medium,
        colors = ButtonDefaults.buttonColors(containerColor = color, contentColor = onColor),
    ) { Text(label) }
}

// ---------------------------------------------------------------- bottom bar

@Composable
private fun BottomBar(
    small: Generation, big: Generation, maxTokens: Int, running: Boolean, bothDone: Boolean, voted: Boolean, canRun: Boolean,
    now: Long, runStartedAt: Long, onRun: () -> Unit, onStop: () -> Unit,
) {
    val c = LocalCorners.current
    Surface(color = MaterialTheme.colorScheme.surfaceContainer, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.navigationBarsPadding().imePadding()) {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                // Two-step progress: one segment per model.
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    val line = when {
                        running && small.isRunning -> "1 of 2 · 4B · ${generationLabel(small)}"
                        running -> "2 of 2 · 26B · ${if (big.phase == Phase.QUEUED || big.phase == Phase.LOADING) "switching models" else generationLabel(big)}"
                        bothDone && !voted -> "Both answered. Your vote?"
                        bothDone -> "Vote counted"
                        small.phase == Phase.ERROR || big.phase == Phase.ERROR -> "A run failed; see the panel"
                        small.phase == Phase.CANCELLED || big.phase == Phase.CANCELLED -> "Stopped"
                        else -> "4B first, then the 26B"
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(line, style = MaterialTheme.typography.labelMedium, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f))
                        if (running) Text("%.0f s".format((now - runStartedAt) / 1000.0), style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        Segment(small, maxTokens, c.small, Modifier.weight(1f))
                        Segment(big, maxTokens, c.big, Modifier.weight(1f))
                    }
                }
                if (running) {
                    OutlinedButton(onClick = onStop, shape = MaterialTheme.shapes.medium) { Text("Stop") }
                } else {
                    Button(
                        onClick = onRun, enabled = canRun, shape = MaterialTheme.shapes.medium,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.primary, contentColor = MaterialTheme.colorScheme.onPrimary,
                        ),
                    ) { Text(if (bothDone) "Run again" else "Run both") }
                }
            }
        }
    }
}

/** One step of the run: empty while waiting, pulsing while loading or reading, filling while writing. */
@Composable
private fun Segment(g: Generation, maxTokens: Int, color: Color, modifier: Modifier) {
    val fill = when (g.phase) {
        Phase.IDLE, Phase.QUEUED -> 0f
        Phase.LOADING, Phase.PROMPT -> 0.08f
        Phase.THINKING, Phase.ANSWERING -> (0.1f + 0.9f * g.pieces / maxTokens.coerceAtLeast(1).toFloat()).coerceAtMost(0.95f)
        Phase.DONE -> 1f
        Phase.CANCELLED, Phase.ERROR -> 0f
    }
    val f by animateFloatAsState(fill, tween(400), label = "segment")
    val shape = RoundedCornerShape(2.dp)
    Box(modifier.height(4.dp).background(MaterialTheme.colorScheme.surfaceVariant, shape)) {
        if (f > 0f) Box(Modifier.fillMaxWidth(f).fillMaxHeight().background(color, shape))
    }
}

// ---------------------------------------------------------------- small helpers

private fun shortName(model: String) = when {
    model.contains("26B", ignoreCase = true) -> "26B"
    model.contains("E4B", ignoreCase = true) -> "4B"
    else -> model
}
