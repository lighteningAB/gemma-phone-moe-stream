package dev.moeflash.demo.agent

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase

/** How a pair of steps differs. Text fields (labels, bodies) are not compared; wording may differ freely. */
enum class Diff(val label: String) { MISSING("Missing step"), TOOL("Different tool"), DATE("Different date"), TIME("Different time"), LENGTH("Different length"), TO("Different recipient") }

data class PairRow(val big: PlannedStep?, val small: PlannedStep?, val diffs: Set<Diff>)

object Compare {
    fun diffs(b: PlannedStep, s: PlannedStep): Set<Diff> {
        if (b.tool != s.tool) return setOf(Diff.TOOL)
        val x = b.action; val y = s.action
        if (x == null || y == null) return emptySet()
        return buildSet {
            when {
                x is Action.Alarm && y is Action.Alarm -> if (x.time != y.time) add(Diff.TIME)
                x is Action.Timer && y is Action.Timer -> if (x.minutes != y.minutes) add(Diff.LENGTH)
                x is Action.Event && y is Action.Event -> {
                    if (x.start.toLocalDate() != y.start.toLocalDate()) add(Diff.DATE)
                    if (x.start.toLocalTime() != y.start.toLocalTime()) add(Diff.TIME)
                    if (x.minutes != y.minutes) add(Diff.LENGTH)
                }
                x is Action.Sms && y is Action.Sms -> if (!same(x.to, y.to)) add(Diff.TO)
                x is Action.Email && y is Action.Email -> if (!same(x.to, y.to)) add(Diff.TO)
            }
        }
    }

    private fun same(a: String, b: String) = a.trim().equals(b.trim(), ignoreCase = true)

    /** Pairs steps by tool (closest values first), then leftovers in order; unpaired steps are "missing" on the other side. */
    fun pair(big: List<PlannedStep>, small: List<PlannedStep>): List<PairRow> {
        val used = mutableSetOf<Int>()
        val match = IntArray(big.size) { -1 }
        big.forEachIndexed { i, b ->
            small.indices.filter { it !in used && small[it].tool == b.tool }.minByOrNull { diffs(b, small[it]).size }
                ?.let { match[i] = it; used += it }
        }
        val left = small.indices.filter { it !in used }.toMutableList()
        big.indices.forEach { i -> if (match[i] == -1 && left.isNotEmpty() && big.size == small.size) { match[i] = left.removeAt(0); used += match[i] } }
        val rows = big.mapIndexed { i, b ->
            val s = small.getOrNull(match[i])
            PairRow(b, s, if (s == null) setOf(Diff.MISSING) else diffs(b, s))
        }
        return rows + small.indices.filter { it !in used }.map { PairRow(null, small[it], setOf(Diff.MISSING)) }
    }
}

/**
 * "Same request on the small model": runs the request through the E4B and shows both plans as
 * compact cards, highlighting where they differ. It never says which plan is right; only the app's
 * own date and time checks (the warning mark) are shown, on both sides alike.
 */
@Composable
fun CompareSection(run: AgentRun, gen: Generation, smallModel: String, fake: Boolean, canStart: Boolean, onStart: () -> Unit) {
    val small = run.small
    val sample = run.sample?.let { Agent.samples[it] }
    val provenance = when {
        !fake -> null
        sample?.recorded != null -> "Fake engine: both plans are the real outputs of scored item ${sample.recorded} " +
            "(Mac test set, results/demo-gap), dates moved to this week. Recorded examples, not this phone."
        else -> "Fake engine: both plans are canned for this app, not measured."
    }
    Column(Modifier.padding(top = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Spacer(Modifier.height(2.dp))
        Text("Same request on the small model", style = MaterialTheme.typography.titleMedium)
        if (small == null) {
            Text(
                "${modelName(smallModel)} (4B, dense) plans the same words with the same prompt. " +
                    "The phone holds one model at a time: switching takes 3-5 s now and 3-5 s again before the next 26B plan.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            provenance?.let { Provenance(it) }
            OutlinedButton(onClick = onStart, enabled = canStart) { Text("Plan it on ${modelName(smallModel)}") }
            return@Column
        }
        provenance?.let { Provenance(it) }
        // column heads: model, wall time, writing speed
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            ModelHead("Gemma 4 26B", run.plan.wallMs, run.plan.stats?.decodeTps, run.plan.stats?.loadMs ?: 0, Modifier.weight(1f))
            ModelHead(modelName(smallModel), small.wallMs, small.stats?.decodeTps, small.stats?.loadMs ?: 0, Modifier.weight(1f))
        }
        if (!small.finished) {
            if (gen.phase == Phase.ERROR || gen.phase == Phase.CANCELLED) {
                Text(if (gen.phase == Phase.ERROR) gen.error ?: "The engine stopped." else "Stopped.",
                    style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
            } else {
                CardFrame(padding = 12) {
                    WaitPanel(gen, small, estTokens = estPromptTokens(run), promptTps = 32.0,
                        modelName = modelName(smallModel), compact = true)
                }
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) { run.steps.forEach { Cell(it, emptySet()) } }
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        val partial = Agent.partialSteps(gen.text)
                        partial.forEach { PartialCell(it) }
                        if (gen.isRunning) SkeletonCell()
                    }
                }
            }
            return@Column
        }
        small.problem?.let {
            Text("The small model's plan could not be read: $it", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
            return@Column
        }
        val rows = Compare.pair(run.steps, small.steps)
        rows.forEach { row ->
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                if (row.diffs.isNotEmpty()) Text(row.diffs.joinToString(" · ") { it.label }, style = TabularLabel, color = MaterialTheme.colorScheme.primary)
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.height(IntrinsicSize.Min)) {
                    Box(Modifier.weight(1f).fillMaxHeight()) { row.big?.let { Cell(it, row.diffs, Modifier.fillMaxHeight()) } ?: MissingCell() }
                    Box(Modifier.weight(1f).fillMaxHeight()) { row.small?.let { Cell(it, row.diffs, Modifier.fillMaxHeight()) } ?: MissingCell() }
                }
            }
        }
        val same = rows.all { it.diffs.isEmpty() }
        Text(
            (if (same) "Same tools, times and dates. " else "Tangerine: where the two plans differ. ") +
                "A warning mark is the app's own date and time check, on either side. Neither plan is scored here.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        small.stats?.let { StatsLine(modelName(smallModel), it, small.wallMs) }
    }
}

@Composable
private fun Provenance(text: String) {
    Text(
        text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSecondaryContainer,
        modifier = Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.secondaryContainer, MaterialTheme.shapes.small).padding(10.dp),
    )
}

@Composable
private fun ModelHead(name: String, wallMs: Long, tps: Double?, loadMs: Long, modifier: Modifier) {
    Column(modifier) {
        Text(name, style = MaterialTheme.typography.labelLarge)
        val parts = buildList {
            if (wallMs > 0) add("%.0f s".format(wallMs / 1000.0))
            if (tps != null && tps > 0) add("%.1f tok/s".format(tps))
            if (loadMs > 0) add("switch %.1f s".format(loadMs / 1000.0))
        }
        Text(parts.joinToString(" · ").ifEmpty { "…" }, style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** A compact step: tool, its key value (time, date, length, recipient) and one line of text. */
@Composable
private fun Cell(step: PlannedStep, diffs: Set<Diff>, modifier: Modifier = Modifier) {
    val doubted = step.doubts.map { it.field }.toSet()
    CardFrame(modifier, padding = 10, border = if (doubted.isNotEmpty()) MaterialTheme.colorScheme.error.copy(alpha = 0.55f) else MaterialTheme.colorScheme.outlineVariant) {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ToolBadge(step.tool.takeIf { step.action != null }, 22)
                Spacer(Modifier.width(6.dp))
                Text(step.tool?.label ?: "Unknown", style = TabularLabel,
                    color = step.tool?.takeIf { step.action != null }?.let { hueFor(it).ink } ?: MaterialTheme.colorScheme.error,
                    modifier = Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (Diff.TOOL in diffs) Mark()
            }
            when (val a = step.action) {
                is Action.Alarm -> { Value(Executor.hm(a.time), Diff.TIME in diffs, Field.TIME in doubted); Line(a.label) }
                is Action.Timer -> { Value(Executor.duration(a.minutes), Diff.LENGTH in diffs, Field.MINUTES in doubted); Line(a.label) }
                is Action.Event -> {
                    Value(Checks.day(a.start.toLocalDate()), Diff.DATE in diffs, Field.DATE in doubted)
                    Value(Executor.hm(a.start.toLocalTime()) + " · " + Executor.duration(a.minutes),
                        Diff.TIME in diffs || Diff.LENGTH in diffs, Field.TIME in doubted || Field.MINUTES in doubted)
                    Line(a.title)
                }
                is Action.Sms -> { Value("To ${a.to.ifBlank { "?" }}", Diff.TO in diffs, false); Line(a.body) }
                is Action.Email -> { Value("To ${a.to.ifBlank { "?" }}", Diff.TO in diffs, false); Line(a.subject.ifBlank { a.body }) }
                is Action.MapSearch -> Line(a.query, 2)
                is Action.Note -> Line(a.text, 2)
                null -> Line("Left out: ${step.problem}", 2)
            }
            step.doubts.forEach { d ->
                Row(verticalAlignment = Alignment.Top) {
                    Icon(painterResource(R.drawable.ic_warn), "Check", Modifier.size(14.dp).padding(top = 1.dp), tint = MaterialTheme.colorScheme.error)
                    Spacer(Modifier.width(4.dp))
                    Text(d.message, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.error, maxLines = 4, overflow = TextOverflow.Ellipsis)
                }
            }
        }
    }
}

@Composable
private fun Mark() = Box(Modifier.size(8.dp).background(MaterialTheme.colorScheme.primary, MaterialTheme.shapes.extraSmall))

/** A key value; tangerine tint where the plans differ, error colour where the app's check doubts it. */
@Composable
private fun Value(text: String, differs: Boolean, doubted: Boolean) {
    val c = MaterialTheme.colorScheme
    Text(
        text, style = MaterialTheme.typography.titleMedium.merge(TabularLabel.copy(fontSize = MaterialTheme.typography.titleMedium.fontSize, lineHeight = MaterialTheme.typography.titleMedium.lineHeight)),
        color = when { doubted -> c.error; differs -> c.onPrimaryContainer; else -> c.onSurface },
        maxLines = 1, overflow = TextOverflow.Ellipsis,
        modifier = if (differs) Modifier.background(c.primaryContainer, MaterialTheme.shapes.extraSmall).padding(horizontal = 4.dp) else Modifier,
    )
}

@Composable
private fun Line(text: String, lines: Int = 1) {
    if (text.isNotBlank()) Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = lines, overflow = TextOverflow.Ellipsis)
}

@Composable
private fun MissingCell() {
    val stroke = MaterialTheme.colorScheme.primary.copy(alpha = 0.6f)
    Box(
        Modifier.fillMaxWidth().fillMaxHeight().heightIn(min = 72.dp).drawBehind {
            drawRoundRect(stroke, cornerRadius = CornerRadius(14.dp.toPx()),
                style = Stroke(1.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(8.dp.toPx(), 6.dp.toPx()))))
        }.padding(10.dp),
        contentAlignment = Alignment.Center,
    ) { Text("No step", style = TabularLabel, color = MaterialTheme.colorScheme.primary) }
}

@Composable
private fun PartialCell(ps: Agent.PartialStep) {
    CardFrame(padding = 10) {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ToolBadge(ps.tool, 22); Spacer(Modifier.width(6.dp))
                Text(ps.tool?.label ?: "Step", style = TabularLabel, color = ps.tool?.let { hueFor(it).ink } ?: MaterialTheme.colorScheme.onSurface)
            }
            Line(ps.values.joinToString(" · "), 2)
        }
    }
}

@Composable
private fun SkeletonCell() {
    val a = breathing()
    CardFrame(padding = 10) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            SkeletonBar(0.4f, 10, a); SkeletonBar(0.7f, 16, a); SkeletonBar(0.55f, 10, a)
        }
    }
}

