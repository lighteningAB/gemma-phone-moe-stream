package dev.moeflash.demo.extract

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.WrapItems
import dev.moeflash.demokit.modelLabel

/** One row of the comparison: the same field on both models. */
data class Pair2(val label: String, val big: String, val bigIssue: String?, val small: String, val smallIssue: String?) {
    val differs get() = Checks0.norm(big) != Checks0.norm(small)
}

private object Checks0 { fun norm(s: String) = s.lowercase().filter { it.isLetterOrDigit() } }

/** Fields first, then each list block as one row ("4 lines: ..."), so a changed list shows too. */
fun compareRows(big: Record, small: Record): List<Pair2> {
    val rows = big.fields.map { f ->
        val o = small.fields.firstOrNull { it.label == f.label }
        Pair2(f.label, f.value, f.issue, o?.value.orEmpty(), o?.issue)
    }.toMutableList()
    big.blocks.forEach { b ->
        val o = small.blocks.firstOrNull { it.label == b.label }
        fun text(x: Block?) = x?.lines?.joinToString("; ") { "${it.left} ${it.right}".trim() }.orEmpty()
        rows += Pair2(b.label, text(b), b.issue, text(o), o?.issue)
    }
    if (big.type == DocType.SHIPMENT) {
        rows.add(2, Pair2("Status", statusLabel(big.json.optString("status")), null, statusLabel(small.json.optString("status")), null))
    }
    return rows
}

/**
 * "Same text on the small model": runs the text through the E4B with the same prompt, type and
 * schema, and lines the two records up. It says only what the code checks say; it does not judge
 * which model is right.
 */
@Composable
fun CompareSection(ex: Extraction, now: Long) {
    val cs = MaterialTheme.colorScheme
    val big = ex.record ?: return
    val small = ex.smallRecord
    Paper(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("Same text on the small model", style = MaterialTheme.typography.titleSmall)
            when {
                small != null -> CompareTable(ex, big, small)
                ex.small.isRunning -> {
                    Text(modelLabel(ex.smallModel ?: SMALL_MODEL_FALLBACK) + " · " + phaseLine(ex.small, now - ex.smallStartedAt),
                        style = MaterialTheme.typography.labelMedium, color = cs.primary)
                    if (ex.small.phase == Phase.LOADING || ex.small.phase == Phase.QUEUED)
                        Text("Switching models takes 3-5 s, and the same again when the 26B is next needed.",
                            style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                    TextButton(onClick = { ex.small.cancel() }, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) { Text("Stop") }
                }
                else -> {
                    Text(
                        "Runs this text through Gemma 4 E4B, the dense 4B model, with the same prompt and fields, then lines the " +
                            "two records up. Switching models costs 3-5 s now and 3-5 s again for the next 26B job.",
                        style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant,
                    )
                    val err = ex.smallProblem ?: ex.small.error
                    if (err != null) Text(err, style = MaterialTheme.typography.labelMedium, color = cs.error)
                    OutlinedButton(onClick = ex::compare) {
                        Icon(Glyphs.Arrow, null, Modifier.size(16.dp)); Text("  Run on the small model")
                    }
                }
            }
        }
    }
}

@Composable
private fun CompareTable(ex: Extraction, big: Record, small: Record) {
    val cs = MaterialTheme.colorScheme
    val rows = compareRows(big, small)
    val differ = rows.count { it.differs }
    Text(
        (if (differ == 0) "Every field is the same." else plural(differ, "field") + " differ" + (if (differ == 1) "s." else ".")) +
            " Code checks flag ${plural(big.doubts, "field")} on the 26B and ${plural(small.doubts, "field")} on the E4B." +
            " Beyond those checks, neither side is marked right.",
        style = MaterialTheme.typography.bodySmall, color = cs.onSurface,
    )
    if (ex.smallRecorded) Text(RECORDED_SOURCE, style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
    Column(Modifier.fillMaxWidth()) {
        rows.forEachIndexed { i, r ->
            if (i > 0) HorizontalDivider(color = cs.outlineVariant.copy(alpha = 0.6f))
            Column(
                Modifier.fillMaxWidth()
                    .background(if (r.differs) cs.secondaryContainer.copy(alpha = 0.55f) else cs.surfaceContainerLowest, RoundedCornerShape(8.dp))
                    .padding(horizontal = 8.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(r.label, style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant, modifier = Modifier.weight(1f))
                    if (r.differs) Text("differs", style = MaterialTheme.typography.labelMedium, color = cs.onSecondaryContainer, fontWeight = FontWeight.SemiBold)
                }
                if (!r.differs && r.bigIssue == null && r.smallIssue == null) {
                    Side("both", r.big, null)
                } else {
                    Side("26B", r.big, r.bigIssue)
                    Side("E4B", r.small, r.smallIssue)
                }
            }
        }
    }
    val bs = ex.fill.stats
    val ss = ex.small.stats
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        val mono = MaterialTheme.typography.labelSmall.copy(fontFamily = Mono)
        if (bs != null) WrapItems(listOf("26B: " + (if (ex.fillMs > 0) secs(ex.fillMs) else secs(bs.runMs))) + statsParts(bs).take(2), style = mono)
        if (ss != null) WrapItems(listOf("E4B: " + (if (ex.smallMs > 0) secs(ex.smallMs) else secs(ss.runMs))) + statsParts(ss).take(2) +
            listOfNotNull(if (ss.loadMs > 0) "model switch " + secs(ss.loadMs) else null), style = mono)
        if (ex.fromShelf && bs == null) Text("The 26B record came from the shelf; its timing was not kept.",
            style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
        if (ex.smallFake) Text("Fake engine: the E4B side is a canned copy of the 26B answer, not a real run.",
            style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
    }
    TextButton(onClick = ex::compare, contentPadding = androidx.compose.foundation.layout.PaddingValues(0.dp)) { Text("Run the small model again") }
}

@Composable
private fun Side(tag: String, value: String, issue: String?) {
    val cs = MaterialTheme.colorScheme
    Row(verticalAlignment = Alignment.Top) {
        Box(Modifier.width(44.dp).padding(top = 2.dp)) {
            Text(tag, style = MaterialTheme.typography.labelMedium.copy(fontFamily = Mono), color = cs.primary)
        }
        Column(Modifier.weight(1f)) {
            if (value.isBlank()) Text("Not in the text", style = MaterialTheme.typography.bodyMedium, color = cs.outline)
            else Text(value, style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.highlighter(LocalDesk.current.highlight, issue != null))
            if (issue != null) NoteLine(issue, Modifier.padding(top = 4.dp))
        }
    }
}
