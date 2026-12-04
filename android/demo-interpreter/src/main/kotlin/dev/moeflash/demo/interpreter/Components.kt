package dev.moeflash.demo.interpreter

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.Phase

/** What a job is doing, in a few words. */
fun liveLabel(job: LiveJob, waiting: Boolean = false): String = when {
    waiting -> "Next in line"
    else -> when (job.phase) {
        Phase.IDLE -> ""
        Phase.QUEUED -> if (job.queuePosition > 0) "Engine busy · ${job.queuePosition} ahead" else "Starting"
        Phase.LOADING -> "Loading the model"
        Phase.PROMPT -> "Reading"
        Phase.THINKING -> "Thinking"
        Phase.ANSWERING -> if (job.liveTps > 0) "Writing · %.1f tok/s".format(job.liveTps) else "Writing"
        Phase.DONE -> job.stats?.let { "%.1f tok/s · %d tokens · %.1f s".format(it.decodeTps, it.generatedTokens, it.runMs / 1000.0) } ?: ""
        Phase.CANCELLED -> "Stopped"
        Phase.ERROR -> job.error ?: "Something went wrong"
    }
}

/** "Gemma 4 · 26B MoE" from the service's model file name. */
fun modelLabel(s: EngineState): String {
    val id = s.modelId ?: return if (s.connected) "No model loaded" else "Gemma 4"
    val size = Regex("(\\d+B|E\\dB)").find(id)?.value
    return buildString {
        append(if (id.contains("gemma", true)) "Gemma 4" else id.substringBefore('_'))
        if (size != null) append(' ').append(size)
        if (s.moeFlash) append(" · MoE from flash")
    }
}

/** Engine chip in the app's colours plus the model in use. */
@Composable
fun EngineLine(state: EngineState, modifier: Modifier = Modifier) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        EngineStatusChip(
            state,
            containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
            busyColor = LocalInterpColors.current.b.accent,
            idleColor = LocalInterpColors.current.a.accent,
        )
        Text(
            modelLabel(state), style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis,
        )
    }
}

/** A language code set like an airport code. */
@Composable
fun CodeTag(lang: Lang, color: Color, modifier: Modifier = Modifier, size: Int = 13) {
    Text(lang.badge, modifier, style = CodeStyle.copy(fontSize = size.sp), color = color)
}

/** Dashed tear line with two half-circle notches: the ticket stub between the two languages. */
@Composable
fun Perforation(modifier: Modifier, vertical: Boolean, color: Color) {
    Canvas(modifier) {
        val dash = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 5.dp.toPx()))
        if (vertical) drawLine(color, Offset(size.width / 2, 0f), Offset(size.width / 2, size.height), 1.5.dp.toPx(), pathEffect = dash)
        else drawLine(color, Offset(0f, size.height / 2), Offset(size.width, size.height / 2), 1.5.dp.toPx(), pathEffect = dash)
    }
}

/** The two languages as a ticket: "You speak EN | They speak JA", tap a stub to change it, swap in the middle. */
@Composable
fun LanguageTicket(ip: Interpreter, onPick: (Side) -> Unit, modifier: Modifier = Modifier) {
    val ic = LocalInterpColors.current
    val paper = MaterialTheme.colorScheme.surfaceContainerLowest
    val bg = MaterialTheme.colorScheme.background
    val edge = MaterialTheme.colorScheme.outlineVariant
    Box(modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
        Row(
            Modifier.fillMaxWidth().background(paper, MaterialTheme.shapes.large).border(1.dp, edge, MaterialTheme.shapes.large),
        ) {
            Stub(Side.A, ip.langA, "You speak", ic.a.accent, Alignment.Start, Modifier.weight(1f)) { onPick(Side.A) }
            Spacer(Modifier.width(56.dp))
            Stub(Side.B, ip.langB, "They speak", ic.b.accent, Alignment.End, Modifier.weight(1f)) { onPick(Side.B) }
        }
        Perforation(Modifier.align(Alignment.Center).width(2.dp).fillMaxHeight().padding(vertical = 10.dp), true, edge)
        // notches punched out of the ticket edge
        Box(Modifier.align(Alignment.TopCenter).offset(y = (-9).dp).size(18.dp).background(bg, CircleShape))
        Box(Modifier.align(Alignment.BottomCenter).offset(y = 9.dp).size(18.dp).background(bg, CircleShape))
        FilledTonalIconButton(
            onClick = ip::swap, modifier = Modifier.align(Alignment.Center).size(44.dp),
            colors = IconButtonDefaults.filledTonalIconButtonColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                contentColor = MaterialTheme.colorScheme.onSurface,
            ),
        ) { Icon(Glyphs.Swap, "Swap languages", Modifier.size(22.dp)) }
    }
}

@Composable
private fun Stub(side: Side, lang: Lang, label: String, accent: Color, align: Alignment.Horizontal, modifier: Modifier, onClick: () -> Unit) {
    Column(
        modifier.clip(MaterialTheme.shapes.large).clickable(role = Role.Button, onClickLabel = "Change language", onClick = onClick)
            .padding(horizontal = 18.dp, vertical = 12.dp),
        horizontalAlignment = align,
    ) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(lang.badge, style = CodeStyle.copy(fontSize = 36.sp, lineHeight = 40.sp, letterSpacing = 3.sp), color = accent)
        Text(lang.native, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurface, maxLines = 1)
    }
}

/** Casual / Neutral / Polite. */
@Composable
fun ToneSelector(tone: Tone, onTone: (Tone) -> Unit, modifier: Modifier = Modifier) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Tone", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
        SingleChoiceSegmentedButtonRow(Modifier.weight(1f)) {
            Tone.entries.forEachIndexed { i, t ->
                SegmentedButton(
                    selected = t == tone, onClick = { onTone(t) },
                    shape = SegmentedButtonDefaults.itemShape(i, Tone.entries.size),
                    icon = {},
                    colors = SegmentedButtonDefaults.colors(
                        activeContainerColor = MaterialTheme.colorScheme.inverseSurface,
                        activeContentColor = MaterialTheme.colorScheme.inverseOnSurface,
                        inactiveContainerColor = Color.Transparent,
                        activeBorderColor = MaterialTheme.colorScheme.outline,
                        inactiveBorderColor = MaterialTheme.colorScheme.outline,
                    ),
                ) { Text(t.label, maxLines = 1) }
            }
        }
    }
}

/** Bottom sheet with the twelve languages. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LanguageSheet(side: Side, current: Lang, onPick: (Lang) -> Unit, onDismiss: () -> Unit) {
    val accent = LocalInterpColors.current.of(side)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        Text(
            if (side == Side.A) "You speak" else "They speak",
            Modifier.padding(horizontal = 24.dp, vertical = 4.dp), style = MaterialTheme.typography.titleLarge,
        )
        LazyColumn(Modifier.navigationBarsPadding().padding(bottom = 8.dp)) {
            items(Langs.all, key = { it.code }) { l ->
                val selected = l == current
                Row(
                    Modifier.fillMaxWidth().clickable { onPick(l) }
                        .background(if (selected) accent.container else Color.Transparent)
                        .padding(horizontal = 24.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(l.badge, Modifier.width(52.dp), style = CodeStyle.copy(fontSize = 20.sp),
                        color = if (selected) accent.onContainer else accent.accent)
                    Column(Modifier.weight(1f)) {
                        Text(l.native, style = MaterialTheme.typography.titleMedium,
                            color = if (selected) accent.onContainer else MaterialTheme.colorScheme.onSurface)
                        if (l.native != l.english) Text(l.english, style = MaterialTheme.typography.bodySmall,
                            color = if (selected) accent.onContainer else MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

/** Tinted "what they probably mean" card with a bulb. */
@Composable
fun NoteCard(note: LiveJob, modifier: Modifier = Modifier, large: Boolean = false) {
    val ic = LocalInterpColors.current
    Surface(modifier, color = ic.note, contentColor = ic.onNote, shape = RoundedCornerShape(16.dp)) {
        Row(Modifier.padding(horizontal = 14.dp, vertical = 12.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Icon(Glyphs.Bulb, null, Modifier.size(20.dp).padding(top = 2.dp), tint = ic.noteAccent)
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("What they probably mean", style = MaterialTheme.typography.labelMedium, color = ic.noteAccent)
                if (note.text.isNotEmpty()) {
                    dev.moeflash.demokit.StreamingText(
                        note.text.trim(), streaming = note.running,
                        style = if (large) MaterialTheme.typography.bodyLarge else MaterialTheme.typography.bodyMedium,
                        cursorColor = ic.noteAccent,
                    )
                }
                val status = if (note.phase == Phase.DONE) "" else liveLabel(note)
                if (status.isNotEmpty()) Text(status, style = MaterialTheme.typography.labelSmall,
                    color = if (note.phase == Phase.ERROR) MaterialTheme.colorScheme.error else ic.onNote.copy(alpha = 0.75f))
            }
        }
    }
}
