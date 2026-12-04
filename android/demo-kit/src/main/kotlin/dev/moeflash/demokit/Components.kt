package dev.moeflash.demokit

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

// Building blocks. They take colours, shapes and type from the app's MaterialTheme (or from
// parameters), so each app keeps its own look. None of them holds state of its own.

/** Short status text for an engine state: "Ready · 7.4 tok/s", "Loading model", "Busy · 2 waiting", ... */
fun engineLabel(s: EngineState): String = when {
    s.error != null && !s.connected -> "Engine unavailable"
    !s.connected -> "Connecting"
    s.loading -> "Loading model"
    s.busy -> if (s.queueLength > 0) "Busy · ${s.queueLength} waiting" else "Generating"
    !s.loaded -> "Model not loaded"
    s.lastDecodeTps > 0 -> "Ready · %.1f tok/s".format(s.lastDecodeTps)
    else -> "Ready"
}

fun heatLabel(h: Heat): String = when (h) { Heat.COOL -> "cool"; Heat.WARM -> "warm"; Heat.HOT -> "hot" }

/**
 * Engine status chip: a dot, [engineLabel], and the temperature state when [showHeat] is set
 * (always shown once the phone is warm). The dot is [busyColor] while loading or generating,
 * [idleColor] otherwise and [errorColor] when the engine is unreachable.
 */
@Composable
fun EngineStatusChip(
    state: EngineState,
    modifier: Modifier = Modifier,
    showHeat: Boolean = false,
    shape: Shape = CircleShape,
    containerColor: Color = MaterialTheme.colorScheme.surfaceVariant,
    contentColor: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    idleColor: Color = MaterialTheme.colorScheme.outline,
    busyColor: Color = MaterialTheme.colorScheme.primary,
    errorColor: Color = MaterialTheme.colorScheme.error,
    textStyle: TextStyle = MaterialTheme.typography.labelMedium,
) {
    val unreachable = state.error != null && !state.connected
    val dot = when {
        unreachable || state.heat == Heat.HOT -> errorColor
        state.loading || state.busy -> busyColor
        else -> idleColor
    }
    Surface(modifier = modifier, shape = shape, color = containerColor, contentColor = contentColor) {
        Row(
            Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Box(Modifier.size(8.dp).background(dot, CircleShape))
            val heat = if (showHeat || state.heat != Heat.COOL) " · ${heatLabel(state.heat)}" else ""
            Text((if (state.fake) "Fake · " else "") + engineLabel(state) + heat, style = textStyle, maxLines = 1)
        }
    }
}

/**
 * Text that is still being written: [text] followed by a blinking [cursor] while [streaming].
 * Style and colour default to the surrounding text style, so wrap it or pass your own.
 */
@Composable
fun StreamingText(
    text: String,
    streaming: Boolean,
    modifier: Modifier = Modifier,
    style: TextStyle = LocalTextStyle.current,
    color: Color = LocalContentColor.current,
    cursor: String = "▍",
    cursorColor: Color = MaterialTheme.colorScheme.primary,
) {
    val alpha = if (streaming) {
        val blink by rememberInfiniteTransition(label = "cursor").animateFloat(
            1f, 0f, infiniteRepeatable(tween(550), RepeatMode.Reverse), label = "cursorAlpha")
        blink
    } else 0f
    Text(
        buildAnnotatedString {
            append(text)
            if (streaming) withStyle(SpanStyle(color = cursorColor.copy(alpha = alpha))) { append(cursor) }
        },
        modifier = modifier, style = style, color = color,
    )
}

/** One line for what a generation is doing: queue position, loading, reading, thinking, live speed. Empty when idle. */
fun generationLabel(g: Generation): String = when (g.phase) {
    Phase.IDLE -> ""
    Phase.QUEUED -> if (g.queuePosition > 0) "Waiting · ${g.queuePosition} ahead" else "Starting"
    Phase.LOADING -> "Loading model"
    Phase.PROMPT -> "Reading the prompt"
    Phase.THINKING -> "Thinking"
    Phase.ANSWERING -> if (g.liveTps > 0) "Writing · %.1f tok/s".format(g.liveTps) else "Writing"
    Phase.DONE -> "Done"
    Phase.CANCELLED -> "Stopped"
    Phase.ERROR -> g.error ?: "Error"
}

/** [generationLabel] as text; error colour for errors. */
@Composable
fun GenerationStatusLine(
    generation: Generation,
    modifier: Modifier = Modifier,
    style: TextStyle = MaterialTheme.typography.labelMedium,
    color: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    errorColor: Color = MaterialTheme.colorScheme.error,
) {
    Text(generationLabel(generation), modifier, style = style, color = if (generation.phase == Phase.ERROR) errorColor else color)
}

/** "7.4 tok/s · 86 tokens · prompt 14.8 tok/s · waited 0.3 s" (+ model load time and stop reason when relevant) */
fun statsLabel(s: Stats): String = buildList {
    add("%.1f tok/s".format(s.decodeTps))
    add("${s.generatedTokens} tokens")
    if (s.promptTps > 0) add("prompt %.1f tok/s".format(s.promptTps))
    add("waited %.1f s".format(s.queueWaitMs / 1000.0))
    if (s.loadMs > 0) add("load %.1f s".format(s.loadMs / 1000.0))
    if (s.stopReason == "length") add("cut at limit")
    if (s.stopReason == "cancelled") add("stopped")
}.joinToString(" · ")

/** Footer under a finished answer: decode tok/s, tokens, prompt tok/s, queue wait. Nothing while [stats] is null. */
@Composable
fun GenStatsFooter(
    stats: Stats?,
    modifier: Modifier = Modifier,
    style: TextStyle = MaterialTheme.typography.labelSmall,
    color: Color = MaterialTheme.colorScheme.onSurfaceVariant,
) {
    if (stats != null) Text(statsLabel(stats), modifier, style = style, color = color)
}

/** Cancel control: enabled while the generation runs. Replace with your own button and call [Generation.cancel]. */
@Composable
fun CancelButton(
    generation: Generation,
    modifier: Modifier = Modifier,
    label: String = "Stop",
    contentPadding: PaddingValues = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
) {
    OutlinedButton(onClick = generation::cancel, enabled = generation.isRunning, modifier = modifier, contentPadding = contentPadding) {
        Text(label)
    }
}
