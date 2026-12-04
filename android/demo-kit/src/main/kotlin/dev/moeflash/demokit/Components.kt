package dev.moeflash.demokit

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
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
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

// Building blocks. They take colours, shapes and type from the app's MaterialTheme (or from
// parameters), so each app keeps its own look. None of them holds state of its own.

/**
 * Root of a demo screen: fills the window with the theme's background and sets the default content
 * colour, so plain `Text` is readable in light and dark. Put it directly inside your theme:
 * `AppTheme { DemoSurface { Screen() } }`. Without a Surface (or Scaffold) at the root, text is
 * drawn black whatever the theme says.
 */
@Composable
fun DemoSurface(
    modifier: Modifier = Modifier.fillMaxSize(),
    color: Color = MaterialTheme.colorScheme.background,
    contentColor: Color = MaterialTheme.colorScheme.onBackground,
    content: @Composable () -> Unit,
) {
    Surface(modifier = modifier, color = color, contentColor = contentColor, content = content)
}

/**
 * Short display name of a model: "gemma-4-26B_q4_0-it" -> "Gemma 4 26B", "gemma-4-E4B_q4_0-it" ->
 * "Gemma 4 E4B". Takes the parts of the file name before the quantisation / variant suffix.
 * null (the service's default model) gives [default].
 */
fun modelLabel(name: String?, default: String = "Default model"): String {
    if (name.isNullOrBlank()) return default
    val suffix = Regex("(?i)^(q\\d.*|f16|f32|bf16|it|gguf|core|instruct|chat)$")
    val parts = name.removeSuffix(".gguf").split('-', '_', ' ').filter { it.isNotEmpty() }.takeWhile { !suffix.matches(it) }
    if (parts.isEmpty()) return name
    return parts.joinToString(" ").replaceFirstChar { it.uppercase() }
}

/** [modelLabel] of a [ModelChoice]. */
val ModelChoice.label: String get() = modelLabel(name)

/** Two or three words about a model for a subtitle: "14.4 GB · from flash" or "5.2 GB · in memory". */
fun modelDetail(m: ModelChoice): String =
    "${DemoLog.num(m.sizeBytes / 1e9, 1)} GB · ${if (m.moeFlash) "from flash" else "in memory"}"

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

/** The main numbers of a finished job as separate short items: "7.4 tok/s", "86 tokens", "11.6 s". */
fun statsItems(s: Stats): List<String> = buildList {
    add("${DemoLog.num(s.decodeTps, 1)} tok/s")
    add("${s.generatedTokens} tokens")
    if (s.runMs > 0) add("${DemoLog.num(s.runMs / 1000.0, 1)} s")
}

/** Secondary details, only those that say something: "prompt 14.8 tok/s", "waited 3.2 s", "load 2.7 s", "cut at limit", "stopped". */
fun statsDetailItems(s: Stats): List<String> = buildList {
    if (s.promptTps > 0) add("prompt ${DemoLog.num(s.promptTps, 1)} tok/s")
    if (s.queueWaitMs >= 100) add("waited ${DemoLog.num(s.queueWaitMs / 1000.0, 1)} s")
    if (s.loadMs > 0) add("load ${DemoLog.num(s.loadMs / 1000.0, 1)} s")
    if (s.stopReason == "length") add("cut at limit")
    if (s.stopReason == "cancelled") add("stopped")
}

/**
 * Short texts in a row, joined by [separator], that wrap as whole items: an item is never cut or
 * broken in the middle, and no separator is left at the end or the start of a line.
 */
@Composable
fun WrapItems(
    items: List<String>,
    modifier: Modifier = Modifier,
    style: TextStyle = MaterialTheme.typography.labelSmall,
    color: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    separator: String = "·",
    gap: Dp = 5.dp,
    lineGap: Dp = 2.dp,
) {
    Layout(
        modifier = modifier,
        content = {
            // children: item, (separator, item)*
            items.forEachIndexed { i, t ->
                if (i > 0) Text(separator, style = style, color = color, maxLines = 1, softWrap = false)
                Text(t, style = style, color = color, maxLines = 1, softWrap = false)
            }
        },
    ) { measurables, constraints ->
        val loose = constraints.copy(minWidth = 0, minHeight = 0)
        val p = measurables.map { it.measure(loose) }
        val g = gap.roundToPx()
        val lg = lineGap.roundToPx()
        val xs = IntArray(p.size) { -1 } // -1 = not placed (a separator dropped at a line break)
        val ys = IntArray(p.size)
        var x = 0; var y = 0; var lineH = 0; var width = 0
        var i = 0
        while (i < p.size) {
            val item = if (i == 0) p[0] else p[i + 1]
            val sep = if (i == 0) null else p[i]
            val need = (if (sep != null) g + sep.width + g else 0) + item.width
            if (sep != null && x + need > constraints.maxWidth) {
                y += lineH + lg; x = 0; lineH = 0
            } else if (sep != null) {
                xs[i] = x + g; ys[i] = y; x += g + sep.width + g
            }
            val at = if (i == 0) 0 else i + 1
            xs[at] = x; ys[at] = y
            x += item.width; lineH = maxOf(lineH, item.height); width = maxOf(width, x)
            i = at + 1
        }
        layout(width.coerceIn(constraints.minWidth, constraints.maxWidth), (y + lineH).coerceIn(constraints.minHeight, constraints.maxHeight)) {
            p.forEachIndexed { k, pl -> if (xs[k] >= 0) pl.place(xs[k], ys[k]) }
        }
    }
}

/**
 * Footer under a finished answer. First line: decode tok/s, tokens, time. Second line (with
 * [showDetails]): prompt tok/s, queue wait, model load time, "cut at limit" / "stopped", each only
 * when it applies. Both lines wrap as whole items on a narrow screen. Nothing while [stats] is null.
 */
@Composable
fun GenStatsFooter(
    stats: Stats?,
    modifier: Modifier = Modifier,
    style: TextStyle = MaterialTheme.typography.labelSmall,
    color: Color = MaterialTheme.colorScheme.onSurfaceVariant,
    showDetails: Boolean = true,
    detailColor: Color = color.copy(alpha = 0.75f),
) {
    if (stats == null) return
    Column(modifier, verticalArrangement = Arrangement.spacedBy(2.dp)) {
        WrapItems(statsItems(stats), style = style, color = color)
        val details = if (showDetails) statsDetailItems(stats) else emptyList()
        if (details.isNotEmpty()) WrapItems(details, style = style, color = detailColor)
    }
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
