package dev.moeflash.demo.extract

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip

/** A paper slip: rounded top, torn zigzag bottom edge. The raw, messy side of the app. */
class TornSlipShape(private val corner: Float = 14f, private val tooth: Float = 7f) : Shape {
    override fun createOutline(size: Size, layoutDirection: LayoutDirection, density: Density): Outline {
        val r = corner * density.density
        val t = tooth * density.density
        val w = size.width; val h = size.height
        val p = Path().apply {
            moveTo(0f, r)
            quadraticTo(0f, 0f, r, 0f)
            lineTo(w - r, 0f)
            quadraticTo(w, 0f, w, r)
            lineTo(w, h - t)
            val n = (w / (t * 2)).toInt().coerceAtLeast(1)
            val step = w / n
            var x = w
            repeat(n) {
                lineTo(x - step / 2, h)
                x -= step
                lineTo(x, h - t)
            }
            close()
        }
        return Outline.Generic(p)
    }
}

/** Highlighter stroke behind a doubtful value: slightly taller than the text, a little uneven, like a marker. */
fun Modifier.highlighter(color: Color, on: Boolean): Modifier = if (!on) this else drawBehind {
    val pad = 3.dp.toPx()
    drawRoundRect(color, Offset(-pad, size.height * 0.12f), Size(size.width + pad * 2, size.height * 0.82f), CornerRadius(3.dp.toPx()))
    drawRoundRect(color.copy(alpha = color.alpha * 0.5f), Offset(-pad * 0.4f, size.height * 0.2f), Size(size.width + pad * 1.2f, size.height * 0.7f), CornerRadius(5.dp.toPx()))
}

/** Colours JSON (complete or still streaming): keys, strings, numbers / literals. */
@Composable
fun jsonColored(text: String): AnnotatedString {
    val desk = LocalDesk.current
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    return buildAnnotatedString {
        var i = 0
        val tok = Regex("\"(?:[^\"\\\\]|\\\\.)*\"?|-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?|true|false|null")
        while (i < text.length) {
            val m = tok.find(text, i)
            if (m == null) { withStyle(SpanStyle(color = muted)) { append(text.substring(i)) }; break }
            if (m.range.first > i) withStyle(SpanStyle(color = muted)) { append(text.substring(i, m.range.first)) }
            val v = m.value
            val after = text.substring(m.range.last + 1).trimStart()
            val color = when {
                v.startsWith("\"") && after.startsWith(":") -> desk.jsonKey
                v.startsWith("\"") -> desk.jsonString
                else -> desk.jsonNumber
            }
            withStyle(SpanStyle(color = color)) { append(v) }
            i = m.range.last + 1
        }
    }
}

/** The type glyph in a soft tile. */
@Composable
fun TypeTile(type: DocType, modifier: Modifier = Modifier, size: Int = 40) {
    Box(
        modifier.size(size.dp).background(MaterialTheme.colorScheme.primaryContainer, RoundedCornerShape((size / 3.5).dp)),
        contentAlignment = Alignment.Center,
    ) {
        Icon(Glyphs.of(type), null, Modifier.size((size * 0.55).dp), tint = MaterialTheme.colorScheme.onPrimaryContainer)
    }
}

/** The kit's status chip in this app's colours, with the model on the line under it when known. */
@Composable
fun EngineBadge(state: EngineState, modifier: Modifier = Modifier) {
    EngineStatusChip(
        state, modifier,
        containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        idleColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.55f),
    )
}

/** Small rounded label used for "2 to check" and type names. */
@Composable
fun Pill(text: String, container: Color, content: Color, modifier: Modifier = Modifier, icon: androidx.compose.ui.graphics.vector.ImageVector? = null) {
    Row(
        modifier.background(container, CircleShape).padding(horizontal = 10.dp, vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        if (icon != null) Icon(icon, null, Modifier.size(14.dp), tint = content)
        Text(text, style = MaterialTheme.typography.labelMedium, color = content, maxLines = 1)
    }
}

/** A bordered paper surface for content blocks. */
@Composable
fun Paper(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    val shape = RoundedCornerShape(18.dp)
    Column(
        modifier
            .background(MaterialTheme.colorScheme.surfaceContainerLowest, shape)
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape),
    ) { content() }
}

/** The raw text's paper: torn bottom edge, with a hairline so the edge still shows on a dark desk. */
@Composable
fun Slip(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    val shape = TornSlipShape()
    androidx.compose.material3.Surface(
        shape = shape, color = LocalDesk.current.slip, modifier = modifier,
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) { content() }
}
