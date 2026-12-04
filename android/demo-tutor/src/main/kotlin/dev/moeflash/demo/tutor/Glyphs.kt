package dev.moeflash.demo.tutor

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** The few icons the app needs, drawn in one stroke weight (no icon library in the kit). */
enum class Glyph { CHEVRON_DOWN, CHEVRON_UP, CHECK, CROSS, TILDE, ARROW_RIGHT, BACK }

@Composable
fun GlyphIcon(glyph: Glyph, tint: Color, modifier: Modifier = Modifier, size: Dp = 18.dp) {
    Canvas(modifier.size(size)) {
        val s = this.size.minDimension
        val stroke = Stroke(width = s * 0.11f, cap = StrokeCap.Round, join = StrokeJoin.Round)
        fun p(vararg pts: Pair<Float, Float>) = Path().apply {
            pts.forEachIndexed { i, (x, y) -> if (i == 0) moveTo(x * s, y * s) else lineTo(x * s, y * s) }
        }
        when (glyph) {
            Glyph.CHEVRON_DOWN -> drawPath(p(0.25f to 0.4f, 0.5f to 0.65f, 0.75f to 0.4f), tint, style = stroke)
            Glyph.CHEVRON_UP -> drawPath(p(0.25f to 0.6f, 0.5f to 0.35f, 0.75f to 0.6f), tint, style = stroke)
            Glyph.CHECK -> drawPath(p(0.2f to 0.52f, 0.42f to 0.74f, 0.8f to 0.3f), tint, style = stroke)
            Glyph.CROSS -> {
                drawPath(p(0.28f to 0.28f, 0.72f to 0.72f), tint, style = stroke)
                drawPath(p(0.72f to 0.28f, 0.28f to 0.72f), tint, style = stroke)
            }
            Glyph.TILDE -> drawPath(Path().apply {
                moveTo(0.2f * s, 0.56f * s)
                cubicTo(0.35f * s, 0.3f * s, 0.5f * s, 0.7f * s, 0.65f * s, 0.46f * s)
                lineTo(0.8f * s, 0.42f * s)
            }, tint, style = stroke)
            Glyph.ARROW_RIGHT -> {
                drawPath(p(0.2f to 0.5f, 0.78f to 0.5f), tint, style = stroke)
                drawPath(p(0.56f to 0.28f, 0.78f to 0.5f, 0.56f to 0.72f), tint, style = stroke)
            }
            Glyph.BACK -> {
                drawPath(p(0.8f to 0.5f, 0.22f to 0.5f), tint, style = stroke)
                drawPath(p(0.44f to 0.28f, 0.22f to 0.5f, 0.44f to 0.72f), tint, style = stroke)
            }
        }
    }
}

/** Squared exercise-book paper behind working: a 12 dp grid in [color]. */
fun DrawScope.squaredPaper(color: Color, step: Dp = 12.dp) {
    val px = step.toPx()
    val w = 1.dp.toPx().coerceAtLeast(1f)
    var x = px
    while (x < size.width) { drawLine(color, Offset(x, 0f), Offset(x, size.height), w); x += px }
    var y = px
    while (y < size.height) { drawLine(color, Offset(0f, y), Offset(size.width, y), w); y += px }
}
