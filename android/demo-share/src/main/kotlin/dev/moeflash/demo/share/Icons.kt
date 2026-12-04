package dev.moeflash.demo.share

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathBuilder
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

// One small hand-drawn icon set: 24-unit grid, 1.8 stroke, round caps and joins. Tinted by Icon().

private fun line(name: String, block: PathBuilder.() -> Unit): ImageVector =
    ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply {
        path(
            stroke = SolidColor(Color.Black), strokeLineWidth = 1.8f,
            strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round, pathBuilder = block,
        )
    }.build()

object MarginIcons {
    val Copy = line("copy") {
        // back sheet
        moveTo(15f, 5.5f); lineTo(15f, 5f); curveTo(15f, 3.9f, 14.1f, 3f, 13f, 3f)
        lineTo(6f, 3f); curveTo(4.9f, 3f, 4f, 3.9f, 4f, 5f); lineTo(4f, 13f)
        curveTo(4f, 14.1f, 4.9f, 15f, 6f, 15f); lineTo(6.5f, 15f)
        // front sheet
        moveTo(11f, 8f); lineTo(18f, 8f); curveTo(19.1f, 8f, 20f, 8.9f, 20f, 10f); lineTo(20f, 19f)
        curveTo(20f, 20.1f, 19.1f, 21f, 18f, 21f); lineTo(11f, 21f); curveTo(9.9f, 21f, 9f, 20.1f, 9f, 19f)
        lineTo(9f, 10f); curveTo(9f, 8.9f, 9.9f, 8f, 11f, 8f); close()
    }
    val Share = line("share") {
        moveTo(12f, 15f); lineTo(12f, 3.5f)
        moveTo(7.5f, 8f); lineTo(12f, 3.5f); lineTo(16.5f, 8f)
        moveTo(8f, 11f); lineTo(6.5f, 11f); curveTo(5.4f, 11f, 4.5f, 11.9f, 4.5f, 13f); lineTo(4.5f, 19f)
        curveTo(4.5f, 20.1f, 5.4f, 21f, 6.5f, 21f); lineTo(17.5f, 21f); curveTo(18.6f, 21f, 19.5f, 20.1f, 19.5f, 19f)
        lineTo(19.5f, 13f); curveTo(19.5f, 11.9f, 18.6f, 11f, 17.5f, 11f); lineTo(16f, 11f)
    }
    /** put the text back where it came from */
    val Replace = line("replace") {
        moveTo(19.5f, 5f); lineTo(19.5f, 11f); curveTo(19.5f, 12.7f, 18.2f, 14f, 16.5f, 14f); lineTo(5f, 14f)
        moveTo(9f, 10f); lineTo(5f, 14f); lineTo(9f, 18f)
    }
    val Close = line("close") {
        moveTo(6f, 6f); lineTo(18f, 18f); moveTo(18f, 6f); lineTo(6f, 18f)
    }
    val Stop = line("stop") {
        moveTo(8f, 7f); lineTo(16f, 7f); curveTo(16.6f, 7f, 17f, 7.4f, 17f, 8f); lineTo(17f, 16f)
        curveTo(17f, 16.6f, 16.6f, 17f, 16f, 17f); lineTo(8f, 17f); curveTo(7.4f, 17f, 7f, 16.6f, 7f, 16f)
        lineTo(7f, 8f); curveTo(7f, 7.4f, 7.4f, 7f, 8f, 7f); close()
    }
    val Retry = line("retry") {
        moveTo(19.5f, 12f)
        arcTo(7.5f, 7.5f, 0f, isMoreThanHalf = true, isPositiveArc = true, x1 = 15.5f, y1 = 5.4f)
        moveTo(15.8f, 2.5f); lineTo(16f, 5.8f); lineTo(12.7f, 6.4f)
    }
    val Check = line("check") {
        moveTo(5f, 12.5f); lineTo(9.5f, 17f); lineTo(19f, 7.5f)
    }
    val Lock = line("lock") {
        moveTo(7f, 11f); lineTo(17f, 11f); curveTo(18.1f, 11f, 19f, 11.9f, 19f, 13f); lineTo(19f, 19f)
        curveTo(19f, 20.1f, 18.1f, 21f, 17f, 21f); lineTo(7f, 21f); curveTo(5.9f, 21f, 5f, 20.1f, 5f, 19f)
        lineTo(5f, 13f); curveTo(5f, 11.9f, 5.9f, 11f, 7f, 11f); close()
        moveTo(8.5f, 11f); lineTo(8.5f, 7.5f); curveTo(8.5f, 5.6f, 10.1f, 4f, 12f, 4f)
        curveTo(13.9f, 4f, 15.5f, 5.6f, 15.5f, 7.5f); lineTo(15.5f, 11f)
    }
}

/** The proofreader's insertion caret, the app's mark. Drawn, so it scales with the wordmark. */
@Composable
fun CaretMark(color: Color, modifier: Modifier = Modifier, size: Dp = 14.dp) {
    Canvas(modifier.size(size)) {
        val w = this.size.width
        val h = this.size.height
        val p = Path().apply {
            moveTo(w * 0.5f, 0f)
            lineTo(w, h); lineTo(w * 0.72f, h)
            lineTo(w * 0.5f, h * 0.52f)
            lineTo(w * 0.28f, h); lineTo(0f, h); close()
        }
        drawPath(p, color)
    }
}
