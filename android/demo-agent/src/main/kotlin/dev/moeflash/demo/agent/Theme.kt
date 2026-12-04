package dev.moeflash.demo.agent

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// Errand: a docket on paper. Warm paper and ink, one signal colour (tangerine) for "act on this",
// and a quiet colour per tool so a plan reads at a glance. Serif carries the person's own words;
// the sans carries the machine's plan; clock times use tabular figures.

private val Light = lightColorScheme(
    primary = Color(0xFFB0430C),
    onPrimary = Color.White,
    primaryContainer = Color(0xFFFFE0CC),
    onPrimaryContainer = Color(0xFF4A1700),
    secondaryContainer = Color(0xFFEDE5D6),
    onSecondaryContainer = Color(0xFF2E2A22),
    background = Color(0xFFF4F0E6),
    onBackground = Color(0xFF1D1B16),
    surface = Color(0xFFF4F0E6),
    onSurface = Color(0xFF1D1B16),
    surfaceContainerLowest = Color(0xFFFFFDF8),
    surfaceContainerLow = Color(0xFFFBF8F1),
    surfaceContainer = Color(0xFFEFEADF),
    surfaceContainerHigh = Color(0xFFE9E3D6),
    surfaceVariant = Color(0xFFE6DFD0),
    onSurfaceVariant = Color(0xFF575144),
    outline = Color(0xFF857D6C),
    outlineVariant = Color(0xFFD8CFBD),
    error = Color(0xFFB3261E),
    onError = Color.White,
)

private val Dark = darkColorScheme(
    primary = Color(0xFFFF9A62),
    onPrimary = Color(0xFF3D1300),
    primaryContainer = Color(0xFF5C2509),
    onPrimaryContainer = Color(0xFFFFDCC8),
    secondaryContainer = Color(0xFF2E2A22),
    onSecondaryContainer = Color(0xFFE6DFD0),
    background = Color(0xFF15130F),
    onBackground = Color(0xFFEDE7DA),
    surface = Color(0xFF15130F),
    onSurface = Color(0xFFEDE7DA),
    surfaceContainerLowest = Color(0xFF110F0C),
    surfaceContainerLow = Color(0xFF1D1A15),
    surfaceContainer = Color(0xFF221F19),
    surfaceContainerHigh = Color(0xFF2B2720),
    surfaceVariant = Color(0xFF2E2A22),
    onSurfaceVariant = Color(0xFFBDB4A2),
    outline = Color(0xFF857D6C),
    outlineVariant = Color(0xFF3B362C),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
)

val Serif = FontFamily.Serif

private val base = Typography()
private val AppTypography = base.copy(
    headlineSmall = base.headlineSmall.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    titleLarge = base.titleLarge.copy(fontFamily = Serif, fontWeight = FontWeight.Normal, lineHeight = 30.sp),
    titleMedium = base.titleMedium.copy(fontWeight = FontWeight.SemiBold),
    labelLarge = base.labelLarge.copy(fontWeight = FontWeight.SemiBold),
)

private val AppShapes = Shapes(
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(14.dp),
    large = RoundedCornerShape(20.dp),
)

/** Big clock-style value on a card: tabular figures so "06:40" and "19:00" line up. */
val ClockStyle = TextStyle(fontSize = 30.sp, lineHeight = 34.sp, fontWeight = FontWeight.SemiBold, fontFeatureSettings = "tnum", letterSpacing = (-0.5).sp)

/** Small numbers in status lines. */
val TabularLabel = TextStyle(fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium, fontFeatureSettings = "tnum")

/** One hue per tool: icon colour and the tint behind it. */
data class ToolHue(val ink: Color, val tint: Color)

@Composable
@ReadOnlyComposable
fun hueFor(tool: Tool): ToolHue {
    val dark = isSystemInDarkTheme()
    val (l, d) = when (tool) {
        Tool.ALARM -> Color(0xFF9A5B00) to Color(0xFFFFC266)
        Tool.TIMER -> Color(0xFF8A4B00) to Color(0xFFFFB870)
        Tool.EVENT -> Color(0xFF00696B) to Color(0xFF6FD7D6)
        Tool.SMS -> Color(0xFF2B5FA8) to Color(0xFF9EC2FF)
        Tool.EMAIL -> Color(0xFF4A4FA3) to Color(0xFFB8BBFF)
        Tool.MAP -> Color(0xFF3B6B1E) to Color(0xFFA6D984)
        Tool.NOTE -> Color(0xFF7A3F78) to Color(0xFFF0AEEB)
    }
    val ink = if (dark) d else l
    return ToolHue(ink, ink.copy(alpha = if (dark) 0.16f else 0.11f))
}

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (isSystemInDarkTheme()) Dark else Light,
        typography = AppTypography,
        shapes = AppShapes,
        content = content,
    )
}
