package dev.moeflash.demo.arena

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// "Weigh station": warm paper and ink, with one colour per corner. Teal is the light, quick
// 4B; ember is the heavy 26B. Neither colour means "better".

@Immutable
data class CornerColors(
    val small: Color,
    val onSmall: Color,
    val smallTint: Color,
    val big: Color,
    val onBig: Color,
    val bigTint: Color,
    val tie: Color,
    val rule: Color,
)

private val LightCorners = CornerColors(
    small = Color(0xFF0E6F6A), onSmall = Color.White, smallTint = Color(0xFFDDEEEA),
    big = Color(0xFFB4410E), onBig = Color.White, bigTint = Color(0xFFF6E3D6),
    tie = Color(0xFF6B6459), rule = Color(0xFFDCD3C4),
)
private val DarkCorners = CornerColors(
    small = Color(0xFF63CCC3), onSmall = Color(0xFF07302D), smallTint = Color(0xFF17302D),
    big = Color(0xFFF2915A), onBig = Color(0xFF3A1606), bigTint = Color(0xFF3A2519),
    tie = Color(0xFFB3AA9C), rule = Color(0xFF3A352D),
)

val LocalCorners = staticCompositionLocalOf { LightCorners }

private val Light = lightColorScheme(
    primary = Color(0xFF211D18),
    onPrimary = Color(0xFFF7F2E9),
    secondary = Color(0xFF0E6F6A),
    surface = Color(0xFFF7F2E9),
    onSurface = Color(0xFF211D18),
    surfaceVariant = Color(0xFFEDE6D9),
    onSurfaceVariant = Color(0xFF5A5247),
    surfaceContainer = Color(0xFFF0E9DD),
    surfaceContainerHigh = Color(0xFFEAE2D4),
    outline = Color(0xFF8C8273),
    outlineVariant = Color(0xFFDCD3C4),
    background = Color(0xFFF7F2E9),
    onBackground = Color(0xFF211D18),
    error = Color(0xFFB3261E),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFF3EDE2),
    onPrimary = Color(0xFF211D18),
    secondary = Color(0xFF63CCC3),
    surface = Color(0xFF16130F),
    onSurface = Color(0xFFEDE6D9),
    surfaceVariant = Color(0xFF29241D),
    onSurfaceVariant = Color(0xFFC0B6A6),
    surfaceContainer = Color(0xFF1E1A15),
    surfaceContainerHigh = Color(0xFF26211B),
    outline = Color(0xFF8C8273),
    outlineVariant = Color(0xFF3A352D),
    background = Color(0xFF16130F),
    onBackground = Color(0xFFEDE6D9),
    error = Color(0xFFF2B8B5),
)

/** Display voice: the platform serif, heavy, for the title and the corner names. */
val Display = FontFamily.Serif
/** Measurements only: tok/s, tokens, seconds, tally counts. */
val Figures = FontFamily.Monospace

private val ArenaType = Typography().let { t ->
    t.copy(
        headlineMedium = TextStyle(fontFamily = Display, fontWeight = FontWeight.Black, fontSize = 30.sp, lineHeight = 34.sp, letterSpacing = (-0.5).sp),
        titleLarge = TextStyle(fontFamily = Display, fontWeight = FontWeight.Bold, fontSize = 22.sp, lineHeight = 26.sp),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.SemiBold),
        bodyLarge = t.bodyLarge.copy(fontSize = 16.sp, lineHeight = 24.sp),
        labelSmall = t.labelSmall.copy(fontFamily = Figures, fontSize = 11.sp, letterSpacing = 0.sp),
    )
}

private val ArenaShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(6.dp),
    medium = RoundedCornerShape(10.dp),
    large = RoundedCornerShape(14.dp),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    CompositionLocalProvider(LocalCorners provides if (dark) DarkCorners else LightCorners) {
        MaterialTheme(
            colorScheme = if (dark) Dark else Light,
            typography = ArenaType,
            shapes = ArenaShapes,
            content = content,
        )
    }
}
