package dev.moeflash.demo.tutor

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
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// Two rooms of the same school. Light: a squared exercise book, green ink, a highlighter.
// Dark: the chalkboard itself, chalk-white text, chalk-yellow for what matters.

private val Light = lightColorScheme(
    primary = Color(0xFF2C5A4C),            // board green, used as ink
    onPrimary = Color(0xFFFBF8F0),
    primaryContainer = Color(0xFFD6E6DC),
    onPrimaryContainer = Color(0xFF123128),
    secondary = Color(0xFF8A6210),          // highlighter, dark enough for text
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFF7E3A6), // the highlighter stroke itself
    onSecondaryContainer = Color(0xFF3A2A00),
    tertiary = Color(0xFFB2472F),           // the teacher's red pen
    onTertiary = Color.White,
    background = Color(0xFFF5F1E6),
    onBackground = Color(0xFF1D2522),
    surface = Color(0xFFF5F1E6),
    onSurface = Color(0xFF1D2522),
    surfaceVariant = Color(0xFFE8E2D2),
    onSurfaceVariant = Color(0xFF4C564F),
    surfaceContainerLowest = Color(0xFFFFFDF8),
    surfaceContainerLow = Color(0xFFFBF8F0),
    surfaceContainer = Color(0xFFEFEADC),
    surfaceContainerHigh = Color(0xFFE8E2D2),
    outline = Color(0xFF7E877F),
    outlineVariant = Color(0xFFD5CEBB),
    error = Color(0xFFB2472F),
    onError = Color.White,
)

private val Dark = darkColorScheme(
    primary = Color(0xFFA8D5BF),            // pale chalk mint
    onPrimary = Color(0xFF0E2A20),
    primaryContainer = Color(0xFF2C4A3F),
    onPrimaryContainer = Color(0xFFD3EDDF),
    secondary = Color(0xFFF1D27A),          // yellow chalk
    onSecondary = Color(0xFF2E2300),
    secondaryContainer = Color(0xFF4A3F1C),
    onSecondaryContainer = Color(0xFFF8E7B4),
    tertiary = Color(0xFFF09A80),           // pink chalk for corrections
    onTertiary = Color(0xFF3A0F04),
    background = Color(0xFF16201C),
    onBackground = Color(0xFFE8E5D8),
    surface = Color(0xFF16201C),
    onSurface = Color(0xFFE8E5D8),
    surfaceVariant = Color(0xFF26332D),
    onSurfaceVariant = Color(0xFFB4BFB6),
    surfaceContainerLowest = Color(0xFF111915),
    surfaceContainerLow = Color(0xFF1B2621),
    surfaceContainer = Color(0xFF1F2B26),
    surfaceContainerHigh = Color(0xFF26332D),
    outline = Color(0xFF7F8C84),
    outlineVariant = Color(0xFF34443C),
    error = Color(0xFFF09A80),
    onError = Color(0xFF3A0F04),
)

/** Colours the Material scheme has no role for. */
@Immutable
data class TutorColors(
    /** squared-paper rule lines / faint chalk grid */
    val grid: Color,
    val correct: Color,
    val correctContainer: Color,
    val close: Color,
    val closeContainer: Color,
    val wrong: Color,
    val wrongContainer: Color,
    /** the scratchpad: a sheet of rough paper, set apart from the lesson */
    val scratch: Color,
    val onScratch: Color,
)

private val LightTutor = TutorColors(
    grid = Color(0xFFE2DBC7), correct = Color(0xFF2E7048), correctContainer = Color(0xFFDDEEDC),
    close = Color(0xFF8A6210), closeContainer = Color(0xFFF7E8BC), wrong = Color(0xFFB2472F), wrongContainer = Color(0xFFF6DDD3),
    scratch = Color(0xFFECE6D6), onScratch = Color(0xFF4F584F),
)
private val DarkTutor = TutorColors(
    grid = Color(0xFF223029), correct = Color(0xFF9BD8AE), correctContainer = Color(0xFF203A2B),
    close = Color(0xFFF1D27A), closeContainer = Color(0xFF3E3519), wrong = Color(0xFFF09A80), wrongContainer = Color(0xFF45261E),
    scratch = Color(0xFF111915), onScratch = Color(0xFFA9B4AB),
)

val LocalTutorColors = staticCompositionLocalOf { LightTutor }

/** Serif for the voice of the teacher (titles, the problem), the system sans for controls, mono for working. */
val Serif = FontFamily.Serif
val Mono = FontFamily.Monospace

private val base = Typography()
private val TutorType = base.copy(
    headlineMedium = base.headlineMedium.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.3).sp),
    headlineSmall = base.headlineSmall.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, fontSize = 23.sp, lineHeight = 30.sp),
    titleLarge = base.titleLarge.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, fontSize = 21.sp, lineHeight = 27.sp),
    titleMedium = base.titleMedium.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, fontSize = 17.sp),
    bodyLarge = base.bodyLarge.copy(fontSize = 16.sp, lineHeight = 24.sp),
    labelMedium = base.labelMedium.copy(letterSpacing = 0.2.sp),
)

/** The problem statement, set like a textbook exercise. */
val ProblemStyle = TextStyle(fontFamily = Serif, fontSize = 18.sp, lineHeight = 27.sp, fontStyle = FontStyle.Normal)
/** Working and maths: monospace keeps columns of a calculation aligned. */
val WorkingStyle = TextStyle(fontFamily = Mono, fontSize = 14.5.sp, lineHeight = 24.sp)
val ScratchStyle = TextStyle(fontFamily = Mono, fontSize = 12.5.sp, lineHeight = 19.sp)

private val TutorShapes = Shapes(
    extraSmall = RoundedCornerShape(4.dp),
    small = RoundedCornerShape(6.dp),
    medium = RoundedCornerShape(10.dp),
    large = RoundedCornerShape(14.dp),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    CompositionLocalProvider(LocalTutorColors provides if (dark) DarkTutor else LightTutor) {
        MaterialTheme(colorScheme = if (dark) Dark else Light, typography = TutorType, shapes = TutorShapes, content = content)
    }
}
