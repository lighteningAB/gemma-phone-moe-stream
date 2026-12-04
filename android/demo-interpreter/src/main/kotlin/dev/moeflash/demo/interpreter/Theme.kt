package dev.moeflash.demo.interpreter

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// "Boarding pass": warm ticket paper, harbour-teal ink for you (side A), stamp vermilion for the
// person across the counter (side B), and a mustard note colour for the "what they mean" lines.
// Language codes are set like airport codes on a ticket stub.

private val Light = lightColorScheme(
    primary = Color(0xFF0F5C63), onPrimary = Color.White,
    primaryContainer = Color(0xFFD3E8E6), onPrimaryContainer = Color(0xFF07363B),
    secondary = Color(0xFFA63D24), onSecondary = Color.White,
    secondaryContainer = Color(0xFFF7DDD3), onSecondaryContainer = Color(0xFF461407),
    tertiary = Color(0xFF735512), onTertiary = Color.White,
    tertiaryContainer = Color(0xFFF2E4BC), onTertiaryContainer = Color(0xFF332500),
    background = Color(0xFFF4EFE5), onBackground = Color(0xFF1C2223),
    surface = Color(0xFFF4EFE5), onSurface = Color(0xFF1C2223),
    surfaceVariant = Color(0xFFE6DFD1), onSurfaceVariant = Color(0xFF51585A),
    surfaceContainerLowest = Color(0xFFFFFDF8), surfaceContainerLow = Color(0xFFFAF6EE),
    surfaceContainer = Color(0xFFEFE9DC), surfaceContainerHigh = Color(0xFFE9E2D4), surfaceContainerHighest = Color(0xFFE3DBCB),
    outline = Color(0xFF8A877D), outlineVariant = Color(0xFFD4CBBA),
    error = Color(0xFFB3261E), onError = Color.White,
)

private val Dark = darkColorScheme(
    primary = Color(0xFF85D0D3), onPrimary = Color(0xFF00363A),
    primaryContainer = Color(0xFF15474C), onPrimaryContainer = Color(0xFFCDEDEC),
    secondary = Color(0xFFFFB49C), onSecondary = Color(0xFF5A1A08),
    secondaryContainer = Color(0xFF5E2718), onSecondaryContainer = Color(0xFFFFDBCF),
    tertiary = Color(0xFFE2C46E), onTertiary = Color(0xFF3B2F00),
    tertiaryContainer = Color(0xFF3B3010), onTertiaryContainer = Color(0xFFF5E3AE),
    background = Color(0xFF0F1414), onBackground = Color(0xFFE5E1D8),
    surface = Color(0xFF0F1414), onSurface = Color(0xFFE5E1D8),
    surfaceVariant = Color(0xFF283030), onSurfaceVariant = Color(0xFFB4BAB6),
    surfaceContainerLowest = Color(0xFF0A0E0E), surfaceContainerLow = Color(0xFF141A1A),
    surfaceContainer = Color(0xFF192020), surfaceContainerHigh = Color(0xFF212929), surfaceContainerHighest = Color(0xFF2B3333),
    outline = Color(0xFF858B87), outlineVariant = Color(0xFF3A4241),
    error = Color(0xFFFFB4AB), onError = Color(0xFF690005),
)

/** Colours of one side of the conversation. */
@Immutable
data class SideColors(val accent: Color, val onAccent: Color, val container: Color, val onContainer: Color)

@Immutable
data class InterpColors(val a: SideColors, val b: SideColors, val note: Color, val onNote: Color, val noteAccent: Color) {
    fun of(side: Side) = if (side == Side.A) a else b
}

private fun interpColors(c: androidx.compose.material3.ColorScheme) = InterpColors(
    a = SideColors(c.primary, c.onPrimary, c.primaryContainer, c.onPrimaryContainer),
    b = SideColors(c.secondary, c.onSecondary, c.secondaryContainer, c.onSecondaryContainer),
    note = c.tertiaryContainer, onNote = c.onTertiaryContainer, noteAccent = c.tertiary,
)

val LocalInterpColors = staticCompositionLocalOf { interpColors(Light) }

/** Condensed bold for language codes, set like the airport codes on a ticket stub. */
val TicketFamily: FontFamily = FontFamily(
    androidx.compose.ui.text.font.Typeface(android.graphics.Typeface.create("sans-serif-condensed", android.graphics.Typeface.BOLD))
)

val CodeStyle = TextStyle(fontFamily = TicketFamily, fontWeight = FontWeight.Bold, letterSpacing = 1.5.sp)

private val base = Typography()
private val AppTypography = base.copy(
    // translations: large and calm, readable at arm's length across a counter
    headlineSmall = base.headlineSmall.copy(fontSize = 25.sp, lineHeight = 33.sp, fontWeight = FontWeight.Medium),
    headlineMedium = base.headlineMedium.copy(fontSize = 29.sp, lineHeight = 38.sp, fontWeight = FontWeight.Medium),
    titleLarge = base.titleLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    labelLarge = base.labelLarge.copy(fontWeight = FontWeight.SemiBold),
)

private val AppShapes = Shapes(
    small = RoundedCornerShape(10.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(24.dp),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val scheme = if (isSystemInDarkTheme()) Dark else Light
    CompositionLocalProvider(LocalInterpColors provides interpColors(scheme)) {
        MaterialTheme(colorScheme = scheme, typography = AppTypography, shapes = AppShapes, content = content)
    }
}
