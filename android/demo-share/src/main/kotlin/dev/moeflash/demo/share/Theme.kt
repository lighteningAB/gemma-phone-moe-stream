package dev.moeflash.demo.share

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

// Margin: an editor's desk. Warm paper and ink, with proofreader's vermilion for the one thing that
// matters on screen (the chosen action, the caret, the button that puts text back). Dark mode is
// ink-stained charcoal with a coral pencil, not an inverted page.

private val Light = lightColorScheme(
    primary = Color(0xFFB8321F),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFF7DDD4),
    onPrimaryContainer = Color(0xFF5A170C),
    secondaryContainer = Color(0xFFEDE3D3),
    onSecondaryContainer = Color(0xFF3A3128),
    surface = Color(0xFFFBF7F0),
    onSurface = Color(0xFF1E1B18),
    surfaceVariant = Color(0xFFF1E9DC),
    onSurfaceVariant = Color(0xFF5E554B),
    surfaceContainerLow = Color(0xFFF6F0E6),
    surfaceContainer = Color(0xFFF1E9DC),
    surfaceContainerHigh = Color(0xFFEBE2D3),
    background = Color(0xFFFBF7F0),
    onBackground = Color(0xFF1E1B18),
    outline = Color(0xFF8F8478),
    outlineVariant = Color(0xFFE0D5C4),
    error = Color(0xFFA3261A),
    scrim = Color(0xFF14110E),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFFF8F75),
    onPrimary = Color(0xFF4A1006),
    primaryContainer = Color(0xFF5C2014),
    onPrimaryContainer = Color(0xFFFFDAD1),
    secondaryContainer = Color(0xFF38322C),
    onSecondaryContainer = Color(0xFFEDE3D6),
    surface = Color(0xFF1C1A18),
    onSurface = Color(0xFFEFE8DD),
    surfaceVariant = Color(0xFF2A2724),
    onSurfaceVariant = Color(0xFFC9BFB2),
    surfaceContainerLow = Color(0xFF221F1D),
    surfaceContainer = Color(0xFF292623),
    surfaceContainerHigh = Color(0xFF322E2A),
    background = Color(0xFF1C1A18),
    onBackground = Color(0xFFEFE8DD),
    outline = Color(0xFF8C8277),
    outlineVariant = Color(0xFF3D3934),
    error = Color(0xFFFFB4A6),
    scrim = Color(0xFF000000),
)

/** The reading face: the source text and the model's answer are set like a page, not like UI. */
val Serif = FontFamily.Serif

private val base = Typography()
private val MarginType = base.copy(
    displaySmall = TextStyle(fontFamily = Serif, fontWeight = FontWeight.Medium, fontSize = 40.sp, lineHeight = 44.sp, letterSpacing = (-0.02).em),
    headlineSmall = TextStyle(fontFamily = Serif, fontWeight = FontWeight.Medium, fontSize = 24.sp, lineHeight = 30.sp),
    titleLarge = TextStyle(fontFamily = Serif, fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 28.sp),
    bodyLarge = TextStyle(fontFamily = Serif, fontSize = 17.sp, lineHeight = 26.sp),
    bodyMedium = base.bodyMedium.copy(lineHeight = 21.sp),
    labelLarge = base.labelLarge.copy(fontWeight = FontWeight.SemiBold, letterSpacing = 0.01.em),
)

/** Quoted source text: the serif in italic, a size down from the answer. */
val QuoteStyle = TextStyle(fontFamily = Serif, fontStyle = FontStyle.Italic, fontSize = 15.sp, lineHeight = 22.sp)

@Composable
fun MarginTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, typography = MarginType, content = content)
}
