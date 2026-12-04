package dev.moeflash.demo.extract

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.unit.sp

// Identity: a filing desk. Warm paper, ink, a ledger-green pen for the structured side and a yellow
// highlighter for fields the app does not trust. Serif titles for the "typed card", monospace only
// for raw text and JSON (the data itself).

private val Light = lightColorScheme(
    primary = Color(0xFF0E5E4E),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD4E7DE),
    onPrimaryContainer = Color(0xFF06372D),
    secondary = Color(0xFF6B5E43),
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFEAE2CF),
    onSecondaryContainer = Color(0xFF2C2414),
    background = Color(0xFFF1EDE3),
    onBackground = Color(0xFF1D1B17),
    surface = Color(0xFFF1EDE3),
    onSurface = Color(0xFF1D1B17),
    surfaceContainerLowest = Color(0xFFFFFDF8),
    surfaceContainerLow = Color(0xFFFAF7F0),
    surfaceContainer = Color(0xFFF6F2EA),
    surfaceContainerHigh = Color(0xFFE9E4D8),
    surfaceVariant = Color(0xFFE6E0D2),
    onSurfaceVariant = Color(0xFF59544A),
    outline = Color(0xFF8D877A),
    outlineVariant = Color(0xFFD3CCBD),
    error = Color(0xFFB0281C),
    onError = Color.White,
)

private val Dark = darkColorScheme(
    primary = Color(0xFF86D3BC),
    onPrimary = Color(0xFF00382D),
    primaryContainer = Color(0xFF1C4A3F),
    onPrimaryContainer = Color(0xFFC6EDE0),
    secondary = Color(0xFFD5C5A1),
    onSecondary = Color(0xFF3A2F18),
    secondaryContainer = Color(0xFF3B3527),
    onSecondaryContainer = Color(0xFFEDE2C8),
    background = Color(0xFF15140F),
    onBackground = Color(0xFFECE7DC),
    surface = Color(0xFF15140F),
    onSurface = Color(0xFFECE7DC),
    surfaceContainerLowest = Color(0xFF1F1D18),
    surfaceContainerLow = Color(0xFF1C1A15),
    surfaceContainer = Color(0xFF22201A),
    surfaceContainerHigh = Color(0xFF2C2A23),
    surfaceVariant = Color(0xFF2F2C25),
    onSurfaceVariant = Color(0xFFB6AFA0),
    outline = Color(0xFF7E786B),
    outlineVariant = Color(0xFF433F36),
    error = Color(0xFFFFB4A8),
    onError = Color(0xFF690004),
)

/** Colours the Material roles do not cover. */
@Immutable
data class DeskColors(
    /** highlighter behind a doubtful value */
    val highlight: Color,
    /** text for the note under a doubtful value */
    val onHighlightNote: Color,
    /** JSON syntax: keys, strings, numbers / booleans */
    val jsonKey: Color,
    val jsonString: Color,
    val jsonNumber: Color,
    /** the paper of the raw-text slip */
    val slip: Color,
)

private val LightDesk = DeskColors(
    highlight = Color(0x80F6CB45), onHighlightNote = Color(0xFF6E4E00),
    jsonKey = Color(0xFF0E5E4E), jsonString = Color(0xFF7A3E12), jsonNumber = Color(0xFF3B4FA0),
    slip = Color(0xFFFFFDF8),
)
private val DarkDesk = DeskColors(
    highlight = Color(0x5CD9A520), onHighlightNote = Color(0xFFF2CF6A),
    jsonKey = Color(0xFF86D3BC), jsonString = Color(0xFFE8B48A), jsonNumber = Color(0xFFA9B8F2),
    slip = Color(0xFF1F1D18),
)

val LocalDesk = staticCompositionLocalOf { LightDesk }

val Serif = FontFamily.Serif
val Mono = FontFamily.Monospace

private val base = Typography()
private val AppType = base.copy(
    headlineSmall = base.headlineSmall.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    titleLarge = base.titleLarge.copy(fontFamily = Serif, fontWeight = FontWeight.SemiBold),
    titleMedium = base.titleMedium.copy(fontWeight = FontWeight.SemiBold),
    labelSmall = base.labelSmall.copy(letterSpacing = 0.4.sp),
)

/** Raw text / JSON style. */
val MonoBody = TextStyle(fontFamily = Mono, fontSize = 13.sp, lineHeight = 19.sp)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    CompositionLocalProvider(LocalDesk provides if (dark) DarkDesk else LightDesk) {
        MaterialTheme(colorScheme = if (dark) Dark else Light, typography = AppType, content = content)
    }
}
