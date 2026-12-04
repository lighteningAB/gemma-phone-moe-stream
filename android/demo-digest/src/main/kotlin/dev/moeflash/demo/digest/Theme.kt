package dev.moeflash.demo.digest

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

// Identity: a morning paper on the kitchen table. Warm paper, ink, and three tier inks
// (vermilion = needs you now, ochre = today, slate = can wait). Serif for what the model wrote,
// the system sans for metadata and controls.

val Newsreader = FontFamily(
    Font(R.font.newsreader_medium, FontWeight.Medium),
    Font(R.font.newsreader_semibold, FontWeight.SemiBold),
    Font(R.font.newsreader_italic, FontWeight.Normal, FontStyle.Italic),
)

private val Light = lightColorScheme(
    primary = Color(0xFF1F2A2C),            // ink: primary actions
    onPrimary = Color(0xFFF6F1E7),
    primaryContainer = Color(0xFFE4DCCD),
    onPrimaryContainer = Color(0xFF1F2A2C),
    secondary = Color(0xFFB23A22),
    background = Color(0xFFF4EFE6),         // paper
    onBackground = Color(0xFF1E1B17),
    surface = Color(0xFFF4EFE6),
    onSurface = Color(0xFF1E1B17),
    surfaceVariant = Color(0xFFE9E2D5),
    onSurfaceVariant = Color(0xFF5A5248),
    surfaceContainer = Color(0xFFEDE6DA),
    surfaceContainerHigh = Color(0xFFE6DED0),
    outline = Color(0xFF8C8376),
    outlineVariant = Color(0xFFD8CFBF),
    error = Color(0xFFA8261C),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFF1EADD),
    onPrimary = Color(0xFF1A2224),
    primaryContainer = Color(0xFF2C3638),
    onPrimaryContainer = Color(0xFFF1EADD),
    secondary = Color(0xFFFF8E6E),
    background = Color(0xFF141A1B),         // ink at night
    onBackground = Color(0xFFECE5D8),
    surface = Color(0xFF141A1B),
    onSurface = Color(0xFFECE5D8),
    surfaceVariant = Color(0xFF232B2D),
    onSurfaceVariant = Color(0xFFB4AC9F),
    surfaceContainer = Color(0xFF1B2224),
    surfaceContainerHigh = Color(0xFF232B2D),
    outline = Color(0xFF7E776C),
    outlineVariant = Color(0xFF333C3E),
    error = Color(0xFFFF8A7A),
)

/** Tier inks; text-safe on the background of their own theme. */
@Immutable
data class TierInks(val now: Color, val today: Color, val later: Color) {
    fun of(t: Tier) = when (t) { Tier.NOW -> now; Tier.TODAY -> today; Tier.LATER -> later }
}

private val LightInks = TierInks(now = Color(0xFFB23A22), today = Color(0xFF85601A), later = Color(0xFF55635F))
private val DarkInks = TierInks(now = Color(0xFFFF8E6E), today = Color(0xFFE5B95E), later = Color(0xFF9DB2AD))

val LocalInks = staticCompositionLocalOf { LightInks }

private val base = Typography()
private val DigestTypography = base.copy(
    displaySmall = base.displaySmall.copy(fontFamily = Newsreader, fontWeight = FontWeight.SemiBold, fontSize = 40.sp, lineHeight = 44.sp, letterSpacing = (-0.02).em),
    headlineSmall = base.headlineSmall.copy(fontFamily = Newsreader, fontWeight = FontWeight.SemiBold, fontSize = 24.sp, lineHeight = 30.sp),
    titleLarge = base.titleLarge.copy(fontFamily = Newsreader, fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 28.sp),
    titleMedium = base.titleMedium.copy(fontFamily = Newsreader, fontWeight = FontWeight.SemiBold, fontSize = 18.sp, lineHeight = 24.sp),
)

/** What the model wrote: one line per item, set in the serif. */
val LineStyle = TextStyle(fontFamily = Newsreader, fontWeight = FontWeight.Medium, fontSize = 19.sp, lineHeight = 26.sp)
/** The line still being written, in italic. */
val TickerStyle = TextStyle(fontFamily = Newsreader, fontStyle = FontStyle.Italic, fontSize = 18.sp, lineHeight = 25.sp)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    androidx.compose.runtime.CompositionLocalProvider(LocalInks provides if (dark) DarkInks else LightInks) {
        MaterialTheme(colorScheme = if (dark) Dark else Light, typography = DigestTypography, content = content)
    }
}
