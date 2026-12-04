package dev.moeflash.demo.batch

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

// "Night ledger": the phone sits on a nightstand and works through a pile while you sleep.
// Midnight ink and paper, one lamp-amber accent for work in progress, a cool moonlight blue for
// finished work. Serif for the few big numbers and titles (a ledger's voice), monospace only for
// measurements (tok/s, tokens, times).

private val Light = lightColorScheme(
    primary = Color(0xFF8C5200),          // lamp amber, darkened for text/buttons on paper
    onPrimary = Color(0xFFFFF8EE),
    primaryContainer = Color(0xFFF6DDB4),
    onPrimaryContainer = Color(0xFF3A2200),
    secondary = Color(0xFF3D4A8F),        // moonlight, finished work
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFDCE1F7),
    onSecondaryContainer = Color(0xFF1A2257),
    tertiary = Color(0xFF3F6B4E),
    background = Color(0xFFF5F0E5),       // paper
    onBackground = Color(0xFF1B1A2B),     // ink
    surface = Color(0xFFF5F0E5),
    onSurface = Color(0xFF1B1A2B),
    surfaceVariant = Color(0xFFEAE3D3),
    onSurfaceVariant = Color(0xFF55536A),
    surfaceContainer = Color(0xFFEFE9DC),
    surfaceContainerHigh = Color(0xFFE8E1D1),
    outline = Color(0xFF8E8A99),
    outlineVariant = Color(0xFFD6CFBF),
    error = Color(0xFFB3261E),
    onError = Color.White,
)

private val Dark = darkColorScheme(
    primary = Color(0xFFF2B45A),          // lamp amber
    onPrimary = Color(0xFF2B1800),
    primaryContainer = Color(0xFF4A3110),
    onPrimaryContainer = Color(0xFFFFDDAE),
    secondary = Color(0xFFA9B8FF),        // moonlight
    onSecondary = Color(0xFF111A4D),
    secondaryContainer = Color(0xFF283166),
    onSecondaryContainer = Color(0xFFDDE2FF),
    tertiary = Color(0xFF9CCFAE),
    background = Color(0xFF0D0F1F),       // midnight ink
    onBackground = Color(0xFFECE6D8),     // warm paper white
    surface = Color(0xFF0D0F1F),
    onSurface = Color(0xFFECE6D8),
    surfaceVariant = Color(0xFF1C2038),
    onSurfaceVariant = Color(0xFFADABC0),
    surfaceContainer = Color(0xFF151830),
    surfaceContainerHigh = Color(0xFF1C2038),
    outline = Color(0xFF6E7090),
    outlineVariant = Color(0xFF2E3250),
    error = Color(0xFFFF8C7E),
    onError = Color(0xFF3B0905),
)

/** Colours the scheme has no slot for: the ledger cells and the triage scale. */
@Immutable
data class LedgerColors(
    val cellEmpty: Color,
    val cellRunning: Color,
    val cellDone: Color,
    val cellFailed: Color,
    val low: Color,
    val medium: Color,
    val high: Color,
    val positive: Color,
    val negative: Color,
)

private val LightLedger = LedgerColors(
    cellEmpty = Color(0xFFDCD4C2), cellRunning = Color(0xFFD98E1F), cellDone = Color(0xFF3D4A8F), cellFailed = Color(0xFFB3261E),
    low = Color(0xFF6E6C80), medium = Color(0xFF8C5200), high = Color(0xFFB3261E),
    positive = Color(0xFF3F6B4E), negative = Color(0xFF9A3A2E),
)
private val DarkLedger = LedgerColors(
    cellEmpty = Color(0xFF262A46), cellRunning = Color(0xFFF2B45A), cellDone = Color(0xFFA9B8FF), cellFailed = Color(0xFFFF8C7E),
    low = Color(0xFF9C9AB2), medium = Color(0xFFF2B45A), high = Color(0xFFFF8C7E),
    positive = Color(0xFF9CCFAE), negative = Color(0xFFFFA494),
)

val LocalLedger = staticCompositionLocalOf { DarkLedger }

private val Serif = FontFamily.Serif
val Mono = FontFamily.Monospace

private val Type = Typography().let { t ->
    t.copy(
        displayMedium = TextStyle(fontFamily = Serif, fontWeight = FontWeight.Normal, fontSize = 52.sp, lineHeight = 56.sp, letterSpacing = (-1).sp),
        headlineSmall = TextStyle(fontFamily = Serif, fontWeight = FontWeight.Normal, fontSize = 26.sp, lineHeight = 32.sp),
        titleLarge = TextStyle(fontFamily = Serif, fontWeight = FontWeight.Medium, fontSize = 22.sp, lineHeight = 28.sp),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.SemiBold),
        labelSmall = t.labelSmall.copy(letterSpacing = 0.2.sp),
    )
}

/** Monospace with tabular figures, for measurements. */
val MeasureStyle = TextStyle(fontFamily = Mono, fontSize = 12.sp, lineHeight = 16.sp, fontFeatureSettings = "tnum")

private val AppShapes = Shapes(
    small = RoundedCornerShape(6.dp),
    medium = RoundedCornerShape(10.dp),
    large = RoundedCornerShape(14.dp),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    CompositionLocalProvider(LocalLedger provides if (dark) DarkLedger else LightLedger) {
        MaterialTheme(colorScheme = if (dark) Dark else Light, typography = Type, shapes = AppShapes, content = content)
    }
}
