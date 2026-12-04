package dev.moeflash.demo.template

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// The app's visual identity lives here: change the colours (and add typography / shapes) per app.
// The kit's composables read everything from MaterialTheme.

private val Light = lightColorScheme(
    primary = Color(0xFF2F4B7C),
    onPrimary = Color.White,
    surface = Color(0xFFFAFAF7),
    onSurface = Color(0xFF1B1C1E),
    surfaceVariant = Color(0xFFE6E8EE),
    onSurfaceVariant = Color(0xFF4A4F5A),
    outline = Color(0xFF8A8F9A),
    background = Color(0xFFFAFAF7),
    onBackground = Color(0xFF1B1C1E),
)

private val Dark = darkColorScheme(
    primary = Color(0xFFA9C1F0),
    onPrimary = Color(0xFF10233F),
    surface = Color(0xFF121316),
    onSurface = Color(0xFFE5E6EA),
    surfaceVariant = Color(0xFF2A2D34),
    onSurfaceVariant = Color(0xFFB9BDC7),
    outline = Color(0xFF7D828D),
    background = Color(0xFF121316),
    onBackground = Color(0xFFE5E6EA),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, content = content)
}
