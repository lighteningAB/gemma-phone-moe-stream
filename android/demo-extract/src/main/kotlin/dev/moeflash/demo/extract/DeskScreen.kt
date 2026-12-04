package dev.moeflash.demo.extract

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import kotlin.math.roundToInt

@Composable
fun DeskScreen(
    engineState: EngineState,
    input: String,
    chosen: DocType?,
    savedCount: Int,
    sampleLabel: String,
    onInput: (String) -> Unit,
    onSample: (Sample) -> Unit,
    onChoose: (DocType?) -> Unit,
    onExtract: () -> Unit,
    onShelf: () -> Unit,
) {
    val cs = MaterialTheme.colorScheme
    val desk = LocalDesk.current
    val gutter = 20.dp
    Scaffold(containerColor = cs.background) { insets ->
        Column(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets).imePadding()) {
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                // ---- heading
                Row(Modifier.fillMaxWidth().padding(start = gutter, end = 8.dp, top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text("Anything to JSON", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
                    IconButton(onClick = onShelf) {
                        BadgedBox(badge = { if (savedCount > 0) Badge(containerColor = cs.primary, contentColor = cs.onPrimary) { Text("$savedCount") } }) {
                            Icon(Glyphs.Shelf, "Saved records", tint = cs.onSurface)
                        }
                    }
                }
                Text(
                    "Paste something messy. Gemma 4 26B sorts it into checked fields, here on the phone. Nothing leaves it.",
                    style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant,
                    modifier = Modifier.padding(start = gutter, end = 40.dp, top = 2.dp),
                )
                EngineBadge(engineState, Modifier.padding(start = gutter, top = 12.dp))

                // ---- samples
                Text("Try a sample", style = MaterialTheme.typography.titleSmall,
                    modifier = Modifier.padding(start = gutter, top = 24.dp, bottom = 4.dp))
                Row(
                    Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = gutter),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    SAMPLES.forEach { s ->
                        val on = s.text == input
                        FilterChip(
                            selected = on, onClick = { onSample(s) },
                            label = { Text(s.label) },
                            leadingIcon = { Icon(Glyphs.of(s.type), null, Modifier.size(18.dp)) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = cs.primaryContainer, selectedLabelColor = cs.onPrimaryContainer,
                                selectedLeadingIconColor = cs.onPrimaryContainer, iconColor = cs.onSurfaceVariant,
                            ),
                        )
                    }
                }

                // ---- the slip
                Surface(
                    shape = TornSlipShape(), color = desk.slip,
                    border = androidx.compose.foundation.BorderStroke(1.dp, cs.outlineVariant),
                    modifier = Modifier.padding(start = gutter, end = gutter, top = 16.dp).fillMaxWidth()
                        .shadow(3.dp, TornSlipShape(), ambientColor = cs.onBackground.copy(alpha = 0.2f), spotColor = cs.onBackground.copy(alpha = 0.25f)),
                ) {
                    Column(Modifier.padding(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 22.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(sampleLabel, style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant, modifier = Modifier.weight(1f))
                            if (input.isNotEmpty()) IconButton(onClick = { onInput("") }, modifier = Modifier.size(32.dp)) {
                                Icon(Glyphs.Close, "Clear", Modifier.size(18.dp), tint = cs.onSurfaceVariant)
                            }
                        }
                        HorizontalDivider(Modifier.padding(vertical = 8.dp), color = cs.outlineVariant)
                        Box(Modifier.heightIn(min = 180.dp)) {
                            if (input.isEmpty()) Text(
                                "Paste a receipt, an invite, a business card, a parcel email or a recipe. Or share or select text in any app and pick Turn into JSON.",
                                style = MonoBody, color = cs.onSurfaceVariant.copy(alpha = 0.8f),
                            )
                            BasicTextField(
                                value = input, onValueChange = onInput, modifier = Modifier.fillMaxWidth(),
                                textStyle = MonoBody.copy(color = cs.onSurface), cursorBrush = SolidColor(cs.primary),
                            )
                        }
                        HorizontalDivider(Modifier.padding(top = 12.dp, bottom = 8.dp), color = cs.outlineVariant)
                        Text(budgetLine(input), style = MaterialTheme.typography.labelMedium,
                            color = if (input.length > MAX_INPUT_CHARS) cs.error else cs.onSurfaceVariant)
                    }
                }

                // ---- type
                Text("File it as", style = MaterialTheme.typography.titleSmall,
                    modifier = Modifier.padding(start = gutter, top = 20.dp, bottom = 4.dp))
                Row(
                    Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = gutter),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    TypeChip("Detect", Glyphs.Auto, chosen == null) { onChoose(null) }
                    DocType.entries.forEach { t -> TypeChip(t.label, Glyphs.of(t), chosen == t) { onChoose(t) } }
                }
                Text(
                    if (chosen == null) "Detect reads keywords first and only asks the model when they are unclear. You can change the type later."
                    else "Skips detection and fills the ${chosen.label.lowercase()} fields straight away.",
                    style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant,
                    modifier = Modifier.padding(start = gutter, end = gutter, top = 6.dp, bottom = 16.dp),
                )
            }
            // ---- primary action, pinned above the keyboard / nav bar
            HorizontalDivider(color = cs.outlineVariant)
            Button(
                onClick = onExtract, enabled = input.isNotBlank(),
                modifier = Modifier.fillMaxWidth().padding(horizontal = gutter, vertical = 12.dp).height(54.dp),
            ) {
                Icon(Glyphs.Braces, null, Modifier.size(20.dp))
                Spacer(Modifier.width(10.dp))
                Text("Turn into JSON", style = MaterialTheme.typography.titleMedium)
            }
        }
    }
}

@Composable
private fun TypeChip(label: String, icon: androidx.compose.ui.graphics.vector.ImageVector, selected: Boolean, onClick: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    FilterChip(
        selected = selected, onClick = onClick, label = { Text(label) },
        leadingIcon = { Icon(icon, null, Modifier.size(18.dp)) },
        colors = FilterChipDefaults.filterChipColors(
            selectedContainerColor = cs.primary, selectedLabelColor = cs.onPrimary, selectedLeadingIconColor = cs.onPrimary,
            iconColor = cs.onSurfaceVariant,
        ),
    )
}

/** "212 characters · ~150 tokens · about 20 s on this phone": an honest wait estimate from the measured speeds. */
private fun budgetLine(text: String): String {
    if (text.isBlank()) return "Up to $MAX_INPUT_CHARS characters"
    val tokens = text.length.coerceAtMost(MAX_INPUT_CHARS) / 4 + 90
    val seconds = tokens / 15.0 + 90 / 6.5
    val base = "${text.length} characters · ~$tokens tokens · about ${(seconds / 5).roundToInt() * 5} s on this phone"
    return if (text.length > MAX_INPUT_CHARS) "Only the first $MAX_INPUT_CHARS characters are read · $base" else base
}
