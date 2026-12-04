package dev.moeflash.demo.extract

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.time.LocalDate
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/** Records saved on this phone, newest first. */
@Composable
fun ShelfScreen(shelf: Shelf, onBack: () -> Unit, onOpen: (Saved) -> Unit) {
    val cs = MaterialTheme.colorScheme
    Scaffold(containerColor = cs.background) { insets ->
        Column(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets)) {
            Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 16.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onBack) { Icon(Glyphs.Back, "Back", tint = cs.onSurface) }
                Text("Saved", style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                Text("${shelf.items.size}", style = MaterialTheme.typography.labelLarge, color = cs.onSurfaceVariant)
            }
            if (shelf.items.isEmpty()) {
                Column(Modifier.padding(horizontal = 24.dp, vertical = 32.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Nothing saved yet", style = MaterialTheme.typography.titleMedium)
                    Text("Turn some text into a record and tap Save. Records stay on this phone, in this app only.",
                        style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                }
                return@Column
            }
            LazyColumn(Modifier.fillMaxSize()) {
                items(shelf.items, key = { it.savedAt.toString() + it.json.hashCode() }) { s ->
                    val r = remember(s) { runCatching { buildRecord(s.type, s.json, s.source, LocalDate.now(), false) }.getOrNull() }
                    Row(
                        Modifier.fillMaxWidth().clickable { onOpen(s) }.padding(start = 20.dp, end = 4.dp, top = 12.dp, bottom = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        TypeTile(s.type, size = 36)
                        Column(Modifier.padding(start = 14.dp).weight(1f)) {
                            Text(r?.title ?: s.type.label, style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            r?.subtitle?.takeIf { it.isNotBlank() }?.let {
                                Text(it, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            Text("Saved " + when0(s.savedAt), style = MaterialTheme.typography.labelSmall, color = cs.outline, maxLines = 1)
                        }
                        if ((r?.doubts ?: 0) > 0) Icon(Glyphs.Flag, "Has fields to check", Modifier.padding(end = 4.dp), tint = LocalDesk.current.onHighlightNote)
                        IconButton(onClick = { shelf.remove(s) }) { Icon(Glyphs.Trash, "Remove", tint = cs.onSurfaceVariant) }
                    }
                    HorizontalDivider(Modifier.padding(start = 70.dp, end = 20.dp), color = cs.outlineVariant)
                }
            }
        }
    }
}

private fun when0(ms: Long): String =
    Instant.ofEpochMilli(ms).atZone(ZoneId.systemDefault()).format(DateTimeFormatter.ofPattern("d MMM 'at' HH:mm", Locale.ENGLISH))
