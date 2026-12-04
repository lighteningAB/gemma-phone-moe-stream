package dev.moeflash.demo.interpreter

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.statsLabel

/**
 * Describe a situation, get four phrases you would say there: your language, theirs, and how to
 * pronounce it. The answer is schema-constrained JSON; complete phrases appear while the rest is
 * still being written.
 */
@Composable
fun PhraseBookScreen(
    ip: Interpreter,
    book: PhraseBook,
    engineState: EngineState,
    contentPadding: PaddingValues,
    onBack: () -> Unit,
    onSpeak: (String, Lang) -> Unit,
    onUse: (Phrase) -> Unit,
) {
    val ic = LocalInterpColors.current
    val (mine, theirs) = book.forPair ?: (ip.langA to ip.langB)
    val phrases = book.phrases
    val job = book.job
    Column(Modifier.fillMaxSize().padding(contentPadding)) {
        Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 16.dp, top = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Icon(Glyphs.Back, "Back to the conversation") }
            Column(Modifier.weight(1f)) {
                Text("Phrase book", style = MaterialTheme.typography.headlineSmall)
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                    CodeTag(mine, ic.a.accent)
                    Icon(Glyphs.Forward, null, Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
                    CodeTag(theirs, ic.b.accent)
                    Text("· ${ip.tone.label.lowercase()}", style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
        EngineLine(engineState, Modifier.padding(start = 20.dp, end = 16.dp, top = 6.dp, bottom = 10.dp))
        LazyColumn(
            Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(key = "input") {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    OutlinedTextField(
                        value = book.situation, onValueChange = { book.situation = it.take(200) },
                        modifier = Modifier.fillMaxWidth(), minLines = 2, maxLines = 4,
                        label = { Text("Where are you, and what do you need?") },
                        placeholder = { Text("At a pharmacy, I need something for a headache") },
                        shape = RoundedCornerShape(20.dp),
                        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Go),
                        keyboardActions = KeyboardActions(onGo = { book.generate(ip.langA, ip.langB, ip.tone) }),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = ic.a.accent, focusedLabelColor = ic.a.accent, cursorColor = ic.a.accent,
                            unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                            focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                        ),
                    )
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Samples.situations.forEach { s ->
                            FilterChip(
                                selected = book.situation == s.text, onClick = { book.situation = s.text },
                                label = { Text(s.label) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = ic.a.container, selectedLabelColor = ic.a.onContainer,
                                ),
                            )
                        }
                    }
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        if (job.running) {
                            OutlinedButton(onClick = book::cancel) {
                                Icon(Glyphs.Stop, null, Modifier.size(18.dp)); Spacer(Modifier.size(6.dp)); Text("Stop")
                            }
                        } else {
                            Button(
                                onClick = { book.generate(ip.langA, ip.langB, ip.tone) }, enabled = book.situation.isNotBlank(),
                                colors = ButtonDefaults.buttonColors(containerColor = ic.a.accent, contentColor = ic.a.onAccent),
                            ) {
                                Icon(Glyphs.Book, null, Modifier.size(18.dp)); Spacer(Modifier.size(8.dp)); Text("Write ${Prompts.PHRASE_COUNT} phrases")
                            }
                        }
                        val status = when {
                            job.running && phrases.isNotEmpty() ->
                                "Phrase ${phrases.size + 1} of ${Prompts.PHRASE_COUNT} · " + liveLabel(job)
                            job.running -> liveLabel(job)
                            job.phase == Phase.ERROR -> job.error ?: ""
                            job.phase == Phase.CANCELLED -> "Stopped"
                            else -> ""
                        }
                        Text(status, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium,
                            color = if (job.phase == Phase.ERROR) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Spacer(Modifier.height(2.dp))
                }
            }
            itemsIndexed(phrases, key = { i, _ -> "p$i" }) { _, p ->
                PhraseCard(p, theirs, onSpeak = { onSpeak(p.translation, theirs) }, onUse = { onUse(p) })
            }
            if (job.running && phrases.size < Prompts.PHRASE_COUNT) {
                item(key = "pending") { PendingCard() }
            }
            job.stats?.let { s ->
                if (job.phase == Phase.DONE) item(key = "stats") {
                    Text(statsLabel(s), Modifier.padding(horizontal = 4.dp), style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            if (job.phase == Phase.IDLE && phrases.isEmpty()) {
                item(key = "empty") {
                    Text(
                        "Pick a situation or describe your own. You get short phrases in ${mine.english}, " +
                            "what to say in ${theirs.english}, and a pronunciation hint. Tap a phrase to show it in the conversation.",
                        Modifier.padding(horizontal = 4.dp, vertical = 8.dp),
                        style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun PhraseCard(p: Phrase, theirs: Lang, onSpeak: () -> Unit, onUse: () -> Unit) {
    val ic = LocalInterpColors.current
    Surface(
        color = MaterialTheme.colorScheme.surfaceContainerLowest, shape = RoundedCornerShape(22.dp),
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(Modifier.fillMaxWidth().padding(start = 18.dp, end = 6.dp, top = 14.dp, bottom = 2.dp)) {
            Text(p.phrase, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(end = 12.dp))
            Spacer(Modifier.height(6.dp))
            Row(Modifier.padding(end = 12.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                CodeTag(theirs, ic.b.accent, Modifier.padding(top = 8.dp))
                Text(p.translation, style = MaterialTheme.typography.headlineSmall, color = MaterialTheme.colorScheme.onSurface)
            }
            if (p.pronunciation.isNotEmpty()) {
                Text(p.pronunciation, Modifier.padding(top = 4.dp, end = 12.dp), style = MaterialTheme.typography.bodyMedium.copy(fontStyle = FontStyle.Italic),
                    color = ic.b.accent)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Spacer(Modifier.weight(1f))
                TextButton(onClick = onUse, colors = ButtonDefaults.textButtonColors(contentColor = ic.a.accent)) {
                    Icon(Glyphs.Add, null, Modifier.size(18.dp)); Spacer(Modifier.size(4.dp)); Text("Show in conversation")
                }
                IconButton(onClick = onSpeak) { Icon(Glyphs.Speak, "Say it aloud", tint = ic.b.accent) }
            }
        }
    }
}

@Composable
private fun PendingCard() {
    Surface(color = MaterialTheme.colorScheme.surfaceContainer, shape = RoundedCornerShape(22.dp)) {
        Column(Modifier.fillMaxWidth().padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            val bar = MaterialTheme.colorScheme.surfaceContainerHighest
            listOf(0.55f, 0.85f, 0.4f).forEach { f ->
                Surface(color = bar, shape = RoundedCornerShape(6.dp), modifier = Modifier.fillMaxWidth(f).height(12.dp)) {}
            }
        }
    }
}
