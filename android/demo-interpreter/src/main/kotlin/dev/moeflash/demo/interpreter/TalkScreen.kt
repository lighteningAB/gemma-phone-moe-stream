package dev.moeflash.demo.interpreter

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.isImeVisible
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.intl.LocaleList
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.statsLabel

/** The default screen: a conversation list, one composer, the speaker chosen with a toggle. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TalkScreen(
    ip: Interpreter,
    engineState: EngineState,
    contentPadding: PaddingValues,
    onPickLang: (Side) -> Unit,
    onFaceToFace: () -> Unit,
    onPhraseBook: () -> Unit,
    onSample: () -> Unit,
    onMic: (Side) -> Unit,
    onSpeak: (String, Lang) -> Unit,
) {
    val listState = rememberLazyListState()
    val last = ip.messages.lastOrNull()
    // follow the conversation as it grows and as the newest bubble streams
    LaunchedEffect(ip.messages.size, last?.shown?.length, last?.note?.text?.length) {
        if (ip.messages.isNotEmpty()) listState.animateScrollToItem(ip.messages.size - 1)
    }
    Column(Modifier.fillMaxSize().padding(contentPadding)) {
        Header(ip, engineState, onFaceToFace, onPhraseBook)
        // with the keyboard up, the messages need the room more than the language ticket does
        AnimatedVisibility(!WindowInsets.isImeVisible) {
            Column(Modifier.padding(horizontal = 16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                LanguageTicket(ip, onPickLang)
                ToneSelector(ip.tone, { ip.tone = it })
            }
        }
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (ip.messages.isEmpty()) {
                EmptyConversation(onSample, onFaceToFace, Modifier.align(Alignment.Center))
            } else {
                LazyColumn(
                    state = listState,
                    contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 14.dp, bottom = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    items(ip.messages, key = { it.id }) { u ->
                        UtteranceCard(u, ip, onSpeak)
                    }
                }
            }
        }
        ActivityLine(ip)
        Composer(ip, onMic)
    }
}

@Composable
private fun Header(ip: Interpreter, state: EngineState, onFaceToFace: () -> Unit, onPhraseBook: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().padding(start = 20.dp, end = 8.dp, top = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("Interpreter", Modifier.weight(1f), style = MaterialTheme.typography.headlineSmall)
        if (ip.messages.isNotEmpty()) {
            IconButton(onClick = ip::clear) { Icon(Glyphs.Trash, "Clear conversation") }
        }
        IconButton(onClick = onPhraseBook) { Icon(Glyphs.Book, "Phrase book") }
        IconButton(onClick = onFaceToFace) { Icon(Glyphs.FaceToFace, "Face-to-face mode") }
    }
    EngineLine(state, Modifier.padding(start = 20.dp, end = 16.dp, bottom = 12.dp))
}

@Composable
private fun EmptyConversation(onSample: () -> Unit, onFaceToFace: () -> Unit, modifier: Modifier) {
    Column(modifier.padding(horizontal = 28.dp).widthIn(max = 420.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Two people, one phone.", style = MaterialTheme.typography.headlineMedium)
        Text(
            "Type or speak a sentence and the translation appears in large type for the person across from you. " +
                "Tone sets how formal it sounds, and any reply can explain what was really meant. " +
                "A 26-billion-parameter model does the work on this phone; nothing is sent anywhere.",
            style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(4.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(onClick = onSample, contentPadding = ButtonDefaults.ButtonWithIconContentPadding) {
                Icon(Glyphs.Play, null, Modifier.size(18.dp)); Spacer(Modifier.size(8.dp)); Text("Play the pharmacy sample")
            }
        }
        OutlinedButton(onClick = onFaceToFace, contentPadding = ButtonDefaults.ButtonWithIconContentPadding) {
            Icon(Glyphs.FaceToFace, null, Modifier.size(18.dp)); Spacer(Modifier.size(8.dp)); Text("Face-to-face mode")
        }
    }
}

/** One utterance: who spoke and what (small), the translation (large), and its actions. */
@Composable
fun UtteranceCard(u: Utterance, ip: Interpreter, onSpeak: (String, Lang) -> Unit) {
    val sc = LocalInterpColors.current.of(u.side)
    val mine = u.side == Side.A
    val shape = if (mine) RoundedCornerShape(24.dp, 24.dp, 6.dp, 24.dp) else RoundedCornerShape(24.dp, 24.dp, 24.dp, 6.dp)
    Column(Modifier.fillMaxWidth(), horizontalAlignment = if (mine) Alignment.End else Alignment.Start) {
        Surface(color = sc.container, contentColor = sc.onContainer, shape = shape, modifier = Modifier.widthIn(max = 360.dp)) {
            Column(Modifier.padding(start = 16.dp, end = 8.dp, top = 12.dp, bottom = 4.dp).animateContentSize()) {
                Row(Modifier.padding(end = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    CodeTag(u.from, sc.accent, Modifier.padding(top = 2.dp))
                    Text(u.text, style = MaterialTheme.typography.bodyMedium, color = sc.onContainer.copy(alpha = 0.78f))
                }
                Spacer(Modifier.height(8.dp))
                val shown = u.shown
                if (shown.isNotEmpty()) {
                    Row(Modifier.padding(end = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        CodeTag(u.to, sc.accent, Modifier.padding(top = 8.dp))
                        StreamingText(shown, streaming = u.translation.running, style = MaterialTheme.typography.headlineSmall,
                            cursorColor = sc.accent)
                    }
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val status = when {
                        u.done && u.translation.stats == null -> "From the phrase book"
                        else -> liveLabel(u.translation, u.waiting)
                    }
                    val toneTag = if (u.tone != Tone.NEUTRAL && u.translation.phase == Phase.DONE) " · ${u.tone.label.lowercase()}" else ""
                    Text(
                        status + toneTag, Modifier.weight(1f).padding(vertical = 12.dp), style = MaterialTheme.typography.labelSmall,
                        color = if (u.translation.phase == Phase.ERROR) MaterialTheme.colorScheme.error else sc.onContainer.copy(alpha = 0.7f),
                    )
                    when {
                        u.done -> {
                            if (u.note.phase == Phase.IDLE || u.note.phase == Phase.ERROR || u.note.phase == Phase.CANCELLED) {
                                TextButton(onClick = { ip.explain(u) }, colors = ButtonDefaults.textButtonColors(contentColor = sc.accent)) {
                                    Icon(Glyphs.Bulb, null, Modifier.size(18.dp)); Spacer(Modifier.size(4.dp)); Text("Meaning")
                                }
                            }
                            IconButton(onClick = { onSpeak(u.shown, u.to) }) { Icon(Glyphs.Speak, "Read the translation aloud", tint = sc.accent) }
                        }
                        u.waiting || u.translation.running ->
                            IconButton(onClick = { ip.cancel(u) }) { Icon(Glyphs.Stop, "Stop", tint = sc.accent) }
                        else -> IconButton(onClick = { ip.retry(u) }) { Icon(Glyphs.Retry, "Retry", tint = sc.accent) }
                    }
                }
            }
        }
        if (u.note.phase != Phase.IDLE) {
            NoteCard(u.note, Modifier.padding(top = 6.dp).widthIn(max = 360.dp))
        }
    }
}

/** What the engine is doing for this screen right now, else the last job's numbers. */
@Composable
private fun ActivityLine(ip: Interpreter) {
    val active = ip.messages.firstOrNull { it.translation.running }?.translation
        ?: ip.messages.firstOrNull { it.note.running }?.note
    val waitingCount = ip.messages.count { it.waiting }
    val text = when {
        active != null -> liveLabel(active) + if (waitingCount > 0) " · $waitingCount more waiting" else ""
        ip.lastStats != null -> "Last answer · " + statsLabel(ip.lastStats!!)
        else -> ""
    }
    if (text.isNotEmpty()) {
        Text(
            text, Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 4.dp),
            style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1,
        )
    }
}

@Composable
private fun Composer(ip: Interpreter, onMic: (Side) -> Unit) {
    val ic = LocalInterpColors.current
    val side = ip.draftSide
    val sc = ic.of(side)
    val lang = ip.lang(side)
    fun send() { if (ip.say(side, ip.draft) != null) ip.draft = "" }
    Surface(color = MaterialTheme.colorScheme.surfaceContainer, shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)) {
        Column(Modifier.fillMaxWidth().padding(start = 16.dp, end = 12.dp, top = 12.dp, bottom = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(end = 4.dp)) {
                Side.entries.forEachIndexed { i, s ->
                    val c = ic.of(s)
                    SegmentedButton(
                        selected = s == side, onClick = { ip.draftSide = s },
                        shape = SegmentedButtonDefaults.itemShape(i, 2), icon = {},
                        colors = SegmentedButtonDefaults.colors(
                            activeContainerColor = c.accent, activeContentColor = c.onAccent,
                            inactiveContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                            inactiveContentColor = c.accent,
                            activeBorderColor = c.accent, inactiveBorderColor = MaterialTheme.colorScheme.outlineVariant,
                        ),
                    ) {
                        Text((if (s == Side.A) "You · " else "They · ") + ip.lang(s).native, maxLines = 1)
                    }
                }
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                OutlinedTextField(
                    value = ip.draft, onValueChange = { ip.draft = it.take(Interpreter.MAX_CHARS) },
                    modifier = Modifier.weight(1f),
                    placeholder = { Text(lang.placeholder) },
                    maxLines = 4, shape = RoundedCornerShape(20.dp),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send, hintLocales = LocaleList(lang.tag)),
                    keyboardActions = KeyboardActions(onSend = { send() }),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = sc.accent, cursorColor = sc.accent,
                        unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                        focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                    ),
                )
                IconButton(onClick = { onMic(side) }, Modifier.size(48.dp)) { Icon(Glyphs.Mic, "Speak ${lang.english}", tint = sc.accent) }
                FilledIconButton(
                    onClick = ::send, enabled = ip.draft.isNotBlank(), modifier = Modifier.size(48.dp),
                    colors = IconButtonDefaults.filledIconButtonColors(containerColor = sc.accent, contentColor = sc.onAccent),
                ) { Icon(Glyphs.Send, "Translate") }
            }
        }
    }
}
