package dev.moeflash.demo.interpreter

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ButtonDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.intl.LocaleList
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.StreamingText

/**
 * Split screen for two people facing each other across the phone. The top half belongs to the
 * person across (side B) and is turned 180 degrees so it reads the right way up for them. Each half
 * shows the other person's words already translated, in large type, and has its own mic and field.
 */
@Composable
fun FaceToFaceScreen(
    ip: Interpreter,
    engineState: EngineState,
    onExit: () -> Unit,
    onMic: (Side) -> Unit,
    onSpeak: (String, Lang) -> Unit,
) {
    val ic = LocalInterpColors.current
    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
        Box(Modifier.weight(1f).fillMaxWidth().background(ic.b.container.copy(alpha = 0.35f)).statusBarsPadding()) {
            Half(ip, Side.B, onMic, onSpeak, Modifier.fillMaxSize().rotate(180f))
        }
        CenterStrip(ip, engineState, onExit)
        Box(Modifier.weight(1f).fillMaxWidth().background(ic.a.container.copy(alpha = 0.35f)).navigationBarsPadding().imePadding()) {
            Half(ip, Side.A, onMic, onSpeak, Modifier.fillMaxSize())
        }
    }
}

@Composable
private fun CenterStrip(ip: Interpreter, state: EngineState, onExit: () -> Unit) {
    val ic = LocalInterpColors.current
    val edge = MaterialTheme.colorScheme.outline
    Box(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLowest)) {
        Perforation(Modifier.fillMaxWidth().height(2.dp).align(Alignment.TopCenter), false, edge)
        Row(
            Modifier.fillMaxWidth().padding(start = 16.dp, end = 4.dp, top = 6.dp, bottom = 6.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            CodeTag(ip.langA, ic.a.accent, size = 18)
            Icon(Glyphs.Swap, null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            CodeTag(ip.langB, ic.b.accent, size = 18)
            Spacer(Modifier.size(4.dp))
            EngineLine(state, Modifier.weight(1f))
            IconButton(onClick = onExit) { Icon(Glyphs.Close, "Leave face-to-face mode") }
        }
        Perforation(Modifier.fillMaxWidth().height(2.dp).align(Alignment.BottomCenter), false, edge)
    }
}

@Composable
private fun Half(ip: Interpreter, owner: Side, onMic: (Side) -> Unit, onSpeak: (String, Lang) -> Unit, modifier: Modifier) {
    val ic = LocalInterpColors.current
    val mine = ic.of(owner)
    val lang = ip.lang(owner)
    val listState = rememberLazyListState()
    val newestFirst = ip.messages.asReversed()
    val last = ip.messages.lastOrNull()
    LaunchedEffect(ip.messages.size, last?.shown?.length, last?.note?.text?.length) {
        if (ip.messages.isNotEmpty()) listState.animateScrollToItem(0)
    }
    var draft by remember { mutableStateOf("") }
    fun send() { if (ip.say(owner, draft) != null) draft = "" }

    Column(modifier) {
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (ip.messages.isEmpty()) {
                Column(Modifier.align(Alignment.Center).padding(horizontal = 32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(lang.badge, style = CodeStyle.copy(fontSize = MaterialTheme.typography.displayMedium.fontSize), color = mine.accent)
                    Text(lang.hint, style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            } else {
                LazyColumn(
                    state = listState, reverseLayout = true,
                    contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    items(newestFirst, key = { it.id }) { u ->
                        if (u.side == owner) OwnLine(u, ip) else TheirLine(u, ip, onSpeak)
                    }
                }
            }
        }
        Row(
            Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 10.dp, top = 4.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            FilledIconButton(
                onClick = { onMic(owner) }, modifier = Modifier.size(56.dp),
                colors = IconButtonDefaults.filledIconButtonColors(containerColor = mine.accent, contentColor = mine.onAccent),
            ) { Icon(Glyphs.Mic, "Speak ${lang.english}", Modifier.size(26.dp)) }
            OutlinedTextField(
                value = draft, onValueChange = { draft = it.take(Interpreter.MAX_CHARS) }, modifier = Modifier.weight(1f),
                placeholder = { Text(lang.placeholder, maxLines = 1) }, singleLine = true, shape = RoundedCornerShape(28.dp),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send, hintLocales = LocaleList(lang.tag)),
                keyboardActions = KeyboardActions(onSend = { send() }),
                trailingIcon = {
                    if (draft.isNotBlank()) IconButton(onClick = ::send) { Icon(Glyphs.Send, "Translate", tint = mine.accent) }
                },
                colors = OutlinedTextFieldDefaults.colors(
                    focusedBorderColor = mine.accent, cursorColor = mine.accent,
                    unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                    focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                ),
            )
        }
    }
}

/** The other person's words, translated into this half's language: the big text. */
@Composable
private fun TheirLine(u: Utterance, ip: Interpreter, onSpeak: (String, Lang) -> Unit) {
    val theirs = LocalInterpColors.current.of(u.side)
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.Start) {
        Surface(color = theirs.container, contentColor = theirs.onContainer, shape = RoundedCornerShape(24.dp, 24.dp, 24.dp, 6.dp),
            modifier = Modifier.widthIn(max = 380.dp)) {
            Column(Modifier.padding(start = 18.dp, end = 6.dp, top = 14.dp, bottom = 2.dp)) {
                val shown = u.shown
                if (shown.isNotEmpty()) {
                    StreamingText(shown, streaming = u.translation.running, style = MaterialTheme.typography.headlineMedium,
                        cursorColor = theirs.accent, modifier = Modifier.padding(end = 12.dp))
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    val status = if (shown.isEmpty() || !u.done) liveLabel(u.translation, u.waiting) else ""
                    Text(status, Modifier.weight(1f).padding(vertical = 10.dp), style = MaterialTheme.typography.labelSmall,
                        color = if (u.translation.phase == Phase.ERROR) MaterialTheme.colorScheme.error else theirs.onContainer.copy(alpha = 0.7f))
                    if (u.done) {
                        if (u.note.phase == Phase.IDLE || u.note.phase == Phase.ERROR) {
                            TextButton(onClick = { ip.explain(u) }, colors = ButtonDefaults.textButtonColors(contentColor = theirs.accent)) {
                                Icon(Glyphs.Bulb, "What they probably mean", Modifier.size(20.dp))
                            }
                        }
                        IconButton(onClick = { onSpeak(u.shown, u.to) }) { Icon(Glyphs.Speak, "Read aloud", tint = theirs.accent) }
                    }
                }
            }
        }
        if (u.note.phase != Phase.IDLE) NoteCard(u.note, Modifier.padding(top = 6.dp).widthIn(max = 380.dp), large = true)
    }
}

/** What this half's owner said, small and to the side, with the state of its translation. */
@Composable
private fun OwnLine(u: Utterance, ip: Interpreter) {
    val mine = LocalInterpColors.current.of(u.side)
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.End) {
        Surface(color = MaterialTheme.colorScheme.surfaceContainerLowest, contentColor = MaterialTheme.colorScheme.onSurface,
            shape = RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp), modifier = Modifier.widthIn(max = 300.dp)) {
            Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp), horizontalAlignment = Alignment.End) {
                Text(u.text, style = MaterialTheme.typography.bodyLarge)
                val status = when {
                    u.done -> "Shown to them"
                    else -> liveLabel(u.translation, u.waiting)
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(status, style = MaterialTheme.typography.labelSmall,
                        color = if (u.translation.phase == Phase.ERROR) MaterialTheme.colorScheme.error else mine.accent)
                    if (u.translation.phase == Phase.ERROR || u.translation.phase == Phase.CANCELLED) {
                        IconButton(onClick = { ip.retry(u) }, Modifier.size(36.dp)) { Icon(Glyphs.Retry, "Retry", Modifier.size(18.dp), tint = mine.accent) }
                    }
                }
            }
        }
    }
}
