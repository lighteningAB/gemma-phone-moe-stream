package dev.moeflash.demo.share

import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.EXTRA_FAKE
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.rememberEngineState

/**
 * Launcher: what Margin is, how to reach it from other apps, a sample to try and a paste box.
 *
 * adb: am start -n dev.moeflash.demo.share/.MainActivity [--ez fake true] [--ez autorun true]
 * With fake or autorun the sheet opens at once over this screen with the sample email and runs
 * Summarise (fake mode also simulates another app holding the engine first, to show the queue).
 * The sheet passes on `--es action/tone/lang` too.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private var fake = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        fake = intent.getBooleanExtra(EXTRA_FAKE, false)
        engine = engineFor(this)
        setContent { MarginTheme { Home(engine, onOpen = { openSheet(it, autorun = false) }) } }
        if (savedInstanceState == null && (fake || intent.getBooleanExtra(EXTRA_AUTORUN, false))) {
            openSheet(null, autorun = true, from = intent)
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (intent.getBooleanExtra(EXTRA_AUTORUN, false)) openSheet(null, autorun = true, from = intent)
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }

    private fun openSheet(text: String?, autorun: Boolean, from: Intent? = null) {
        val i = Intent(this, ShareActivity::class.java)
            .putExtra(EXTRA_FAKE, fake)
            .putExtra("text", text ?: Samples.EMAIL)
            .putExtra(EXTRA_AUTORUN, autorun)
        from?.let { src -> listOf("action", "tone", "lang").forEach { k -> src.getStringExtra(k)?.let { i.putExtra(k, it) } } }
        startActivity(i)
    }
}

@Composable
private fun Home(engine: Engine, onOpen: (String?) -> Unit) {
    val state by rememberEngineState(engine)
    var own by remember { mutableStateOf("") }
    val cs = MaterialTheme.colorScheme
    Surface(color = cs.background, modifier = Modifier.fillMaxSize()) {
        Box(Modifier.fillMaxSize().safeDrawingPadding().imePadding(), contentAlignment = Alignment.TopCenter) {
            Column(
                Modifier.widthIn(max = 560.dp).fillMaxWidth().verticalScroll(rememberScrollState())
                    .padding(horizontal = 24.dp, vertical = 16.dp),
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Spacer(Modifier.weight(1f))
                    EngineStatusChip(state, containerColor = cs.surfaceContainerHigh)
                }
                Spacer(Modifier.height(28.dp))
                Wordmark(big = true)
                Spacer(Modifier.height(10.dp))
                Text(
                    "An editor in every app's share menu. Summarise, rewrite, reply, translate or explain any text, " +
                        "with a 26-billion-parameter model running on this phone.",
                    style = MaterialTheme.typography.bodyLarge, color = cs.onSurfaceVariant,
                )

                Spacer(Modifier.height(32.dp))
                Text("Two ways in", style = MaterialTheme.typography.titleMedium, color = cs.onSurface)
                Spacer(Modifier.height(12.dp))
                Step("1", "Select text anywhere", "Long-press a word, drag the handles, then pick Margin from the menu (it may sit under ⋮). In a text box, Replace puts the result back.")
                Step("2", "Or tap Share", "In Mail, Chrome, Notes or Messages, share text and choose Margin. The sheet opens over the app; Copy or Share the result onward.")

                Spacer(Modifier.height(28.dp))
                Text("Try it on a sample", style = MaterialTheme.typography.titleMedium, color = cs.onSurface)
                Spacer(Modifier.height(12.dp))
                SampleCard(onOpen = { onOpen(null) })

                Spacer(Modifier.height(28.dp))
                Text("Or paste your own", style = MaterialTheme.typography.titleMedium, color = cs.onSurface)
                Spacer(Modifier.height(10.dp))
                OutlinedTextField(
                    value = own, onValueChange = { own = it },
                    modifier = Modifier.fillMaxWidth(),
                    minLines = 3, maxLines = 8,
                    textStyle = QuoteStyle.copy(fontStyle = null, color = cs.onSurface),
                    placeholder = { Text("A message, a paragraph, a clause you want explained", style = QuoteStyle) },
                    keyboardOptions = KeyboardOptions(capitalization = KeyboardCapitalization.Sentences),
                    shape = RoundedCornerShape(16.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        unfocusedBorderColor = cs.outlineVariant, focusedBorderColor = cs.primary,
                        unfocusedContainerColor = cs.surfaceContainerLow, focusedContainerColor = cs.surfaceContainerLow,
                    ),
                )
                Spacer(Modifier.height(10.dp))
                Row {
                    Spacer(Modifier.weight(1f))
                    FilledTonalButton(onClick = { onOpen(own.trim()) }, enabled = own.isNotBlank()) { Text("Open in Margin") }
                }

                Spacer(Modifier.height(32.dp))
                HorizontalDivider(color = cs.outlineVariant)
                Spacer(Modifier.height(14.dp))
                Row(verticalAlignment = Alignment.Top) {
                    Icon(MarginIcons.Lock, contentDescription = null, Modifier.padding(top = 2.dp).size(16.dp), tint = cs.onSurfaceVariant)
                    Spacer(Modifier.width(10.dp))
                    Text(
                        "Nothing leaves the phone: Margin has no internet permission. The engine runs one request at a time " +
                            "for every app on the phone, so if another app is using it, Margin shows its place in the queue.",
                        style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant,
                    )
                }
                Spacer(Modifier.height(16.dp))
            }
        }
    }
}

@Composable
private fun Step(n: String, title: String, body: String) {
    val cs = MaterialTheme.colorScheme
    Row(Modifier.fillMaxWidth().padding(bottom = 14.dp), verticalAlignment = Alignment.Top) {
        Box(Modifier.size(28.dp), contentAlignment = Alignment.Center) {
            Surface(shape = CircleShape, color = cs.primaryContainer, modifier = Modifier.size(28.dp)) {
                Box(contentAlignment = Alignment.Center) {
                    Text(n, style = MaterialTheme.typography.labelLarge, color = cs.onPrimaryContainer)
                }
            }
        }
        Spacer(Modifier.width(14.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall, color = cs.onSurface)
            Spacer(Modifier.height(2.dp))
            Text(body, style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
        }
    }
}

@Composable
private fun SampleCard(onOpen: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    Surface(color = cs.surfaceContainer, shape = RoundedCornerShape(20.dp)) {
        Column(Modifier.fillMaxWidth().padding(18.dp)) {
            Text("Office move: what you need to do", style = MaterialTheme.typography.titleSmall, color = cs.onSurface)
            Text("Email from Facilities · about 150 tokens", style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
            Spacer(Modifier.height(10.dp))
            Text(
                Samples.EMAIL, style = QuoteStyle, color = cs.onSurface.copy(alpha = 0.86f),
                maxLines = 5, overflow = TextOverflow.Ellipsis,
            )
            Spacer(Modifier.height(14.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Opens the sheet as if shared from Mail",
                    style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant, modifier = Modifier.weight(1f),
                )
                Button(onClick = onOpen) { Text("Open in Margin") }
            }
        }
    }
}
