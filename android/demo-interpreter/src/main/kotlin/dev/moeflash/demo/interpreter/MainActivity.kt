package dev.moeflash.demo.interpreter

import android.content.Intent
import android.content.res.Configuration
import android.os.Bundle
import android.util.Base64
import android.util.Log
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.engineFor
import dev.moeflash.demokit.rememberEngineState
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

enum class Screen { TALK, FACE, PHRASES }

/** What the launching intent asked for. [id] changes on every intent so the screen reacts once. */
data class Launch(
    val id: Int,
    val autorun: Boolean,
    val screen: Screen?,
    val from: Lang?,
    val to: Lang?,
    val tone: Tone?,
    val situation: String?,
    val say: String?,
    val sayAs: Side,
)

/**
 * Offline interpreter.
 *
 * adb: am start -n dev.moeflash.demo.interpreter/.MainActivity
 *   --ez fake true              canned answers, no engine needed (plays the sample unless --ez autorun false)
 *   --ez autorun true           play the built-in scenario at once (pharmacy chat, or the phrase book with --es screen phrases)
 *   --es screen talk|face|phrases
 *   --es from en --es to ja     language codes: en es fr de it pt ja zh ko ar hi th
 *   --es tone casual|neutral|polite
 *   --es situation_b64 <base64> phrase-book situation
 *   --es say_b64 <base64> [--es side a|b]   translate one line at once
 * Finished translations, notes and phrase books are logged under the tag MoeDemo.
 */
class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private lateinit var voice: Voice
    private var launch by mutableStateOf<Launch?>(null)
    private var launches = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        engine = engineFor(this)
        voice = Voice(this)
        if (savedInstanceState == null) readIntent(intent, first = true)
        setContent { AppTheme { InterpreterApp(engine, voice, launch) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        readIntent(intent, first = false)
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        enableEdgeToEdge() // re-pick light/dark system bar icons after a theme switch
    }

    private fun readIntent(intent: Intent?, first: Boolean) {
        intent ?: return
        fun b64(key: String) = intent.getStringExtra(key)?.let {
            runCatching { String(Base64.decode(it, Base64.DEFAULT)).trim() }.getOrNull()
        }?.takeIf { it.isNotEmpty() }
        val autorun = if (intent.hasExtra("autorun")) intent.getBooleanExtra("autorun", false) else first && engine.isFake
        val screen = when (intent.getStringExtra("screen")?.lowercase()) {
            "talk", "list" -> Screen.TALK
            "face", "split" -> Screen.FACE
            "phrases", "phrasebook" -> Screen.PHRASES
            else -> null
        }
        launch = Launch(
            id = ++launches, autorun = autorun, screen = screen,
            from = Langs.byCode(intent.getStringExtra("from")), to = Langs.byCode(intent.getStringExtra("to")),
            tone = Tone.parse(intent.getStringExtra("tone")),
            situation = b64("situation_b64"), say = b64("say_b64"),
            sayAs = if (intent.getStringExtra("side")?.lowercase() == "b") Side.B else Side.A,
        )
    }

    override fun onDestroy() {
        voice.shutdown()
        engine.close()
        super.onDestroy()
    }
}

@Composable
fun InterpreterApp(engine: Engine, voice: Voice, launch: Launch?) {
    val scope = rememberCoroutineScope()
    val ip = remember(engine) { Interpreter(engine, scope) }
    val book = remember(engine) { PhraseBook(engine, scope) }
    val engineState by rememberEngineState(engine)
    var screen by remember { mutableStateOf(Screen.TALK) }
    var picking by remember { mutableStateOf<Side?>(null) }
    val snackbar = remember { SnackbarHostState() }
    var sample by remember { mutableStateOf<Job?>(null) }

    fun toast(msg: String) { scope.launch { snackbar.currentSnackbarData?.dismiss(); snackbar.showSnackbar(msg) } }
    val speak: (String, Lang) -> Unit = { text, lang -> voice.speak(text, lang)?.let(::toast) }
    val dictate = rememberDictation(
        onResult = { side, text ->
            if (screen == Screen.FACE) ip.say(side, text) else { ip.draftSide = side; ip.draft = text }
        },
        onUnavailable = ::toast,
    )
    fun playSample() {
        sample?.cancel()
        sample = scope.launch { runSample(ip, typing = screen == Screen.TALK) }
    }

    BackHandler(enabled = screen != Screen.TALK) { screen = Screen.TALK }

    LaunchedEffect(launch?.id) {
        val l = launch ?: return@LaunchedEffect
        l.from?.let { ip.setLang(Side.A, it) }
        l.to?.let { ip.setLang(Side.B, it) }
        l.tone?.let { ip.tone = it }
        l.screen?.let { screen = it }
        l.situation?.let { book.situation = it }
        l.say?.let { ip.say(l.sayAs, it) }
        if (l.autorun && l.say == null) {
            if (screen == Screen.PHRASES) scope.launch { runPhraseSample(ip, book) } else playSample()
        }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbar) },
        containerColor = MaterialTheme.colorScheme.background,
    ) { pad ->
        when (screen) {
            Screen.FACE -> FaceToFaceScreen(
                ip, engineState, onExit = { screen = Screen.TALK },
                onMic = { side -> dictate(side, ip.lang(side)) }, onSpeak = speak,
            )
            else -> Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).padding(pad).consumeWindowInsets(pad).imePadding()) {
                if (screen == Screen.TALK) {
                    TalkScreen(
                        ip, engineState, PaddingValues(0.dp),
                        onPickLang = { picking = it },
                        onFaceToFace = { screen = Screen.FACE },
                        onPhraseBook = { screen = Screen.PHRASES },
                        onSample = ::playSample,
                        onMic = { side -> dictate(side, ip.lang(side)) },
                        onSpeak = speak,
                    )
                } else {
                    PhraseBookScreen(
                        ip, book, engineState, PaddingValues(0.dp),
                        onBack = { screen = Screen.TALK },
                        onSpeak = speak,
                        onUse = { p ->
                            val (mine, theirs) = book.forPair ?: (ip.langA to ip.langB)
                            ip.addKnown(p, mine, theirs)
                            screen = Screen.TALK
                        },
                    )
                }
            }
        }
    }

    picking?.let { side ->
        LanguageSheet(side, ip.lang(side), onPick = { ip.setLang(side, it); picking = null }, onDismiss = { picking = null })
    }
}

private fun isWide(c: Char) = Character.UnicodeScript.of(c.code).let {
    it == Character.UnicodeScript.HAN || it == Character.UnicodeScript.HIRAGANA || it == Character.UnicodeScript.KATAKANA
}

/** Types [text] into the list-mode composer so the sample reads like a person using the app. */
private suspend fun typeInto(ip: Interpreter, side: Side, text: String) {
    ip.draftSide = side
    ip.draft = ""
    for (i in text.indices) {
        ip.draft = text.substring(0, i + 1)
        delay(if (isWide(text[i])) 55 else 24)
    }
    delay(350)
    ip.draft = ""
}

/**
 * The built-in scenario: English-speaking traveller, Japanese pharmacist, polite tone. Four turns,
 * then the "what they mean" note on the pharmacist's last, indirect answer.
 */
suspend fun runSample(ip: Interpreter, typing: Boolean) {
    ip.clear()
    ip.langA = Langs.EN; ip.langB = Langs.JA; ip.tone = Tone.POLITE
    delay(500)
    for (line in Samples.conversation) {
        if (typing) typeInto(ip, line.side, line.text) else delay(400)
        val u = ip.say(line.side, line.text) ?: continue
        ip.awaitTranslation(u)
        if (u.translation.phase == Phase.ERROR || u.translation.phase == Phase.CANCELLED) return
        delay(800)
    }
    val u = ip.messages.lastOrNull { it.text == Samples.noteLine } ?: return
    ip.explain(u)
    ip.awaitNote(u)
    Log.i("MoeDemo", "[interpreter] sample conversation finished")
}

/** Phrase-book scenario: allergy at a restaurant, English -> Japanese. */
suspend fun runPhraseSample(ip: Interpreter, book: PhraseBook) {
    if (ip.langA == ip.langB) return
    if (book.situation.isBlank()) {
        val text = Samples.situations.first().text
        for (i in text.indices) { book.situation = text.substring(0, i + 1); delay(18) }
        delay(300)
    }
    book.generate(ip.langA, ip.langB, ip.tone)
}

