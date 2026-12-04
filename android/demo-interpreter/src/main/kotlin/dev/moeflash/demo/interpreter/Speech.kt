package dev.moeflash.demo.interpreter

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext

/**
 * Speech output through the system TextToSpeech. Uses whatever voices are installed; if a language
 * has no voice, [speak] says so instead of failing silently. Needs no permission.
 */
class Voice(context: Context) : TextToSpeech.OnInitListener {
    private val tts = TextToSpeech(context.applicationContext, this)
    var ready by mutableStateOf(false); private set
    private var failed = false

    override fun onInit(status: Int) {
        ready = status == TextToSpeech.SUCCESS
        failed = !ready
    }

    /** Speaks [text]; returns a message for the person if it cannot. */
    fun speak(text: String, lang: Lang): String? {
        if (failed) return "Text-to-speech isn't available on this phone."
        if (!ready) return "Text-to-speech is still starting. Try again in a second."
        return when (tts.setLanguage(lang.locale)) {
            TextToSpeech.LANG_MISSING_DATA, TextToSpeech.LANG_NOT_SUPPORTED ->
                "No ${lang.english} voice installed. Add one in Settings > Text-to-speech."
            else -> {
                tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "interp-${text.hashCode()}")
                null
            }
        }
    }

    fun stop() { if (ready) tts.stop() }

    fun shutdown() { tts.shutdown() }
}

/**
 * Speech input through the system recognizer (RecognizerIntent: the system shows its own UI and
 * asks for the microphone itself, so this app needs no permission). Prefers offline recognition.
 * Returns a function that starts dictation for a side in a language; [onUnavailable] gets a
 * message when the phone has no recognizer.
 */
@Composable
fun rememberDictation(
    onResult: (Side, String) -> Unit,
    onUnavailable: (String) -> Unit,
): (Side, Lang) -> Unit {
    val context = LocalContext.current
    val result by rememberUpdatedState(onResult)
    val unavailable by rememberUpdatedState(onUnavailable)
    val pending = remember { mutableStateOf(Side.A) }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val text = r.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()
        if (r.resultCode == Activity.RESULT_OK && !text.isNullOrBlank()) result(pending.value, text)
    }
    return remember(launcher) {
        { side: Side, lang: Lang ->
            val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, lang.tag)
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
                putExtra(RecognizerIntent.EXTRA_PROMPT, lang.native)
                putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            }
            if (intent.resolveActivity(context.packageManager) == null) {
                unavailable("Speech input isn't available on this phone. Type instead.")
            } else {
                pending.value = side
                try { launcher.launch(intent) } catch (e: ActivityNotFoundException) {
                    unavailable("Speech input isn't available on this phone. Type instead.")
                }
            }
        }
    }
}
