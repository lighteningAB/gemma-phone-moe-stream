package dev.moeflash.demo.share

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.util.Base64
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EXTRA_FAKE
import dev.moeflash.demokit.engineFor

/** Text handed to the sheet, wherever it came from. */
data class Incoming(
    val raw: String,
    /** "From Chrome", or null when the caller is unknown */
    val source: String?,
    /** ACTION_PROCESS_TEXT from an editable field: the result can replace the selection */
    val editable: Boolean,
    /** the built-in sample (fake mode has realistic canned answers for it) */
    val isSample: Boolean,
)

/** What to run without a tap: `--ez autorun true [--es action translate --es tone formal --es lang japanese]`. */
data class AutoRun(val action: Action, val tone: Tone?, val lang: Lang?)

const val EXTRA_AUTORUN = "autorun"
const val EXTRA_TEXT_B64 = "text_b64"

/**
 * The bottom sheet that opens over the calling app, from the share sheet (ACTION_SEND text/plain)
 * or the text-selection menu (ACTION_PROCESS_TEXT). Transparent window; Compose draws the scrim.
 *
 * adb: am start -n dev.moeflash.demo.share/.ShareActivity [--ez fake true] [--ez autorun true]
 *        [--es text_b64 <base64>] [--es action summarise|rewrite|reply|translate|explain]
 *        [--es tone clearer|shorter|friendlier|formal] [--es lang spanish|french|german|japanese|chinese|english]
 */
class ShareActivity : ComponentActivity() {
    private lateinit var engine: Engine

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // the sheet animates itself; no window slide on top of it
        overrideActivityTransition(OVERRIDE_TRANSITION_OPEN, 0, 0)
        overrideActivityTransition(OVERRIDE_TRANSITION_CLOSE, 0, 0)
        engine = engineFor(this)
        val incoming = readIncoming(intent)
        val auto = readAutoRun(intent, incoming)
        setContent {
            MarginTheme {
                ShareSheet(
                    engine = engine,
                    incoming = incoming,
                    autoRun = if (savedInstanceState == null) auto else null,
                    simulateOtherApp = engine.isFake && auto != null && savedInstanceState == null,
                    onClose = { finish() },
                    onCopy = { copy(it) },
                    onShare = { shareOnward(it) },
                    onReplace = if (incoming.editable) { text -> replace(text) } else null,
                )
            }
        }
    }

    override fun onDestroy() { engine.close(); super.onDestroy() }

    private fun readIncoming(i: Intent): Incoming {
        val source = callerLabel()
        when (i.action) {
            Intent.ACTION_PROCESS_TEXT -> {
                val t = i.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()
                if (!t.isNullOrBlank()) {
                    val readonly = i.getBooleanExtra(Intent.EXTRA_PROCESS_TEXT_READONLY, false)
                    return Incoming(t, source, editable = !readonly, isSample = false)
                }
            }
            Intent.ACTION_SEND -> {
                val t = i.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()
                val subject = i.getStringExtra(Intent.EXTRA_SUBJECT)
                if (!t.isNullOrBlank()) {
                    val body = if (!subject.isNullOrBlank() && !t.contains(subject)) "$subject\n\n$t" else t
                    return Incoming(body, source, editable = false, isSample = false)
                }
            }
        }
        // from the launcher or adb
        val own = i.getStringExtra("text")
            ?: i.getStringExtra(EXTRA_TEXT_B64)?.let { runCatching { String(Base64.decode(it, Base64.DEFAULT)) }.getOrNull() }
        if (!own.isNullOrBlank() && own.trim() != Samples.EMAIL) return Incoming(own, null, editable = false, isSample = false)
        return Incoming(Samples.EMAIL, Samples.SOURCE, editable = false, isSample = true)
    }

    /** autorun when asked, and always in fake mode with the sample so a screenshot shows a full run */
    private fun readAutoRun(i: Intent, incoming: Incoming): AutoRun? {
        val asked = i.getBooleanExtra(EXTRA_AUTORUN, false)
        val fakeSample = i.getBooleanExtra(EXTRA_FAKE, false) && incoming.isSample && i.action != Intent.ACTION_SEND
        if (!asked && !fakeSample) return null
        return AutoRun(
            Action.from(i.getStringExtra("action")) ?: Action.SUMMARISE,
            Tone.from(i.getStringExtra("tone")),
            Lang.from(i.getStringExtra("lang")),
        )
    }

    /** "From Chrome" when the caller can be named; package visibility may hide it, then null. */
    private fun callerLabel(): String? {
        val pkg = referrer?.takeIf { it.scheme == "android-app" }?.host ?: callingPackage ?: return null
        if (pkg == packageName) return null
        return runCatching {
            "From " + packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg, 0)).toString()
        }.getOrNull()
    }

    private fun copy(text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Margin", text))
    }

    private fun shareOnward(text: String) {
        val send = Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, text)
        val chooser = Intent.createChooser(send, null)
            .putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(ComponentName(this, ShareActivity::class.java)))
        startActivity(chooser)
    }

    private fun replace(text: String) {
        Log.i("MoeDemo", "[share] replaced selection, ${text.length} chars")
        setResult(Activity.RESULT_OK, Intent().putExtra(Intent.EXTRA_PROCESS_TEXT, text))
        finish()
    }
}
