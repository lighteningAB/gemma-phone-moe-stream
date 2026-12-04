package dev.moeflash.demo.batch

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.FileProvider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.platform.LocalContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Overnight batch: a pile of notes, one job type, the shared engine working through it one note
 * at a time from a foreground service.
 *
 * adb: am start -n dev.moeflash.demo.batch/.MainActivity [--ez fake true] [--ez autorun true]
 *        [--es job tags|actions|triage] [--ez charging true]
 * `autorun` starts a new batch over the built-in sample pile at once (no taps, no permission dialog).
 */
class MainActivity : ComponentActivity() {
    /** an autorun request from the intent, consumed by the screen */
    private var autorun by mutableStateOf<JobType?>(null)
    /** a text file picked for import, until a batch starts from it */
    private var imported by mutableStateOf<Imported?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        BatchHub.init(this, intent?.getBooleanExtra("fake", false) == true)
        if (savedInstanceState == null) readIntent(intent)
        setContent {
            AppTheme {
                val state by BatchHub.state.collectAsState()
                val ctx = LocalContext.current
                val scope = rememberCoroutineScope()
                val notify = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { }
                val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
                    if (uri != null) scope.launch { imported = readImport(uri) }
                }
                LaunchedEffect(autorun) {
                    autorun?.let { job ->
                        BatchHub.startNew(ctx, job, SAMPLE_PILE.map { it.text }, "Sample pile", samples = true)
                        autorun = null
                    }
                }
                BatchScreen(
                    state = state,
                    engine = BatchHub.engine(),
                    imported = imported,
                    actions = ScreenActions(
                        start = { job, imp ->
                            if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                                notify.launch(Manifest.permission.POST_NOTIFICATIONS)
                            }
                            if (imp != null) BatchHub.startNew(ctx, job, imp.notes, imp.name, samples = false)
                            else BatchHub.startNew(ctx, job, SAMPLE_PILE.map { it.text }, "Sample pile", samples = true)
                        },
                        pickFile = { picker.launch(arrayOf("text/*")) },
                        dropImport = { imported = null },
                        resume = { BatchHub.resume(ctx) },
                        pause = { BatchHub.pause() },
                        cancel = { BatchHub.cancel() },
                        clear = { BatchHub.clear() },
                        onlyCharging = { BatchHub.setOnlyCharging(it) },
                        export = { scope.launch { share() } },
                    ),
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        readIntent(intent)
    }

    private fun readIntent(intent: Intent?) {
        intent ?: return
        if (intent.hasExtra("charging")) BatchHub.setOnlyCharging(intent.getBooleanExtra("charging", false))
        if (intent.getBooleanExtra("autorun", false)) autorun = JobType.of(intent.getStringExtra("job"))
    }

    private suspend fun readImport(uri: Uri): Imported = withContext(Dispatchers.IO) {
        val name = runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull() ?: "Imported file"
        val text = runCatching {
            contentResolver.openInputStream(uri)?.use { s -> String(s.readNBytes(512 * 1024)) }
        }.getOrNull()
        if (text == null) Imported(name, emptyList(), "Could not read that file")
        else splitNotes(text).let { Imported(name, it, if (it.isEmpty()) "No notes found: separate notes with a blank line" else null) }
    }

    private suspend fun share() {
        val file = BatchHub.exportFile(this) ?: return
        val uri = FileProvider.getUriForFile(this, "dev.moeflash.demo.batch.export", file)
        val send = Intent(Intent.ACTION_SEND).setType("application/json")
            .putExtra(Intent.EXTRA_STREAM, uri).putExtra(Intent.EXTRA_SUBJECT, file.name)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, "Export results"))
    }
}

/** A text file picked for import, split into notes. */
data class Imported(val name: String, val notes: List<String>, val problem: String?)

class ScreenActions(
    val start: (JobType, Imported?) -> Unit,
    val pickFile: () -> Unit,
    val dropImport: () -> Unit,
    val resume: () -> Unit,
    val pause: () -> Unit,
    val cancel: () -> Unit,
    val clear: () -> Unit,
    val onlyCharging: (Boolean) -> Unit,
    val export: () -> Unit,
)
