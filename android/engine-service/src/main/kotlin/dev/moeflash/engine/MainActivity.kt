package dev.moeflash.engine

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.util.Log
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.moeflash.client.GenEvent
import dev.moeflash.client.MoeFlashClient
import dev.moeflash.client.chatRequest
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlin.concurrent.thread

/** Status, settings, load/unload and a local test prompt. The prompt goes through the AIDL client like any other app's. */
class MainActivity : Activity() {
    private val scope = CoroutineScope(Dispatchers.Main + SupervisorJob())
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var client: MoeFlashClient
    private lateinit var status: TextView
    private lateinit var output: TextView
    private var running: Job? = null
    private val tick = object : Runnable {
        override fun run() { showStatus(); ui.postDelayed(this, 1000) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        client = MoeFlashClient(this)
        val s = EngineHost.settings
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(32, 32, 32, 32) }
        status = TextView(this).apply { textSize = 13f; setTextIsSelectable(true) }
        root.addView(status)

        fun field(label: String, value: String, number: Boolean = true): EditText {
            val row = LinearLayout(this)
            row.addView(TextView(this).apply { text = label }, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            val e = EditText(this).apply {
                setText(value); textSize = 14f
                inputType = if (number) InputType.TYPE_CLASS_NUMBER else InputType.TYPE_CLASS_TEXT
            }
            row.addView(e, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            root.addView(row)
            return e
        }
        // memory profile: Auto (by RAM) / 16 / 12 / 8 GB presets / Custom; the pool and k fields show the values in
        // effect, and editing either one switches to Custom at Save
        fun profileLabel(): String {
            val pr = s.preset
            val name = when (s.profile) { Settings.AUTO -> "Auto, ${pr?.label}"; Settings.CUSTOM -> "Custom"; else -> pr?.label ?: s.profile }
            return "Memory profile: $name"
        }
        val profileButton = Button(this).apply { text = profileLabel() }
        root.addView(profileButton)
        val pool = field("Pool MiB (256-4096)", s.poolMib.toString())
        val k = field("Experts per token (1-8)", s.expertsPerToken.toString())
        profileButton.setOnClickListener {
            val order = listOf(Settings.AUTO) + Settings.PROFILES.map { it.id } + Settings.CUSTOM
            s.profile = order[(order.indexOf(s.profile) + 1) % order.size]
            profileButton.text = profileLabel()
            pool.setText(s.poolMib.toString())
            k.setText(s.expertsPerToken.toString())
            output.text = "${profileLabel()}. Applies at the next model load (Unload, then Load)."
        }
        val threads = field("Threads", s.threads.toString())
        val idle = field("Idle unload, minutes (0 = off)", s.idleUnloadMinutes.toString())
        val path = field("Model path (empty = auto)", s.modelPath, number = false)
        val stage = field("GPU expert file (empty = next to the model)", s.stagePath, number = false)

        fun button(label: String, onClick: () -> Unit) = Button(this).apply { text = label; setOnClickListener { onClick() } }
        val buttons = LinearLayout(this)
        buttons.addView(button("Save") {
            // only an edited value is written: writing one switches the profile to Custom
            pool.text.toString().toIntOrNull()?.let { if (it != s.poolMib) s.poolMib = it }
            k.text.toString().toIntOrNull()?.let { if (it != s.expertsPerToken) s.expertsPerToken = it }
            profileButton.text = profileLabel()
            pool.setText(s.poolMib.toString())
            k.setText(s.expertsPerToken.toString())
            s.threads = threads.text.toString().toIntOrNull() ?: 6
            s.idleUnloadMinutes = idle.text.toString().toIntOrNull() ?: 0
            s.modelPath = path.text.toString()
            s.stagePath = stage.text.toString()
            EngineHost.settingsChanged()
            output.text = "Saved. Settings apply at the next model load."
        })
        buttons.addView(button("Load") { EngineHost.requestLoad() })
        buttons.addView(button("Unload") { EngineHost.requestUnload() })
        root.addView(buttons)
        // GPU prompt reading: Auto (default) / Off; applies at the next model load, like the other settings
        fun gpuLabel() = "GPU prompt reading: ${if (s.gpuPrompt) "Auto" else "Off"}"
        root.addView(Button(this).apply {
            text = gpuLabel()
            setOnClickListener {
                s.gpuPrompt = !s.gpuPrompt
                text = gpuLabel()
                output.text = "${gpuLabel()}. Applies at the next model load (Unload, then Load)."
            }
        })
        // Neural chip for dense models: Auto (default) / CPU / NPU; the NPU only after its first-load check passed
        fun chipLabel() = "Neural chip: ${s.neuralChip.label}"
        val chip = LinearLayout(this)
        chip.addView(Button(this).apply {
            text = chipLabel()
            setOnClickListener {
                s.neuralChip = NeuralChip.entries[(s.neuralChip.ordinal + 1) % NeuralChip.entries.size]
                EngineHost.settingsChanged()
                text = chipLabel()
                output.text = ScreenRules.chipNote(s.neuralChip.label)
            }
        })
        chip.addView(button("Re-run NPU check") {
            EngineHost.requestRecheck()
            output.text = ScreenRules.RECHECK_NOTE
        })
        root.addView(chip)
        val more = LinearLayout(this)
        more.addView(button("Storage test") { storageBench() })
        // the service runs in the foreground without it; the permission only makes its notification visible
        more.addView(button("Show notification") { requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1) })
        root.addView(more)

        val prompt = EditText(this).apply { hint = "Test prompt"; minLines = 2 }
        root.addView(prompt)
        val run = LinearLayout(this)
        run.addView(button("Generate") { generate(prompt.text.toString()) })
        run.addView(button("Cancel") { running?.cancel() })
        root.addView(run)
        output = TextView(this).apply { textSize = 14f; setTextIsSelectable(true) }
        root.addView(output)
        setContentView(ScrollView(this).apply { addView(root, MATCH_PARENT, WRAP_CONTENT) })

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // binding creates the service, which then keeps itself in the foreground
        scope.launch { runCatching { client.connect() } }
        if (ScreenRules.actOnCreate(savedInstanceState != null, intent?.flags ?: 0)) handleAction(intent)
    }

    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); handleAction(intent) }

    /** adb hooks: am start -n dev.moeflash.engine/.MainActivity --es action load|unload|bench_storage|models|status
     *    --es action set [--es profile auto|16|12|8|custom] [--ei pool_mib N] [--es gpu_prompt auto|off] [--ei k K]
     *        [--es model_path P] [--es stage_path P] [--es dense_device auto|cpu|npu] [--es chat_state auto|8bit|16bit]
     *        (persisted settings, as the Save button; apply at the next load; an empty path = auto; pool_mib or k
     *        switch the profile to Custom, keeping the other value; dense_device is the Neural chip button, any case;
     *        chat_state toggles 8-bit vs 16-bit chat state for CPU/MoE loads)
     *  All of them debuggable builds only (the activity is exported, so in a release build other apps could send them).
     *    --es npu_check rerun|clear   (with or without an action) rerun = the Re-run NPU check button; clear = forget the
     *        remembered check results and crash records (and this process's NPU fallbacks) only. Both run on the engine's
     *        worker thread, after whatever it is doing (never in the middle of a check)
     *  An intent's extras act once: not again when the activity is re-created (rotation) or opened from Recents.
     *  To test the memory guard without starving the phone:
     *    --es action mem_guard --el floor_kb N [--ei samples M]   (0 = back to the constants; not persisted)
     *  and to show the NPU check's fallback: --es npu_check force_fail (the check compares <pad> in place of the CPU's
     *  words, so it fails; also re-runs it) | --es npu_check off (back to the real comparison; not persisted)
     *  and to test a stop in the check's NPU part: --el npu_check_delay_ms N (the check waits N ms after saving its crash
     *  marker, before the NPU load; kill the process meanwhile; 0 = off; not persisted)
     *  and to test a crash: --es npu_crash_in check|load|unload|reply|off (the next such NPU step aborts the process, SIGABRT,
     *  as a DSP fault does; the step's crash marker is saved first; not persisted) */
    private fun handleAction(intent: Intent?) {
        val debuggable = applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0
        if (intent?.extras?.isEmpty != false) return
        if (!ScreenRules.hooksAllowed(debuggable)) {
            Log.w(EngineHost.TAG, "adb hooks: ignored, debuggable builds only")
            return
        }
        when (val c = intent.getStringExtra("npu_check")?.lowercase()) {
            null -> {}
            "rerun" -> EngineHost.requestRecheck()
            "clear" -> EngineHost.requestClearChecks()
            "force_fail", "off" -> {
                EngineHost.debugForceCheckFail = c == "force_fail"
                Log.i(EngineHost.TAG, "NPU check: forced mismatch ${if (c == "off") "off" else "on (re-running the check)"}")
                if (c == "force_fail") EngineHost.requestRecheck()
            }
            else -> Log.e(EngineHost.TAG, "npu_check: unknown value '$c' (rerun, clear, force_fail, off)")
        }
        intent.getStringExtra("npu_crash_in")?.lowercase()?.let { c ->
            EngineHost.debugCrashIn = NpuPhase.entries.firstOrNull { it.name.equals(c, ignoreCase = true) }
            Log.i(EngineHost.TAG, "NPU crash test: the next ${EngineHost.debugCrashIn?.label ?: "(off)"} aborts the process")
        }
        if (intent.hasExtra("npu_check_delay_ms")) {
            EngineHost.debugCheckNpuDelayMs = intent.getLongExtra("npu_check_delay_ms", 0)
            Log.i(EngineHost.TAG, "NPU check: debug delay before the NPU part ${EngineHost.debugCheckNpuDelayMs} ms")
        }
        when (intent.getStringExtra("action")) {
            "models" -> thread { EngineHost.listModels().forEach {
                Log.i(EngineHost.TAG, "model ${it.name} moeFlash=${it.moeFlash} default=${it.isDefault} loaded=${it.loaded} ${it.sizeBytes} bytes ${it.path}")
            } }
            "mem_guard" -> {
                EngineHost.debugMemFloorKb = intent.getLongExtra("floor_kb", 0)
                EngineHost.debugMemSamples = intent.getIntExtra("samples", 0)
                Log.i(EngineHost.TAG, "memory guard test override: floor ${EngineHost.debugMemFloorKb} kB, samples ${EngineHost.debugMemSamples} (0 = default)")
            }
            "set" -> with(EngineHost.settings) {
                intent.getStringExtra("profile")?.let { id ->
                    if (id == Settings.AUTO || id == Settings.CUSTOM || Settings.PROFILES.any { it.id == id }) profile = id
                    else Log.w(EngineHost.TAG, "unknown profile '$id' (auto, ${Settings.PROFILES.joinToString(", ") { it.id }}, custom)")
                }
                intent.getStringExtra("gpu_prompt")?.let { gpuPrompt = it != "off" }
                if (intent.hasExtra("pool_mib")) poolMib = intent.getIntExtra("pool_mib", 4096)
                if (intent.hasExtra("k")) expertsPerToken = intent.getIntExtra("k", 8)
                intent.getStringExtra("model_path")?.let { modelPath = it }
                intent.getStringExtra("stage_path")?.let { stagePath = it }
                intent.getStringExtra("dense_device")?.let { dd ->
                    NeuralChip.parse(dd)?.let { neuralChip = it }
                        ?: Log.e(EngineHost.TAG, "settings: unknown dense_device '$dd' (auto, cpu or npu); neural chip left at ${neuralChip.label}")
                }
                intent.getStringExtra("chat_state")?.lowercase()?.let { cs ->
                    when (cs) {
                        "auto" -> chatState8bitChoice = null
                        "8bit" -> chatState8bit = true
                        "16bit" -> chatState8bit = false
                        else -> Log.e(EngineHost.TAG, "settings: unknown chat_state '$cs' (auto, 8bit or 16bit); chat state left at ${if (chatState8bit) "8bit" else "16bit"}")
                    }
                }
                EngineHost.settingsChanged()
                Log.i(EngineHost.TAG, "settings: profile $profile (MemTotal ${Settings.memTotalKb()} kB), pool $poolMib MiB, " +
                    "GPU prompt reading ${if (gpuPrompt) "Auto" else "Off"}, k=$expertsPerToken, " +
                    "model path '$modelPath', expert file '$stagePath', neural chip ${neuralChip.label}, " +
                    "chat state ${when (chatState8bitChoice) { null -> "auto"; true -> "8bit"; false -> "16bit" }} (apply at the next load)")
            }
            "status" -> thread { Log.i(EngineHost.TAG, "status: ${(EngineHost.gpuStatus() + "\n" + EngineHost.neuralChipStatus()).replace("\n", "; ")}") }
            "load" -> EngineHost.requestLoad()
            "unload" -> EngineHost.requestUnload()
            "bench_storage" -> storageBench()
        }
    }

    private fun storageBench() {
        output.text = "Storage test running (writes and deletes 2 GiB scratch files)\n"
        thread(name = "storage-bench") {
            StorageBench.run(this) { line ->
                Log.i(EngineHost.TAG, "storage: $line")
                ui.post { output.append(line + "\n") }
            }
        }
    }

    private fun generate(text: String) {
        if (text.isBlank() || running?.isActive == true) return
        output.text = ""
        running = scope.launch {
            try {
                client.generate(chatRequest(listOf("user" to text), maxTokens = 256)).collect { ev ->
                    when (ev) {
                        is GenEvent.Queued -> output.text = "queued, ${ev.position} ahead\n"
                        is GenEvent.Started -> output.text = ""
                        is GenEvent.Token -> output.append(ev.text)
                        is GenEvent.Thought -> {}
                        is GenEvent.Done -> output.append("\n\n[${ev.stats.stopReason}: ${ev.stats.generatedTokens} tokens, %.2f tok/s decode, %.1f tok/s prompt]"
                            .format(ev.stats.decodeTps, ev.stats.promptTps))
                    }
                }
            } catch (e: Exception) {
                output.append("\n[${e.message}]")
            }
        }
    }

    private fun showStatus() {
        val s = EngineHost.status()
        status.text = buildString {
            append(if (s.loading) "LOADING ${s.modelId}" else if (s.loaded) "LOADED  ${s.modelId} (${if (s.moeFlash) "moe-flash" else "dense"})" else "NOT LOADED")
            append("\npool ${s.poolMib} MiB, k=${s.expertsPerToken}, ${s.threads} threads")
            append("\njob: ${if (s.currentJobId == 0L) "idle" else "#${s.currentJobId} running"}, ${s.queueLength} queued")
            append("\nlast: %.2f tok/s decode, %.1f tok/s prompt, pool hit rate %s".format(
                s.lastDecodeTps, s.lastPromptTps, if (s.poolHitRate < 0) "n/a" else "%.3f".format(s.poolHitRate)))
            append("\nRSS %.2f GB (peak %.2f), MemAvailable %.2f GB".format(s.rssKb / 1048576.0, s.peakRssKb / 1048576.0, s.memAvailableKb / 1048576.0))
            append("\nbattery %.1f C, thermal status ${s.thermalStatus}".format(s.batteryTempC))
            append("\n${EngineHost.gpuStatus()}")
            append("\n${EngineHost.neuralChipStatus()}")
            s.lastError?.let { append("\nerror: $it") }
        }
    }

    override fun onResume() { super.onResume(); ui.post(tick) }
    override fun onPause() { ui.removeCallbacks(tick); super.onPause() }
    override fun onDestroy() { scope.cancel(); client.close(); super.onDestroy() }
}
