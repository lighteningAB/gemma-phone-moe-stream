package dev.moeflash.engine

import android.content.Context
import java.io.File

/** Engine settings, read at every model load. */
class Settings(private val ctx: Context) {
    private val p = ctx.getSharedPreferences("engine", Context.MODE_PRIVATE)

    /** Memory profile: [AUTO] (picked from the phone's RAM), a preset id from [PROFILES], or [CUSTOM] (the pool
     *  and k the user set). Installs that saved a pool or k before profiles existed stay on Custom. */
    var profile: String
        get() = p.getString("profile", null) ?: if (p.contains("poolMib") || p.contains("k")) CUSTOM else AUTO
        // Custom starts from the profile being left, not from the old 4096 / 8 defaults
        set(v) { if (v == CUSTOM) toCustom() else p.edit().putString("profile", v).apply() }
    /** the preset in effect, null = Custom */
    val preset: MemProfile?
        get() = when (val id = profile) { CUSTOM -> null; AUTO -> autoProfile(memTotalKb()); else -> PROFILES.firstOrNull { it.id == id } }

    /** the profile's pool, or the custom one; setting it switches to Custom */
    var poolMib: Int
        get() = preset?.poolMib ?: p.getInt("poolMib", 4096).coerceIn(256, MAX_POOL_MIB)
        set(v) { toCustom(); p.edit().putInt("poolMib", v.coerceIn(256, MAX_POOL_MIB)).apply() }
    /** the profile's experts per token, or the custom one; setting it switches to Custom */
    var expertsPerToken: Int
        get() = preset?.k ?: p.getInt("k", 8).coerceIn(1, 8)
        set(v) { toCustom(); p.edit().putInt("k", v.coerceIn(1, 8)).apply() }
    /** Custom starts from the values in effect, so changing one keeps the other */
    private fun toCustom() {
        val pr = preset
        val e = p.edit().putString("profile", CUSTOM)
        if (pr != null) e.putInt("poolMib", pr.poolMib).putInt("k", pr.k)
        e.apply()
    }
    var threads: Int
        get() = p.getInt("threads", 6).coerceIn(1, 8)
        set(v) = p.edit().putInt("threads", v.coerceIn(1, 8)).apply()
    /** explicit context size set by the user, or null when using the default for the active chat-state mode / device */
    val explicitContextTokens: Int?
        get() = if (p.contains("nCtx")) p.getInt("nCtx", 4096) else null
    /** chat state capacity in tokens. Default 16,384 with the 8-bit chat state (Gemma 4 26B: about 0.33 GB, less than
     *  4,096 tokens at 16 bits took), 4,096 without. Up to 32,768 (8-bit: about 0.5 GB). */
    var contextTokens: Int
        get() = p.getInt("nCtx", if (chatState8bit) 16384 else 4096).coerceIn(512, MAX_CONTEXT_TOKENS)
        set(v) = p.edit().putInt("nCtx", v.coerceIn(512, MAX_CONTEXT_TOKENS)).apply()
    /** chat state (KV cache) stored as 8-bit (q8_0) instead of 16-bit: about half the memory per token; next-token
     *  choices change negligibly (Gemma 4 26B, KL 0.007 vs 16-bit) */
    var chatState8bit: Boolean
        get() = p.getBoolean("kvQ8", true)
        set(v) = p.edit().putBoolean("kvQ8", v).apply()
    /** what the user chose for [chatState8bit]; null = auto ([NpuPolicy.moeChatState]) */
    var chatState8bitChoice: Boolean?
        get() = if (p.contains("kvQ8")) chatState8bit else null
        set(v) { if (v == null) p.edit().remove("kvQ8").apply() else chatState8bit = v }
    /** 0 = never unload */
    var idleUnloadMinutes: Int
        get() = p.getInt("idleUnloadMin", 0).coerceAtLeast(0)
        set(v) = p.edit().putInt("idleUnloadMin", v.coerceAtLeast(0)).apply()
    /** empty = search [candidates] */
    var modelPath: String
        get() = p.getString("modelPath", "") ?: ""
        set(v) = p.edit().putString("modelPath", v.trim()).apply()

    /** "GPU prompt reading": true = Auto (long prompts of a MoE model may be read on the GPU), false = Off (CPU only) */
    var gpuPrompt: Boolean
        get() = p.getBoolean("gpuPrompt", true)
        set(v) = p.edit().putBoolean("gpuPrompt", v).apply()
    /** "Neural chip" for dense models: Auto (pick by memory and chip, [NpuPolicy.tier]), CPU or NPU. The NPU is used only
     *  after its first-load check passed. Replaces slice B's denseDevice (dropped: the default is Auto). */
    var neuralChip: NeuralChip
        get() = NeuralChip.parse(p.getString("neuralChip", null)) ?: NeuralChip.AUTO
        set(v) = p.edit().putString("neuralChip", v.name.lowercase()).remove("denseDevice").apply()
    /** GPU-layout expert file (integrity-stamped); empty = [stageFileFor] next to the model */
    var stagePath: String
        get() = p.getString("stagePath", "") ?: ""
        set(v) = p.edit().putString("stagePath", v.trim()).apply()

    /** the expert file for [model]: the configured one, else `<stem>.experts-adreno-trans4ns.bin` in the model's
     *  directory, stem = the file name without `.gguf` and without a `.prepacked-*` suffix (a plain and a prepacked
     *  GGUF of one model share the file). Not checked here: the engine checks its integrity block when it opens it. */
    fun stageFileFor(model: File): File =
        if (stagePath.isNotEmpty()) File(stagePath)
        else File(model.parentFile, model.name.removeSuffix(".gguf").replace(Regex("\\.prepacked-[^.]*$"), "") + STAGE_SUFFIX)

    /** searched in this order; the first directory that has a given file name wins */
    fun modelDirs(): List<File> = listOfNotNull(
        File(ctx.filesDir, "models"),
        ctx.getExternalFilesDir(null)?.let { File(it, "models") },
        File(DEV_MODEL_DIR),
    )

    fun candidates(): List<File> = modelDirs().map { File(it, MODEL_FILE) }

    /** the default model: the configured path, else [MODEL_FILE] in the first directory that has it */
    fun resolveModel(): File? =
        if (modelPath.isNotEmpty()) File(modelPath).takeIf { it.canRead() } else candidates().firstOrNull { it.canRead() }

    /** every readable .gguf in [modelDirs] plus the configured path, one per file name */
    fun modelFiles(): List<File> {
        val out = LinkedHashMap<String, File>()
        if (modelPath.isNotEmpty()) File(modelPath).takeIf { it.canRead() }?.let { out[it.name] = it }
        for (dir in modelDirs()) {
            // a directory the app may read files in but not list falls back to the known names
            val files = dir.listFiles { f -> f.name.endsWith(".gguf") }?.sortedBy { it.name } ?: KNOWN_FILES.map { File(dir, it) }
            for (f in files) if (f.isFile && f.canRead()) out.putIfAbsent(f.name, f)
        }
        return out.values.toList()
    }

    /** A memory preset. The app process holds about 2.8 GB besides the pool (core weights, chat state, prompt
     *  staging copy, head screen, buffers: docs/STATE.md), so the pool is what scales with the phone's RAM. */
    data class MemProfile(val id: String, val label: String, val poolMib: Int, val k: Int)

    companion object {
        const val AUTO = "auto"
        const val CUSTOM = "custom"
        /** 16 GB: today's defaults. 12 GB / 8 GB: smaller pools, and 6 experts per token (no measurable quality loss
         *  on 290 items, docs/notebook/02; 30-35% fewer flash reads per token at a small pool) */
        val PROFILES = listOf(
            MemProfile("16", "16 GB phone", 4096, 8),
            MemProfile("12", "12 GB phone", 2048, 6),
            MemProfile("8", "8 GB phone", 1024, 6),
        )
        /** by MemTotal, which is below the advertised RAM (a 16 GB phone reports about 15 GB, a 12 GB one about 11) */
        fun autoProfile(memTotalKb: Long): MemProfile = when {
            memTotalKb <= 0 || memTotalKb >= 13L * 1024 * 1024 -> PROFILES[0] // unknown: as before profiles
            memTotalKb >= 19L * 1024 * 1024 / 2 -> PROFILES[1]
            else -> PROFILES[2]
        }
        fun memTotalKb(): Long = runCatching {
            File("/proc/meminfo").useLines { lines -> lines.first { it.startsWith("MemTotal:") }.split(Regex("\\s+"))[1].toLong() }
        }.getOrDefault(0L)

        const val MODEL_FILE = "gemma-4-26B_q4_0-it.gguf"
        const val DEV_MODEL_DIR = "/data/local/tmp/gemma/models"
        val KNOWN_FILES = listOf(MODEL_FILE, "gemma-4-E4B_q4_0-it.gguf", "gemma-4-26B-core-q4_0-gate_up_exps-q3_k-im.gguf")
        const val MAX_POOL_MIB = 4096
        const val MAX_CONTEXT_TOKENS = 32768
        const val STAGE_SUFFIX = ".experts-adreno-trans4ns.bin"
    }
}
