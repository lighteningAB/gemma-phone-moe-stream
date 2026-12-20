package dev.moeflash.engine

import android.content.Context
import java.io.File

/** Engine settings, read at every model load. */
class Settings(private val ctx: Context) {
    private val p = ctx.getSharedPreferences("engine", Context.MODE_PRIVATE)

    var poolMib: Int
        get() = p.getInt("poolMib", 4096).coerceIn(256, MAX_POOL_MIB)
        set(v) = p.edit().putInt("poolMib", v.coerceIn(256, MAX_POOL_MIB)).apply()
    var expertsPerToken: Int
        get() = p.getInt("k", 8).coerceIn(1, 8)
        set(v) = p.edit().putInt("k", v.coerceIn(1, 8)).apply()
    var threads: Int
        get() = p.getInt("threads", 6).coerceIn(1, 8)
        set(v) = p.edit().putInt("threads", v.coerceIn(1, 8)).apply()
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

    companion object {
        const val MODEL_FILE = "gemma-4-26B_q4_0-it.gguf"
        const val DEV_MODEL_DIR = "/data/local/tmp/gemma/models"
        val KNOWN_FILES = listOf(MODEL_FILE, "gemma-4-E4B_q4_0-it.gguf", "gemma-4-26B-core-q4_0-gate_up_exps-q3_k-im.gguf")
        const val MAX_POOL_MIB = 4096
        const val MAX_CONTEXT_TOKENS = 32768
        const val STAGE_SUFFIX = ".experts-adreno-trans4ns.bin"
    }
}
