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
    var contextTokens: Int
        get() = p.getInt("nCtx", 4096).coerceIn(512, 8192)
        set(v) = p.edit().putInt("nCtx", v.coerceIn(512, 8192)).apply()
    /** 0 = never unload */
    var idleUnloadMinutes: Int
        get() = p.getInt("idleUnloadMin", 0).coerceAtLeast(0)
        set(v) = p.edit().putInt("idleUnloadMin", v.coerceAtLeast(0)).apply()
    /** empty = search [candidates] */
    var modelPath: String
        get() = p.getString("modelPath", "") ?: ""
        set(v) = p.edit().putString("modelPath", v.trim()).apply()

    fun candidates(): List<File> = listOfNotNull(
        File(ctx.filesDir, "models/$MODEL_FILE"),
        ctx.getExternalFilesDir(null)?.let { File(it, "models/$MODEL_FILE") },
        File("/data/local/tmp/gemma/models/$MODEL_FILE"),
    )

    fun resolveModel(): File? =
        if (modelPath.isNotEmpty()) File(modelPath).takeIf { it.canRead() } else candidates().firstOrNull { it.canRead() }

    companion object {
        const val MODEL_FILE = "gemma-4-26B_q4_0-it.gguf"
        const val MAX_POOL_MIB = 4096
    }
}
