package dev.moeflash.engine

/** JNI surface of libmoeflash_jni.so (src/main/cpp/moeflash_jni.cpp, moeflash-core.cpp). */
object NativeEngine {
    init { System.loadLibrary("moeflash_jni") }

    interface TokenSink {
        /** answer text */
        fun onToken(utf8: ByteArray)
        /** text of the model's thought channel; only called when the job asked for thoughts */
        fun onThought(utf8: ByteArray)
    }

    const val GPU_AUTO = -1
    const val GPU_OFF = 0

    /** poolMib > 0: loads with the moe-flash engine (LFU, O_DIRECT, 4 I/O threads) through the hybrid session:
     *  gpuMode [GPU_AUTO] with an expert file in the GPU layout ([stagePath], "" = none) lets long prompts be read
     *  on the GPU; decode stays on the CPU. poolMib == 0: plain dense load without the engine, CPU only.
     *  kvQ8: chat state (KV cache) stored as 8-bit (q8_0, flash attention), about half the memory of f16. Throws on failure. */
    external fun nativeLoad(path: String, poolMib: Int, k: Int, threads: Int, nCtx: Int, gpuMode: Int, stagePath: String, kvQ8: Boolean): Long
    /** chat state capacity in tokens: the prompt plus the generated tokens of one job must fit */
    external fun nativeContextTokens(handle: Long): Int
    /** Worker thread only, never from a finaliser. */
    external fun nativeUnload(handle: Long)
    /** Any thread: makes a load in progress fail at its next progress step. */
    external fun nativeAbortLoad()
    /** Any thread (onTrimMemory): frees the GPU-side model now, or when a prompt read in progress returns.
     *  The caller keeps [handle] from being unloaded meanwhile. */
    external fun nativeReleaseGpu(handle: Long)
    /** "available" or "not available: <why>" */
    external fun nativeGpuStatus(handle: Long): String
    /** routing reason of the last prompt ("gpu", "short", "hot", "memory", "temp-unknown", "gpu-off", "gpu-failed"; "" dense) */
    external fun nativeLastWhy(handle: Long): String
    /** what the OpenCL loader did when the library loaded (one line) */
    external fun nativeOpenclStatus(): String
    /** GGUF metadata only, no model load: {expert count (0 = dense), architecture key present, MiB of per-layer token embeddings (read one row per token)}; null if unreadable. */
    external fun nativeModelInfo(path: String): IntArray?
    /** The only call allowed from another thread: generation stops at the next token while set. */
    external fun nativeSetCancel(handle: Long, on: Boolean)
    external fun nativeModelDesc(handle: Long): String
    external fun nativeTokenize(handle: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): IntArray
    external fun nativeApplyTemplate(handle: Long, roles: Array<String>, contents: Array<ByteArray>): ByteArray
    /** Pass rawPrompt or roles+contents. Result layout: see moeflash-core.h (20 values). */
    external fun nativeGenerate(
        handle: Long, rawPrompt: ByteArray?, roles: Array<String>?, contents: Array<ByteArray>?,
        maxTokens: Int, temperature: Float, seed: Int, stops: Array<ByteArray>?,
        grammar: ByteArray?, jsonSchema: ByteArray?, cachePrompt: Boolean, thinking: Boolean, sink: TokenSink,
    ): DoubleArray
    external fun nativeEngineStats(handle: Long): DoubleArray
    external fun nativeReadBench(path: String, readBytes: Long, nReads: Int, threads: Int, direct: Boolean): DoubleArray
}
