package dev.moeflash.engine

/** JNI surface of libmoeflash_jni.so (src/main/cpp/moeflash_jni.cpp). */
object NativeEngine {
    init { System.loadLibrary("moeflash_jni") }

    fun interface TokenSink { fun onToken(utf8: ByteArray) }

    /** Loads the model with the moe-flash engine (LFU, O_DIRECT, 4 I/O threads, CPU only). Throws on failure. */
    external fun nativeLoad(path: String, poolMib: Int, k: Int, threads: Int, nCtx: Int): Long
    external fun nativeUnload(handle: Long)
    /** The only call allowed from another thread: generation stops at the next token while set. */
    external fun nativeSetCancel(handle: Long, on: Boolean)
    external fun nativeModelDesc(handle: Long): String
    external fun nativeTokenize(handle: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): IntArray
    external fun nativeApplyTemplate(handle: Long, roles: Array<String>, contents: Array<ByteArray>): ByteArray
    /** Pass rawPrompt or roles+contents. Result layout: see moeflash_jni.cpp. */
    external fun nativeGenerate(
        handle: Long, rawPrompt: ByteArray?, roles: Array<String>?, contents: Array<ByteArray>?,
        maxTokens: Int, temperature: Float, seed: Int, stops: Array<ByteArray>?,
        grammar: ByteArray?, jsonSchema: ByteArray?, cachePrompt: Boolean, sink: TokenSink,
    ): DoubleArray
    external fun nativeEngineStats(handle: Long): DoubleArray
    external fun nativeReadBench(path: String, readBytes: Long, nReads: Int, threads: Int, direct: Boolean): DoubleArray
}
