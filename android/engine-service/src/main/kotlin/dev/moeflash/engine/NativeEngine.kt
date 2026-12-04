package dev.moeflash.engine

/** JNI surface of libmoeflash_jni.so (src/main/cpp/moeflash_jni.cpp). */
object NativeEngine {
    init { System.loadLibrary("moeflash_jni") }

    interface TokenSink {
        /** answer text */
        fun onToken(utf8: ByteArray)
        /** text of the model's thought channel; only called when the job asked for thoughts */
        fun onThought(utf8: ByteArray)
    }

    /** poolMib > 0: loads with the moe-flash engine (LFU, O_DIRECT, 4 I/O threads). poolMib == 0: plain
     *  dense load without the engine. CPU only. Throws on failure. */
    external fun nativeLoad(path: String, poolMib: Int, k: Int, threads: Int, nCtx: Int): Long
    external fun nativeUnload(handle: Long)
    /** Any thread: makes a load in progress fail at its next progress step. */
    external fun nativeAbortLoad()
    /** GGUF metadata only, no model load: {expert count (0 = dense), architecture key present}; null if unreadable. */
    external fun nativeModelInfo(path: String): IntArray?
    /** The only call allowed from another thread: generation stops at the next token while set. */
    external fun nativeSetCancel(handle: Long, on: Boolean)
    external fun nativeModelDesc(handle: Long): String
    external fun nativeTokenize(handle: Long, utf8: ByteArray, addSpecial: Boolean, parseSpecial: Boolean): IntArray
    external fun nativeApplyTemplate(handle: Long, roles: Array<String>, contents: Array<ByteArray>): ByteArray
    /** Pass rawPrompt or roles+contents. Result layout: see moeflash_jni.cpp. */
    external fun nativeGenerate(
        handle: Long, rawPrompt: ByteArray?, roles: Array<String>?, contents: Array<ByteArray>?,
        maxTokens: Int, temperature: Float, seed: Int, stops: Array<ByteArray>?,
        grammar: ByteArray?, jsonSchema: ByteArray?, cachePrompt: Boolean, thinking: Boolean, sink: TokenSink,
    ): DoubleArray
    external fun nativeEngineStats(handle: Long): DoubleArray
    external fun nativeReadBench(path: String, readBytes: Long, nReads: Int, threads: Int, direct: Boolean): DoubleArray
}
