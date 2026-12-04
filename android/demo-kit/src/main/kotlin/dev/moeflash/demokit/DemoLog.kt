package dev.moeflash.demokit

import android.util.Log

/**
 * Logging that cannot fail. The message is written as it is: it is never used as a format string,
 * so model text with a '%' in it is safe. Build the message with string templates
 * (`"gen=${stats.generatedTokens} text=${DemoLog.oneLine(answer)}"`) and do not call
 * `String.format` on anything that contains model output.
 */
object DemoLog {
    const val TAG = "MoeDemo"

    fun i(message: String, tag: String = TAG) = write(Log.INFO, tag, message, null)
    fun w(message: String, error: Throwable? = null, tag: String = TAG) = write(Log.WARN, tag, message, error)
    fun e(message: String, error: Throwable? = null, tag: String = TAG) = write(Log.ERROR, tag, message, error)

    /** [text] on one line, cut to [max] characters: for putting model output into a log line. */
    fun oneLine(text: String?, max: Int = 80): String {
        val t = (text ?: "").replace('\n', ' ').replace('\r', ' ')
        return if (t.length <= max) t else t.take(max) + "…"
    }

    /** A number with a fixed count of decimals; safe for NaN and infinity. */
    fun num(value: Double, decimals: Int = 2): String =
        try { "%.${decimals.coerceIn(0, 6)}f".format(java.util.Locale.US, value) } catch (e: Exception) { value.toString() }

    private fun write(priority: Int, tag: String, message: String, error: Throwable?) {
        try {
            val full = if (error == null) message else message + "\n" + Log.getStackTraceString(error)
            // logcat cuts a line at about 4000 bytes
            var i = 0
            do {
                val end = (i + 3500).coerceAtMost(full.length)
                Log.println(priority, tag.take(23), full.substring(i, end))
                i = end
            } while (i < full.length)
        } catch (t: Throwable) {
            // e.g. android.util.Log not available in a plain JVM test: logging must never break the caller
        }
    }
}
