package dev.moeflash.demo.arena

import android.content.Context
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

enum class Vote(val key: String, val label: String) {
    SMALL("small", "4B better"),
    TIE("tie", "Tie"),
    BIG("big", "26B better"),
    NEITHER("neither", "Both wrong"),
}

data class Counts(val small: Int = 0, val tie: Int = 0, val big: Int = 0, val neither: Int = 0) {
    val total get() = small + tie + big + neither
    operator fun get(v: Vote) = when (v) { Vote.SMALL -> small; Vote.TIE -> tie; Vote.BIG -> big; Vote.NEITHER -> neither }
    fun plus(v: Vote, d: Int) = when (v) {
        Vote.SMALL -> copy(small = (small + d).coerceAtLeast(0))
        Vote.TIE -> copy(tie = (tie + d).coerceAtLeast(0))
        Vote.BIG -> copy(big = (big + d).coerceAtLeast(0))
        Vote.NEITHER -> copy(neither = (neither + d).coerceAtLeast(0))
    }
}

/** Running vote tally, kept on the device only (SharedPreferences). Fake-mode votes are kept apart. */
@Stable
class Tally(context: Context, fake: Boolean) {
    private val prefs = context.getSharedPreferences(if (fake) "tally_fake" else "tally", Context.MODE_PRIVATE)
    var counts by mutableStateOf(load()); private set

    private fun load() = Counts(
        prefs.getInt(Vote.SMALL.key, 0), prefs.getInt(Vote.TIE.key, 0),
        prefs.getInt(Vote.BIG.key, 0), prefs.getInt(Vote.NEITHER.key, 0),
    )

    private fun save(c: Counts) {
        counts = c
        prefs.edit().apply { Vote.entries.forEach { putInt(it.key, c[it]) } }.apply()
    }

    fun add(v: Vote) = save(counts.plus(v, 1))
    fun remove(v: Vote) = save(counts.plus(v, -1))
    fun reset() = save(Counts())
}
