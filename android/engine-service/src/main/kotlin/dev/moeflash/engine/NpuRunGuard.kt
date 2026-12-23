package dev.moeflash.engine

// Crash protection for work on the neural chip. Pure Kotlin (no Android calls): JVM unit tests in src/test.
//
// Before a step that can take the process down (a DSP fault aborts it), [NpuRunGuard.around] saves a marker; the step
// clears it when it ends, by a return or an exception. A marker that is still there at the next start means the process
// died in that step. [NpuRunGuard.settle] then asks how it ended (Android's exit record, [NpuPolicy.runEnd]):
// - a native crash: the NPU is off for that key until "Re-run NPU check" ([NpuRunGuard.off]);
// - a stop (low memory, the user, an update): says nothing about the chip, so it is tried again, but only
//   [NpuPolicy.MAX_STOPS] times in a row in a check or a load (a load that always runs out of memory must not repeat
//   forever). A stop during a reply or an unload never turns the NPU off: under memory pressure that is ordinary.
// - an unclear end (a Java crash, an ANR, no exit record, also a phone restart without one): maybe not the NPU, so
//   [NpuPolicy.MAX_STOPS] in a row in any step.
// [NpuRunGuard.off] is per key: a part with a key of its own (CPU+NPU) is turned off on its own.

/** What the app was doing on the NPU. [stopsCount]: stops (low memory, the user) in a row in this step turn the NPU off.
 *  Unclear ends count in every step, crashes turn it off at once. */
enum class NpuPhase(val label: String, val stopsCount: Boolean) {
    CHECK("the NPU check", true),
    LOAD("an NPU load", true),
    UNLOAD("an NPU unload", false), // the memory guard unloads when memory is short: a kill then is ordinary
    REPLY("an NPU reply", false),
}

/** How a process ended, as far as the NPU is concerned ([NpuPolicy.endKind]) */
enum class EndKind { CRASH, STOP, UNCLEAR }

/** A saved marker: the process [pid] started [phase] at [startMs] (wall clock) in boot [boot] (-1 = unknown) on [date]. */
data class RunMarker(val phase: NpuPhase, val pid: Int, val startMs: Long, val boot: Int, val date: String) {
    fun encode() = listOf("run1", phase.name, pid, startMs, boot, date).joinToString("\t")

    companion object {
        /** null for anything unreadable */
        fun decode(s: String?): RunMarker? {
            val f = s?.split('\t') ?: return null
            if (f.size != 6 || f[0] != "run1") return null
            val phase = NpuPhase.entries.firstOrNull { it.name == f[1] } ?: return null
            return RunMarker(phase, f[2].toIntOrNull() ?: return null, f[3].toLongOrNull() ?: return null, f[4].toIntOrNull() ?: return null, f[5])
        }
    }
}

/** One of Android's exit records of a process (ApplicationExitInfo: reason, status, timestamp in wall-clock ms) */
data class ProcessEnd(val reason: Int, val status: Int, val timestampMs: Long, val description: String = "")

/** How a process with a leftover marker ended, and why in words */
data class RunEnd(val kind: EndKind, val why: String)

/** The saved state the guard needs: SharedPreferences "npu_run" in the app, a map in the tests. */
interface RunStore {
    fun get(k: String): String?
    /** null removes; false = not on disk */
    fun put(k: String, v: String?): Boolean
    /** several changes in one write (null removes); false = not on disk */
    fun putAll(changes: Map<String, String?>): Boolean
    fun keys(): Set<String>
}

/** The marker could not be saved: the step did not run (no crash protection, so no NPU) */
class NoCrashProtection(msg: String) : IllegalStateException(msg)

/**
 * One per process. [key]: a check key (EngineHost.decideDense), with a part of its own where one key has several (the
 * CPU+NPU mode passes its own). [pid], [boot] (Settings.Global.BOOT_COUNT, -1 = unknown), [now] (wall clock ms) and
 * [today] belong to this process.
 */
class NpuRunGuard(
    private val store: RunStore, private val pid: Int, private val boot: Int,
    private val now: () -> Long, private val today: () -> String,
    /** a problem this process should log (a marker it could not remove) */
    private val warn: (String) -> Unit = {},
) {
    private val held = HashSet<String>()

    /** Runs [block] under a marker for [key] (not empty) and [phase] and returns its result. Throws [NoCrashProtection]
     *  without running it if the marker is not saved. The marker goes when [block] ends, by a return or an exception, and
     *  so does the count of ends in a row of this step: the process lived through it. Not re-entrant: a second [around]
     *  of the same key and phase while one runs is refused (it would remove the first one's marker). */
    fun <T> around(key: String, phase: NpuPhase, block: () -> T): T {
        require(key.isNotEmpty()) { "crash marker without a key" }
        val mk = markerKey(key, phase)
        synchronized(held) { check(held.add(mk)) { "crash marker for ${phase.label} is already held" } }
        try {
            if (!store.put(mk, RunMarker(phase, pid, now(), boot, today()).encode())) {
                // SharedPreferences keeps a failed change in memory and would write it with the next one: take it back
                store.put(mk, null)
                throw NoCrashProtection("could not save the crash marker for ${phase.label}")
            }
            try {
                return block()
            } finally {
                // a marker left on disk would read as a death in this step at the next start: one retry
                if (!store.putAll(mapOf(mk to null, stopsKey(key, phase) to null)) && !store.putAll(mapOf(mk to null, stopsKey(key, phase) to null))) {
                    warn("could not remove the crash marker for ${phase.label}: the next start may read it as a death in that step")
                }
            }
        } finally {
            synchronized(held) { held.remove(mk) }
        }
    }

    /** Why the NPU is off for [key] ("the app crashed during an NPU reply, 2026-12-23"); null = it is not. */
    fun off(key: String): String? = store.get(offKey(key))

    /** Settles every marker left by a process that is gone; call it once at start, before any [around]. [ends]: Android's
     *  exit records of a pid (empty = none, null = could not ask). Returns one log line per marker. */
    fun settle(ends: (Int) -> List<ProcessEnd>?): List<String> {
        val lines = mutableListOf<String>()
        for (mk in store.keys().filter { it.startsWith(RUN) }.sorted()) {
            val (key, _) = split(mk) ?: run { store.put(mk, null); continue }
            val m = RunMarker.decode(store.get(mk))
            if (m == null) { store.put(mk, null); lines += "unreadable crash marker removed"; continue }
            val end = NpuPolicy.runEnd(m, boot, ends(m.pid))
            val sk = stopsKey(key, m.phase)
            val counts = end.kind == EndKind.UNCLEAR || (end.kind == EndKind.STOP && m.phase.stopsCount)
            // a stop that does not count (in a reply or an unload) ends a row of unclear ends
            val n = if (counts) (store.get(sk)?.toIntOrNull() ?: 0) + 1 else 0
            val offWhy = when {
                end.kind == EndKind.CRASH -> "the app crashed during ${m.phase.label} (${end.why}), ${m.date}"
                counts && n >= NpuPolicy.MAX_STOPS -> "the app ended during ${m.phase.label} $n times in a row (last: ${end.why}), ${m.date}"
                else -> null
            }
            // one write: killed in between, the next start would count this end twice
            val changes = mutableMapOf<String, String?>(mk to null, sk to if (offWhy == null && n > 0) n.toString() else null)
            if (offWhy != null) changes[offKey(key)] = offWhy
            store.putAll(changes)
            lines += "pid ${m.pid} ended during ${m.phase.label}: ${end.why} (${end.kind}) -> " +
                (offWhy?.let { "NPU off: $it" } ?: if (counts) "end $n of ${NpuPolicy.MAX_STOPS} in a row, NPU tried again" else "NPU tried again")
        }
        return lines
    }

    /** Re-run NPU check, npu_check clear: the NPU is tried again everywhere */
    fun clear() = store.keys().filter { it.startsWith(RUN) || it.startsWith(STOPS) || it.startsWith(OFF) }.forEach { store.put(it, null) }

    private companion object {
        const val RUN = "run|"
        const val STOPS = "stops|"
        const val OFF = "off|"
        fun markerKey(key: String, p: NpuPhase) = "$RUN$key|${p.name}"
        fun stopsKey(key: String, p: NpuPhase) = "$STOPS$key|${p.name}"
        fun offKey(key: String) = "$OFF$key"
        /** "run|KEY|PHASE" -> KEY, PHASE */
        fun split(mk: String): Pair<String, String>? {
            val rest = mk.removePrefix(RUN)
            val i = rest.lastIndexOf('|')
            return if (i <= 0) null else rest.substring(0, i) to rest.substring(i + 1)
        }
    }
}
