package dev.moeflash.engine

import android.app.ApplicationExitInfo.REASON_ANR
import android.app.ApplicationExitInfo.REASON_CRASH
import android.app.ApplicationExitInfo.REASON_CRASH_NATIVE
import android.app.ApplicationExitInfo.REASON_DEPENDENCY_DIED
import android.app.ApplicationExitInfo.REASON_EXIT_SELF
import android.app.ApplicationExitInfo.REASON_LOW_MEMORY
import android.app.ApplicationExitInfo.REASON_OTHER
import android.app.ApplicationExitInfo.REASON_PERMISSION_CHANGE
import android.app.ApplicationExitInfo.REASON_SIGNALED
import android.app.ApplicationExitInfo.REASON_UNKNOWN
import android.app.ApplicationExitInfo.REASON_USER_REQUESTED
import android.app.ApplicationExitInfo.REASON_USER_STOPPED
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The crash guard on a fake phone: a map for SharedPreferences, processes that die by throwing [Death]. */
class NpuRunGuardTest {
    private class MapStore : RunStore {
        val m = HashMap<String, String>()
        var failWrites = false
        override fun get(k: String) = m[k]
        override fun put(k: String, v: String?) = putAll(mapOf(k to v))
        /** as SharedPreferences.commit(): a failed write still changes the copy in memory, which a later write saves */
        override fun putAll(changes: Map<String, String?>): Boolean {
            changes.forEach { (k, v) -> if (v == null) m.remove(k) else m[k] = v }
            return !failWrites
        }
        override fun keys() = m.keys.toSet()
    }

    /** the process dies here: nothing after it runs, no finally either (as a SIGABRT or a SIGKILL) */
    private class Death : Throwable()

    private val store = MapStore()
    private var clock = 1_000_000L
    private val key = "k1"
    private val other = "k2"

    private fun process(pid: Int, boot: Int = 7) = NpuRunGuard(store, pid, boot, { clock }, { "2026-12-23" })

    /** runs [phase] in process [pid] and lets it die there; the store keeps what was saved before (a dead process
     *  runs no finally: the fake store is shared, so the test drops the guard's cleanup by copying the state back) */
    private fun dieIn(pid: Int, phase: NpuPhase, k: String = key, boot: Int = 7) {
        val g = process(pid, boot)
        var saved: Map<String, String> = emptyMap()
        try {
            g.around(k, phase) { saved = HashMap(store.m); throw Death() }
        } catch (_: Death) {
            store.m.clear(); store.m.putAll(saved)
        }
        clock += 1000
    }

    private fun lowMemory(at: Long = clock) = listOf(ProcessEnd(REASON_LOW_MEMORY, 0, at))
    private fun nativeCrash(at: Long = clock) = listOf(ProcessEnd(REASON_CRASH_NATIVE, 6, at))

    // ---- what counts as a crash ----

    @Test fun exitReasons() {
        for (r in listOf(REASON_CRASH, REASON_ANR, REASON_EXIT_SELF, REASON_UNKNOWN)) assertEquals("reason $r", EndKind.UNCLEAR, NpuPolicy.endKind(r, 0))
        for (r in listOf(REASON_LOW_MEMORY, REASON_USER_REQUESTED, REASON_USER_STOPPED, REASON_PERMISSION_CHANGE, REASON_DEPENDENCY_DIED, REASON_OTHER))
            assertEquals("reason $r", EndKind.STOP, NpuPolicy.endKind(r, 0))
        assertEquals("a DSP fault aborts the process", EndKind.CRASH, NpuPolicy.endKind(REASON_CRASH_NATIVE, 6))
        assertEquals("SIGKILL: a low-memory kill Android did not label", EndKind.STOP, NpuPolicy.endKind(REASON_SIGNALED, 9))
        assertEquals("SIGSEGV", EndKind.CRASH, NpuPolicy.endKind(REASON_SIGNALED, 11))
        assertEquals("SIGABRT", EndKind.CRASH, NpuPolicy.endKind(REASON_SIGNALED, 6))
        assertEquals("low memory", NpuPolicy.reasonName(REASON_LOW_MEMORY, 0))
        assertEquals("native crash, signal 6", NpuPolicy.reasonName(REASON_CRASH_NATIVE, 6))
    }

    @Test fun anOldExitRecordOfAReusedPidIsNotThisOne() {
        val m = RunMarker(NpuPhase.REPLY, 4711, startMs = 500_000, boot = 7, date = "2026-12-23")
        val old = 500_000 - NpuPolicy.CLOCK_SLACK_MS - 1
        // a crash of another process with the same pid, well before the marker: ignored -> no record -> unclear
        assertEquals(RunEnd(EndKind.UNCLEAR, "Android has no exit record of it"), NpuPolicy.runEnd(m, 7, nativeCrash(at = old)))
        // the newest record after the marker decides
        assertEquals(EndKind.STOP, NpuPolicy.runEnd(m, 7, nativeCrash(at = old) + lowMemory(at = 600_000)).kind)
        assertEquals(EndKind.CRASH, NpuPolicy.runEnd(m, 7, lowMemory(at = 500_000) + nativeCrash(at = 700_000)).kind)
        assertEquals(EndKind.UNCLEAR, NpuPolicy.runEnd(m, 7, null).kind)
    }

    @Test fun aClockSetBackAFewSecondsStillFindsTheRecord() {
        val m = RunMarker(NpuPhase.REPLY, 4711, startMs = 500_000, boot = 7, date = "2026-12-23")
        assertEquals(RunEnd(EndKind.STOP, "low memory"), NpuPolicy.runEnd(m, 7, lowMemory(at = 500_000 - 5_000)))
    }

    @Test fun aPhoneRestartIsUnclearUnlessAndroidRecordedWhy() {
        val m = RunMarker(NpuPhase.REPLY, 4711, 5000, boot = 7, date = "2026-12-23")
        assertEquals(RunEnd(EndKind.UNCLEAR, "the phone restarted"), NpuPolicy.runEnd(m, 8, emptyList()))
        // exit records survive a restart: a crash before it is still a crash
        assertEquals(EndKind.CRASH, NpuPolicy.runEnd(m, 8, nativeCrash(at = 6000)).kind)
        // boot count unknown on either side: no record is unclear
        assertEquals(EndKind.UNCLEAR, NpuPolicy.runEnd(m.copy(boot = -1), 8, emptyList()).kind)
        assertEquals(EndKind.UNCLEAR, NpuPolicy.runEnd(m, -1, emptyList()).kind)
    }

    // ---- the guard ----

    @Test fun aCrashInAReplyTurnsTheNpuOffForItsKeyOnly() {
        dieIn(100, NpuPhase.REPLY)
        val next = process(101)
        val log = next.settle { pid -> if (pid == 100) nativeCrash() else emptyList() }
        assertEquals(1, log.size)
        val off = next.off(key)
        assertNotNull(off)
        assertEquals("the app crashed during an NPU reply (native crash, signal 6), 2026-12-23", off)
        assertNull(next.off(other))
        assertTrue("the marker is gone", store.keys().none { it.startsWith("run|") })
        // the plan then uses the CPU and says how to get the NPU back
        val p = NpuPolicy.plan(NeuralChip.AUTO, NpuPolicy.tier(15_554_856L, 73, setOf(73)), 73, setOf(73),
            CheckRecord(true, "2026-12-21", 0f, 0, 16, 9000, ""), off = off)
        assertEquals(DenseMode.CPU, p.mode)
        assertEquals("CPU (auto: NPU off: $off)", p.why)
    }

    @Test fun aCrashInALoadOrTheCheckTurnsItOffToo() {
        for (phase in listOf(NpuPhase.LOAD, NpuPhase.UNLOAD, NpuPhase.CHECK)) {
            store.m.clear()
            dieIn(100, phase)
            val g = process(101)
            g.settle { nativeCrash() }
            assertTrue(phase.name, g.off(key)!!.startsWith("the app crashed during ${phase.label}"))
        }
    }

    @Test fun aMemoryKillDuringAReplyNeverTurnsTheNpuOff() {
        repeat(5) { i ->
            dieIn(100 + i, NpuPhase.REPLY)
            val g = process(200 + i)
            g.settle { lowMemory() }
            assertNull("kill ${i + 1}", g.off(key))
        }
        // SIGKILL is a stop too
        dieIn(300, NpuPhase.REPLY)
        process(301).settle { listOf(ProcessEnd(REASON_SIGNALED, 9, clock)) }
        assertNull(process(304).off(key))
        assertTrue(store.keys().isEmpty())
    }

    @Test fun aMemoryKillDuringAnUnloadNeverTurnsTheNpuOff() {
        repeat(3) { i -> dieIn(100 + i, NpuPhase.UNLOAD); process(200 + i).settle { lowMemory() } }
        assertNull(process(300).off(key))
    }

    @Test fun twoPhoneRestartsInARowDuringRepliesTurnTheNpuOff() {
        // an NPU fault that takes the whole phone down leaves no exit record
        dieIn(100, NpuPhase.REPLY, boot = 7)
        process(101, boot = 8).settle { emptyList() }
        assertNull(process(101, boot = 8).off(key))
        dieIn(101, NpuPhase.REPLY, boot = 8)
        val g = process(102, boot = 9)
        g.settle { emptyList() }
        assertEquals("the app ended during an NPU reply 2 times in a row (last: the phone restarted), 2026-12-23", g.off(key))
    }

    @Test fun aMemoryKillInAReplyEndsARowOfUnclearEnds() {
        dieIn(100, NpuPhase.REPLY); process(101).settle { emptyList() }   // unclear: 1
        dieIn(101, NpuPhase.REPLY); process(102).settle { lowMemory() }   // a stop: the row ends
        dieIn(102, NpuPhase.REPLY); process(103).settle { emptyList() }   // unclear: 1 again
        assertNull(process(104).off(key))
    }

    @Test fun aFailedMarkerSaveLeavesNothingBehind() {
        store.failWrites = true
        runCatching { process(100).around(key, NpuPhase.REPLY) { 1 } }
        store.failWrites = false
        process(100).around(other, NpuPhase.LOAD) { 2 } // a later write must not save the failed marker
        assertTrue(store.keys().isEmpty())
    }

    @Test fun aMemoryKillDuringTheCheckIsNotAFailButTwoInARowAre() {
        dieIn(100, NpuPhase.CHECK)
        val g1 = process(101)
        val log1 = g1.settle { lowMemory() }
        assertNull("one kill: the check runs again", g1.off(key))
        assertTrue(log1.single(), log1.single().endsWith("end 1 of 2 in a row, NPU tried again"))
        dieIn(101, NpuPhase.CHECK)
        val g2 = process(102)
        g2.settle { lowMemory() }
        assertEquals("the app ended during the NPU check 2 times in a row (last: low memory), 2026-12-23", g2.off(key))
    }

    @Test fun aStepThatEndsResetsItsStops() {
        dieIn(100, NpuPhase.LOAD)
        process(101).settle { lowMemory() }
        // the next load lives through it (a return or an exception: the process is still there)
        val g = process(101)
        assertEquals(42, g.around(key, NpuPhase.LOAD) { 42 })
        runCatching { g.around(key, NpuPhase.LOAD) { error("NPU load failed") } }
        assertTrue("marker and count gone", store.keys().isEmpty())
        dieIn(102, NpuPhase.LOAD)
        val g3 = process(103)
        g3.settle { lowMemory() }
        assertNull("one stop after a good load: tried again", g3.off(key))
    }

    @Test fun aroundReturnsTheResultAndClearsTheMarkerOnAnException() {
        val g = process(100)
        assertEquals("x", g.around(key, NpuPhase.REPLY) { assertTrue(store.keys().any { it.startsWith("run|") }); "x" })
        assertTrue(store.keys().isEmpty())
        val e = runCatching { g.around(key, NpuPhase.REPLY) { throw IllegalStateException("boom") } }.exceptionOrNull()
        assertEquals("boom", e?.message)
        assertTrue(store.keys().isEmpty())
    }

    @Test fun noMarkerNoNpuStep() {
        store.failWrites = true
        var ran = false
        val e = runCatching { process(100).around(key, NpuPhase.LOAD) { ran = true } }.exceptionOrNull()
        assertTrue(e is NoCrashProtection)
        assertFalse(ran)
    }

    @Test fun reRunClearsEverything() {
        dieIn(100, NpuPhase.REPLY)
        val g = process(101)
        g.settle { nativeCrash() }
        assertNotNull(g.off(key))
        g.clear()
        assertNull(g.off(key))
        assertTrue(store.keys().isEmpty())
    }

    @Test fun markersOfSeveralKeysAndPhasesSettleOnTheirOwn() {
        // two markers left at once: a CPU+NPU part (a key with the separator in it) loading, and a reply of another key
        store.m["run|split|both|LOAD"] = RunMarker(NpuPhase.LOAD, 100, clock, 7, "2026-12-23").encode()
        store.m["run|$other|REPLY"] = RunMarker(NpuPhase.REPLY, 100, clock, 7, "2026-12-23").encode()
        val g = process(101)
        assertEquals(2, g.settle { lowMemory() }.size)
        assertNull(g.off("split|both"))
        assertNull(g.off(other))
        assertEquals("1", store.m["stops|split|both|LOAD"])
        assertNull("a stop in a reply is not counted", store.m["stops|$other|REPLY"])
        assertTrue(store.keys().none { it.startsWith("run|") })
        // a crash in the CPU+NPU part turns off that part only
        dieIn(102, NpuPhase.LOAD, k = "split|both")
        process(103).settle { nativeCrash() }
        assertNotNull(g.off("split|both"))
        assertNull(g.off("split"))
    }

    @Test fun unclearEndsCountInEveryStepEvenAReply() {
        dieIn(100, NpuPhase.REPLY)
        process(101).settle { emptyList() } // no exit record
        assertNull("one unclear end: tried again", process(101).off(key))
        dieIn(101, NpuPhase.REPLY)
        val g = process(102)
        g.settle { listOf(ProcessEnd(REASON_CRASH, 0, clock)) } // a Java crash: maybe not the NPU
        assertEquals("the app ended during an NPU reply 2 times in a row (last: Java crash), 2026-12-23", g.off(key))
    }

    @Test fun aroundIsNotReentrantAndNeedsAKey() {
        val g = process(100)
        val e = runCatching { g.around(key, NpuPhase.LOAD) { g.around(key, NpuPhase.LOAD) { 1 } } }.exceptionOrNull()
        assertTrue(e is IllegalStateException && e !is NoCrashProtection)
        assertTrue("the outer marker is gone too", store.keys().isEmpty())
        assertEquals(2, g.around(key, NpuPhase.LOAD) { g.around(key, NpuPhase.REPLY) { 2 } }) // other phase: fine
        assertTrue(runCatching { g.around("", NpuPhase.LOAD) { 3 } }.exceptionOrNull() is IllegalArgumentException)
    }

    @Test fun markerRoundTrip() {
        val m = RunMarker(NpuPhase.CHECK, 4711, 1_766_500_000_000L, -1, "2026-12-23")
        assertEquals(m, RunMarker.decode(m.encode()))
        assertNull(RunMarker.decode("run1\tFLY\t1\t2\t3\td"))
        assertNull(RunMarker.decode(null))
    }

    @Test fun anUnreadableMarkerIsRemoved() {
        store.m["run|k1|REPLY"] = "garbage"
        val g = process(101)
        assertEquals(listOf("unreadable crash marker removed"), g.settle { nativeCrash() })
        assertNull(g.off(key))
        assertTrue(store.keys().isEmpty())
    }
}
