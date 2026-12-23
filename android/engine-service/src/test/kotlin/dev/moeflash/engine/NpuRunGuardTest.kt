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
        override fun put(k: String, v: String?): Boolean {
            if (failWrites) return false
            if (v == null) m.remove(k) else m[k] = v
            return true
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
        for (r in listOf(REASON_CRASH_NATIVE, REASON_CRASH, REASON_ANR, REASON_EXIT_SELF, REASON_UNKNOWN)) assertTrue("reason $r", NpuPolicy.crashed(r, 0))
        for (r in listOf(REASON_LOW_MEMORY, REASON_USER_REQUESTED, REASON_USER_STOPPED, REASON_PERMISSION_CHANGE, REASON_DEPENDENCY_DIED, REASON_OTHER))
            assertFalse("reason $r", NpuPolicy.crashed(r, 0))
        assertFalse("SIGKILL: a low-memory kill Android did not label", NpuPolicy.crashed(REASON_SIGNALED, 9))
        assertTrue("SIGSEGV", NpuPolicy.crashed(REASON_SIGNALED, 11))
        assertTrue("SIGABRT", NpuPolicy.crashed(REASON_SIGNALED, 6))
    }

    @Test fun anOldExitRecordOfAReusedPidIsNotThisOne() {
        val m = RunMarker(NpuPhase.REPLY, 4711, startMs = 5000, boot = 7, date = "2026-12-23")
        // a crash of another process with the same pid, before the marker: ignored -> no record -> crash (unknown)
        assertEquals(RunEnd(true, "Android has no exit record of it"), NpuPolicy.runEnd(m, 7, nativeCrash(at = 4999)))
        // the newest record after the marker decides
        assertFalse(NpuPolicy.runEnd(m, 7, nativeCrash(at = 4000) + lowMemory(at = 6000)).crash)
        assertTrue(NpuPolicy.runEnd(m, 7, lowMemory(at = 5000) + nativeCrash(at = 7000)).crash)
        assertTrue(NpuPolicy.runEnd(m, 7, null).crash)
    }

    @Test fun aPhoneRestartIsAStop() {
        val m = RunMarker(NpuPhase.LOAD, 4711, 5000, boot = 7, date = "2026-12-23")
        assertEquals(RunEnd(false, "the phone restarted"), NpuPolicy.runEnd(m, 8, emptyList()))
        // boot count unknown on either side: decided by the exit record as usual
        assertTrue(NpuPolicy.runEnd(m.copy(boot = -1), 8, emptyList()).crash)
        assertTrue(NpuPolicy.runEnd(m, -1, emptyList()).crash)
    }

    // ---- the guard ----

    @Test fun aCrashInAReplyTurnsTheNpuOffForItsKeyOnly() {
        dieIn(100, NpuPhase.REPLY)
        val next = process(101)
        val log = next.settle { pid -> if (pid == 100) nativeCrash() else emptyList() }
        assertEquals(1, log.size)
        val off = next.off(key)
        assertNotNull(off)
        assertTrue(off!!, off.startsWith("the app crashed during an NPU reply (exit reason $REASON_CRASH_NATIVE, status 6), 2026-12-23"))
        assertNull(next.off(other))
        assertTrue("the marker is gone", store.keys().none { it.startsWith("run|") })
        // the plan then uses the CPU and says how to get the NPU back
        val p = NpuPolicy.plan(NeuralChip.AUTO, NpuPolicy.tier(15_554_856L, 73, setOf(73)), 73, setOf(73),
            CheckRecord(true, "2026-12-21", 0f, 0, 16, 9000, ""), off = off)
        assertEquals(DenseMode.CPU, p.mode)
        assertEquals("CPU (auto: NPU off: $off; tap Re-run NPU check to try the NPU again)", p.why)
    }

    @Test fun aCrashInALoadOrTheCheckTurnsItOffToo() {
        for (phase in listOf(NpuPhase.LOAD, NpuPhase.CHECK)) {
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
        // SIGKILL and a phone restart are stops too
        dieIn(300, NpuPhase.REPLY)
        process(301).settle { listOf(ProcessEnd(REASON_SIGNALED, 9, clock)) }
        dieIn(302, NpuPhase.REPLY, boot = 7)
        process(303, boot = 8).settle { emptyList() }
        assertNull(process(304).off(key))
        assertTrue(store.keys().isEmpty())
    }

    @Test fun aMemoryKillDuringTheCheckIsNotAFailButTwoInARowAre() {
        dieIn(100, NpuPhase.CHECK)
        val g1 = process(101)
        val log1 = g1.settle { lowMemory() }
        assertNull("one kill: the check runs again", g1.off(key))
        assertTrue(log1.single(), log1.single().endsWith("stop 1 of 2, NPU tried again"))
        dieIn(101, NpuPhase.CHECK)
        val g2 = process(102)
        g2.settle { lowMemory() }
        assertEquals("the app was stopped during the NPU check 2 times in a row (last: exit reason $REASON_LOW_MEMORY, status 0), 2026-12-23", g2.off(key))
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
        dieIn(100, NpuPhase.LOAD, k = "split|both") // a key with the separator in it (the CPU+NPU part)
        val g = process(101)
        g.settle { lowMemory() }
        assertNull(g.off("split|both"))
        assertEquals("1", store.m["stops|split|both|LOAD"])
        assertTrue(store.keys().none { it.startsWith("run|") })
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
