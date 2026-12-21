package dev.moeflash.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NpuPolicyTest {
    private val skels = setOf(73, 75, 79, 81) // the libggml-htp-v*.so the APK carries
    private fun gib(x: Double) = (x * 1048576).toLong()

    // Phone 3 (16 GB) reports 15554856 kB; typical 12 GB and 8 GB phones
    private val phone3 = 15_554_856L
    private val gb12 = gib(11.2)
    private val gb8 = gib(7.4)

    // ---- memory class ----

    @Test fun memClassEdges() {
        assertEquals(MemClass.UNKNOWN, NpuPolicy.memClass(0))
        assertEquals(MemClass.UNKNOWN, NpuPolicy.memClass(-5))
        assertEquals(MemClass.UNDER_12GB, NpuPolicy.memClass(gib(3.6)))
        assertEquals(MemClass.UNDER_12GB, NpuPolicy.memClass(gb8))
        assertEquals(MemClass.UNDER_12GB, NpuPolicy.memClass(gib(7.6)))
        assertEquals(MemClass.UNDER_12GB, NpuPolicy.memClass(NpuPolicy.CUT_12GB_KB - 1))
        assertEquals(MemClass.GB12, NpuPolicy.memClass(NpuPolicy.CUT_12GB_KB))
        assertEquals(MemClass.GB12, NpuPolicy.memClass(gib(10.8)))
        assertEquals(MemClass.GB12, NpuPolicy.memClass(gib(11.5)))
        assertEquals(MemClass.GB12, NpuPolicy.memClass(NpuPolicy.CUT_16GB_KB - 1))
        assertEquals(MemClass.GB16, NpuPolicy.memClass(NpuPolicy.CUT_16GB_KB))
        assertEquals(MemClass.GB16, NpuPolicy.memClass(gib(14.5)))
        assertEquals(MemClass.GB16, NpuPolicy.memClass(phone3))
        assertEquals(MemClass.GB16, NpuPolicy.memClass(gib(22.0)))
    }

    @Test fun cutIs10Point5GiB() {
        assertEquals(gib(10.5), NpuPolicy.CUT_12GB_KB)
        assertEquals(gib(13.5), NpuPolicy.CUT_16GB_KB)
    }

    // ---- tier ----

    @Test fun phone3PicksNpu() {
        val t = NpuPolicy.tier(phone3, 73, skels)
        assertEquals(DenseMode.NPU, t.mode)
        assertEquals("16 GB, V73", t.why)
    }

    @Test fun twelveGbV73PlusPicksNpu() {
        for (arch in listOf(73, 75, 79, 81)) assertEquals("v$arch", DenseMode.NPU, NpuPolicy.tier(gb12, arch, skels).mode)
        assertEquals("12 GB, V75", NpuPolicy.tier(gb12, 75, skels).why)
    }

    @Test fun eightGbPicksCpuWhateverTheChip() {
        for (arch in listOf(0, 69, 73, 75, 79, 81, 85)) {
            val t = NpuPolicy.tier(gb8, arch, skels)
            assertEquals("v$arch", DenseMode.CPU, t.mode)
            assertEquals("under 12 GB, 7.4 GiB", t.why)
        }
        assertEquals(DenseMode.CPU, NpuPolicy.tier(NpuPolicy.CUT_12GB_KB - 1, 73, skels).mode)
        assertEquals(DenseMode.NPU, NpuPolicy.tier(NpuPolicy.CUT_12GB_KB, 73, skels).mode)
    }

    @Test fun archTable() {
        val want = mapOf(69 to DenseMode.CPU, 73 to DenseMode.NPU, 75 to DenseMode.NPU, 79 to DenseMode.NPU, 81 to DenseMode.NPU, 85 to DenseMode.CPU)
        for ((arch, mode) in want) {
            assertEquals("16 GB v$arch", mode, NpuPolicy.tier(phone3, arch, skels).mode)
            assertEquals("12 GB v$arch", mode, NpuPolicy.tier(gb12, arch, skels).mode)
        }
        assertEquals("neural chip V69 is older than V73", NpuPolicy.tier(phone3, 69, skels).why)
        assertEquals("no NPU library for V85 in this app", NpuPolicy.tier(phone3, 85, skels).why)
    }

    @Test fun unknownArchOrTimeoutPicksCpu() {
        assertEquals("neural chip unknown", NpuPolicy.tier(phone3, 0, skels).why)
        assertEquals(DenseMode.CPU, NpuPolicy.tier(phone3, 0, skels).mode)
        assertEquals("neural chip query timed out", NpuPolicy.tier(phone3, NpuPolicy.ARCH_TIMEOUT, skels).why)
        assertEquals(DenseMode.CPU, NpuPolicy.tier(phone3, NpuPolicy.ARCH_TIMEOUT, skels).mode)
    }

    @Test fun missingSkelPicksCpu() {
        val t = NpuPolicy.tier(phone3, 73, setOf(75, 79, 81))
        assertEquals(DenseMode.CPU, t.mode)
        assertEquals("no NPU library for V73 in this app", t.why)
        assertEquals(DenseMode.CPU, NpuPolicy.tier(phone3, 79, emptySet()).mode)
    }

    @Test fun unknownMemoryPicksCpu() {
        assertEquals(DenseMode.CPU, NpuPolicy.tier(0, 73, skels).mode)
        assertEquals("memory size unknown", NpuPolicy.tier(0, 73, skels).why)
    }

    // ---- setting over the pick, and the check record ----

    private val passed = CheckRecord(true, "2026-12-21", 0.2f, 1, 16, 9800, "")
    private val failed = CheckRecord(false, "2026-12-21", 9.1f, 12, 16, 9100, "position 1: CPU word is NPU choice 40, 9.10 below the top")

    private fun plan(s: NeuralChip, mem: Long, arch: Int, rec: CheckRecord?, sk: Set<Int> = skels) =
        NpuPolicy.plan(s, NpuPolicy.tier(mem, arch, sk), arch, sk, rec)

    @Test fun autoNeedsAPassedCheck() {
        assertEquals(DensePlan(DenseMode.NPU, true, "NPU (auto: 16 GB, V73, check pending)"), plan(NeuralChip.AUTO, phone3, 73, null))
        assertEquals(DensePlan(DenseMode.NPU, false, "NPU (auto: 16 GB, V73, check passed 2026-12-21)"), plan(NeuralChip.AUTO, phone3, 73, passed))
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (auto: NPU check failed 2026-12-21)"), plan(NeuralChip.AUTO, phone3, 73, failed))
    }

    @Test fun autoOnSmallPhoneNeverChecks() {
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (auto: under 12 GB, 7.4 GiB)"), plan(NeuralChip.AUTO, gb8, 73, null))
        assertEquals(DenseMode.CPU, plan(NeuralChip.AUTO, gb8, 73, passed).mode) // an old pass does not override the tier
    }

    @Test fun cpuSettingWins() {
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (CPU setting)"), plan(NeuralChip.CPU, phone3, 73, passed))
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (CPU setting)"), plan(NeuralChip.CPU, phone3, 73, null))
    }

    @Test fun npuSettingStillNeedsAPassedCheck() {
        // forced NPU skips the memory tier, not the check
        assertEquals(DensePlan(DenseMode.NPU, true, "NPU (NPU setting, V73, check pending)"), plan(NeuralChip.NPU, gb8, 73, null))
        assertEquals(DensePlan(DenseMode.NPU, false, "NPU (NPU setting, V73, check passed 2026-12-21)"), plan(NeuralChip.NPU, phone3, 73, passed))
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (NPU setting: NPU check failed 2026-12-21)"), plan(NeuralChip.NPU, phone3, 73, failed))
    }

    @Test fun npuSettingOnAChipWithoutNpuSupportStaysOnCpu() {
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (NPU setting, but neural chip V69 is older than V73)"), plan(NeuralChip.NPU, phone3, 69, null))
        assertEquals(DenseMode.CPU, plan(NeuralChip.NPU, phone3, 0, null).mode)
        assertEquals(DenseMode.CPU, plan(NeuralChip.NPU, phone3, NpuPolicy.ARCH_TIMEOUT, passed).mode)
        assertEquals(DenseMode.CPU, plan(NeuralChip.NPU, phone3, 85, null).mode)
        assertEquals(DenseMode.CPU, plan(NeuralChip.NPU, phone3, 73, null, setOf(75)).mode)
    }

    @Test fun settingParse() {
        assertEquals(NeuralChip.AUTO, NeuralChip.parse("auto"))
        assertEquals(NeuralChip.CPU, NeuralChip.parse("CPU"))
        assertEquals(NeuralChip.NPU, NeuralChip.parse(" Npu "))
        assertNull(NeuralChip.parse("gpu"))
        assertNull(NeuralChip.parse("1"))
        assertNull(NeuralChip.parse(""))
        assertNull(NeuralChip.parse(null))
    }

    // ---- the same-next-word comparison ----

    /** a position where the CPU's word has NPU rank [rank] and sits [gap] below the NPU's top logit */
    private fun pos(rank: Int, gap: Float, top: Float = 25f): CheckPosition {
        val cpuId = 1000
        val ids = IntArray(NpuPolicy.TOP_K) { if (it == rank) cpuId else 2000 + it }
        val logits = FloatArray(NpuPolicy.TOP_K) { top - it * 0.01f }
        if (rank in 0 until NpuPolicy.TOP_K) logits[rank] = top - gap
        return CheckPosition(cpuId, top - gap, rank, ids, logits)
    }

    private fun sixteen(vararg special: Pair<Int, CheckPosition>): List<CheckPosition> {
        val m = special.toMap()
        return List(16) { m[it] ?: pos(0, 0f) }
    }

    @Test fun allTopChoicesPass() {
        val v = NpuPolicy.judge(sixteen())
        assertTrue(v.pass)
        assertEquals(0f, v.maxGap)
        assertEquals(0, v.offTop)
        assertEquals(16, v.positions)
    }

    @Test fun nearTieWithinMarginPasses() {
        val v = NpuPolicy.judge(sixteen(4 to pos(1, 0.3f), 9 to pos(2, NpuPolicy.MARGIN)))
        assertTrue(v.reason, v.pass)
        assertEquals(2, v.offTop)
        assertEquals(NpuPolicy.MARGIN, v.maxGap)
    }

    @Test fun gapOverMarginFails() {
        val v = NpuPolicy.judge(sixteen(7 to pos(1, NpuPolicy.MARGIN + 0.01f)))
        assertFalse(v.pass)
        assertTrue(v.reason, v.reason.startsWith("position 8: CPU word is NPU choice 2"))
    }

    @Test fun outsideTopThreeFailsEvenWhenClose() {
        val v = NpuPolicy.judge(sixteen(3 to pos(3, 0.05f)))
        assertFalse(v.pass)
        assertTrue(v.reason, v.reason.startsWith("position 4: CPU word is NPU choice 4"))
    }

    @Test fun brokenBackendFailsByAWideMargin() {
        // what HMX on v73 looks like: the CPU's words far down the NPU's list at most positions
        val v = NpuPolicy.judge(List(16) { if (it % 4 == 0) pos(0, 0f) else pos(57, 9.5f) })
        assertFalse(v.pass)
        assertEquals(12, v.offTop)
        assertEquals(9.5f, v.maxGap)
    }

    @Test fun nonFiniteScoresFail() {
        val nan = CheckPosition(1000, Float.NaN, 0, intArrayOf(1000, 1, 2), floatArrayOf(Float.NaN, Float.NaN, Float.NaN))
        val v = NpuPolicy.judge(sixteen(5 to nan))
        assertFalse(v.pass)
        assertEquals(Float.POSITIVE_INFINITY, v.maxGap)
        assertEquals("position 6: the NPU gave no finite scores", v.reason)
        val inf = CheckPosition(1000, 20f, 0, intArrayOf(5, 1, 2), floatArrayOf(Float.POSITIVE_INFINITY, 1f, 0f))
        assertFalse(NpuPolicy.judge(sixteen(0 to inf)).pass)
    }

    @Test fun tooFewPositionsFail() {
        assertFalse(NpuPolicy.judge(emptyList()).pass)
        val v = NpuPolicy.judge(List(NpuPolicy.MIN_POSITIONS - 1) { pos(0, 0f) })
        assertFalse(v.pass)
        assertEquals("only 7 positions compared (need 8)", v.reason)
        assertTrue(NpuPolicy.judge(List(NpuPolicy.MIN_POSITIONS) { pos(0, 0f) }).pass)
    }

    @Test fun scoreRowsParse() {
        // two positions, k = 3: logit, rank, then (id, logit) x 3
        val rows = floatArrayOf(
            27.5f, 0f, 818f, 27.5f, 14521f, 19f, 10450f, 18.9f,
            23.1f, 1f, 2779f, 23.3f, 1547f, 23.1f, 13336f, 17.8f,
        )
        val ps = NpuPolicy.positions(intArrayOf(818, 1547), rows)
        assertEquals(2, ps.size)
        assertEquals(818, ps[0].cpuId); assertEquals(0, ps[0].rank); assertEquals(14521, ps[0].topIds[1])
        assertEquals(1, ps[1].rank); assertEquals(2779, ps[1].topIds[0]); assertEquals(23.3f, ps[1].topLogits[0])
        val v = NpuPolicy.judge(ps, minPositions = 2)
        assertTrue(v.pass)
        assertEquals(1, v.offTop)
        assertEquals(0.2f, v.maxGap, 1e-4f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun scoreRowsOfTheWrongSizeThrow() {
        NpuPolicy.positions(intArrayOf(1, 2), FloatArray(9))
    }

    // ---- remembered results ----

    @Test fun recordRoundTrip() {
        for (r in listOf(passed, failed, failed.copy(maxGap = Float.POSITIVE_INFINITY, reason = "tab\there"))) {
            val back = CheckRecord.decode(r.encode())!!
            assertEquals(r.copy(reason = r.reason.replace('\t', ' ')), back)
        }
    }

    @Test fun badRecordsDecodeToNull() {
        assertNull(CheckRecord.decode(null))
        assertNull(CheckRecord.decode(""))
        assertNull(CheckRecord.decode("maybe\t2026-12-21\t0.1\t0\t16\t100\t"))
        assertNull(CheckRecord.decode("pass\t2026-12-21\tx\t0\t16\t100\t"))
        assertNull(CheckRecord.decode("pass\t2026-12-21\t0.1\t0\t16\t100"))
    }

    @Test fun recordSummary() {
        assertEquals("passed 2026-12-21 in 9.8 s: CPU word = NPU top choice at 15 of 16 positions, max gap 0.20", passed.summary())
    }
}
