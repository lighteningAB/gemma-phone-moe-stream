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

    @Test fun twelveGbIsOptIn() {
        // user decision 2026-12-21: memory pressure, so Auto keeps 12 GB phones on the CPU; NPU only by the setting
        for (arch in listOf(73, 75, 79, 81)) assertEquals("v$arch", DenseMode.CPU, NpuPolicy.tier(gb12, arch, skels).mode)
        assertEquals(NpuPolicy.OPT_IN_12GB, NpuPolicy.tier(gb12, 75, skels).why)
        // a chip the NPU cannot run on says so, not "turn NPU on"
        assertEquals("neural chip V69 is older than V73", NpuPolicy.tier(gb12, 69, skels).why)
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (auto: ${NpuPolicy.OPT_IN_12GB})"), plan(NeuralChip.AUTO, gb12, 73, passed))
        assertEquals(DensePlan(DenseMode.NPU, true, "NPU (NPU setting, V73, check pending)"), plan(NeuralChip.NPU, gb12, 73, null))
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (NPU setting: NPU check failed 2026-12-21)"), plan(NeuralChip.NPU, gb12, 73, failed))
    }

    @Test fun twelveAndSixteenGbCutInMemTotal() {
        // a 12 GB phone has at most 12 GiB of RAM, so MemTotal can never reach 12 GiB, let alone the 13.5 GiB cut
        assertEquals(MemClass.GB12, NpuPolicy.memClass(gib(12.0)))
        assertEquals(DenseMode.CPU, NpuPolicy.tier(gib(12.0), 73, skels).mode)
        assertEquals(DenseMode.CPU, NpuPolicy.tier(NpuPolicy.CUT_16GB_KB - 1, 73, skels).mode)
        // a 16 GB phone reports less than 16 GiB (Phone 3: 14.83 GiB); carve-outs of up to ~2 GiB still land above the cut
        assertEquals(DenseMode.NPU, NpuPolicy.tier(phone3, 73, skels).mode)
        assertEquals(DenseMode.NPU, NpuPolicy.tier(gib(14.0), 73, skels).mode)
        assertEquals(DenseMode.NPU, NpuPolicy.tier(NpuPolicy.CUT_16GB_KB, 73, skels).mode)
    }

    @Test fun eightGbPicksCpuWhateverTheChip() {
        for (arch in listOf(0, 69, 73, 75, 79, 81, 85)) {
            val t = NpuPolicy.tier(gb8, arch, skels)
            assertEquals("v$arch", DenseMode.CPU, t.mode)
            assertEquals("under 12 GB, 7.4 GiB", t.why)
        }
        assertEquals(DenseMode.CPU, NpuPolicy.tier(NpuPolicy.CUT_12GB_KB - 1, 73, skels).mode)
        assertEquals(DenseMode.CPU, NpuPolicy.tier(NpuPolicy.CUT_12GB_KB, 73, skels).mode) // 12 GB: opt-in
    }

    @Test fun archTable() {
        val want = mapOf(69 to DenseMode.CPU, 73 to DenseMode.NPU, 75 to DenseMode.NPU, 79 to DenseMode.NPU, 81 to DenseMode.NPU, 85 to DenseMode.CPU)
        for ((arch, mode) in want) {
            assertEquals("16 GB v$arch", mode, NpuPolicy.tier(phone3, arch, skels).mode)
            assertEquals("12 GB v$arch", DenseMode.CPU, NpuPolicy.tier(gb12, arch, skels).mode) // opt-in
        }
        assertEquals("neural chip V69 is older than V73", NpuPolicy.tier(phone3, 69, skels).why)
        assertEquals("no NPU library for V85 in this app", NpuPolicy.tier(phone3, 85, skels).why)
    }

    @Test fun archValuesBetweenPackagedLibrariesPickCpu() {
        // the backend would open libggml-htp-v<arch>.so for any arch from 73 to 85; only 73, 75, 79 and 81 are packaged
        for (arch in listOf(74, 76, 77, 78, 80, 82, 83, 84)) {
            val t = NpuPolicy.tier(phone3, arch, skels)
            assertEquals("v$arch", DenseMode.CPU, t.mode)
            assertEquals("no NPU library for V$arch in this app", t.why)
            assertEquals("v$arch 12 GB", DenseMode.CPU, NpuPolicy.tier(gb12, arch, skels).mode)
            assertEquals("v$arch NPU setting", DensePlan(DenseMode.CPU, false, "CPU (NPU setting, but no NPU library for V$arch in this app)"),
                plan(NeuralChip.NPU, phone3, arch, passed))
        }
        assertEquals("neural chip V72 is older than V73", NpuPolicy.tier(phone3, 72, skels).why)
        assertEquals(DenseMode.CPU, plan(NeuralChip.NPU, phone3, 72, passed).mode)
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

    @Test fun npuOffAfterACrashWinsOverAPassedCheck() {
        val off = "the app crashed during an NPU reply (native crash, signal 6), 2026-12-23"
        for (s in listOf(NeuralChip.AUTO, NeuralChip.NPU)) {
            val p = NpuPolicy.plan(s, NpuPolicy.tier(phone3, 73, skels), 73, skels, passed, null, off)
            assertEquals(DensePlan(DenseMode.CPU, false, "CPU (${if (s == NeuralChip.AUTO) "auto" else "NPU setting"}: NPU off: $off)"), p)
        }
        assertEquals("CPU (CPU setting)", NpuPolicy.plan(NeuralChip.CPU, NpuPolicy.tier(phone3, 73, skels), 73, skels, passed, null, off).why)
    }

    @Test fun anOlderBuildsPendingRecordMeansTheCheckRunsAgain() {
        // check version 3 wrote "pending" before its NPU part; its crash marker is now NpuRunGuard's
        assertNull(CheckRecord.decode("pending\t2026-12-21\t0.0\t0\t0\t0\t"))
    }

    @Test fun sessionFallbackKeepsThisProcessOnTheCpu() {
        val why = "NPU load failed: boom"
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (auto: $why; NPU again after Load, a settings change or a restart)"),
            NpuPolicy.plan(NeuralChip.AUTO, NpuPolicy.tier(phone3, 73, skels), 73, skels, passed, why))
        // no record yet (the check ended without a verdict): no new check either
        assertEquals(DensePlan(DenseMode.CPU, false, "CPU (NPU setting: $why; NPU again after Load, a settings change or a restart)"),
            NpuPolicy.plan(NeuralChip.NPU, NpuPolicy.tier(phone3, 73, skels), 73, skels, null, why))
        // a remembered fail or crash still says so; the CPU setting and the tier are unchanged
        assertEquals("CPU (auto: NPU check failed 2026-12-21)", NpuPolicy.plan(NeuralChip.AUTO, NpuPolicy.tier(phone3, 73, skels), 73, skels, failed, why).why)
        assertEquals("CPU (CPU setting)", NpuPolicy.plan(NeuralChip.CPU, NpuPolicy.tier(phone3, 73, skels), 73, skels, passed, why).why)
        assertEquals("CPU (auto: under 12 GB, 7.4 GiB)", NpuPolicy.plan(NeuralChip.AUTO, NpuPolicy.tier(gb8, 73, skels), 73, skels, passed, why).why)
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
        return CheckPosition(cpuId, top - gap, rank, 0, ids, logits)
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
        val nan = CheckPosition(1000, Float.NaN, 0, 0, intArrayOf(1000, 1, 2), floatArrayOf(Float.NaN, Float.NaN, Float.NaN))
        val v = NpuPolicy.judge(sixteen(5 to nan))
        assertFalse(v.pass)
        assertEquals(Float.POSITIVE_INFINITY, v.maxGap)
        assertEquals("position 6: the NPU gave no finite scores", v.reason)
        val inf = CheckPosition(1000, 20f, 0, 0, intArrayOf(5, 1, 2), floatArrayOf(Float.POSITIVE_INFINITY, 1f, 0f))
        assertFalse(NpuPolicy.judge(sixteen(0 to inf)).pass)
    }

    @Test fun nanOnlyInTheCpuWordsLogitFails() {
        // NaN > x is false for every x, so a NaN logit counts no word above it: rank 0
        val p = CheckPosition(1000, Float.NaN, 0, 0, intArrayOf(1000, 2000, 2001), floatArrayOf(25f, 24f, 23f))
        val v = NpuPolicy.judge(sixteen(2 to p))
        assertFalse(v.pass)
        assertEquals("position 3: the NPU gave no finite scores", v.reason)
    }

    @Test fun flatRowFails() {
        // an NPU that wrote nothing into zeroed buffers: every logit 0, the CPU word "rank 0" tied with all others
        val zero = CheckPosition(1000, 0f, 0, 262_143, intArrayOf(0, 1, 2), floatArrayOf(0f, 0f, 0f))
        val v = NpuPolicy.judge(List(16) { zero })
        assertFalse(v.pass)
        assertEquals(16, v.offTop)
        assertEquals(0f, v.maxGap)
        assertEquals("position 1: CPU word ties with 262143 other word(s) on the NPU (0.00)", v.reason)
        // softcap saturated at +30 for many words
        val sat = CheckPosition(1000, 30f, 0, 41, intArrayOf(7, 1000, 9), floatArrayOf(30f, 30f, 30f))
        assertFalse(NpuPolicy.judge(sixteen(0 to sat)).pass)
        // a flat top K even if the row claims no ties (inconsistent row): no clear top choice
        val flat = CheckPosition(1000, 30f, 0, 0, intArrayOf(1000, 8, 9), floatArrayOf(30f, 30f, 30f))
        val vf = NpuPolicy.judge(sixteen(4 to flat))
        assertFalse(vf.pass)
        assertEquals("position 5: the NPU's top 3 scores are equal (30.00)", vf.reason)
    }

    @Test fun tiesFailAtAnyRank() {
        val atTop = CheckPosition(1000, 25f, 0, 1, intArrayOf(1000, 2000, 2001), floatArrayOf(25f, 25f, 24f))
        val v = NpuPolicy.judge(sixteen(6 to atTop))
        assertFalse(v.pass)
        assertEquals("position 7: CPU word ties with 1 other word(s) on the NPU (25.00)", v.reason)
        // second choice, within the margin, but tied with the third
        val second = CheckPosition(1000, 24.8f, 1, 1, intArrayOf(2000, 1000, 2001), floatArrayOf(25f, 24.8f, 24.8f))
        assertFalse(NpuPolicy.judge(sixteen(6 to second)).pass)
        // far down the list and tied: the rank is the reason given
        val far = CheckPosition(1000, 15.5f, 57, 2, intArrayOf(2000, 2001, 2002), floatArrayOf(25f, 24.8f, 24.7f))
        assertEquals("position 7: CPU word is NPU choice 58, 9.50 below the top", NpuPolicy.judge(sixteen(6 to far)).reason)
        // the same without the tie passes (near tie within the margin)
        val clean = CheckPosition(1000, 24.8f, 1, 0, intArrayOf(2000, 1000, 2001), floatArrayOf(25f, 24.8f, 24.7f))
        assertTrue(NpuPolicy.judge(sixteen(6 to clean)).pass)
    }

    @Test fun rankZeroNeedsTheCpuWordFirst() {
        val p = CheckPosition(1000, 25f, 0, 0, intArrayOf(2000, 1000, 3), floatArrayOf(25.5f, 25f, 24f))
        val v = NpuPolicy.judge(sixteen(1 to p))
        assertFalse(v.pass)
        assertEquals("position 2: NPU rank 0 for the CPU word 1000, but its top choice is 2000", v.reason)
    }

    @Test fun malformedRowsFail() {
        val negRank = CheckPosition(1000, 25f, -1, 0, intArrayOf(1000, 1, 2), floatArrayOf(25f, 24f, 23f))
        assertEquals("position 1: malformed score row", NpuPolicy.judge(sixteen(0 to negRank)).reason)
        assertFalse(NpuPolicy.judge(sixteen(0 to negRank)).pass)
        val negTies = CheckPosition(1000, 25f, 0, -3, intArrayOf(1000, 1, 2), floatArrayOf(25f, 24f, 23f))
        assertFalse(NpuPolicy.judge(sixteen(0 to negTies)).pass)
        val empty = CheckPosition(1000, 25f, 0, 0, IntArray(0), FloatArray(0))
        val v = NpuPolicy.judge(sixteen(15 to empty))
        assertFalse(v.pass)
        assertEquals(Float.POSITIVE_INFINITY, v.maxGap)
        assertEquals("position 16: malformed score row", v.reason)
        val short = CheckPosition(1000, 25f, 0, 0, intArrayOf(1000), floatArrayOf(25f, 24f))
        assertFalse(NpuPolicy.judge(sixteen(3 to short)).pass)
    }

    @Test fun tooFewPositionsFail() {
        assertFalse(NpuPolicy.judge(emptyList()).pass)
        val v = NpuPolicy.judge(List(NpuPolicy.MIN_POSITIONS - 1) { pos(0, 0f) })
        assertFalse(v.pass)
        assertEquals("only 7 positions compared (need 8)", v.reason)
        assertTrue(NpuPolicy.judge(List(NpuPolicy.MIN_POSITIONS) { pos(0, 0f) }).pass)
    }

    @Test fun scoreRowsParse() {
        // two positions, k = 3: logit, rank, ties, then (id, logit) x 3
        val rows = floatArrayOf(
            27.5f, 0f, 0f, 818f, 27.5f, 14521f, 19f, 10450f, 18.9f,
            23.1f, 1f, 0f, 2779f, 23.3f, 1547f, 23.1f, 13336f, 17.8f,
        )
        val ps = NpuPolicy.positions(intArrayOf(818, 1547), rows)
        assertEquals(2, ps.size)
        assertEquals(818, ps[0].cpuId); assertEquals(0, ps[0].rank); assertEquals(0, ps[0].ties); assertEquals(14521, ps[0].topIds[1])
        assertEquals(1, ps[1].rank); assertEquals(2779, ps[1].topIds[0]); assertEquals(23.3f, ps[1].topLogits[0])
        val v = NpuPolicy.judge(ps, minPositions = 2)
        assertTrue(v.pass)
        assertEquals(1, v.offTop)
        assertEquals(0.2f, v.maxGap, 1e-4f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun scoreRowsOfTheWrongSizeThrow() {
        NpuPolicy.positions(intArrayOf(1, 2), FloatArray(16)) // 2 rows of 9 floats needed
    }

    // ---- remembered results ----

    @Test fun recordRoundTrip() {
        for (r in listOf(passed, failed, failed.copy(maxGap = Float.POSITIVE_INFINITY, reason = "tab\there"), CheckRecord(false, "2026-12-21", 0f, 0, 0, 0, ""))) {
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

    // ---- Rule 2: NPU keeps 16-bit chat state and 4,096 default context (max 8,192 explicit); CPU uses normal settings ----

    @Test fun npuKeeps16BitAnd4kDefaultEvenWhen8BitIsOn() {
        assertEquals(ChatStateConfig(4096, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = null))
        assertEquals(ChatStateConfig(4096, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = false, explicitContextTokens = null))
    }

    @Test fun npuHonorsExplicitContextWithin8192Limit() {
        assertEquals(ChatStateConfig(2048, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = 2048))
        assertEquals(ChatStateConfig(6144, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = 6144))
        assertEquals(ChatStateConfig(8192, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = 8192))
        assertEquals(ChatStateConfig(8192, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = 16384))
        assertEquals(ChatStateConfig(512, false), NpuPolicy.chatStateForLoad(forNpu = true, chatState8bit = true, explicitContextTokens = 128))
    }

    @Test fun cpuUsesNormal8BitAnd16kSettingsWhenNpuRefusedOrFailed() {
        assertEquals(ChatStateConfig(16384, true), NpuPolicy.chatStateForLoad(forNpu = false, chatState8bit = true, explicitContextTokens = null))
        assertEquals(ChatStateConfig(4096, false), NpuPolicy.chatStateForLoad(forNpu = false, chatState8bit = false, explicitContextTokens = null))
        assertEquals(ChatStateConfig(24576, true), NpuPolicy.chatStateForLoad(forNpu = false, chatState8bit = true, explicitContextTokens = 24576))
        assertEquals(ChatStateConfig(32768, true), NpuPolicy.chatStateForLoad(forNpu = false, chatState8bit = true, explicitContextTokens = 65536))
    }

    // ---- MoE: a 16 GB phone that reads prompts on the GPU keeps 16-bit (the 8-bit state slows the GPU read) ----

    @Test fun moeAutoKeeps16BitOnlyWithGpuPromptAndFullPool() {
        assertEquals(ChatStateConfig(16384, false), NpuPolicy.moeChatState(null, null, gpuPromptReady = true, poolMib = 4096))
        assertEquals(ChatStateConfig(8192, false), NpuPolicy.moeChatState(null, 8192, gpuPromptReady = true, poolMib = 4096))
        assertEquals(ChatStateConfig(16384, true), NpuPolicy.moeChatState(null, null, gpuPromptReady = false, poolMib = 4096))
        assertEquals(ChatStateConfig(16384, true), NpuPolicy.moeChatState(null, null, gpuPromptReady = true, poolMib = 2048))
        assertEquals(ChatStateConfig(16384, true), NpuPolicy.moeChatState(null, null, gpuPromptReady = true, poolMib = 1024))
    }

    @Test fun moeUserChoiceWins() {
        assertEquals(ChatStateConfig(16384, true), NpuPolicy.moeChatState(true, null, gpuPromptReady = true, poolMib = 4096))
        assertEquals(ChatStateConfig(4096, false), NpuPolicy.moeChatState(false, null, gpuPromptReady = true, poolMib = 4096))
    }

    // ---- Rule 3: dense no-repack applies only to CPU in 8 GB profile; combined dense memory check ----

    @Test fun denseNoRepackAppliesOnlyToCpuIn8GbProfileNeverNpu() {
        assertTrue(NpuPolicy.denseNoRepack(forNpu = false, poolMib = 1024))
        assertTrue(NpuPolicy.denseNoRepack(forNpu = false, poolMib = NpuPolicy.SMALL_POOL_MIB))
        assertFalse(NpuPolicy.denseNoRepack(forNpu = false, poolMib = 2048))
        assertFalse(NpuPolicy.denseNoRepack(forNpu = false, poolMib = 4096))
        // Never on the NPU, even in the 8 GB profile
        assertFalse(NpuPolicy.denseNoRepack(forNpu = true, poolMib = 1024))
        assertFalse(NpuPolicy.denseNoRepack(forNpu = true, poolMib = NpuPolicy.SMALL_POOL_MIB))
        assertFalse(NpuPolicy.denseNoRepack(forNpu = true, poolMib = 4096))
    }

    @Test fun denseMemoryCheckSubtractsSparseOnceAndKeepsNpuHeadroom() {
        // E4B-like model: ~5.1 GiB file, ~2.3 GiB per_layer_token_embd -> ~2.8 GiB resident
        val fileBytes = 5100L * 1024 * 1024
        val sparseMib = 2300
        val expectedResidentKb = (5100L - 2300L) * 1024L // 2,867,200 kB (subtracted once, not twice)

        // NPU keeps main's 1.5 GB headroom even in an 8 GB profile (never 0 headroom, never 1.0 GB)
        val npu4g = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = true, poolMib = 4096, memAvailableKb = expectedResidentKb + 1_400_000L)
        assertEquals(expectedResidentKb, npu4g.residentKb)
        assertEquals(NpuPolicy.NPU_DENSE_HEADROOM_KB, npu4g.headroomKb)
        assertFalse("1.4 GB headroom is below NPU's 1.5 GB", npu4g.fits)

        val npuFits = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = true, poolMib = 1024, memAvailableKb = expectedResidentKb + 1_500_000L)
        assertEquals(expectedResidentKb, npuFits.residentKb)
        assertEquals(NpuPolicy.NPU_DENSE_HEADROOM_KB, npuFits.headroomKb)
        assertTrue("1.5 GB headroom fits on NPU even with 1024 MiB pool", npuFits.fits)

        // CPU normal profile (12/16 GB): 1.0 GB headroom (#17)
        val cpuNormalLow = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = false, poolMib = 2048, memAvailableKb = expectedResidentKb + 900_000L)
        assertEquals(NpuPolicy.CPU_DENSE_HEADROOM_KB, cpuNormalLow.headroomKb)
        assertFalse(cpuNormalLow.fits)
        val cpuNormalOk = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = false, poolMib = 2048, memAvailableKb = expectedResidentKb + 1_000_000L)
        assertTrue(cpuNormalOk.fits)

        // CPU 8 GB profile (no-repack): 0 headroom (#17)
        val cpu8gOk = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = false, poolMib = 1024, memAvailableKb = expectedResidentKb)
        assertEquals(0L, cpu8gOk.headroomKb)
        assertTrue(cpu8gOk.fits)
        val cpu8gLow = NpuPolicy.denseMemoryCheck(fileBytes, sparseMib, forNpu = false, poolMib = 1024, memAvailableKb = expectedResidentKb - 1)
        assertFalse(cpu8gLow.fits)
    }
}
