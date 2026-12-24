package dev.moeflash.engine

import android.app.ApplicationExitInfo
import java.util.Locale
import kotlin.math.max

// Where a dense model runs, and the NPU first-load check. Pure Kotlin (no Android calls, only constants): JVM unit tests in src/test.

/** "Neural chip" setting for dense models: AUTO picks by tier ([NpuPolicy.tier]); CPU and NPU override the pick. */
enum class NeuralChip {
    AUTO, CPU, NPU;

    val label get() = if (this == AUTO) "Auto" else name

    companion object {
        /** "auto", "cpu" or "npu" in any case; null for anything else */
        fun parse(s: String?): NeuralChip? = entries.firstOrNull { it.name.equals(s?.trim(), ignoreCase = true) }
    }
}

/** Where a dense model runs. Stream 2 adds a split mode for the 16 GB class (graphics chip reads the prompt, NPU writes
 *  the reply); [NpuPolicy.tier] is the one place that would return it. */
enum class DenseMode { CPU, NPU }

/** Memory class from MemTotal. A phone reports less than its nominal size: 8 GB ~7.2-7.6 GiB, 12 GB ~10.8-11.5 GiB,
 *  16 GB ~14.5-15.3 GiB. */
enum class MemClass(val label: String) { UNKNOWN("memory size unknown"), UNDER_12GB("under 12 GB"), GB12("12 GB"), GB16("16 GB") }

data class TierPick(val mode: DenseMode, val memClass: MemClass, val why: String)

/** What a load of a dense model does: the device, whether the first-load check runs first, and the status text. */
data class DensePlan(val mode: DenseMode, val runCheck: Boolean, val why: String)

/** Effective chat-state (KV cache) parameters for a load: context length and whether 8-bit KV is used. */
data class ChatStateConfig(val contextTokens: Int, val chatState8bit: Boolean)

/** Result of the dense-model pre-load memory check. */
data class DenseMemCheck(val fits: Boolean, val residentKb: Long, val headroomKb: Long, val requiredKb: Long)

/** One compared position of the check: the CPU's id and the NPU's scores for it (one row of nativeScore). rank: NPU
 *  logits strictly above the CPU id's; ties: other ids with exactly the same NPU logit as the CPU id. */
class CheckPosition(val cpuId: Int, val logit: Float, val rank: Int, val ties: Int, val topIds: IntArray, val topLogits: FloatArray)

/** offTop: positions where the CPU's id is not the NPU's top choice; maxGap: largest NPU top logit minus the logit
 *  of the CPU's id (0 when every position is the top choice, infinite if the NPU gave a NaN or inf). */
data class CheckVerdict(val pass: Boolean, val maxGap: Float, val offTop: Int, val positions: Int, val reason: String)

/** A remembered check verdict, one per device + model + app key (SharedPreferences "npu_check"). A crash during the
 *  check is not kept here but by [NpuRunGuard] (its marker covers the check, NPU loads and replies alike). */
data class CheckRecord(
    val pass: Boolean, val date: String, val maxGap: Float, val offTop: Int, val positions: Int, val ms: Long, val reason: String,
) {
    fun encode(): String =
        listOf(if (pass) "pass" else "fail", date, maxGap, offTop, positions, ms, reason.replace(Regex("[\t\n]"), " ")).joinToString("\t")

    /** "passed 2026-12-21 in 9.8 s: CPU word = NPU top choice at 15 of 16 positions, max gap 0.31" */
    fun summary(): String =
        "${if (pass) "passed" else "failed"} $date in %.1f s: CPU word = NPU top choice at %d of %d positions, max gap %.2f%s"
            .format(Locale.ROOT, ms / 1000.0, positions - offTop, positions, maxGap, if (reason.isEmpty()) "" else "; $reason")

    companion object {
        /** null for a missing or unreadable record (the check then runs again). An older build's "pending" record (its
         *  check's crash marker) is null too: the check runs again, now under [NpuRunGuard]. */
        fun decode(s: String?): CheckRecord? {
            val f = s?.split('\t') ?: return null
            if (f.size != 7 || f[0] !in setOf("pass", "fail")) return null
            return CheckRecord(f[0] == "pass", f[1], f[2].toFloatOrNull() ?: return null, f[3].toIntOrNull() ?: return null,
                f[4].toIntOrNull() ?: return null, f[5].toLongOrNull() ?: return null, f[6])
        }
    }
}

object NpuPolicy {
    /** at or above: the 12 GB class (10.5 GiB in kB); below: CPU */
    const val CUT_12GB_KB = 11_010_048L
    /** at or above: the 16 GB class (13.5 GiB in kB). A 12 GB phone has at most 12 GiB of RAM, so its MemTotal is always
     *  below 12 GiB; a 16 GB phone reports about 14.5-15.3 GiB (Phone 3: 14.83 GiB) after firmware carve-outs. */
    const val CUT_16GB_KB = 14_155_776L
    /** Auto's reason on a 12 GB phone (user decision 2026-12-21: memory pressure, so the NPU is opt-in there) */
    const val OPT_IN_12GB = "12 GB phone: the neural chip is opt-in here (memory is tight); set Neural chip to NPU to use it"
    /** oldest Hexagon version the NPU code supports */
    const val MIN_ARCH = 73
    /** arch value when the DSP version query did not answer in time */
    const val ARCH_TIMEOUT = -1

    /** Part of every check record's key: bump it on any change to the check (how it runs or judges, MARGIN, TOP_K,
     *  CHECK_TOKENS, MIN_POSITIONS, the chat in EngineHost), so results of an older check are not reused.
     *  1: slice C (one batch). 2: prompt batch + one-token decode steps over a 189-token chat, ties fail, crash = fail.
     *  3: no verdict when the decode steps would stay below MIN_CHECK_CONTEXT; no NPU part when its crash marker is not saved. */
    const val CHECK_VERSION = 3
    /** greedy CPU tokens the check compares */
    const val CHECK_TOKENS = 16
    /** the CPU's word must be among the NPU's top TOP_K ... */
    const val TOP_K = 3
    /** ... and at most MARGIN logits below the NPU's top choice. Calibrated on Phone 3 (results/npu-s1c-20261221/calib):
     *  good NPU (HVX), 8 prompts: 0 of 128 positions off the top at 16 words; at 64 words 5 of 512, largest gap 0.037; the
     *  same word's logit differs by up to 0.32 between CPU and NPU. HMX on (wrong text on v73): 125 of 128 off the top,
     *  124 outside the top 3, every prompt's largest gap 20.9 or more. */
    const val MARGIN = 1.0f
    /** fewer compared positions (the CPU ended its answer early): no verdict, the CPU for this process (EngineHost) */
    const val MIN_POSITIONS = 8
    /** the last decode step must reach this context, so the check runs the NPU's split-KV flash attention (it starts at
     *  4 active 64-token blocks, context 193; flash-attn-ops.c). A model whose chat tokenizes shorter gets no verdict. */
    const val MIN_CHECK_CONTEXT = 196

    /** ends in a row of a step that are not a clear crash before the NPU is off for that key ([NpuRunGuard]): stops (low
     *  memory, the user) in a check or a load, and unclear ends in any step. A crash: at once. */
    const val MAX_STOPS = 2
    /** an exit record this much older than the marker still counts (the clock may be set back meanwhile, e.g. by network
     *  time). Pids are reused, but the newest record wins, so an older process's record matters only when ours is missing. */
    const val CLOCK_SLACK_MS = 60_000L
    /** how a user gets the NPU back after a crash; the status line and the docs say it */
    const val NPU_BACK = "To use the NPU again, tap Re-run NPU check."

    const val MIN_CONTEXT_TOKENS = 512
    const val NPU_DEFAULT_CONTEXT_TOKENS = 4096
    const val NPU_MAX_CONTEXT_TOKENS = 8192
    const val CPU_DEFAULT_CONTEXT_8BIT = 16384
    const val CPU_DEFAULT_CONTEXT_16BIT = 4096
    const val CPU_MAX_CONTEXT_TOKENS = 32768

    /** pools up to this size mean a low-memory phone (the 8 GB profile): Q2_K head screen and CPU dense no-repack */
    const val SMALL_POOL_MIB = 1536
    /** CPU repacked dense model headroom: the memory guard's floor (#17) */
    const val CPU_DENSE_HEADROOM_KB = 1_000_000L
    /** NPU dense model headroom: main's headroom for the NPU copy */
    const val NPU_DENSE_HEADROOM_KB = 1_500_000L

    /** Effective context size and KV-cache type for a load (Rule 2).
     *  - [forNpu] = true (an NPU load, or the CPU reference of the NPU first-load check): always 16-bit chat state
     *    and 4,096 default context, even when [chatState8bit] is on; an explicit user context still counts, clamped
     *    to 512..8,192 (main's old NPU limit).
     *  - [forNpu] = false (CPU dense load, MoE load, or CPU fallback after NPU refusal / check failure / load failure):
     *    normal CPU settings ([chatState8bit], default 16,384 for 8-bit or 4,096 for 16-bit, max 32,768). */
    fun chatStateForLoad(forNpu: Boolean, chatState8bit: Boolean, explicitContextTokens: Int?): ChatStateConfig =
        if (forNpu) {
            val ctx = (explicitContextTokens ?: NPU_DEFAULT_CONTEXT_TOKENS).coerceIn(MIN_CONTEXT_TOKENS, NPU_MAX_CONTEXT_TOKENS)
            ChatStateConfig(ctx, false)
        } else {
            val def = if (chatState8bit) CPU_DEFAULT_CONTEXT_8BIT else CPU_DEFAULT_CONTEXT_16BIT
            val ctx = (explicitContextTokens ?: def).coerceIn(MIN_CONTEXT_TOKENS, CPU_MAX_CONTEXT_TOKENS)
            ChatStateConfig(ctx, chatState8bit)
        }

    /** pools from this size mean a phone with memory to spare (the 16 GB profile) */
    const val FULL_POOL_MIB = 4096

    /** Chat state of a MoE load. With nothing chosen, a phone with memory to spare that reads long prompts on the GPU
     *  keeps the 16-bit state, with the 16k context: with the 8-bit one the GPU read a 2,740-token prompt at 38 instead
     *  of 59 tok/s (Phone 3, 26B). Otherwise, or when the user chose, the normal CPU rule. */
    fun moeChatState(choice8bit: Boolean?, explicitContextTokens: Int?, gpuPromptReady: Boolean, poolMib: Int): ChatStateConfig =
        if (choice8bit == null && gpuPromptReady && poolMib >= FULL_POOL_MIB) {
            ChatStateConfig((explicitContextTokens ?: CPU_DEFAULT_CONTEXT_8BIT).coerceIn(MIN_CONTEXT_TOKENS, CPU_MAX_CONTEXT_TOKENS), false)
        } else {
            chatStateForLoad(forNpu = false, choice8bit ?: true, explicitContextTokens)
        }

    /** Whether a dense model loads without weight repacking (MOEFLASH_DENSE_NO_REPACK / -nr; Rule 3).
     *  Applies only to CPU loads in the 8 GB profile ([poolMib] <= [SMALL_POOL_MIB]); never to an NPU load. */
    fun denseNoRepack(forNpu: Boolean, poolMib: Int): Boolean = !forNpu && poolMib <= SMALL_POOL_MIB

    /** Combined dense-model pre-load memory check (#17 + #20; Rule 3).
     *  [sparseMib]: MiB of per_layer_token_embd tensors (nativeModelInfo[2]), mapped from the file on both CPU (#17)
     *  and NPU (#20); subtracted once from [fileBytes] to get the resident copy.
     *  Headroom: [NPU_DENSE_HEADROOM_KB] (1.5 GB, main) for the NPU copy; 0 for CPU without weight repacking
     *  (8 GB profile); [CPU_DENSE_HEADROOM_KB] (1.0 GB, #17) for repacked CPU loads. */
    fun denseMemoryCheck(fileBytes: Long, sparseMib: Int, forNpu: Boolean, poolMib: Int, memAvailableKb: Long): DenseMemCheck {
        val fileKb = (fileBytes / 1024L).coerceAtLeast(0L)
        val sparseKb = (sparseMib.coerceAtLeast(0) * 1024L).coerceAtMost(fileKb)
        val residentKb = fileKb - sparseKb
        val headroomKb = when {
            forNpu -> NPU_DENSE_HEADROOM_KB
            denseNoRepack(forNpu = false, poolMib = poolMib) -> 0L
            else -> CPU_DENSE_HEADROOM_KB
        }
        val requiredKb = residentKb + headroomKb
        return DenseMemCheck(requiredKb <= memAvailableKb, residentKb, headroomKb, requiredKb)
    }

    /** What an ApplicationExitInfo reason and status say about the NPU step that was running:
     *  - CRASH: a native crash (a DSP fault aborts the process: CRASH_NATIVE, or a signal other than 9);
     *  - STOP: Android or the user ended it (low memory, a force stop, an update, a permission change; signal 9 is how a
     *    low-memory kill looks where Android does not report it as LOW_MEMORY);
     *  - UNCLEAR: anything else (a Java crash, an ANR, the app's own exit, unknown): maybe not the NPU at all. */
    fun endKind(reason: Int, status: Int): EndKind = when (reason) {
        ApplicationExitInfo.REASON_CRASH_NATIVE -> EndKind.CRASH
        ApplicationExitInfo.REASON_SIGNALED -> if (status == 9) EndKind.STOP else EndKind.CRASH
        ApplicationExitInfo.REASON_LOW_MEMORY, ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED,
        ApplicationExitInfo.REASON_PERMISSION_CHANGE, ApplicationExitInfo.REASON_DEPENDENCY_DIED, ApplicationExitInfo.REASON_OTHER,
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE, ApplicationExitInfo.REASON_FREEZER, ApplicationExitInfo.REASON_PACKAGE_STATE_CHANGE,
        ApplicationExitInfo.REASON_PACKAGE_UPDATED -> EndKind.STOP
        else -> EndKind.UNCLEAR
    }

    /** "low memory" for the status line; numbers only for reasons without a plain name */
    fun reasonName(reason: Int, status: Int): String = when (reason) {
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "native crash, signal $status"
        ApplicationExitInfo.REASON_SIGNALED -> if (status == 9) "killed (signal 9)" else "signal $status"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "low memory"
        ApplicationExitInfo.REASON_CRASH -> "Java crash"
        ApplicationExitInfo.REASON_ANR -> "not responding (ANR)"
        ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED -> "stopped by the user"
        ApplicationExitInfo.REASON_EXIT_SELF -> "the app exited"
        ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "a permission changed"
        ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "a process it depends on died"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "too much resource use"
        ApplicationExitInfo.REASON_FREEZER -> "stopped while frozen"
        ApplicationExitInfo.REASON_PACKAGE_UPDATED, ApplicationExitInfo.REASON_PACKAGE_STATE_CHANGE -> "the app was updated or changed"
        ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "failed to start"
        ApplicationExitInfo.REASON_OTHER -> "ended by the system"
        else -> "unknown end (reason $reason)"
    }

    /** How the process of a leftover [m] ended. [bootNow]: this boot's count (-1 = unknown). [ends]: Android's exit
     *  records of m.pid (null = could not ask); they survive a restart. The newest record from after the marker (less
     *  [CLOCK_SLACK_MS]) decides ([endKind]). None: UNCLEAR, "the phone restarted" if the boot changed (its battery ran out,
     *  or an NPU fault took the phone down: so it counts in every step, a reply too). */
    fun runEnd(m: RunMarker, bootNow: Int, ends: List<ProcessEnd>?): RunEnd {
        val e = ends.orEmpty().filter { it.timestampMs >= m.startMs - CLOCK_SLACK_MS }.maxByOrNull { it.timestampMs }
        if (e != null) return RunEnd(endKind(e.reason, e.status), reasonName(e.reason, e.status))
        if (m.boot >= 0 && bootNow >= 0 && m.boot != bootNow) return RunEnd(EndKind.UNCLEAR, "the phone restarted")
        return RunEnd(EndKind.UNCLEAR, if (ends == null) "Android's exit records could not be read" else "Android has no exit record of it")
    }

    fun memClass(memTotalKb: Long): MemClass = when {
        memTotalKb <= 0 -> MemClass.UNKNOWN
        memTotalKb < CUT_12GB_KB -> MemClass.UNDER_12GB
        memTotalKb < CUT_16GB_KB -> MemClass.GB12
        else -> MemClass.GB16
    }

    /** null if the NPU can run here, else why not. skels: Hexagon versions with a DSP library in the app. */
    fun npuBlocker(arch: Int, skels: Set<Int>): String? = when {
        arch == ARCH_TIMEOUT -> "neural chip query timed out"
        arch <= 0 -> "neural chip unknown"
        arch < MIN_ARCH -> "neural chip V$arch is older than V$MIN_ARCH"
        arch !in skels -> "no NPU library for V$arch in this app"
        else -> null
    }

    /** Auto pick: under 12 GB (or memory unknown), or no usable neural chip -> CPU; 12 GB class -> CPU (the NPU is opt-in
     *  there, user decision 2026-12-21: the check's CPU step left ~87 MB of margin under 12 GB-level memory pressure);
     *  16 GB class with V73+ -> NPU. */
    fun tier(memTotalKb: Long, arch: Int, skels: Set<Int>): TierPick {
        val mc = memClass(memTotalKb)
        when (mc) {
            MemClass.UNKNOWN -> return TierPick(DenseMode.CPU, mc, mc.label)
            MemClass.UNDER_12GB -> return TierPick(DenseMode.CPU, mc, "under 12 GB, %.1f GiB".format(Locale.ROOT, memTotalKb / 1048576.0))
            MemClass.GB12, MemClass.GB16 -> {}
        }
        npuBlocker(arch, skels)?.let { return TierPick(DenseMode.CPU, mc, it) }
        if (mc == MemClass.GB12) return TierPick(DenseMode.CPU, mc, OPT_IN_12GB)
        return TierPick(DenseMode.NPU, mc, "${mc.label}, V$arch") // stream 2: GB16 -> split
    }

    /** The setting over the tier pick; the NPU only after a passed check for this device + model + app ([record]).
     *  [sessionCpu]: why this process stays on the CPU for this key although no failed check is remembered (an NPU load
     *  failed after a passed check, or the check ended without a verdict); null = no such reason. [off]: why the NPU is
     *  off for this key after a crash or repeated stops ([NpuRunGuard.off]); null = it is not. */
    fun plan(setting: NeuralChip, tier: TierPick, arch: Int, skels: Set<Int>, record: CheckRecord?, sessionCpu: String? = null, off: String? = null): DensePlan {
        val via = when (setting) {
            NeuralChip.CPU -> return DensePlan(DenseMode.CPU, false, "CPU (CPU setting)")
            NeuralChip.AUTO ->
                if (tier.mode == DenseMode.CPU) return DensePlan(DenseMode.CPU, false, "CPU (auto: ${tier.why})") else "auto: ${tier.why}"
            NeuralChip.NPU ->
                npuBlocker(arch, skels)?.let { return DensePlan(DenseMode.CPU, false, "CPU (NPU setting, but $it)") } ?: "NPU setting, V$arch"
        }
        val who = if (setting == NeuralChip.AUTO) "auto" else "NPU setting"
        return when {
            off != null -> DensePlan(DenseMode.CPU, false, "CPU ($who: NPU off: $off)")
            record != null && !record.pass -> DensePlan(DenseMode.CPU, false, "CPU ($who: NPU check failed ${record.date})")
            sessionCpu != null -> DensePlan(DenseMode.CPU, false, "CPU ($who: $sessionCpu; NPU again after Load, a settings change or a restart)")
            record == null -> DensePlan(DenseMode.NPU, true, "NPU ($via, check pending)")
            else -> DensePlan(DenseMode.NPU, false, "NPU ($via, check passed ${record.date})")
        }
    }

    /** nativeScore's rows (MOEFLASH_SCORE_W(k) = 3 + 2k floats each: logit, rank, ties, k (id, logit) pairs) */
    fun positions(cpuIds: IntArray, scores: FloatArray, k: Int = TOP_K): List<CheckPosition> {
        val w = 3 + 2 * k
        require(scores.size == cpuIds.size * w) { "score rows: ${scores.size} floats for ${cpuIds.size} positions of $w" }
        return cpuIds.indices.map { i ->
            val o = i * w
            CheckPosition(cpuIds[i], scores[o], scores[o + 1].toInt(), scores[o + 2].toInt(),
                IntArray(k) { scores[o + 3 + 2 * it].toInt() }, FloatArray(k) { scores[o + 4 + 2 * it] })
        }
    }

    /** Pass if at every position the CPU's word is the NPU's clear top choice, or among its top [TOP_K] and at most
     *  [margin] logits below the top; and at least [minPositions] positions were compared. A clear top choice: rank 0,
     *  the NPU's first id is the CPU's, no other id has the same logit, and the top score is above the K-th (a flat row,
     *  e.g. an NPU that wrote nothing into zeroed buffers, or every logit saturated by the softcap, never passes). A
     *  tie with another word fails at any rank; so does a malformed row (negative rank or ties, no scores). */
    fun judge(ps: List<CheckPosition>, margin: Float = MARGIN, minPositions: Int = MIN_POSITIONS): CheckVerdict {
        var maxGap = 0f
        var off = 0
        var fail: String? = null
        for ((i, p) in ps.withIndex()) {
            val top = p.topLogits.firstOrNull() ?: Float.NaN
            val bad = when {
                p.topLogits.isEmpty() || p.topIds.size != p.topLogits.size || p.rank < 0 || p.ties < 0 -> "malformed score row"
                !p.logit.isFinite() || p.topLogits.any { !it.isFinite() } -> "the NPU gave no finite scores"
                else -> null
            }
            if (bad != null) {
                off++
                maxGap = Float.POSITIVE_INFINITY
                fail = fail ?: "position ${i + 1}: $bad"
                continue
            }
            val gap = top - p.logit
            val clearTop = p.rank == 0 && p.ties == 0 && p.topIds[0] == p.cpuId && (p.topLogits.size < 2 || top > p.topLogits.last())
            if (clearTop) continue
            off++
            maxGap = max(maxGap, gap)
            if (fail != null) continue
            fail = when { // the plainest reason first: far down the NPU's list, then a tie, a flat top, an odd row
                gap > margin || p.rank >= TOP_K -> "position ${i + 1}: CPU word is NPU choice ${p.rank + 1}, %.2f below the top".format(Locale.ROOT, gap)
                p.ties > 0 -> "position ${i + 1}: CPU word ties with ${p.ties} other word(s) on the NPU (%.2f)".format(Locale.ROOT, p.logit)
                p.topLogits.size >= 2 && top == p.topLogits.last() -> "position ${i + 1}: the NPU's top ${p.topLogits.size} scores are equal (%.2f)".format(Locale.ROOT, top)
                p.rank == 0 -> "position ${i + 1}: NPU rank 0 for the CPU word ${p.cpuId}, but its top choice is ${p.topIds[0]}"
                else -> null
            }
        }
        if (fail == null && ps.size < minPositions) fail = "only ${ps.size} positions compared (need $minPositions)"
        return CheckVerdict(fail == null, maxGap, off, ps.size, fail ?: "")
    }
}
