package dev.moeflash.engine

// Rules of the engine screen (MainActivity) that tests can reach. Pure Kotlin (no Android calls): JVM unit tests in src/test.

object ScreenRules {
    /** Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY (a constant, copied so the tests need no Android) */
    const val FLAG_LAUNCHED_FROM_HISTORY = 0x00100000

    /** Does onCreate act on the intent's adb extras? Not when the activity is re-created (a rotation, a theme change:
     *  [restored] = a saved state) or opened again from Recents (the old intent comes back): each would repeat the action,
     *  for example start another NPU check. */
    fun actOnCreate(restored: Boolean, intentFlags: Int): Boolean =
        !restored && intentFlags and FLAG_LAUNCHED_FROM_HISTORY == 0

    /** May an intent's npu_check extra (rerun, clear, force_fail, off) act? Only in debuggable builds: the activity is
     *  exported (it is the launcher), so in a release build any app could clear the check results or start a check. The
     *  Re-run NPU check button always works. */
    fun npuCheckHookAllowed(debuggable: Boolean): Boolean = debuggable

    /** What the Neural chip button says after a change. A dense model that is loaded moves at the next reply or Load
     *  (each job loads its model again when the device the plan picks has changed); nothing reloads before that. */
    fun chipNote(label: String): String = "Neural chip: $label. Applies at the next reply or Load (a loaded dense model reloads then)."

    /** What the Re-run NPU check button says */
    const val RECHECK_NOTE = "NPU check results and crash records cleared, so the NPU is tried again; a loaded dense model that would use the NPU reloads and checks now."
}
