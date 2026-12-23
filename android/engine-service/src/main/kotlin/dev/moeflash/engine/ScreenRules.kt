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

    /** May an intent's adb extras (npu_check, action load/unload/set/..., the debug hooks) act? Only in debuggable builds:
     *  the activity is exported (it is the launcher), so in a release build any app could clear the check results, start
     *  a check, force the NPU on or point the engine at another model file. The buttons always work. */
    fun hooksAllowed(debuggable: Boolean): Boolean = debuggable

    /** What the Neural chip button says after a change. Dense models only; a loaded one moves at the next reply or Load
     *  if the setting changes where it runs (each job asks the plan again); nothing reloads before that. */
    fun chipNote(label: String): String = "Neural chip: $label. For dense models; applies at the next reply or Load."

    /** What the Re-run NPU check button says */
    const val RECHECK_NOTE = "NPU check results and crash records cleared. Where the setting picks the NPU, a loaded dense model reloads and checks now; otherwise at the next load."
}
