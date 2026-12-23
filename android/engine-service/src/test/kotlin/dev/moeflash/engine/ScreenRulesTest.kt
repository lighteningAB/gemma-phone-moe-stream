package dev.moeflash.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenRulesTest {
    @Test fun anIntentActsOnceNotAgainAfterARotation() {
        assertTrue("first start", ScreenRules.actOnCreate(restored = false, intentFlags = 0))
        assertFalse("re-created after a rotation", ScreenRules.actOnCreate(restored = true, intentFlags = 0))
        assertFalse("opened again from Recents", ScreenRules.actOnCreate(restored = false, intentFlags = ScreenRules.FLAG_LAUNCHED_FROM_HISTORY))
        assertEquals(0x00100000, ScreenRules.FLAG_LAUNCHED_FROM_HISTORY) // Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY
    }

    @Test fun otherAppsCannotClearOrRerunTheCheckInAReleaseBuild() {
        assertFalse(ScreenRules.npuCheckHookAllowed(debuggable = false))
        assertTrue(ScreenRules.npuCheckHookAllowed(debuggable = true))
    }

    @Test fun theNeuralChipButtonSaysWhenItApplies() {
        assertEquals("Neural chip: NPU. Applies at the next reply or Load (a loaded dense model reloads then).", ScreenRules.chipNote("NPU"))
        assertTrue(ScreenRules.RECHECK_NOTE.contains("crash records cleared"))
    }
}
