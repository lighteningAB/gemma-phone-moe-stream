package dev.moeflash.demokit

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.State
import androidx.compose.runtime.produceState
import androidx.compose.ui.platform.LocalContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** How warm the phone is, read from the phone itself (works in fake mode and without the service). */
data class ThermalState(
    /** PowerManager.THERMAL_STATUS_*: 0 none, 1 light, 2 moderate, 3 severe, 4 critical, ... */
    val status: Int = 0,
    /** 0 if the phone does not report it */
    val batteryTempC: Float = 0f,
) {
    /** same thresholds as [EngineState.heat] */
    val heat: Heat
        get() = when {
            status >= 3 || batteryTempC >= 43f -> Heat.HOT
            status >= 1 || batteryTempC >= 38f -> Heat.WARM
            else -> Heat.COOL
        }

    /** "31.0 °C · cool" */
    val label: String get() = (if (batteryTempC > 0f) "${DemoLog.num(batteryTempC.toDouble(), 1)} °C · " else "") + heatLabel(heat)

    fun coolEnough(maxStatus: Int, maxBatteryTempC: Float): Boolean = status <= maxStatus && batteryTempC <= maxBatteryTempC
}

/** The current thermal status and battery temperature. Cheap; no permission needed. */
fun thermalState(context: Context): ThermalState {
    val app = context.applicationContext
    val status = runCatching { app.getSystemService(PowerManager::class.java).currentThermalStatus }.getOrDefault(0)
    val temp = runCatching {
        val i = app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        (i?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f
    }.getOrDefault(0f)
    return ThermalState(status, temp)
}

/** [thermalState] every [periodMs]. */
fun thermalFlow(context: Context, periodMs: Long = 5000): Flow<ThermalState> = flow {
    while (true) { emit(thermalState(context)); delay(periodMs) }
}

/** Thermal state as Compose state, refreshed every [periodMs] while on screen. */
@Composable
fun rememberThermalState(periodMs: Long = 5000): State<ThermalState> {
    val context = LocalContext.current.applicationContext
    return produceState(thermalState(context), context, periodMs) {
        thermalFlow(context, periodMs).collect { value = it }
    }
}

/**
 * Suspends until the phone is cool enough for the next job: thermal status at most [maxStatus]
 * and battery at most [maxBatteryTempC]. Returns at once if it already is. Use it between the
 * jobs of a batch; cancel the coroutine to stop waiting. [onWaiting] is called with every reading
 * that is still too warm (to show "cooling down, 41.5 °C"). With [timeoutMs] above 0 it gives up
 * after that time and returns the last reading; check [ThermalState.coolEnough] if that matters.
 */
suspend fun awaitCoolEnough(
    context: Context,
    maxStatus: Int = PowerManager.THERMAL_STATUS_LIGHT,
    maxBatteryTempC: Float = 42f,
    pollMs: Long = 5000,
    timeoutMs: Long = 0,
    onWaiting: (ThermalState) -> Unit = {},
): ThermalState {
    val start = System.nanoTime()
    while (true) {
        val t = thermalState(context)
        if (t.coolEnough(maxStatus, maxBatteryTempC)) return t
        if (timeoutMs > 0 && (System.nanoTime() - start) / 1_000_000 >= timeoutMs) return t
        onWaiting(t)
        delay(pollMs)
    }
}
