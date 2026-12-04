package dev.moeflash.demokit

import android.content.Context
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel

/**
 * Owns the [Engine], a [CoroutineScope] and whatever state the app parks in it, and survives
 * configuration changes (rotation, light/dark switch, font size): the activity is recreated, the
 * holder is not, so a running generation keeps streaming into the new screen. When the activity
 * really finishes, the scope is cancelled (which cancels its jobs in the service) and the engine is
 * closed. Get it with [retainedEngine]; do not call `engine.close()` yourself.
 *
 * State kept with `remember { }` in a composable is still lost on a configuration change. Keep what
 * must survive in the holder: [generation] for the stream, [retained] for anything else (a
 * `mutableStateListOf` history, a `mutableStateOf` input, your own state class).
 */
class EngineHolder internal constructor(val engine: Engine, private val appContext: Context) : ViewModel() {
    /** Main-thread scope that lives as long as the holder. Launch work here, not in rememberCoroutineScope. */
    val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val values = HashMap<String, Any>()

    /** The [Generation] with this [key], created on first use. It runs in [scope], so it survives recreation. */
    fun generation(key: String = "main"): Generation = retained("dev.moeflash.demokit.generation:$key") { Generation(engine, scope) }

    /** The object stored under [key], created with [create] the first time. Must not hold the activity or a view. */
    @Suppress("UNCHECKED_CAST")
    fun <T : Any> retained(key: String, create: () -> T): T = synchronized(values) {
        values.getOrPut(key, create) as T
    }

    /** [dev.moeflash.demokit.awaitCoolEnough] without having to pass a context. */
    suspend fun awaitCoolEnough(
        maxStatus: Int = PowerManager.THERMAL_STATUS_LIGHT,
        maxBatteryTempC: Float = 42f,
        onWaiting: (ThermalState) -> Unit = {},
    ): ThermalState = awaitCoolEnough(appContext, maxStatus, maxBatteryTempC, onWaiting = onWaiting)

    override fun onCleared() {
        engine.close() // cancels every job of this engine that is running or queued in the service, then unbinds
        scope.cancel()
    }
}

/**
 * The activity's [EngineHolder]: the same instance before and after a configuration change, a new
 * one after the activity finished. [create] runs only when a new holder is made; by default it is
 * [engineFor], so `--ez fake true` on the launching intent selects the fake engine.
 */
fun ComponentActivity.retainedEngine(create: () -> Engine = { engineFor(this) }): EngineHolder {
    val app = applicationContext
    val factory = object : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T = EngineHolder(create(), app) as T
    }
    return ViewModelProvider(this, factory)[EngineHolder::class.java]
}
