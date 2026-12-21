package dev.moeflash.engine

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Binder
import android.os.IBinder
import android.util.Log
import dev.moeflash.engine.core.R

/** Foreground service that exposes [EngineHost] over AIDL. */
class EngineService : Service() {
    private val binder = object : IEngineService.Stub() {
        override fun submit(req: Request, cb: IResultCallback): Long = EngineHost.submit(req, cb, Binder.getCallingUid())
        override fun cancel(jobId: Long) = EngineHost.cancel(jobId, Binder.getCallingUid())
        override fun status(): EngineStatus = EngineHost.status()
        override fun listModels(): Array<ModelInfo> = EngineHost.listModels()
    }
    private val onChange: () -> Unit = { if (foreground) getSystemService(NotificationManager::class.java).notify(NOTIF_ID, notification()) }
    private var foreground = false

    override fun onCreate() {
        super.onCreate()
        EngineHost.init(this)
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL, "Engine status", NotificationManager.IMPORTANCE_LOW))
        EngineHost.listeners += onChange
        // Become a started foreground service so the model outlives client bindings.
        try {
            startForegroundService(Intent(this, EngineService::class.java))
        } catch (e: Exception) {
            Log.w(EngineHost.TAG, "could not start in the foreground, running as a bound service only: $e")
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            EngineHost.requestUnload()
            foreground = false
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        try {
            startForeground(NOTIF_ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            foreground = true
        } catch (e: Exception) {
            Log.w(EngineHost.TAG, "startForeground refused: $e")
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent): IBinder = binder

    override fun onDestroy() {
        EngineHost.listeners -= onChange
        super.onDestroy()
    }

    private fun notification(): Notification {
        val s = EngineHost.status()
        val text = when {
            s.loading -> "Loading model"
            s.currentJobId != 0L -> "Generating (job ${s.currentJobId}, ${s.queueLength} waiting)"
            s.loaded -> "Model loaded, idle. %.1f tok/s last".format(s.lastDecodeTps)
            else -> "Model not loaded"
        }
        // opens whatever app hosts the engine (the engine-service app, or an app that embeds it)
        val open = packageManager.getLaunchIntentForPackage(packageName)
            ?.let { PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE) }
        val stop = PendingIntent.getService(this, 1, Intent(this, EngineService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_gem)
            .setContentTitle("moe-flash engine")
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .apply { if (open != null) setContentIntent(open) }
            .addAction(Notification.Action.Builder(null, "Unload and stop", stop).build())
            .build()
    }

    companion object {
        private const val CHANNEL = "engine"
        private const val NOTIF_ID = 1
        const val ACTION_STOP = "dev.moeflash.engine.STOP"
    }
}
