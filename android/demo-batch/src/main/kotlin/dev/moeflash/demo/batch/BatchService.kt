package dev.moeflash.demo.batch

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

/**
 * Keeps the batch alive while the activity is closed: a foreground service with a progress
 * notification and a partial wake lock. The work itself is [BatchHub]'s loop; this service starts
 * it and stops itself when the loop ends (done, paused, cancelled).
 */
class BatchService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var watcher: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var fake = false
    private var lastStartId = 0

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lastStartId = startId
        fake = intent?.getBooleanExtra(EXTRA_FAKE_RUN, false) ?: false
        createChannel()
        startForeground(NOTE_ID, build(BatchHub.state.value), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        if (wakeLock == null) {
            wakeLock = (getSystemService(POWER_SERVICE) as PowerManager)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "overnightbatch:run")
                .apply { setReferenceCounted(false); acquire(12 * 60 * 60 * 1000L) }
        }
        BatchHub.init(this, fake)
        BatchHub.launchLoop { if (!BatchHub.loopActive) finish() }
        if (watcher == null) watcher = scope.launch {
            val nm = getSystemService(NotificationManager::class.java)
            BatchHub.state.collectLatest { s ->
                nm.notify(NOTE_ID, build(s))
                delay(1_500) // at most one notification update per 1.5 s
            }
        }
        return START_NOT_STICKY
    }

    private fun finish() {
        val s = BatchHub.state.value
        stopForeground(STOP_FOREGROUND_REMOVE)
        // leave a quiet summary behind when the night's work is finished
        if (s.control == Control.DONE && s.run != null) {
            getSystemService(NotificationManager::class.java).notify(DONE_ID, build(s, ongoing = false))
        }
        // a start that arrived after this loop ended (a new batch) keeps the service running
        stopSelfResult(lastStartId)
    }

    override fun onDestroy() {
        watcher?.cancel()
        scope.cancel()
        wakeLock?.let { if (it.isHeld) it.release() }
        if (BatchHub.loopActive) BatchHub.pause()
        super.onDestroy()
    }

    private fun createChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        if (nm.getNotificationChannel(CHANNEL) == null) {
            nm.createNotificationChannel(NotificationChannel(CHANNEL, "Batch progress", NotificationManager.IMPORTANCE_LOW).apply {
                description = "Progress of the overnight batch"
                setShowBadge(false)
            })
        }
    }

    private fun build(s: BatchState, ongoing: Boolean = true): Notification {
        val run = s.run
        val open = PendingIntent.getActivity(this, 0,
            Intent(this, MainActivity::class.java).putExtra("fake", s.fake).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val title = when {
            run == null -> "Overnight batch"
            !ongoing -> "Batch finished · ${run.done} of ${run.items.size} notes"
            else -> "${run.job.title} · ${run.done} of ${run.items.size}"
        }
        val text = when {
            run == null -> "Starting"
            !ongoing -> "${run.failed} failed · ${formatTokens(run.tokens)} tokens. Tap to browse and export."
            s.wait == Wait.Charger -> "Waiting for the charger"
            s.wait == Wait.Cooling -> "Phone is hot · waiting to cool down"
            s.wait is Wait.Engine -> "Engine unavailable · retrying"
            run.msPerItem > 0 -> "%.0f notes/hour · done about %s".format(run.itemsPerHour, clockIn(run.etaMs))
            else -> "Working on the first note"
        }
        val b = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_batch)
            .setContentTitle(title).setContentText(text)
            .setContentIntent(open).setOngoing(ongoing).setOnlyAlertOnce(true)
            .setCategory(Notification.CATEGORY_PROGRESS)
            .setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
        if (ongoing && run != null) b.setProgress(run.items.size, run.done + run.failed, false)
        if (!ongoing) b.setAutoCancel(true)
        return b.build()
    }

    companion object {
        private const val CHANNEL = "batch"
        private const val NOTE_ID = 7
        private const val DONE_ID = 8
        private const val EXTRA_FAKE_RUN = "fake_run"

        fun start(context: Context, fake: Boolean) {
            context.startForegroundService(Intent(context, BatchService::class.java).putExtra(EXTRA_FAKE_RUN, fake))
        }
    }
}

fun formatTokens(n: Int): String = when {
    n >= 10_000 -> "%.0fk".format(n / 1000.0)
    n >= 1_000 -> "%.1fk".format(n / 1000.0)
    else -> n.toString()
}

/** Wall-clock time [ms] from now, "02:40". */
fun clockIn(ms: Long): String {
    val c = java.util.Calendar.getInstance().apply { timeInMillis = System.currentTimeMillis() + ms }
    return "%02d:%02d".format(c.get(java.util.Calendar.HOUR_OF_DAY), c.get(java.util.Calendar.MINUTE))
}

fun durationLabel(ms: Long): String {
    val m = (ms / 60_000.0).roundToInt()
    return when {
        ms < 60_000 -> "under a minute"
        m < 60 -> "$m min"
        else -> "${m / 60} h ${m % 60} min"
    }
}
