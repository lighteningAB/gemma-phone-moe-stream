package dev.moeflash.demo.digest

import android.app.Notification
import android.content.ComponentName
import android.content.Context
import android.content.pm.ApplicationInfo
import android.provider.Settings
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import org.json.JSONArray
import java.io.File

/**
 * Copies notifications (app, title, text, time) into this app's private storage once the person
 * has granted notification access. It never posts, snoozes or dismisses a notification, and
 * nothing it stores leaves the phone (the app has no network permission, backups are off).
 */
class DigestListener : NotificationListenerService() {
    override fun onListenerConnected() {
        val active = runCatching { activeNotifications?.toList() }.getOrNull().orEmpty()
        NotificationStore.addAll(this, active.mapNotNull { toNotif(it) })
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        sbn ?: return
        toNotif(sbn)?.let { NotificationStore.addAll(this, listOf(it)) }
    }

    private fun toNotif(sbn: StatusBarNotification): Notif? {
        if (sbn.packageName == packageName || sbn.packageName.startsWith("dev.moeflash.")) return null
        val n = sbn.notification ?: return null
        if (n.flags and Notification.FLAG_GROUP_SUMMARY != 0) return null
        if (n.flags and Notification.FLAG_ONGOING_EVENT != 0) return null
        val ex = n.extras ?: return null
        val title = ex.getCharSequence(Notification.EXTRA_TITLE)?.toString()?.trim().orEmpty()
        val text = (ex.getCharSequence(Notification.EXTRA_BIG_TEXT) ?: ex.getCharSequence(Notification.EXTRA_TEXT))
            ?.toString()?.trim().orEmpty()
        if (title.isEmpty() && text.isEmpty()) return null
        return Notif(
            key = "${sbn.key}@${sbn.postTime}",
            app = appLabel(sbn),
            title = title.take(80),
            text = text.replace(Regex("\\s+"), " ").take(240),
            time = sbn.postTime,
        )
    }

    private fun appLabel(sbn: StatusBarNotification): String {
        // The posting app's ApplicationInfo travels in the extras; reading it avoids package queries.
        val info = runCatching {
            sbn.notification.extras.getParcelable("android.appInfo", ApplicationInfo::class.java)
        }.getOrNull()
        val label = info?.let { runCatching { packageManager.getApplicationLabel(it).toString() }.getOrNull() }
        return label?.takeIf { it.isNotBlank() } ?: sbn.packageName.substringAfterLast('.').replaceFirstChar { it.uppercase() }
    }

    companion object {
        fun hasAccess(context: Context): Boolean {
            val enabled = Settings.Secure.getString(context.contentResolver, "enabled_notification_listeners") ?: return false
            val me = ComponentName(context, DigestListener::class.java)
            return enabled.split(':').any { ComponentName.unflattenFromString(it) == me }
        }
    }
}

/** Collected notifications in a private JSON file: the last 24 hours, at most [MAX]. */
object NotificationStore {
    private const val FILE = "collected-notifications.json"
    private const val MAX = 80
    private const val DAY = 24 * 60 * 60 * 1000L

    @Synchronized
    fun load(context: Context): List<Notif> {
        val f = File(context.filesDir, FILE)
        if (!f.exists()) return emptyList()
        val cutoff = System.currentTimeMillis() - DAY
        return runCatching { Notif.listFromJson(JSONArray(f.readText())) }.getOrDefault(emptyList())
            .filter { it.time >= cutoff }.sortedByDescending { it.time }
    }

    @Synchronized
    fun addAll(context: Context, items: List<Notif>) {
        if (items.isEmpty()) return
        // a re-posted notification with the same app, title and text is kept once, newest first
        val merged = (load(context) + items)
            .sortedByDescending { it.time }
            .distinctBy { it.key }
            .distinctBy { Triple(it.app, it.title, it.text) }
            .take(MAX)
        val f = File(context.filesDir, FILE)
        val tmp = File(context.filesDir, "$FILE.tmp")
        tmp.writeText(JSONArray().apply { merged.forEach { put(it.toJson()) } }.toString())
        tmp.renameTo(f)
    }

    @Synchronized
    fun clear(context: Context) { File(context.filesDir, FILE).delete() }
}
