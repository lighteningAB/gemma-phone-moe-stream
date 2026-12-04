package dev.moeflash.demo.digest

import org.json.JSONArray
import org.json.JSONObject

/** One notification as the digest sees it. [key] is unique; [time] is epoch millis. */
data class Notif(
    val key: String,
    val app: String,
    val title: String,
    val text: String,
    val time: Long,
) {
    /** notifications of the same app and title are one conversation and stay in one batch */
    val thread get() = "$app\u0000$title"

    fun toJson() = JSONObject().put("key", key).put("app", app).put("title", title).put("text", text).put("time", time)

    companion object {
        fun fromJson(o: JSONObject) = Notif(o.getString("key"), o.getString("app"), o.optString("title"), o.optString("text"), o.getLong("time"))
        fun listFromJson(a: JSONArray) = (0 until a.length()).mapNotNull { runCatching { fromJson(a.getJSONObject(it)) }.getOrNull() }
    }
}

enum class Tier(val wire: String, val heading: String) {
    NOW("now", "Needs you now"),
    TODAY("today", "Today"),
    LATER("later", "Can wait");

    companion object {
        fun parse(s: String?): Tier? = entries.firstOrNull { it.wire.equals(s?.trim(), ignoreCase = true) }
    }
}

/** One line of the digest. It may stand for several notifications. */
data class DigestItem(
    val tier: Tier,
    val line: String,
    /** empty = no reply suggested */
    val reply: String,
    val sources: List<Notif>,
    /** true when the model left these notifications out and the app filed them itself */
    val unsorted: Boolean = false,
    /** batch index, for stable keys */
    val batch: Int = 0,
) {
    val key get() = "b$batch:" + sources.joinToString(",") { it.key }
}
