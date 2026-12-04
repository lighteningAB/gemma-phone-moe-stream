package dev.moeflash.demo.extract

import android.content.Context
import androidx.compose.runtime.mutableStateListOf
import org.json.JSONArray
import org.json.JSONObject

/** A record saved on the in-app shelf. Kept in app-private preferences on this phone only. */
data class Saved(val type: DocType, val json: String, val source: String, val savedAt: Long)

class Shelf private constructor(context: Context) {
    companion object {
        @Volatile private var one: Shelf? = null
        /** One shelf per process, so the sheet and the full app see the same records. */
        fun get(context: Context): Shelf = one ?: synchronized(this) { one ?: Shelf(context.applicationContext).also { one = it } }
    }

    private val prefs = context.getSharedPreferences("shelf", Context.MODE_PRIVATE)
    val items = mutableStateListOf<Saved>()

    init {
        try {
            val a = JSONArray(prefs.getString("items", "[]"))
            for (i in 0 until a.length()) {
                val o = a.getJSONObject(i)
                val t = DocType.of(o.getString("type")) ?: continue
                items += Saved(t, o.getString("json"), o.optString("source"), o.optLong("savedAt"))
            }
        } catch (e: Exception) { /* a damaged shelf starts empty */ }
    }

    fun add(s: Saved) { items.add(0, s); persist() }
    fun remove(s: Saved) { items.remove(s); persist() }
    fun contains(json: String) = items.any { it.json == json }

    private fun persist() {
        val a = JSONArray()
        items.forEach { a.put(JSONObject().put("type", it.type.key).put("json", it.json).put("source", it.source).put("savedAt", it.savedAt)) }
        prefs.edit().putString("items", a.toString()).apply()
    }
}
