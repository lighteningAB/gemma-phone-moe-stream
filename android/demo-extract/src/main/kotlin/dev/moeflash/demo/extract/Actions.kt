package dev.moeflash.demo.extract

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.provider.CalendarContract
import android.provider.ContactsContract
import java.time.LocalDate
import java.time.ZoneId

/** The natural next step for a record, done through another app's insert/share screen: no permissions here. */
data class NextAction(
    val label: String,
    val enabledReason: String?,
    /** what happens on tap, said before the tap */
    val note: String? = null,
    val run: (Context) -> String?,
)

/**
 * Returns a message for the snackbar, or null. [opened] says where the person goes next; the other
 * app may first ask for an account, and nothing is saved until they save it there, so the app
 * never claims it was saved.
 */
private fun Context.launch(intent: Intent, missing: String, opened: String? = null): String? = try {
    startActivity(intent); opened
} catch (e: ActivityNotFoundException) { missing }

fun Context.copy(label: String, text: String): String {
    getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText(label, text))
    return "$label copied"
}

fun Context.shareText(subject: String, text: String): String? = launch(
    Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_SUBJECT, subject).putExtra(Intent.EXTRA_TEXT, text), subject),
    "No app to share with",
)

fun nextAction(r: Record): NextAction {
    val o = r.json
    return when (r.type) {
        DocType.EVENT -> {
            val date = try { LocalDate.parse(o.optString("date")) } catch (e: Exception) { null }
            NextAction("Add to calendar", if (date == null) "Needs a valid date" else null,
                note = "Opens your calendar app with this filled in. You check it and save it there.") { ctx ->
                val zone = ZoneId.systemDefault()
                val start = parseTime(o.optString("start_time"))
                val end = parseTime(o.optString("end_time"))
                val i = Intent(Intent.ACTION_INSERT).setData(CalendarContract.Events.CONTENT_URI)
                    .putExtra(CalendarContract.Events.TITLE, o.optString("title"))
                    .putExtra(CalendarContract.Events.EVENT_LOCATION, o.optString("location"))
                    .putExtra(CalendarContract.Events.DESCRIPTION, o.optString("notes"))
                if (date != null && start != null) {
                    val b = date.atTime(start)
                    val e = when {
                        end == null || end == start -> b.plusHours(1)
                        end.isAfter(start) -> date.atTime(end)
                        else -> date.plusDays(1).atTime(end)    // 19:00-01:30 ends the next morning
                    }
                    i.putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, b.atZone(zone).toInstant().toEpochMilli())
                    i.putExtra(CalendarContract.EXTRA_EVENT_END_TIME, e.atZone(zone).toInstant().toEpochMilli())
                } else if (date != null) {
                    i.putExtra(CalendarContract.EXTRA_EVENT_ALL_DAY, true)
                    i.putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, date.atStartOfDay(zone).toInstant().toEpochMilli())
                }
                ctx.launch(i, "No calendar app found", "Opened in Calendar: finish there")
            }
        }
        DocType.CONTACT -> NextAction("Add contact", if (o.optString("name").isBlank()) "Needs a name" else null,
            note = "Opens your contacts app with this filled in. You check it and save it there.") { ctx ->
            val i = Intent(ContactsContract.Intents.Insert.ACTION).setType(ContactsContract.RawContacts.CONTENT_TYPE)
                .putExtra(ContactsContract.Intents.Insert.NAME, o.optString("name"))
                .putExtra(ContactsContract.Intents.Insert.PHONE, o.optString("phone"))
                .putExtra(ContactsContract.Intents.Insert.EMAIL, o.optString("email"))
                .putExtra(ContactsContract.Intents.Insert.COMPANY, o.optString("company"))
                .putExtra(ContactsContract.Intents.Insert.JOB_TITLE, o.optString("job_title"))
                .putExtra(ContactsContract.Intents.Insert.POSTAL, o.optString("address"))
                .putExtra(ContactsContract.Intents.Insert.NOTES, o.optString("website"))
            ctx.launch(i, "No contacts app found", "Opened in Contacts: finish there")
        }
        DocType.RECEIPT -> NextAction("Share as expense", null) { ctx ->
            val line = listOf(o.optString("date"), o.optString("merchant"),
                "${o.optString("currency")} ${money(o.optDouble("total", 0.0))}".trim(), o.optString("payment"))
                .filter { it.isNotBlank() }.joinToString(" · ")
            ctx.shareText("Expense", line)
        }
        DocType.SHIPMENT -> NextAction("Copy tracking number", if (o.optString("tracking_number").isBlank()) "No tracking number" else null) { ctx ->
            ctx.copy("Tracking number", o.optString("tracking_number"))
        }
        DocType.RECIPE -> NextAction("Share shopping list", null) { ctx ->
            val ing = o.optJSONArray("ingredients")
            val list = (0 until (ing?.length() ?: 0)).mapNotNull { ing?.optJSONObject(it) }
                .joinToString("\n") { "☐ ${it.optString("amount")} ${it.optString("item")}".replace("  ", " ") }
            ctx.shareText(o.optString("title").ifBlank { "Shopping list" }, "${o.optString("title")}\n\n$list")
        }
    }
}

/** org.json escapes '/', which nobody wants to read. */
fun prettyJson(o: org.json.JSONObject): String = o.toString(2).replace("\\/", "/")
