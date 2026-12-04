package dev.moeflash.demo.agent

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.AlarmClock
import android.provider.CalendarContract
import java.io.File
import java.time.LocalDateTime
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

/** What happened to a card. [forModel] is the line fed back to the model in turn 2. */
sealed interface Outcome {
    val forModel: String
    data class Done(val shown: String, override val forModel: String) : Outcome
    data class Skipped(override val forModel: String = "skipped by the user") : Outcome
    data class Failed(val shown: String, override val forModel: String) : Outcome
    data class Rehearsed(override val forModel: String = "rehearsal only, not executed") : Outcome
    data class Rejected(val reason: String, override val forModel: String = "not usable: $reason") : Outcome
}

/**
 * Runs an approved step. Only standard intents that need no dangerous permission: AlarmClock
 * (SET_ALARM is a normal permission), the calendar insert screen, SENDTO drafts, a geo: search,
 * and a note in app storage. Drafts and the calendar screen still wait for the person in the other app.
 */
object Executor {
    fun run(context: Context, a: Action): Outcome {
        val intent: Intent = when (a) {
            is Action.Alarm -> Intent(AlarmClock.ACTION_SET_ALARM)
                .putExtra(AlarmClock.EXTRA_HOUR, a.time.hour)
                .putExtra(AlarmClock.EXTRA_MINUTES, a.time.minute)
                .putExtra(AlarmClock.EXTRA_MESSAGE, a.label)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            is Action.Timer -> Intent(AlarmClock.ACTION_SET_TIMER)
                .putExtra(AlarmClock.EXTRA_LENGTH, a.minutes * 60)
                .putExtra(AlarmClock.EXTRA_MESSAGE, a.label)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, false)
            is Action.Event -> {
                val begin = a.start.atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
                Intent(Intent.ACTION_INSERT).setData(CalendarContract.Events.CONTENT_URI)
                    .putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, begin)
                    .putExtra(CalendarContract.EXTRA_EVENT_END_TIME, begin + a.minutes * 60_000L)
                    .putExtra(CalendarContract.Events.TITLE, a.title)
                    .putExtra(CalendarContract.Events.EVENT_LOCATION, a.place)
            }
            is Action.Sms -> {
                val number = a.to.takeIf { Regex("^[+0-9 ()-]{5,}$").matches(it) }?.filter { it.isDigit() || it == '+' } ?: ""
                Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:$number")).putExtra("sms_body", a.body)
            }
            is Action.Email -> Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:")).apply {
                if (a.to.contains('@')) putExtra(Intent.EXTRA_EMAIL, arrayOf(a.to))
                putExtra(Intent.EXTRA_SUBJECT, a.subject)
                putExtra(Intent.EXTRA_TEXT, a.body)
            }
            is Action.MapSearch -> Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(a.query)))
            is Action.Note -> return try {
                Notes.add(context, a.text)
                Outcome.Done("Saved in Errand", "note saved")
            } catch (e: Exception) {
                Outcome.Failed("Could not save the note", "failed: could not save")
            }
        }
        return try {
            context.startActivity(intent)
            when (a) {
                is Action.Alarm -> Outcome.Done("Sent to Clock", "alarm ${hm(a.time)} \"${a.label}\" set")
                is Action.Timer -> Outcome.Done("Sent to Clock", "${a.minutes} min timer started")
                is Action.Event -> Outcome.Done("Opened in Calendar · save it there", "calendar screen opened, user must tap Save")
                is Action.Sms -> Outcome.Done("Draft open in Messages", "text draft opened" + if (a.to.isNotBlank()) ", user must pick ${a.to} and send" else ", user must send")
                is Action.Email -> Outcome.Done("Draft open in Mail", "email draft opened, user must add the address and send")
                is Action.MapSearch -> Outcome.Done("Opened in Maps", "map search opened")
                is Action.Note -> Outcome.Done("Saved", "note saved")
            }
        } catch (e: ActivityNotFoundException) {
            Outcome.Failed("No app on this phone handles this", "failed: no app installed for it")
        } catch (e: SecurityException) {
            Outcome.Failed("Android blocked this", "failed: blocked by Android")
        }
    }

    fun hm(t: java.time.LocalTime): String = "%02d:%02d".format(t.hour, t.minute)
}

/** Notes live in app storage as one line each: ISO time, tab, text. */
object Notes {
    private fun file(c: Context) = File(c.filesDir, "notes.tsv")

    fun add(c: Context, text: String) {
        file(c).appendText(LocalDateTime.now().withNano(0).toString() + "\t" + text.replace('\n', ' ').replace('\t', ' ') + "\n")
    }

    fun all(c: Context): List<Pair<String, String>> = try {
        file(c).takeIf { it.exists() }?.readLines()?.mapNotNull { l ->
            val i = l.indexOf('\t'); if (i < 0) null else l.substring(0, i) to l.substring(i + 1)
        }?.reversed() ?: emptyList()
    } catch (e: Exception) { emptyList() }

    private val SHOW = DateTimeFormatter.ofPattern("EEE d MMM, HH:mm", Locale.ENGLISH)
    fun pretty(iso: String): String = try { LocalDateTime.parse(iso).format(SHOW) } catch (e: Exception) { iso }
}
