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

/**
 * What happened to a card, as far as this app can know. Only a note saved here is known to be done;
 * everything handed to another app (Clock, Calendar, Messages, Mail, Maps) is "opened, not confirmed":
 * the other app may show a dialog, ask for an account, or wait for Save, and nothing reports back.
 */
sealed interface Outcome {
    /** finished inside this app */
    data class Saved(val shown: String) : Outcome
    /** opened in another app; [app] is where the person finishes it, [todo] what is left there */
    data class Opened(val app: String, val shown: String, val todo: String) : Outcome
    data object Skipped : Outcome
    data object Rehearsed : Outcome
    data class Failed(val shown: String) : Outcome
    data class Rejected(val reason: String) : Outcome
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
                Outcome.Saved("Saved in Errand")
            } catch (e: Exception) {
                Outcome.Failed("Could not save the note")
            }
        }
        return try {
            context.startActivity(intent)
            when (a) {
                is Action.Alarm -> Outcome.Opened("Clock", "Sent to Clock: check it there", "check the alarm in Clock")
                is Action.Timer -> Outcome.Opened("Clock", "Sent to Clock: check it there", "check the timer in Clock")
                is Action.Event -> Outcome.Opened("Calendar", "Opened in Calendar: finish there", "tap Save in Calendar")
                is Action.Sms -> Outcome.Opened("Messages", "Draft open in Messages: you send it",
                    if (a.to.isNotBlank()) "pick ${a.to} and send" else "send it")
                is Action.Email -> Outcome.Opened("Mail", "Draft open in Mail: you send it", "add the address and send")
                is Action.MapSearch -> Outcome.Opened("Maps", "Opened in Maps", "")
                is Action.Note -> Outcome.Saved("Saved in Errand")
            }
        } catch (e: ActivityNotFoundException) {
            Outcome.Failed("No app on this phone handles this")
        } catch (e: SecurityException) {
            Outcome.Failed("Android blocked this")
        }
    }

    fun hm(t: java.time.LocalTime): String = "%02d:%02d".format(t.hour, t.minute)

    /** "11 min", "1 h", "1 h 30 min": a length never reads like a clock time. */
    fun duration(minutes: Int): String = when {
        minutes < 60 -> "$minutes min"
        minutes % 60 == 0 -> "${minutes / 60} h"
        else -> "${minutes / 60} h ${minutes % 60} min"
    }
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
