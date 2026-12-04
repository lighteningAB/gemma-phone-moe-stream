package dev.moeflash.demo.agent

import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.Month
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.util.Locale

/** Which field of a step a doubt is about, so the card can mark that value. */
enum class Field { TIME, DATE, MINUTES }

/** Something the app's own checks could not confirm. Shown as "Check this" on the card. */
data class Doubt(val field: Field, val message: String)

/**
 * Code-side checks of a plan against the person's own words. They do not decide what is right; they
 * flag a value the request does not support (a weekday that does not match the date, a clock time
 * nobody said, a time that has already passed). Measured failures they target: the 26B turning
 * "Thursday" into Friday, "Friday" said on a Friday landing on today, the E4B writing 19:30 for
 * "half past nine tonight" and a Thursday date for "Tuesday".
 */
object Checks {
    private val DAY = DateTimeFormatter.ofPattern("EEE d MMM", Locale.ENGLISH)
    fun day(d: LocalDate): String = d.format(DAY)
    fun weekday(d: DayOfWeek): String = d.getDisplayName(TextStyle.FULL, Locale.ENGLISH)

    private val WEEKDAYS = mapOf(
        "monday" to DayOfWeek.MONDAY, "tuesday" to DayOfWeek.TUESDAY, "tues" to DayOfWeek.TUESDAY, "tue" to DayOfWeek.TUESDAY,
        "wednesday" to DayOfWeek.WEDNESDAY, "weds" to DayOfWeek.WEDNESDAY, "wed" to DayOfWeek.WEDNESDAY,
        "thursday" to DayOfWeek.THURSDAY, "thurs" to DayOfWeek.THURSDAY, "thur" to DayOfWeek.THURSDAY, "thu" to DayOfWeek.THURSDAY,
        "friday" to DayOfWeek.FRIDAY, "fri" to DayOfWeek.FRIDAY, "saturday" to DayOfWeek.SATURDAY, "sunday" to DayOfWeek.SUNDAY,
    )
    private val NUM = listOf("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
    private const val NUMW = "(\\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"

    fun review(a: Action, request: String, now: LocalDateTime): List<Doubt> {
        // "two weeks from today" names a span, not today
        val q = request.lowercase(Locale.ENGLISH).replace('’', '\'')
            .replace(Regex("\\b(\\w+ )?(days?|weeks?|months?) from today\\b"), "later")
        return when (a) {
            is Action.Alarm -> buildList {
                timeDoubt(a.time, q)?.let { add(it) }
                if (a.time.isBefore(now.toLocalTime()) && saysToday(q))
                    add(Doubt(Field.TIME, "${Executor.hm(a.time)} has already passed today; Clock would ring tomorrow."))
            }
            is Action.Event -> buildList {
                dateDoubt(a.start.toLocalDate(), q, now.toLocalDate())?.let { add(it) }
                timeDoubt(a.start.toLocalTime(), q)?.let { add(it) }
                if (a.start.isBefore(now)) add(Doubt(Field.TIME,
                    if (a.start.toLocalDate() == now.toLocalDate()) "${Executor.hm(a.start.toLocalTime())} today has already passed."
                    else "${day(a.start.toLocalDate())} is in the past."))
                lengthDoubt(a.minutes, q, event = true)?.let { add(it) }
            }
            is Action.Timer -> listOfNotNull(lengthDoubt(a.minutes, q, event = false))
            else -> emptyList()
        }
    }

    private fun saysToday(q: String) = Regex("\\b(today|tonight|this (morning|afternoon|evening))\\b").containsMatchIn(q)

    // ------------------------------------------------------------------ dates

    /** Weekdays named in the request, in order. */
    fun namedWeekdays(q: String): Set<DayOfWeek> =
        Regex("\\b(" + WEEKDAYS.keys.sortedByDescending { it.length }.joinToString("|") + ")\\b")
            .findAll(q).mapNotNull { WEEKDAYS[it.value] }.toSet()

    private fun dateDoubt(d: LocalDate, q: String, today: LocalDate): Doubt? {
        val named = namedWeekdays(q)
        val exact = mutableListOf<Pair<LocalDate, String>>()           // dates the words fix
        val monthDays = mutableListOf<Pair<Int, Int>>()
        if (Regex("\\bday after tomorrow\\b").containsMatchIn(q)) exact += today.plusDays(2) to "the day after tomorrow"
        else if (Regex("\\btomorrow\\b").containsMatchIn(q)) exact += today.plusDays(1) to "tomorrow"
        if (saysToday(q)) exact += today to "today"
        val months = Month.entries.associateBy { it.getDisplayName(TextStyle.FULL, Locale.ENGLISH).lowercase().take(3) }
        Regex("\\b(\\d{1,2})(st|nd|rd|th)?\\s+(of\\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\b").findAll(q).forEach {
            months[it.groupValues[4]]?.let { m -> monthDays += m.value to it.groupValues[1].toInt() }
        }
        Regex("\\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\s+(\\d{1,2})(st|nd|rd|th)?\\b").findAll(q).forEach {
            months[it.groupValues[1]]?.let { m -> monthDays += m.value to it.groupValues[2].toInt() }
        }
        if ("christmas eve" in q) monthDays += 12 to 24 else if ("christmas" in q) monthDays += 12 to 25
        if ("new year's eve" in q) monthDays += 12 to 31 else if ("new year's day" in q || "new year's" in q) monthDays += 1 to 1
        val hasCue = named.isNotEmpty() || exact.isNotEmpty() || monthDays.isNotEmpty()

        // "Friday" said on a Friday: the model may mean today or next week; today is the riskier reading.
        if (d == today && today.dayOfWeek in named && exact.none { it.first == today }) {
            val next = today.plusDays(7)
            return Doubt(Field.DATE, "${weekday(today.dayOfWeek)} is today. You may mean next ${weekday(today.dayOfWeek)}, ${day(next)}.")
        }
        if (!hasCue) return null
        val ok = d.dayOfWeek in named || exact.any { it.first == d } || monthDays.any { (m, dd) -> d.monthValue == m && d.dayOfMonth == dd }
        if (ok) return null
        val said = buildList {
            named.forEach { add(weekday(it)) }
            exact.forEach { add(it.second + " (" + day(it.first) + ")") }
            monthDays.forEach { (m, dd) -> add("$dd " + Month.of(m).getDisplayName(TextStyle.SHORT, Locale.ENGLISH)) }
        }.joinToString(" or ")
        return Doubt(Field.DATE, "${day(d)} is a ${weekday(d.dayOfWeek)}. You said $said.")
    }

    // ------------------------------------------------------------------ clock times

    /** Clock times the request's words allow, with the phrase each came from. */
    fun saidTimes(q: String): List<Pair<String, Set<LocalTime>>> {
        val out = mutableListOf<Pair<String, Set<LocalTime>>>()
        fun hourOf(s: String) = s.toIntOrNull() ?: (NUM.indexOf(s) + 1)
        fun context(endIdx: Int, explicit: String?): String? {
            explicit?.let { return if (it.startsWith("p")) "pm" else "am" }
            val after = q.substring(endIdx, minOf(q.length, endIdx + 28))
            return when {
                Regex("^\\s*(tonight|in the evening|this evening|in the afternoon|this afternoon|pm|p\\.m\\.)").containsMatchIn(after) -> "pm"
                Regex("^\\s*(tomorrow )?(morning|in the morning|this morning|am|a\\.m\\.)").containsMatchIn(after) -> "am"
                else -> null
            }
        }
        fun add(phrase: String, h: Int, m: Int, mer: String?) {
            if (h !in 0..23 || m !in 0..59) return
            val set = when {
                h > 12 || h == 0 -> setOf(LocalTime.of(h, m))
                mer == "pm" -> setOf(LocalTime.of(if (h == 12) 12 else h + 12, m))
                mer == "am" -> setOf(LocalTime.of(if (h == 12) 0 else h, m))
                else -> setOf(LocalTime.of(h % 12, m), LocalTime.of(h % 12 + 12, m)) + if (h == 12) setOf(LocalTime.NOON.withMinute(m)) else emptySet()
            }
            out += phrase.trim() to set
        }
        Regex("\\b(\\d{1,2})[:.](\\d{2})\\s*(am|pm|a\\.m\\.|p\\.m\\.)?").findAll(q).forEach {
            add(it.value, it.groupValues[1].toInt(), it.groupValues[2].toInt(), context(it.range.last + 1, it.groupValues[3].ifEmpty { null }))
        }
        Regex("\\b(\\d{1,2})\\s*(am|pm)\\b").findAll(q).forEach { add(it.value, it.groupValues[1].toInt(), 0, it.groupValues[2]) }
        Regex("\\b$NUMW\\s*o'?clock").findAll(q).forEach { add(it.value, hourOf(it.groupValues[1]), 0, context(it.range.last + 1, null)) }
        Regex("\\b(half past|quarter past|quarter to)\\s+$NUMW\\b").findAll(q).forEach {
            val h = hourOf(it.groupValues[2])
            val (hh, mm) = when (it.groupValues[1]) { "half past" -> h to 30; "quarter past" -> h to 15; else -> (h - 1).let { x -> if (x == 0) 12 else x } to 45 }
            add(it.value, hh, mm, context(it.range.last + 1, null))
        }
        Regex("\\b$NUMW\\s+in the (morning|afternoon|evening)").findAll(q).forEach {
            add(it.value, hourOf(it.groupValues[1]), 0, if (it.groupValues[2] == "morning") "am" else "pm")
        }
        Regex("\\bat\\s+(\\d{1,2})\\b(?![:.\\d]|\\s*(am|pm|o'?clock|minutes?|mins?|hours?))").findAll(q).forEach {
            add(it.value, it.groupValues[1].toInt(), 0, context(it.range.last + 1, null))
        }
        if (Regex("\\b(noon|midday)\\b").containsMatchIn(q)) out += "noon" to setOf(LocalTime.NOON)
        if ("midnight" in q) out += "midnight" to setOf(LocalTime.MIDNIGHT)
        return out
    }

    private fun timeDoubt(t: LocalTime, q: String): Doubt? {
        val said = saidTimes(q)
        if (said.isEmpty()) return null
        if (said.any { t in it.second }) return null
        // the prompt's own defaults, when their word is in the request
        if ("lunch" in q && t == LocalTime.of(12, 30)) return null
        if ("tonight" in q && t == LocalTime.of(19, 0) && said.none { it.first.contains("tonight") }) return null
        val phrases = said.map { "“${it.first}”" }.distinct().take(3).joinToString(", ")
        return Doubt(Field.TIME, "${Executor.hm(t)} is not a time you said ($phrases).")
    }

    // ------------------------------------------------------------------ lengths

    private fun lengthDoubt(minutes: Int, q: String, event: Boolean): Doubt? {
        val said = mutableSetOf<Int>()
        val w = "(\\d{1,2}|an?|one|two|three)"
        fun n(x: String) = x.toIntOrNull() ?: when (x) { "a", "an", "one" -> 1; "two" -> 2; "three" -> 3; else -> 0 }
        Regex("\\b(\\d{1,4})[ -]?(minutes?|mins?)\\b").findAll(q).forEach { said += it.groupValues[1].toInt() }
        Regex("\\b$w[ -]?(hours?|hrs?|h)\\b").findAll(q).forEach { said += n(it.groupValues[1]) * 60 }
        Regex("\\b$w (and a half hours?|hours? and a half)\\b").findAll(q).forEach { said += n(it.groupValues[1]) * 60 + 30 }
        Regex("\\b$w hours? and (\\d{1,2}) (minutes?|mins?)\\b").findAll(q).forEach { said += n(it.groupValues[1]) * 60 + it.groupValues[2].toInt() }
        if (Regex("\\bhalf an? hour\\b").containsMatchIn(q)) said += 30
        if (Regex("\\bquarter of an hour\\b").containsMatchIn(q)) said += 15
        // "from 9 to 5", "18:15 to 19:30": the span is a length too
        Regex("\\b(\\d{1,2})(?:[:.](\\d{2}))?\\s*(?:am|pm)?\\s*(?:to|until|till|-)\\s*(\\d{1,2})(?:[:.](\\d{2}))?").findAll(q).forEach {
            val a = it.groupValues[1].toInt() * 60 + (it.groupValues[2].toIntOrNull() ?: 0)
            val b = it.groupValues[3].toInt() * 60 + (it.groupValues[4].toIntOrNull() ?: 0)
            listOf(b - a, b + 720 - a).filter { d -> d in 1..1439 }.forEach { d -> said += d }
        }
        if (said.isEmpty() || minutes in said) return null
        if (event && minutes == 60) return null       // the prompt's default length
        return Doubt(Field.MINUTES, "${Executor.duration(minutes)} is not a length you said.")
    }
}
