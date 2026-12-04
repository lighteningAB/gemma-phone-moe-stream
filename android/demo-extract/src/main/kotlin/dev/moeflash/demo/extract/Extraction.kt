package dev.moeflash.demo.extract

import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.Msg
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import org.json.JSONArray
import org.json.JSONObject
import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.time.format.TextStyle
import java.time.temporal.ChronoUnit
import java.util.Locale
import kotlin.math.abs

/** The record types the app knows. [key] is the word the classifier answers with. */
enum class DocType(val key: String, val label: String) {
    RECEIPT("receipt", "Receipt"),
    EVENT("event", "Event"),
    CONTACT("contact", "Contact"),
    SHIPMENT("shipment", "Parcel"),
    RECIPE("recipe", "Recipe");

    companion object {
        fun of(key: String): DocType? = entries.firstOrNull { it.key == key.trim().lowercase() }
    }
}

// ---------------------------------------------------------------- prompts

/** Longest input we send. ~1400 chars is ~350 tokens: about 25 s of prompt reading on the phone. */
const val MAX_INPUT_CHARS = 1400

private const val SYSTEM =
    "You turn messy text into structured data. Copy names, numbers and codes exactly as written. " +
        "Never invent a value: if it is not in the text, use an empty string, or 0 for numbers."

/**
 * Both calls start with the same system message and the same quoted text, so the second call can
 * reuse the first one's prompt cache (cachePrompt) and only reads the short task line.
 */
private fun messages(text: String, task: String): List<Msg> =
    listOf(system(SYSTEM), user("Text:\n\"\"\"\n${text.take(MAX_INPUT_CHARS)}\n\"\"\"\n\n$task"))

/** GBNF that allows only the type names. */
val CLASSIFY_GRAMMAR = "root ::= " + DocType.entries.joinToString(" | ") { "\"${it.key}\"" }

fun classifyRequest(text: String, fakeAnswer: DocType) = GenRequest(
    messages = messages(text, "What kind of text is this: receipt, event, contact, shipment or recipe? Answer with one word."),
    grammar = CLASSIFY_GRAMMAR,
    maxTokens = 4,
    temperature = 0f,
    fakeResponse = fakeAnswer.key,
)

private fun todayLine(today: LocalDate) =
    "Today is ${today.dayOfWeek.getDisplayName(TextStyle.FULL, Locale.ENGLISH)} $today."

fun extractRequest(type: DocType, text: String, today: LocalDate, fakeJson: String) = GenRequest(
    messages = messages(text, type.task(today)),
    jsonSchema = type.schema,
    maxTokens = type.maxTokens,
    temperature = 0f,
    fakeResponse = fakeJson,
)

/**
 * On the phone both models indent the JSON unless told otherwise (the grammar allows any whitespace):
 * an event took 94-107 tokens and a five-line receipt ran into the 220-token limit ("cut off").
 */
private const val ONE_LINE = " Write the JSON on one line, without line breaks or indentation."

private fun DocType.task(today: LocalDate): String = taskBody(today) + ONE_LINE

private fun DocType.taskBody(today: LocalDate): String = when (this) {
    DocType.RECEIPT -> "Extract the receipt as JSON with: merchant, date (YYYY-MM-DD), currency (3-letter code), " +
        "items (up to 8, each with name, qty as an integer, price = the line amount as printed), tax (0 if none), " +
        "total, payment (how it was paid). ${todayLine(today)}"
    DocType.EVENT -> "Extract the event as JSON with: title (short), date (YYYY-MM-DD), start_time (HH:MM, 24-hour), " +
        "end_time (HH:MM or empty), location, organizer, notes (one short line). ${todayLine(today)} " +
        "If the year is not written, use the next such date from today."
    DocType.CONTACT -> "Extract the person as JSON with: name, job_title, company, phone (as written), email, " +
        "website, address (one line)."
    DocType.SHIPMENT -> "Extract the parcel as JSON with: carrier, tracking_number, status (one of ordered, shipped, " +
        "in_transit, out_for_delivery, delivered, exception), eta (YYYY-MM-DD expected delivery date), " +
        "contents (short), sender (the shop). ${todayLine(today)}"
    DocType.RECIPE -> "Extract the recipe as JSON with: title, servings (integer), total_minutes (integer), " +
        "ingredients (up to 12, each with amount and item), steps (up to 6 short steps, at most 15 words each)."
}

private val DocType.maxTokens: Int get() = when (this) {
    DocType.RECEIPT -> 300   // was 220: a receipt with four items was cut when the model indented
    DocType.EVENT -> 150
    DocType.CONTACT -> 140
    DocType.SHIPMENT -> 130
    DocType.RECIPE -> 400    // was 320, same reason
}

private fun str(vararg names: String) = names.joinToString(",") { "\"$it\":{\"type\":\"string\"}" }
private fun obj(props: String, required: List<String>) =
    "{\"type\":\"object\",\"properties\":{$props},\"required\":[${required.joinToString(",") { "\"$it\"" }}],\"additionalProperties\":false}"

val DocType.schema: String get() = when (this) {
    DocType.RECEIPT -> obj(
        str("merchant", "date", "currency") +
            ",\"items\":{\"type\":\"array\",\"maxItems\":8,\"items\":" +
            obj("\"name\":{\"type\":\"string\"},\"qty\":{\"type\":\"integer\"},\"price\":{\"type\":\"number\"}", listOf("name", "qty", "price")) + "}" +
            ",\"tax\":{\"type\":\"number\"},\"total\":{\"type\":\"number\"}," + str("payment"),
        listOf("merchant", "date", "currency", "items", "tax", "total", "payment"),
    )
    DocType.EVENT -> obj(
        str("title", "date", "start_time", "end_time", "location", "organizer", "notes"),
        listOf("title", "date", "start_time", "end_time", "location", "organizer", "notes"),
    )
    DocType.CONTACT -> obj(
        str("name", "job_title", "company", "phone", "email", "website", "address"),
        listOf("name", "job_title", "company", "phone", "email", "website", "address"),
    )
    DocType.SHIPMENT -> obj(
        str("carrier", "tracking_number") +
            ",\"status\":{\"type\":\"string\",\"enum\":[${SHIP_STEPS.plus("exception").joinToString(",") { "\"$it\"" }}]}," +
            str("eta", "contents", "sender"),
        listOf("carrier", "tracking_number", "status", "eta", "contents", "sender"),
    )
    DocType.RECIPE -> obj(
        str("title") + ",\"servings\":{\"type\":\"integer\"},\"total_minutes\":{\"type\":\"integer\"}" +
            ",\"ingredients\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":12,\"items\":" +
            obj(str("amount", "item"), listOf("amount", "item")) + "}" +
            ",\"steps\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":6,\"items\":{\"type\":\"string\"}}",
        listOf("title", "servings", "total_minutes", "ingredients", "steps"),
    )
}

val SHIP_STEPS = listOf("ordered", "shipped", "in_transit", "out_for_delivery", "delivered")

// ---------------------------------------------------------------- the typed record

enum class Kind { TEXT, DATE, TIME, MONEY, PHONE, EMAIL, URL, CODE, NUMBER }

data class Field(val label: String, val value: String, val kind: Kind = Kind.TEXT, val issue: String? = null)
data class Line(val left: String, val right: String)
enum class BlockStyle { PRICES, AMOUNTS, STEPS }
data class Block(val label: String, val lines: List<Line>, val style: BlockStyle, val footer: String? = null, val issue: String? = null)

/** What the card shows: values already validated, doubts attached to the field they concern. */
data class Record(
    val type: DocType,
    val title: String,
    val subtitle: String,
    val fields: List<Field>,
    val blocks: List<Block> = emptyList(),
    val json: JSONObject,
    /** index in [SHIP_STEPS], -2 for "exception", -1 when not a parcel */
    val shipStep: Int = -1,
    /** problems with the record as a whole (cut short, title missing) */
    val notes: List<String> = emptyList(),
) {
    val doubts: Int get() = fields.count { it.issue != null } + blocks.count { it.issue != null } + notes.size
}

class BadOutput(message: String) : Exception(message)

/** Parses and validates the model's JSON against the source [text]. Throws [BadOutput] if it is unusable. */
fun buildRecord(type: DocType, raw: String, text: String, today: LocalDate, cut: Boolean): Record {
    val o = try { JSONObject(raw.trim()) } catch (e: Exception) {
        throw BadOutput(if (cut) "The answer was cut off before the JSON was complete." else "The answer was not valid JSON.")
    }
    val v = Checks(text, today)
    val notes = buildList { if (cut) add("The answer hit its length limit; later fields may be missing.") }
    return when (type) {
        DocType.RECEIPT -> {
            val items = o.optJSONArray("items") ?: JSONArray()
            val lines = (0 until items.length()).mapNotNull { items.optJSONObject(it) }.map {
                val q = it.optInt("qty", 1)
                Line((if (q > 1) "$q × " else "") + it.optString("name"), money(it.optDouble("price", 0.0)))
            }
            val sum = (0 until items.length()).sumOf { items.optJSONObject(it)?.optDouble("price", 0.0) ?: 0.0 }
            val tax = o.optDouble("tax", 0.0)
            val total = o.optDouble("total", 0.0)
            val cur = o.optString("currency")
            val totalIssue = when {
                total <= 0.0 -> "No total found."
                !v.hasNumber(total) -> "${money(total)} does not appear in the text."
                lines.isNotEmpty() && abs(sum - total) > 0.05 && abs(sum + tax - total) > 0.05 ->
                    "Items add up to ${money(sum)}${if (tax > 0) " (${money(sum + tax)} with tax)" else ""}; a discount, tip or misread line?"
                else -> null
            }
            val date = o.optString("date")
            Record(
                type, title = o.optString("merchant").ifBlank { "Receipt" },
                subtitle = listOf(prettyDate(date), if (total > 0) "$cur ${money(total)}".trim() else "").filter { it.isNotBlank() }.joinToString(" · "),
                fields = listOf(
                    Field("Merchant", o.optString("merchant"), issue = v.grounded(o.optString("merchant"))),
                    Field("Date", prettyDate(date).ifBlank { date }, Kind.DATE, v.date(date, futureExpected = false)),
                    Field("Total", if (total > 0) "$cur ${money(total)}".trim() else "", Kind.MONEY, totalIssue),
                    Field("Tax", if (tax > 0) money(tax) else "", Kind.MONEY, if (tax > 0 && !v.hasNumber(tax)) "${money(tax)} does not appear in the text." else null),
                    Field("Currency", cur, Kind.CODE, if (cur.isNotBlank() && !Regex("[A-Z]{3}").matches(cur)) "Not a 3-letter currency code." else null),
                    Field("Paid by", o.optString("payment")),
                ),
                blocks = if (lines.isEmpty()) emptyList() else listOf(Block("Items", lines, BlockStyle.PRICES, footer = "Items add up to ${money(sum)}")),
                json = o, notes = notes,
            )
        }
        DocType.EVENT -> {
            val date = o.optString("date"); val start = o.optString("start_time"); val end = o.optString("end_time")
            val startIssue = v.time(start)
            val s = parseTime(start); val e = parseTime(end)
            // 19:00-01:30 is a late night, not an error; 19:00-10:00 is
            val overnight = s != null && e != null && e.isBefore(s) && e.hour < 6
            val endIssue = v.time(end) ?: when {
                s != null && e != null && e == s -> "Starts and ends at the same time."
                s != null && e != null && e.isBefore(s) && !overnight -> "Ends before it starts."
                else -> null
            }
            val whenText = listOf(prettyDate(date), timeRange(start, end)).filter { it.isNotBlank() }.joinToString(" · ")
            Record(
                type, title = o.optString("title").ifBlank { "Event" }, subtitle = whenText,
                fields = listOf(
                    Field("Date", prettyDate(date).ifBlank { date }, Kind.DATE, v.date(date, futureExpected = true)),
                    Field("Starts", start, Kind.TIME, startIssue),
                    Field("Ends", if (overnight) "$end (next day)" else end, Kind.TIME, endIssue),
                    Field("Where", o.optString("location")),
                    Field("Organiser", o.optString("organizer")),
                    Field("Notes", o.optString("notes")),
                ),
                json = o, notes = notes,
            )
        }
        DocType.CONTACT -> {
            val phone = o.optString("phone"); val email = o.optString("email"); val web = o.optString("website")
            Record(
                type, title = o.optString("name").ifBlank { "Contact" },
                subtitle = listOf(o.optString("job_title"), o.optString("company")).filter { it.isNotBlank() }.joinToString(", "),
                fields = listOf(
                    Field("Name", o.optString("name"), issue = v.grounded(o.optString("name"))),
                    Field("Role", o.optString("job_title")),
                    Field("Company", o.optString("company"), issue = v.grounded(o.optString("company"))),
                    Field("Phone", phone, Kind.PHONE, v.phone(phone)),
                    Field("Email", email, Kind.EMAIL, v.email(email)),
                    Field("Website", web, Kind.URL, v.grounded(web)),
                    Field("Address", o.optString("address")),
                ),
                json = o, notes = notes,
            )
        }
        DocType.SHIPMENT -> {
            val status = o.optString("status")
            val step = if (status == "exception") -2 else SHIP_STEPS.indexOf(status)
            val eta = o.optString("eta")
            val track = o.optString("tracking_number")
            Record(
                type, title = o.optString("contents").ifBlank { "Parcel" },
                subtitle = listOf(o.optString("carrier"), statusLabel(status)).filter { it.isNotBlank() }.joinToString(" · "),
                fields = listOf(
                    Field("Carrier", o.optString("carrier")),
                    Field("Tracking", track, Kind.CODE, v.tracking(track)),
                    Field("Expected", prettyDate(eta).ifBlank { eta }, Kind.DATE, v.date(eta, futureExpected = status != "delivered")),
                    Field("From", o.optString("sender")),
                    Field("Contents", o.optString("contents")),
                ),
                json = o, shipStep = step, notes = notes,
            )
        }
        DocType.RECIPE -> {
            val ing = o.optJSONArray("ingredients") ?: JSONArray()
            val steps = o.optJSONArray("steps") ?: JSONArray()
            val serves = o.optInt("servings", 0); val mins = o.optInt("total_minutes", 0)
            Record(
                type, title = o.optString("title").ifBlank { "Recipe" },
                subtitle = listOf(if (serves > 0) "Serves $serves" else "", duration(mins)).filter { it.isNotBlank() }.joinToString(" · "),
                fields = listOf(
                    Field("Serves", if (serves > 0) "$serves" else "", Kind.NUMBER, if (serves > 0 && !v.hasNumber(serves.toDouble())) "Not written in the text; estimated." else null),
                    Field("Time", duration(mins), Kind.NUMBER, if (mins > 0 && !v.hasNumber(mins.toDouble())) "Not written in the text; estimated." else null),
                ),
                blocks = listOf(
                    Block("Ingredients", (0 until ing.length()).mapNotNull { ing.optJSONObject(it) }.map { Line(it.optString("amount"), it.optString("item")) }, BlockStyle.AMOUNTS),
                    Block("Method", (0 until steps.length()).map { Line("${it + 1}", steps.optString(it)) }, BlockStyle.STEPS),
                ),
                json = o, notes = notes,
            )
        }
    }
}

/** Validation against the source text and the calendar. Each check returns a short reason or null. */
private class Checks(private val text: String, private val today: LocalDate) {
    private val src = text.lowercase()
    private val flat = norm(text)
    private val digits = text.filter { it.isDigit() }
    private val mentions = dateMentions(src)

    fun grounded(value: String): String? {
        val n = norm(value)
        if (n.length < 3 || flat.contains(n)) return null
        return "Not found in the text as written."
    }

    fun hasNumber(x: Double): Boolean {
        val forms = listOf("%.2f".format(Locale.US, x), "%.2f".format(Locale.US, x).replace('.', ','),
            if (x == x.toLong().toDouble()) x.toLong().toString() else "%.1f".format(Locale.US, x))
        return forms.any { src.contains(it) }
    }

    /**
     * Checks a date against the place in the text that names it: the weekday written next to that
     * date (not any weekday in the text), a day/month order the text leaves open, the year when the
     * text gives none (the next such date from today), and a past date for something still to come.
     */
    fun date(v: String, futureExpected: Boolean): String? {
        if (v.isBlank()) return null
        val d = try { LocalDate.parse(v) } catch (e: Exception) { return "Not a real date: $v" }
        val reasons = mutableListOf<String>()
        val here = mentions.filter { it.matches(d) }
        here.firstOrNull { it.weekday != null && it.weekday != d.dayOfWeek }?.let {
            reasons += "The text says \"${written(it)}\", but ${prettyDate(v)} is a ${dayName(d.dayOfWeek)}."
        }
        here.firstOrNull { it.numeric && it.a <= 12 && it.b <= 12 && it.a != it.b && it.weekday == null }?.let { m ->
            // a past date (a receipt's "03/12/26") keeps its year in the other reading: 12 Mar 2026, not the next 12 March
            fun inYear(day: Int, month: Int) =
                (if (d.isBefore(today)) runCatching { LocalDate.of(d.year, month, day) }.getOrNull() else null) ?: upcoming(day, month)
            val other = if (m.a == d.dayOfMonth && m.b == d.monthValue) inYear(m.b, m.a) else inYear(m.a, m.b)
            reasons += "The text says \"${written(m)}\": that could also be ${other?.let { short(it) } ?: "another date"}. Day and month may be swapped."
        }
        if (reasons.isEmpty()) {
            // no written date matched: a lone weekday ("this Saturday") must still agree
            val loose = looseWeekdays(src, mentions)
            if (here.isEmpty() && loose.size == 1 && loose.first() != d.dayOfWeek)
                reasons += "The text says ${dayName(loose.first())}, but ${prettyDate(v)} is a ${dayName(d.dayOfWeek)}."
        }
        val noYear = here.firstOrNull { it.year == null }
        if (futureExpected && noYear != null) {
            val (day, month) = noYear.dayMonth(d)
            val next = upcoming(day, month)
            if (next != null && next != d) reasons +=
                if (d.isBefore(today)) "The text gives no year, and ${short(d)} has passed. The next ${short(next, withYear = false)} is ${short(next)}."
                else "The text gives no year; the next ${short(next, withYear = false)} is ${short(next)}, not ${d.year}."
        }
        if (futureExpected && d.isBefore(today) && reasons.none { it.contains("has passed") })
            reasons += "This date has already passed, but the text reads as something still to come."
        if (reasons.isEmpty() && abs(ChronoUnit.DAYS.between(today, d)) > 550) reasons += "Far from today; check the year."
        return reasons.takeIf { it.isNotEmpty() }?.joinToString(" ")
    }

    /** the next (day, month) from today, today included */
    private fun upcoming(day: Int, month: Int): LocalDate? =
        nextDate(day, month, today.year)?.let { if (it.isBefore(today)) nextDate(day, month, today.year + 1) else it }
            ?: nextDate(day, month, today.year + 1)

    /** the mention as written, in its original case */
    private fun written(m: Mention): String =
        (if (src.length == text.length) text.substring(m.range) else m.text).trim().trimEnd(',', '.')

    fun time(v: String): String? = if (v.isBlank() || parseTime(v) != null) null else "Not a valid time: $v"

    fun phone(v: String): String? {
        if (v.isBlank()) return null
        val d = v.filter { it.isDigit() }
        if (d.length !in 7..15) return "Too ${if (d.length < 7) "short" else "long"} for a phone number."
        return if (digits.contains(d) || digits.contains(d.takeLast(9))) null else "These digits are not in the text."
    }

    fun email(v: String): String? {
        if (v.isBlank()) return null
        if (!Regex("^[^@\\s]+@[^@\\s]+\\.[A-Za-z]{2,}$").matches(v)) return "Not a valid email address."
        return grounded(v)
    }

    /** A tracking number that the text introduces as an order number. */
    fun tracking(v: String): String? {
        if (v.isBlank()) return null
        grounded(v)?.let { return it }
        val at = src.indexOf(v.lowercase())
        if (at < 0) return null
        val before = src.substring((at - 24).coerceAtLeast(0), at)
        return if (Regex("order\\s*(no\\.?|number|#|ref)?\\W*$").containsMatchIn(before) && !before.contains("track"))
            "The text calls this the order number, not a tracking number." else null
    }

    companion object {
        fun norm(s: String) = s.lowercase().filter { it.isLetterOrDigit() }
    }
}

// ---------------------------------------------------------------- dates written in the text

/** A date as written: "Thursday 15th January", "Sun 10 Jan", "Tue 08/12", "28/11/26". */
private data class Mention(
    val text: String, val weekday: DayOfWeek?, val numeric: Boolean,
    /** textual: a = day, b = month. numeric: the two numbers in written order */
    val a: Int, val b: Int, val year: Int?, val range: IntRange,
) {
    fun matches(d: LocalDate): Boolean = if (!numeric) a == d.dayOfMonth && b == d.monthValue
        else (a == d.dayOfMonth && b == d.monthValue) || (b == d.dayOfMonth && a == d.monthValue)

    /** the reading that gave [d]: (day, month) */
    fun dayMonth(d: LocalDate): Pair<Int, Int> = if (!numeric || a == d.dayOfMonth) a to b else b to a
}

private const val WD = "(?:(mon|tue|wed|thu|fri|sat|sun)(?:day|s|sday|nesday|r|rs|rsday|urday)?\\b\\.?,?\\s+(?:the\\s+)?)?"
private const val MON = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\\b\\.?"
private val DAY_MONTH = Regex("\\b$WD(\\d{1,2})(?:st|nd|rd|th)?\\s+(?:of\\s+)?$MON(?:,?\\s+(\\d{4}))?")
private val MONTH_DAY = Regex("\\b$WD$MON\\s+(\\d{1,2})(?:st|nd|rd|th)?\\b(?:,?\\s+(\\d{4}))?")
/** 08/12, 08/12/26, 08.12.2026; not 3.40 (a time or a price) and not 1/2 tsp */
private val NUMERIC = Regex("\\b$WD(?<![\\d/.])(\\d{1,2})(?:/(\\d{1,2})(?:/(\\d{2,4}))?|\\.(\\d{1,2})\\.(\\d{2,4}))(?![\\d/])(?!\\s*(?:tsp|tbsp|cups?|kg|g\\b|lb|oz|pints?|inch))")
private val MONTHS = listOf("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
private val WEEKDAY_WORD = Regex("\\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\\.?(?=\\s+\\d))\\b")

private fun weekdayOf(s: String?): DayOfWeek? = when (s?.take(3)) {
    "mon" -> DayOfWeek.MONDAY; "tue" -> DayOfWeek.TUESDAY; "wed" -> DayOfWeek.WEDNESDAY; "thu" -> DayOfWeek.THURSDAY
    "fri" -> DayOfWeek.FRIDAY; "sat" -> DayOfWeek.SATURDAY; "sun" -> DayOfWeek.SUNDAY; else -> null
}

private fun year(s: String?): Int? = s?.takeIf { it.isNotEmpty() }?.toInt()?.let { if (it < 100) 2000 + it else it }

private fun dateMentions(src: String): List<Mention> = buildList {
    DAY_MONTH.findAll(src).forEach { m ->
        val g = m.groupValues
        add(Mention(m.value.trim(), weekdayOf(g[1].ifEmpty { null }), false, g[2].toInt(), MONTHS.indexOf(g[3].take(3)) + 1, year(g[4]), m.range))
    }
    MONTH_DAY.findAll(src).forEach { m ->
        val g = m.groupValues
        if (none { it.range.first <= m.range.first && m.range.first <= it.range.last })
            add(Mention(m.value.trim(), weekdayOf(g[1].ifEmpty { null }), false, g[3].toInt(), MONTHS.indexOf(g[2].take(3)) + 1, year(g[4]), m.range))
    }
    NUMERIC.findAll(src).forEach { m ->
        val g = m.groupValues
        val second = g[3].ifEmpty { g[5] }.toInt()
        add(Mention(m.value.trim(), weekdayOf(g[1].ifEmpty { null }), true, g[2].toInt(), second, year(g[4].ifEmpty { g[6] }), m.range))
    }
}

/** weekdays written on their own, not as part of a date */
private fun looseWeekdays(src: String, mentions: List<Mention>): Set<DayOfWeek> =
    WEEKDAY_WORD.findAll(src).filter { w -> mentions.none { w.range.first in it.range } }.mapNotNull { weekdayOf(it.value) }.toSet()

private fun nextDate(day: Int, month: Int, year: Int): LocalDate? = runCatching { LocalDate.of(year, month, day) }.getOrNull()

private fun dayName(d: DayOfWeek) = d.getDisplayName(TextStyle.FULL, Locale.ENGLISH)

private fun short(d: LocalDate, withYear: Boolean = true): String =
    d.format(DateTimeFormatter.ofPattern(if (withYear) "EEE d MMM yyyy" else "d MMM", Locale.ENGLISH))

fun parseTime(v: String): LocalTime? =
    if (Regex("^([01]?\\d|2[0-3]):[0-5]\\d$").matches(v)) LocalTime.parse(v.padStart(5, '0')) else null

fun prettyDate(v: String): String = try {
    LocalDate.parse(v).format(DateTimeFormatter.ofPattern("EEE d MMM yyyy", Locale.ENGLISH))
} catch (e: Exception) { "" }

private fun timeRange(start: String, end: String) = when {
    start.isBlank() -> ""
    end.isBlank() -> start
    else -> "$start–$end"
}

fun money(x: Double) = "%.2f".format(Locale.US, x)

private fun duration(min: Int) = when {
    min <= 0 -> ""
    min < 60 -> "$min min"
    min % 60 == 0 -> "${min / 60} h"
    else -> "${min / 60} h ${min % 60} min"
}

fun statusLabel(s: String) = when (s) {
    "ordered" -> "Ordered"
    "shipped" -> "Shipped"
    "in_transit" -> "In transit"
    "out_for_delivery" -> "Out for delivery"
    "delivered" -> "Delivered"
    "exception" -> "Problem with delivery"
    else -> ""
}

/** The fake engine's answer to the detect call for text that is not a sample: the rules' leader. */
fun guessType(text: String): DocType =
    detectByRules(text).scores.entries.maxByOrNull { it.value }?.takeIf { it.value > 0 }?.key ?: DocType.EVENT

/** The top-level fields in the order the card shows them while they stream in: (JSON key, label). */
val DocType.streamFields: List<Pair<String, String>> get() = when (this) {
    DocType.RECEIPT -> listOf("merchant" to "Merchant", "date" to "Date", "items" to "Items", "tax" to "Tax", "total" to "Total", "currency" to "Currency", "payment" to "Paid by")
    DocType.EVENT -> listOf("title" to "Title", "date" to "Date", "start_time" to "Starts", "end_time" to "Ends", "location" to "Where", "organizer" to "Organiser", "notes" to "Notes")
    DocType.CONTACT -> listOf("name" to "Name", "job_title" to "Role", "company" to "Company", "phone" to "Phone", "email" to "Email", "website" to "Website", "address" to "Address")
    DocType.SHIPMENT -> listOf("carrier" to "Carrier", "tracking_number" to "Tracking", "status" to "Status", "eta" to "Expected", "contents" to "Contents", "sender" to "From")
    DocType.RECIPE -> listOf("title" to "Title", "servings" to "Serves", "total_minutes" to "Minutes", "ingredients" to "Ingredients", "steps" to "Method")
}

fun plural(n: Int, one: String, many: String = one + "s") = if (n == 1) "1 $one" else "$n $many"
