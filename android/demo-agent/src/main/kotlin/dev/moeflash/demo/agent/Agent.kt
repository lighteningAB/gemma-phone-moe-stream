package dev.moeflash.demo.agent

import org.json.JSONArray
import org.json.JSONObject
import java.time.DayOfWeek
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.time.temporal.TemporalAdjusters
import java.util.Locale

/** The tools the model may plan with. Every one runs through a standard intent or app storage. */
enum class Tool(val key: String, val label: String, val verb: String, val icon: Int) {
    ALARM("alarm", "Alarm", "Set alarm", R.drawable.ic_tool_alarm),
    TIMER("timer", "Timer", "Start timer", R.drawable.ic_tool_timer),
    EVENT("event", "Calendar", "Add to calendar", R.drawable.ic_tool_event),
    SMS("sms", "Text message", "Draft text", R.drawable.ic_tool_sms),
    EMAIL("email", "Email", "Draft email", R.drawable.ic_tool_email),
    MAP("map", "Map", "Search map", R.drawable.ic_tool_map),
    NOTE("note", "Note", "Save note", R.drawable.ic_tool_note);

    companion object { fun of(key: String) = entries.firstOrNull { it.key == key.trim().lowercase() } }
}

/** One validated step of a plan. */
sealed interface Action {
    val tool: Tool
    data class Alarm(val time: LocalTime, val label: String) : Action { override val tool = Tool.ALARM }
    data class Timer(val minutes: Int, val label: String) : Action { override val tool = Tool.TIMER }
    data class Event(val title: String, val start: LocalDateTime, val minutes: Int, val place: String) : Action { override val tool = Tool.EVENT }
    data class Sms(val to: String, val body: String) : Action { override val tool = Tool.SMS }
    data class Email(val to: String, val subject: String, val body: String) : Action { override val tool = Tool.EMAIL }
    data class MapSearch(val query: String) : Action { override val tool = Tool.MAP }
    data class Note(val text: String) : Action { override val tool = Tool.NOTE }
}

/** A step as the model wrote it: either usable, or rejected with a reason the person can read. */
data class PlannedStep(
    val raw: JSONObject, val action: Action?, val problem: String?, val tool: Tool?,
    /** what the app's own date and time checks could not confirm ("Check this" on the card) */
    val doubts: List<Doubt> = emptyList(),
)

object Agent {
    const val MAX_STEPS = 4
    private val HM = DateTimeFormatter.ofPattern("HH:mm")

    // ---------------------------------------------------------------- the plan prompt

    /**
     * Today's date and weekday plus a table of the next seven days, so the model looks a weekday up
     * instead of counting (the 26B was a day off on two scored items). 320-352 prompt tokens with the
     * chat template for a one-line to a three-step request (up to 372 when the week crosses New Year),
     * counted with the Gemma 4 tokenizer; the old prompt without the table was 249-281 (269 on the phone). The schema constrains the shape but is not
     * shown to the model, so every field is named here in the order the schema wants it.
     */
    // The parts that change (day table daily, clock every minute) come last so the service's prompt
    // cache keeps the fixed tool list: on the phone the clock in line one cost 16-20 s of re-reading per request.
    fun systemPrompt(now: LocalDateTime): String {
        val today = now.toLocalDate()
        // MM-DD costs 61 tokens for the week against 96 for full dates (Gemma splits digits); a day past New Year gets its year
        val days = (1..7L).joinToString(", ") { val d = today.plusDays(it)
            "${short(d.dayOfWeek)} " + if (d.year == today.year) "%02d-%02d".format(d.monthValue, d.dayOfMonth) else d.toString() }
        return """
You are an offline phone assistant.
Turn the request into 1-4 tool steps. Tools and fields:
alarm: time (HH:MM, 24h), label
timer: minutes, label
event: title, date (YYYY-MM-DD), time (HH:MM), minutes (length), place
sms: to (name or number), body
email: to, subject, body
map: query
note: text
Reply as JSON {"steps":[{"tool":"alarm","time":"06:40","label":"Wake up"}, ...]}.
Rules: a weekday means its date in the 7-day list; "lunch" is 12:30, "tonight" 19:00; a reminder at a time is an alarm with that label; event length 60 unless said; place "" if none. Use only facts in the request. Write message bodies in the user's voice, short.
Next 7 days (${today.year}): $days.
Now: ${Checks.weekday(today.dayOfWeek)} $today ${now.format(HM)}.
""".trim()
    }

    private fun short(d: DayOfWeek) = d.getDisplayName(java.time.format.TextStyle.SHORT, Locale.ENGLISH)

    private fun str(maxLen: Int) = """{"type":"string","maxLength":$maxLen}"""
    private fun obj(tool: String, vararg fields: Pair<String, String>): String {
        val props = (listOf("tool" to """{"type":"string","enum":["$tool"]}""") + fields)
            .joinToString(",") { (k, v) -> "\"$k\":$v" }
        val req = (listOf("tool") + fields.map { it.first }).joinToString(",") { "\"$it\"" }
        return """{"type":"object","properties":{$props},"required":[$req],"additionalProperties":false}"""
    }

    /** anyOf per tool, so each step carries only its own fields (fewer tokens to write). */
    val schema: String by lazy {
        val time = str(5)
        val mins = """{"type":"integer","minimum":1,"maximum":1440}"""
        val items = listOf(
            obj("alarm", "time" to time, "label" to str(40)),
            obj("timer", "minutes" to mins, "label" to str(40)),
            obj("event", "title" to str(60), "date" to str(10), "time" to time, "minutes" to mins, "place" to str(60)),
            obj("sms", "to" to str(40), "body" to str(160)),
            obj("email", "to" to str(60), "subject" to str(60), "body" to str(240)),
            obj("map", "query" to str(80)),
            obj("note", "text" to str(200)),
        ).joinToString(",")
        """{"type":"object","properties":{"steps":{"type":"array","minItems":1,"maxItems":$MAX_STEPS,"items":{"anyOf":[$items]}}},"required":["steps"],"additionalProperties":false}"""
    }

    /** A step of a plan that is still streaming: its tool and the values written so far. */
    data class PartialStep(val tool: Tool?, val values: List<String>)

    /** Splits a streaming plan at each "tool" key, so a card can fill in while the model writes it. */
    fun partialSteps(partial: String): List<PartialStep> {
        val starts = Regex("\"tool\"\\s*:\\s*\"(\\w*)").findAll(partial).toList()
        return starts.mapIndexed { i, m ->
            val end = if (i + 1 < starts.size) starts[i + 1].range.first else partial.length
            val body = partial.substring(m.range.last + 1, end)
            val values = Regex("\"(\\w+)\"\\s*:\\s*(\"([^\"]*)\"?|(\\d+))").findAll(body).mapNotNull { v ->
                val key = v.groupValues[1]
                val text = v.groupValues[3].ifEmpty { v.groupValues[4] }.trim()
                when {
                    text.isEmpty() -> null
                    key == "minutes" -> Executor.duration(text.toIntOrNull() ?: return@mapNotNull null)
                    else -> text
                }
            }.toList()
            PartialStep(Tool.of(m.groupValues[1]), values)
        }
    }

    /** Parses and validates the plan. Throws with a readable message if the overall shape is wrong. */
    fun parse(text: String, request: String, now: LocalDateTime): List<PlannedStep> {
        val root = try { JSONObject(text) } catch (e: Exception) {
            throw IllegalStateException("The plan was not complete JSON.")
        }
        val arr: JSONArray = root.optJSONArray("steps") ?: throw IllegalStateException("The plan had no steps.")
        if (arr.length() == 0) throw IllegalStateException("The plan had no steps.")
        return (0 until minOf(arr.length(), MAX_STEPS)).map { i ->
            val o = arr.optJSONObject(i) ?: JSONObject()
            val tool = Tool.of(o.optString("tool"))
            try {
                val a = validate(o, tool)
                PlannedStep(o, a, null, tool, Checks.review(a, request, now))
            } catch (e: IllegalArgumentException) {
                PlannedStep(o, null, e.message, tool)
            }
        }
    }

    private fun JSONObject.text(k: String) = optString(k, "").trim()

    private fun validate(o: JSONObject, tool: Tool?): Action = when (tool) {
        null -> throw IllegalArgumentException("Unknown tool \"${o.optString("tool")}\".")
        Tool.ALARM -> Action.Alarm(clock(o.text("time")), o.text("label").ifEmpty { "Alarm" })
        Tool.TIMER -> {
            val m = o.optInt("minutes", 0)
            require(m in 1..1440) { "A timer of $m minutes is out of range." }
            Action.Timer(m, o.text("label"))
        }
        Tool.EVENT -> {
            val title = o.text("title"); require(title.isNotEmpty()) { "The event has no title." }
            val date = try { LocalDate.parse(o.text("date")) } catch (e: Exception) {
                throw IllegalArgumentException("\"${o.text("date")}\" is not a date.")
            }
            val minutes = o.optInt("minutes", 60).let { if (it in 5..1440) it else 60 }
            Action.Event(title, LocalDateTime.of(date, clock(o.text("time"))), minutes, o.text("place"))
        }
        Tool.SMS -> {
            require(o.text("body").isNotEmpty()) { "The message is empty." }
            Action.Sms(o.text("to"), o.text("body"))
        }
        Tool.EMAIL -> {
            require(o.text("body").isNotEmpty() || o.text("subject").isNotEmpty()) { "The email is empty." }
            Action.Email(o.text("to"), o.text("subject"), o.text("body"))
        }
        Tool.MAP -> Action.MapSearch(o.text("query").also { require(it.isNotEmpty()) { "Nothing to search for." } })
        Tool.NOTE -> Action.Note(o.text("text").also { require(it.isNotEmpty()) { "The note is empty." } })
    }

    /** "06:40", "6:40", "18.30" -> LocalTime; anything else is rejected. */
    fun clock(s: String): LocalTime {
        val m = Regex("^(\\d{1,2})[:.](\\d{2})$").find(s.trim())
            ?: throw IllegalArgumentException("\"$s\" is not a clock time.")
        val h = m.groupValues[1].toInt(); val min = m.groupValues[2].toInt()
        require(h in 0..23 && min in 0..59) { "\"$s\" is not a clock time." }
        return LocalTime.of(h, min)
    }


    // ---------------------------------------------------------------- the small model

    /** Fallback when the engine cannot list its models. */
    const val SMALL_MODEL = "gemma-4-E4B_q4_0-it"

    // ---------------------------------------------------------------- built-in requests and fake answers

    /**
     * A chip request with the plans the fake engine streams for the 26B ([big]) and the E4B ([small]).
     * [recorded] names the scored item (tools/demo-gap/items_agent.py) whose real Mac outputs the two
     * fake plans copy, with dates moved from the reference day (Wed 2026-11-25) to today; null means
     * the fake plans are written for this app, not measured.
     */
    data class Sample(
        val chip: String, val request: String,
        val big: (LocalDate) -> String, val small: (LocalDate) -> String,
        val recorded: String? = null,
    )

    private fun next(d: LocalDate, w: DayOfWeek) = d.with(TemporalAdjusters.next(w))
    private fun steps(vararg s: String) = """{"steps":[${s.joinToString(",")}]}"""
    private fun alarm(t: String, l: String) = """{"tool":"alarm","time":"$t","label":"$l"}"""
    private fun timer(m: Int, l: String) = """{"tool":"timer","minutes":$m,"label":"$l"}"""
    private fun event(title: String, d: LocalDate, t: String, m: Int, place: String = "") =
        """{"tool":"event","title":"$title","date":"$d","time":"$t","minutes":$m,"place":"$place"}"""
    private fun sms(to: String, body: String) = """{"tool":"sms","to":"$to","body":"$body"}"""
    private fun email(to: String, subj: String, body: String) = """{"tool":"email","to":"$to","subject":"$subj","body":"$body"}"""
    private fun map(q: String) = """{"tool":"map","query":"$q"}"""
    private fun note(t: String) = """{"tool":"note","text":"$t"}"""

    /** The E4B writes indented JSON (1.8 times the tokens on the scored set); the fake copies that. */
    private fun indented(json: String) = JSONObject(json).toString(2)

    val samples = listOf(
        Sample(
            "Alarm, dentist, dinner",
            "Wake me at 6:40 and remind me to call the dentist at lunch. Also add dinner with Sam on Friday 7pm at Dishoom.",
            { d -> steps(alarm("06:40", "Wake up"), alarm("12:30", "Call the dentist"), event("Dinner with Sam", next(d, DayOfWeek.FRIDAY), "19:00", 120, "Dishoom")) },
            { d -> indented(steps(alarm("06:40", "Wake up"), alarm("12:30", "Call the dentist"), event("Dinner with Sam", next(d, DayOfWeek.FRIDAY), "19:00", 60, "Dishoom"))) },
        ),
        Sample(
            "Bins at half nine",
            "Remind me at half past nine tonight to put the bins out.",
            { _ -> steps(alarm("21:30", "put the bins out")) },
            { _ -> indented(steps(alarm("19:30", "Put the bins out"))) },
            recorded = "a14",
        ),
        Sample(
            "Boiler: note, email, reminder",
            "Note that the boiler pressure was 1.2 bar, email the landlord about it, and set a reminder for 9am tomorrow to check it again.",
            { _ -> steps(note("Boiler pressure was 1.2 bar"), email("landlord", "Boiler pressure update", "The boiler pressure was 1.2 bar."), alarm("09:00", "Check boiler pressure")) },
            { _ -> indented(steps(email("landlord", "Boiler Pressure", "The boiler pressure was 1.2 bar."), alarm("09:00", "Check boiler pressure"))) },
            recorded = "a36",
        ),
        Sample(
            "Stand-up, planning, retro",
            "Put a 30 minute stand-up on Monday at 9:15, a 2 hour planning session on Tuesday at 1pm, and the retro on the Friday after next at 3:30.",
            { d -> steps(event("stand-up", next(d, DayOfWeek.MONDAY), "09:15", 30), event("planning session", next(d, DayOfWeek.TUESDAY), "13:00", 120), event("retro", next(d, DayOfWeek.FRIDAY).plusDays(7), "15:30", 60)) },
            // recorded: "Tuesday" became the next day's date (a Thursday on the reference day), the retro a week later than the 26B's
            { d -> indented(steps(event("Stand-up", next(d, DayOfWeek.MONDAY), "09:15", 30), event("Planning session", d.plusDays(1), "13:00", 120), event("Retro", next(d, DayOfWeek.FRIDAY).plusDays(14), "15:30", 60))) },
            recorded = "a43",
        ),
        Sample(
            "Lunch with Noor, Thursday",
            "Put lunch with Noor in my calendar for Thursday.",
            // recorded: here the 26B is the one a day off (Friday for Thursday)
            { d -> steps(event("Lunch with Noor", next(d, DayOfWeek.THURSDAY).plusDays(1), "12:30", 60)) },
            { d -> indented(steps(event("lunch with Noor", next(d, DayOfWeek.THURSDAY), "12:30", 60))) },
            recorded = "a10",
        ),
        Sample(
            "Pasta timer + note",
            "Pasta's on, set an 11 minute timer, and note that we're out of parmesan.",
            { _ -> steps(timer(11, "Pasta"), note("Out of parmesan")) },
            { _ -> indented(steps(timer(11, "Pasta"), note("We're out of parmesan"))) },
        ),
        Sample(
            "Text Sam, map",
            "Text Sam that dinner on Friday at 7 is booked and show me how to get to Dishoom King's Cross.",
            { _ -> steps(sms("Sam", "Dinner's booked for Friday at 7 at Dishoom King's Cross. See you there!"), map("Dishoom King's Cross")) },
            { _ -> indented(steps(sms("Sam", "Dinner on Friday at 7 is booked."), map("Dishoom King's Cross"))) },
        ),
    )

    /** Fake plan for a typed request that is not one of the samples (both models). */
    fun fakePlanFor(request: String): String {
        val note = JSONObject().put("tool", "note").put("text", request.take(180))
        return JSONObject().put("steps", JSONArray().put(note)).toString()
    }
}
