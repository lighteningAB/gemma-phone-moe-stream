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
data class PlannedStep(val raw: JSONObject, val action: Action?, val problem: String?, val tool: Tool?)

object Agent {
    const val MAX_STEPS = 4
    private val HM = DateTimeFormatter.ofPattern("HH:mm")

    // ---------------------------------------------------------------- turn 1: plan

    /**
     * Compact on purpose: about 190 tokens with the date line. The schema constrains the shape but is
     * not shown to the model, so every field is named here in the order the schema wants it.
     */
    fun systemPrompt(now: LocalDateTime): String {
        val day = now.dayOfWeek.getDisplayName(java.time.format.TextStyle.FULL, Locale.ENGLISH)
        return """
You are an offline phone assistant. Now: $day ${now.toLocalDate()} ${now.format(HM)}.
Turn the request into 1-4 tool steps. Tools and fields:
alarm: time (HH:MM, 24h), label
timer: minutes, label
event: title, date (YYYY-MM-DD), time (HH:MM), minutes (length), place
sms: to (name or number), body
email: to, subject, body
map: query
note: text
Reply as JSON {"steps":[{"tool":"alarm","time":"06:40","label":"Wake up"}, ...]}.
Rules: a weekday means its next date after today; "lunch" is 12:30, "tonight" 19:00; a reminder at a time is an alarm with that label; event length 60 unless said; place "" if none. Use only facts in the request. Write message bodies in the user's voice, short.
""".trim()
    }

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

    /** Tools named so far in a plan that is still streaming, for placeholder cards. */
    fun toolsSoFar(partial: String): List<Tool?> =
        Regex("\"tool\"\\s*:\\s*\"(\\w+)\"").findAll(partial).map { Tool.of(it.groupValues[1]) }.toList()

    /** Parses and validates the plan. Throws with a readable message if the overall shape is wrong. */
    fun parse(text: String, now: LocalDateTime): List<PlannedStep> {
        val root = try { JSONObject(text) } catch (e: Exception) {
            throw IllegalStateException("The plan was not complete JSON.")
        }
        val arr: JSONArray = root.optJSONArray("steps") ?: throw IllegalStateException("The plan had no steps.")
        if (arr.length() == 0) throw IllegalStateException("The plan had no steps.")
        return (0 until minOf(arr.length(), MAX_STEPS)).map { i ->
            val o = arr.optJSONObject(i) ?: JSONObject()
            val tool = Tool.of(o.optString("tool"))
            try {
                PlannedStep(o, validate(o, tool, now), null, tool)
            } catch (e: IllegalArgumentException) {
                PlannedStep(o, null, e.message, tool)
            }
        }
    }

    private fun JSONObject.text(k: String) = optString(k, "").trim()

    private fun validate(o: JSONObject, tool: Tool?, now: LocalDateTime): Action = when (tool) {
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
            require(!date.isBefore(now.toLocalDate())) { "The date ${o.text("date")} is in the past." }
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

    // ---------------------------------------------------------------- turn 2: report back

    /** One line per step with what really happened; about 15 tokens a line. */
    fun resultsPrompt(lines: List<String>): String =
        "Results:\n" + lines.mapIndexed { i, l -> "${i + 1}. $l" }.joinToString("\n") +
            "\nIn at most two short sentences of plain text, tell me what is done and what I still need to do. " +
            "No JSON, no markdown."

    // ---------------------------------------------------------------- built-in sample requests and fake answers

    data class Sample(val chip: String, val request: String, val fakePlan: (LocalDateTime) -> String, val fakeReply: String)

    private fun nextDow(now: LocalDateTime, d: DayOfWeek) = now.toLocalDate().with(TemporalAdjusters.next(d))

    val samples = listOf(
        Sample(
            "Alarm, dentist, dinner",
            "Wake me at 6:40 and remind me to call the dentist at lunch. Also add dinner with Sam on Friday 7pm at Dishoom.",
            { now ->
                """{"steps":[{"tool":"alarm","time":"06:40","label":"Wake up"},""" +
                    """{"tool":"alarm","time":"12:30","label":"Call the dentist"},""" +
                    """{"tool":"event","title":"Dinner with Sam","date":"${nextDow(now, DayOfWeek.FRIDAY)}","time":"19:00","minutes":120,"place":"Dishoom"}]}"""
            },
            "Your 6:40 wake-up and the 12:30 reminder to call the dentist are set. Dinner with Sam at Dishoom is open in Calendar; tap Save there to keep it.",
        ),
        Sample(
            "Tell Sam it's booked",
            "Text Sam that dinner on Friday at 7 is booked and show me how to get to Dishoom King's Cross.",
            { _ ->
                """{"steps":[{"tool":"sms","to":"Sam","body":"Dinner's booked for Friday at 7 at Dishoom King's Cross. See you there!"},""" +
                    """{"tool":"map","query":"Dishoom King's Cross"}]}"""
            },
            "Your message to Sam is drafted; pick Sam and press send in Messages. The map to Dishoom King's Cross is open.",
        ),
        Sample(
            "Pasta timer + note",
            "Pasta's on, set an 11 minute timer, and note that we're out of parmesan.",
            { _ ->
                """{"steps":[{"tool":"timer","minutes":11,"label":"Pasta"},{"tool":"note","text":"Out of parmesan, buy more"}]}"""
            },
            "An 11-minute pasta timer is running, and I noted that you're out of parmesan.",
        ),
        Sample(
            "Running late",
            "Email Alex that I'll be 20 minutes late to the 3pm review, and find a coffee place near Old Street.",
            { _ ->
                """{"steps":[{"tool":"email","to":"Alex","subject":"Running 20 minutes late","body":"Hi Alex, I'll be about 20 minutes late to the 3pm review. Sorry, see you soon."},""" +
                    """{"tool":"map","query":"coffee near Old Street"}]}"""
            },
            "The email to Alex is drafted; add the address and send it. Coffee places near Old Street are on the map.",
        ),
    )

    /** Fake plan for a request typed in fake mode that is not one of the samples. */
    fun fakePlanFor(request: String): String {
        val note = JSONObject().put("tool", "note").put("text", request.take(180))
        return JSONObject().put("steps", JSONArray().put(note)).toString()
    }
    const val FAKE_REPLY_GENERIC = "I saved that as a note in this app. The fake engine only knows the sample requests; the real model plans any of them."

    /** The reply the fake engine gives when steps were only rehearsed (autorun). */
    const val FAKE_REPLY_REHEARSAL =
        "This was a rehearsal, so nothing was set yet. Tap each card to set the 6:40 alarm, the 12:30 dentist reminder and add dinner with Sam on Friday."
}
