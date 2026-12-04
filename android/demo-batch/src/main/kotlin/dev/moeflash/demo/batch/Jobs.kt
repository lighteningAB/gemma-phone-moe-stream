package dev.moeflash.demo.batch

import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import org.json.JSONArray
import org.json.JSONObject

/** Raised when the answer is JSON of the right shape but unusable content (empty summary, no tags...). */
class BadAnswer(message: String) : Exception(message)

/**
 * The three things the batch can do to each note. Every job is one schema-constrained call. The
 * schema only fixes the shape and is not shown to the model, so each prompt names the fields too.
 * The instruction comes before the note so consecutive jobs share a prompt prefix (prompt cache).
 *
 * Rough sizes: instruction ~60-80 tokens, note up to ~150 (cut at [MAX_NOTE_CHARS]), answer
 * 30-120 tokens. At 15 tok/s in and 6-8 out that is about 15-30 s per note, 120-240 notes an hour.
 */
enum class JobType(val key: String, val title: String, val blurb: String, val maxTokens: Int) {
    TAGS("tags", "Tag & summarise", "Up to three topic tags and a one-line summary per note", 96),
    ACTIONS("actions", "Action items", "Every task in the note, with owner and due date when stated", 176),
    TRIAGE("triage", "Sentiment & urgency", "Positive, neutral or negative; low, medium or high; one reason", 80);

    val schema: String
        get() = when (this) {
            TAGS -> """{"type":"object","properties":{
                "tags":{"type":"array","items":{"type":"string","maxLength":24},"minItems":1,"maxItems":3},
                "summary":{"type":"string","maxLength":160}},
                "required":["tags","summary"],"additionalProperties":false}"""
            ACTIONS -> """{"type":"object","properties":{
                "actions":{"type":"array","maxItems":4,"items":{"type":"object","properties":{
                    "task":{"type":"string","maxLength":100},"owner":{"type":"string","maxLength":30},
                    "due":{"type":"string","maxLength":30}},
                    "required":["task","owner","due"],"additionalProperties":false}}},
                "required":["actions"],"additionalProperties":false}"""
            TRIAGE -> """{"type":"object","properties":{
                "sentiment":{"type":"string","enum":["positive","neutral","negative"]},
                "urgency":{"type":"string","enum":["low","medium","high"]},
                "reason":{"type":"string","maxLength":120}},
                "required":["sentiment","urgency","reason"],"additionalProperties":false}"""
        }

    private val instruction: String
        get() = when (this) {
            TAGS -> "Read the note. Reply as JSON with \"tags\": one to three short lowercase topic words, " +
                "and \"summary\": one plain sentence of at most 20 words saying what the note is about."
            ACTIONS -> "Read the note. List every concrete task it asks for or implies. Reply as JSON with " +
                "\"actions\": a list (empty if there are none) of objects with \"task\" (a short imperative phrase), " +
                "\"owner\" (who should do it as written in the note, \"me\" if it is the reader, \"\" if unclear) " +
                "and \"due\" (the deadline as written, \"\" if none)."
            TRIAGE -> "Read the note. Reply as JSON with \"sentiment\" (positive, neutral or negative), " +
                "\"urgency\" (low, medium or high: high means it needs action within a few days or something " +
                "is at risk) and \"reason\": one short sentence explaining the urgency."
        }

    fun request(note: String, sample: Sample?, attempt: Int): GenRequest = GenRequest(
        messages = listOf(
            system("You process notes in a batch. Answer only with the JSON asked for. Plain text inside strings, no markdown."),
            user(instruction + "\n\nNote:\n" + note.take(MAX_NOTE_CHARS)),
        ),
        // a retry after a cut or unusable answer gets more room and a little randomness
        maxTokens = if (attempt == 0) maxTokens else maxTokens + maxTokens / 2,
        temperature = if (attempt == 0) 0f else 0.4f,
        jsonSchema = schema,
        fakeResponse = fakeFor(note, sample),
    )

    /** Parses and cleans an answer; throws [BadAnswer] or a JSON exception when it cannot be used. */
    fun validate(text: String): JSONObject {
        val o = JSONObject(text.trim())
        return when (this) {
            TAGS -> {
                val tags = o.getJSONArray("tags").strings()
                    .map { it.trim().lowercase().trimStart('#').replace(Regex("\\s+"), "-").take(24) }
                    .filter { it.isNotEmpty() }.distinct().take(3)
                val summary = o.getString("summary").trim().replace(Regex("\\s+"), " ")
                if (tags.isEmpty()) throw BadAnswer("no tags")
                if (summary.length < 4) throw BadAnswer("empty summary")
                JSONObject().put("tags", JSONArray(tags)).put("summary", summary)
            }
            ACTIONS -> {
                val list = JSONArray()
                val arr = o.getJSONArray("actions")
                for (i in 0 until arr.length()) {
                    val a = arr.getJSONObject(i)
                    val task = a.optString("task").trim()
                    if (task.length < 3) continue
                    list.put(JSONObject().put("task", task).put("owner", a.optString("owner").trim()).put("due", a.optString("due").trim()))
                }
                JSONObject().put("actions", list)
            }
            TRIAGE -> {
                val sentiment = o.getString("sentiment").lowercase()
                val urgency = o.getString("urgency").lowercase()
                if (sentiment !in SENTIMENTS) throw BadAnswer("sentiment '$sentiment'")
                if (urgency !in URGENCIES) throw BadAnswer("urgency '$urgency'")
                JSONObject().put("sentiment", sentiment).put("urgency", urgency).put("reason", o.optString("reason").trim())
            }
        }
    }

    /** Lower-case words of a result, for search. */
    fun searchText(result: JSONObject?): String = result?.toString()?.lowercase() ?: ""

    private fun fakeFor(note: String, sample: Sample?): String {
        val s = sample ?: return when (this) {
            TAGS -> JSONObject().put("tags", JSONArray(listOf("imported"))).put("summary", note.take(80).substringBefore('\n')).toString()
            ACTIONS -> """{"actions":[]}"""
            TRIAGE -> """{"sentiment":"neutral","urgency":"low","reason":"Canned answer from the fake engine."}"""
        }
        return when (this) {
            TAGS -> JSONObject().put("tags", JSONArray(s.tags)).put("summary", s.summary).toString()
            ACTIONS -> JSONObject().put("actions", JSONArray(s.actions.map { a ->
                val p = a.split("|")
                JSONObject().put("task", p[0]).put("owner", p.getOrElse(1) { "" }).put("due", p.getOrElse(2) { "" })
            })).toString()
            TRIAGE -> JSONObject().put("sentiment", s.sentiment).put("urgency", s.urgency).put("reason", s.reason).toString()
        }
    }

    companion object {
        const val MAX_NOTE_CHARS = 640
        val SENTIMENTS = listOf("positive", "neutral", "negative")
        val URGENCIES = listOf("low", "medium", "high")
        fun of(key: String?) = entries.firstOrNull { it.key == key || it.name.equals(key, true) } ?: TAGS
    }
}

fun JSONArray.strings(): List<String> = (0 until length()).map { optString(it) }

/** Splits an imported text file into notes: blocks separated by blank lines. */
fun splitNotes(text: String, limit: Int = 300): List<String> =
    text.replace("\r\n", "\n").split(Regex("\\n\\s*\\n"))
        .map { it.trim() }.filter { it.length >= 3 }.take(limit)
