package dev.moeflash.demo.interpreter

import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import org.json.JSONObject

/**
 * Every prompt the app sends. All three are kept small on purpose: the phone reads a prompt at about
 * 15 tokens/s and writes at 6-8 tokens/s, and a person is waiting on each one.
 */
object Prompts {
    /** Fixed system message: identical for every translation, so the service can reuse it from the cache. (~60 tokens) */
    private val TRANSLATE_SYSTEM = system(
        "You are an interpreter for a face-to-face conversation between two people. Translate each message " +
            "faithfully into the requested language, keeping names, numbers, doses and meaning. Reply with the " +
            "translation only, on one line: no quotes, no notes, no romanization."
    )

    /**
     * One utterance -> one line of translation. About 90-140 prompt tokens (the system part is
     * cached after the first call), answers of 15-60 tokens; stops at the first newline.
     */
    fun translate(text: String, from: Lang, to: Lang, tone: Tone, previous: String?): GenRequest {
        val ctx = previous?.let { "\nFor context, the message before was: \"${it.take(140)}\"" } ?: ""
        return GenRequest(
            messages = listOf(
                TRANSLATE_SYSTEM,
                user("Translate from ${from.promptName} into ${to.promptName}. Tone: ${tone.instruction}.$ctx\nMessage: $text"),
            ),
            maxTokens = 110,
            temperature = 0.2f,
            stop = listOf("\n"),
            fakeResponse = Samples.translations[text.trim()] ?: to.fakeFallback,
        )
    }

    /**
     * "What they probably mean": one or two sentences for the listener, in the listener's language.
     * About 110-160 prompt tokens, answer capped at 90.
     */
    fun explain(original: String, translation: String, from: Lang, to: Lang): GenRequest = GenRequest(
        messages = listOf(
            user(
                "Two people are talking through an interpreter. One of them said in ${from.promptName}: \"$original\"\n" +
                    "It was translated into ${to.promptName} as: \"$translation\"\n" +
                    "For the listener, write in ${to.promptName}, in at most two short sentences, what the speaker probably " +
                    "means and any cultural nuance (politeness, indirectness, local custom). If it is plain and direct, " +
                    "say so in one sentence. Plain text, no markdown, no preamble."
            )
        ),
        maxTokens = 90,
        temperature = 0.3f,
        stop = listOf("\n\n"),
        fakeResponse = Samples.notes[original.trim()]
            ?: "(Demo) A short note on what they probably mean, and on tone and custom, appears here when the model runs.",
    )

    const val PHRASE_COUNT = 4

    /** Shape only; the field names are spelled out in the prompt too, because the model never sees this. */
    val PHRASE_SCHEMA = """
        {"type":"object","properties":{"phrases":{"type":"array","minItems":$PHRASE_COUNT,"maxItems":$PHRASE_COUNT,
        "items":{"type":"object","properties":{"phrase":{"type":"string"},"translation":{"type":"string"},
        "pronunciation":{"type":"string"}},"required":["phrase","translation","pronunciation"],
        "additionalProperties":false}}},"required":["phrases"],"additionalProperties":false}
    """.trimIndent().replace("\n", "")

    /**
     * Situational phrase book as JSON. About 150 prompt tokens; 4 phrases come to roughly 180-260
     * tokens of output depending on the script, so maxTokens leaves room to close the object.
     */
    fun phrases(situation: String, mine: Lang, theirs: Lang, tone: Tone): GenRequest = GenRequest(
        messages = listOf(
            user(
                "I am travelling and I speak ${mine.promptName}. I need to talk with someone who speaks ${theirs.promptName}.\n" +
                    "Situation: ${situation.take(200)}\n" +
                    "Write the $PHRASE_COUNT most useful short phrases I would say in this situation (each under 12 words). " +
                    "Reply as JSON: an object with \"phrases\", a list of $PHRASE_COUNT objects, each with \"phrase\" " +
                    "(in ${mine.promptName}), \"translation\" (the same phrase in ${theirs.promptName}, ${tone.instruction}, " +
                    "in its usual script) and \"pronunciation\" (how to say the translation, spelled simply for a " +
                    "${mine.promptName} speaker)."
            )
        ),
        maxTokens = 340,
        temperature = 0.3f,
        jsonSchema = PHRASE_SCHEMA,
        fakeResponse = Samples.phraseSetFor(situation),
    )
}

data class Phrase(val phrase: String, val translation: String, val pronunciation: String)

/**
 * Reads the phrase objects that are already complete in a JSON text that may still be streaming:
 * `{"phrases":[{...},{...},{"phr` gives the first two. Invalid or empty entries are dropped.
 */
fun completedPhrases(text: String): List<Phrase> {
    val start = text.indexOf('[').takeIf { it >= 0 } ?: return emptyList()
    val out = mutableListOf<Phrase>()
    var depth = 0
    var inString = false
    var escape = false
    var objStart = -1
    for (i in start + 1 until text.length) {
        val c = text[i]
        if (inString) {
            when {
                escape -> escape = false
                c == '\\' -> escape = true
                c == '"' -> inString = false
            }
            continue
        }
        when (c) {
            '"' -> inString = true
            '{' -> { if (depth == 0) objStart = i; depth++ }
            '}' -> {
                depth--
                if (depth == 0 && objStart >= 0) {
                    runCatching { JSONObject(text.substring(objStart, i + 1)) }.getOrNull()?.let { o ->
                        val p = Phrase(
                            o.optString("phrase").trim(),
                            o.optString("translation").trim(),
                            o.optString("pronunciation").trim(),
                        )
                        if (p.phrase.isNotEmpty() && p.translation.isNotEmpty()) out += p
                    }
                    objStart = -1
                }
            }
            ']' -> if (depth == 0) return out
        }
    }
    return out
}

/** One line, no wrapping quotes or "Translation:" label: what a model sometimes adds despite the prompt. */
fun cleanTranslation(raw: String): String {
    var s = raw.lineSequence().map { it.trim() }.firstOrNull { it.isNotEmpty() } ?: return ""
    s = s.replace(Regex("^(translation|traducción|traduction|übersetzung)\\s*:\\s*", RegexOption.IGNORE_CASE), "")
    val pairs = listOf("\"" to "\"", "“" to "”", "「" to "」", "«" to "»", "'" to "'")
    for ((open, close) in pairs) {
        if (s.length > 2 && s.startsWith(open) && s.endsWith(close)) s = s.substring(open.length, s.length - close.length).trim()
    }
    return s
}
