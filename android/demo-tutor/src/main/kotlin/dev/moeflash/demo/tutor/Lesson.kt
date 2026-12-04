package dev.moeflash.demo.tutor

import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import org.json.JSONObject

/** One lesson step as the model writes it. */
data class Step(val title: String, val hint: String, val working: String, val check: String, val expected: String)

// ---------------------------------------------------------------------------------------------
// Prompts. The schema is not shown to the model, so every prompt names its fields.
// Rough sizes (Gemma tokenizer, about 4 characters per token): plan ~110 + problem, lesson ~210 +
// problem + plan, judge ~110, explain ~90 + step.
// ---------------------------------------------------------------------------------------------

private const val PLAIN = "Plain text only: no markdown, no LaTeX. Write maths like 3x + 5 = 20, x^2, sqrt(2), 3/4."

/** Call 1 (optional): thinking on, plain-text plan. The thought stream is the scratchpad. */
fun planRequest(problem: String, thinking: Boolean, sample: Sample?) = GenRequest(
    messages = listOf(
        system("You are a careful tutor preparing a lesson. Solve the problem yourself before planning how to teach it."),
        user("Problem:\n$problem\n\nSolve it, then plan how to teach it in 3 to 5 small steps. Reply in under 80 words, " +
            "exactly in this form:\nAnswer: <the final answer>\nSteps: 1) ... 2) ... 3) ...\n$PLAIN"),
    ),
    // thought tokens count towards maxTokens: leave room so the plan still gets written
    maxTokens = if (thinking) 1000 else 200,
    temperature = 0.3f,
    thinking = thinking,
    fakeResponse = sample?.plan ?: "Answer: (worked out in the scratchpad)\nSteps: 1) Name what is asked. 2) Set it up. 3) Work it through. 4) Check.",
    fakeThought = sample?.thought,
)

val LESSON_SCHEMA = """
{"type":"object","properties":{
 "topic":{"type":"string"},
 "steps":{"type":"array","minItems":3,"maxItems":6,"items":{"type":"object","properties":{
   "title":{"type":"string"},"hint":{"type":"string"},"working":{"type":"string"},
   "check":{"type":"string"},"expected":{"type":"string"}},
   "required":["title","hint","working","check","expected"],"additionalProperties":false}},
 "answer":{"type":"string"}},
 "required":["topic","steps","answer"],"additionalProperties":false}
""".trimIndent()

/** Call 2: the lesson, constrained to [LESSON_SCHEMA]; streamed and parsed step by step. */
fun lessonRequest(problem: String, plan: String?, sample: Sample?) = GenRequest(
    messages = listOf(
        system("You are a patient tutor. You lead the student to the answer one small step at a time instead of giving it away."),
        user(buildString {
            append("Problem:\n").append(problem).append("\n\n")
            if (!plan.isNullOrBlank()) append("Your own worked plan (includes the answer):\n").append(plan.trim()).append("\n\n")
            append("Write a step-by-step lesson as JSON with: topic (a few words), steps (3 to 5 items), answer (the final answer, short). ")
            append("Each step has: title (at most 6 words), hint (one sentence nudge that does not give the result), ")
            append("working (the calculation or reasoning for this step, at most 40 words), ")
            append("check (one short question the student answers to confirm the step), ")
            append("expected (the short answer to check, such as a number with its unit). ")
            append(PLAIN)
        }),
    ),
    maxTokens = 900,
    temperature = 0.2f,
    jsonSchema = LESSON_SCHEMA,
    fakeResponse = sample?.lessonJson(),
)

val JUDGE_SCHEMA = """
{"type":"object","properties":{
 "verdict":{"type":"string","enum":["correct","close","wrong"]},
 "feedback":{"type":"string"}},
 "required":["verdict","feedback"],"additionalProperties":false}
""".trimIndent()

/** Call 3 (tiny): judge the student's answer to one check question. */
fun judgeRequest(step: Step, answer: String, fakeVerdict: Verdict) = GenRequest(
    messages = listOf(
        system("You are a kind, brief tutor marking one short answer."),
        user("Question: ${step.check}\nExpected answer: ${step.expected}\nStudent answered: $answer\n\n" +
            "Does the student's answer mean the same as the expected one? Equivalent forms, small rounding and missing units are fine. " +
            "Reply as JSON with verdict (correct, close or wrong) and feedback (one encouraging sentence, at most 25 words; " +
            "if wrong, point at the mistake without stating the expected answer). $PLAIN"),
    ),
    maxTokens = 96,
    temperature = 0.2f,
    jsonSchema = JUDGE_SCHEMA,
    fakeResponse = JSONObject().put("verdict", fakeVerdict.kind.name.lowercase()).put("feedback", fakeVerdict.feedback).toString(),
)

/** Call 4: "explain differently", plain streamed text. */
fun explainRequest(problem: String, step: Step, fake: String) = GenRequest(
    messages = listOf(
        system("You are a patient tutor."),
        user("Problem:\n${problem.take(500)}\n\nStep: ${step.title}\nWorking: ${step.working}\n\n" +
            "The student did not follow this step. Explain it a different way, with an everyday picture or another method, " +
            "in at most 60 words. Do not move on to later steps. $PLAIN"),
    ),
    maxTokens = 140,
    temperature = 0.6f,
    fakeResponse = fake,
)

// ---------------------------------------------------------------------------------------------
// Parsing the lesson while it streams
// ---------------------------------------------------------------------------------------------

class LessonSoFar(val topic: String?, val steps: List<Step>, val answer: String?)

/**
 * Reads the partial JSON of a lesson: the topic once its string is closed, every step object that
 * is complete, and the answer once closed. Tolerates an unfinished tail, so step 1 can be shown
 * while step 3 is still being written.
 */
fun parsePartialLesson(text: String): LessonSoFar {
    val topic = closedString(text, "topic")
    val steps = mutableListOf<Step>()
    val arr = Regex("\"steps\"\\s*:\\s*\\[").find(text)
    if (arr != null) {
        var i = arr.range.last + 1
        var depth = 0; var start = -1; var inStr = false; var esc = false
        while (i < text.length) {
            val c = text[i]
            if (inStr) {
                if (esc) esc = false else if (c == '\\') esc = true else if (c == '"') inStr = false
            } else when (c) {
                '"' -> inStr = true
                '{' -> { if (depth == 0) start = i; depth++ }
                '}' -> {
                    depth--
                    if (depth == 0 && start >= 0) {
                        stepFrom(text.substring(start, i + 1))?.let(steps::add)
                        start = -1
                    }
                }
                ']' -> if (depth == 0) break
            }
            i++
        }
    }
    val answer = closedString(text, "answer")
    return LessonSoFar(topic?.let(::plainMath), steps, answer?.let(::plainMath))
}

private fun closedString(text: String, key: String): String? {
    val m = Regex("\"$key\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").find(text) ?: return null
    return try { JSONObject("{\"v\":\"${m.groupValues[1]}\"}").getString("v").trim() } catch (e: Exception) { null }
}

/** A step is kept only if every field has real content; text is cleaned for plain display. */
private fun stepFrom(json: String): Step? = try {
    val o = JSONObject(json)
    val s = Step(
        plainMath(o.optString("title")), plainMath(o.optString("hint")), plainMath(o.optString("working")),
        plainMath(o.optString("check")), plainMath(o.optString("expected")),
    )
    if (listOf(s.title, s.working, s.check, s.expected).any { it.isBlank() }) null else s
} catch (e: Exception) { null }

// ---------------------------------------------------------------------------------------------
// Plain-text maths: turns stray LaTeX and markdown into readable Unicode
// ---------------------------------------------------------------------------------------------

private val SUPERS = mapOf('0' to '⁰', '1' to '¹', '2' to '²', '3' to '³', '4' to '⁴', '5' to '⁵', '6' to '⁶', '7' to '⁷', '8' to '⁸', '9' to '⁹', 'n' to 'ⁿ')

fun plainMath(input: String): String {
    var s = input
    // LaTeX constructs
    repeat(3) { s = s.replace(Regex("\\\\[dt]?frac\\{([^{}]*)\\}\\{([^{}]*)\\}")) { m -> fraction(m.groupValues[1], m.groupValues[2]) } }
    s = s.replace(Regex("\\\\sqrt\\{([^{}]*)\\}")) { m -> "√" + wrap(m.groupValues[1]) }
    s = s.replace(Regex("\\\\(?:text|mathrm|mathbf|operatorname)\\{([^{}]*)\\}"), "$1")
    val symbols = listOf(
        "\\times" to "×", "\\cdot" to "·", "\\div" to "÷", "\\pm" to "±", "\\pi" to "π", "\\approx" to "≈",
        "\\neq" to "≠", "\\leq" to "≤", "\\geq" to "≥", "\\le" to "≤", "\\ge" to "≥", "\\to" to "→",
        "\\rightarrow" to "→", "\\Rightarrow" to "⇒", "\\infty" to "∞", "\\theta" to "θ", "\\Delta" to "Δ",
        "\\degree" to "°", "^\\circ" to "°", "\\%" to "%", "\\," to " ", "\\;" to " ", "\\!" to "",
        "\\left" to "", "\\right" to "", "\\(" to "", "\\)" to "", "\\[" to "", "\\]" to "",
    )
    for ((a, b) in symbols.sortedByDescending { it.first.length }) s = s.replace(a, b)
    s = s.replace(Regex("\\$+"), "")
    // markdown emphasis and inline code
    s = s.replace(Regex("\\*\\*(.+?)\\*\\*"), "$1").replace(Regex("(?<![\\w*])\\*(\\S[^*\\n]*?\\S|\\S)\\*(?![\\w*])"), "$1")
    s = s.replace(Regex("`([^`]+)`"), "$1")
    // powers and roots written ASCII-style
    s = s.replace(Regex("\\^\\{([0-9n])\\}")) { m -> SUPERS[m.groupValues[1][0]].toString() }
    s = s.replace(Regex("(?<=[\\w)])\\^([0-9n])(?![0-9.])")) { m -> SUPERS[m.groupValues[1][0]].toString() }
    s = s.replace(Regex("\\bsqrt\\s*\\("), "√(")
    // 3*4 -> 3 × 4 (digits only, so code like x*y stays)
    s = s.replace(Regex("(?<=\\d)\\s*\\*\\s*(?=\\d)"), " × ")
    s = s.replace("->", "→").replace("=>", "⇒")
    return s.replace(Regex("(?<=\\S)[ \\t]{3,}"), "  ").trim()
}

private fun wrap(x: String) = if (x.length <= 1) x else "($x)"
private fun fraction(a: String, b: String) = "${wrap(a.trim())}/${wrap(b.trim())}"

// ---------------------------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------------------------

enum class VerdictKind { CORRECT, CLOSE, WRONG }

data class Verdict(val kind: VerdictKind, val feedback: String, val byModel: Boolean)

fun parseVerdict(o: JSONObject): Verdict? {
    val kind = when (o.optString("verdict").trim().lowercase()) {
        "correct" -> VerdictKind.CORRECT; "close" -> VerdictKind.CLOSE; "wrong" -> VerdictKind.WRONG; else -> return null
    }
    val fb = plainMath(o.optString("feedback")).ifBlank {
        when (kind) { VerdictKind.CORRECT -> "That's right."; VerdictKind.CLOSE -> "Nearly there."; VerdictKind.WRONG -> "Not quite yet." }
    }
    return Verdict(kind, fb, byModel = true)
}

private fun norm(s: String) = s.lowercase()
    .replace('−', '-').replace('–', '-').replace("£", "").replace("$", "")
    .replace(Regex("^(the answer is|answer:|it is|it's)\\s*"), "")
    .replace(Regex("[\\s.,!]+$"), "")
    .replace(Regex("\\s+"), " ").trim()

private val NUM = Regex("-?\\d+(?:\\.\\d+)?(?:/\\d+(?:\\.\\d+)?)?")

private fun numbers(s: String): List<Double> = NUM.findAll(s.replace(",", "")).mapNotNull { m ->
    val v = m.value
    if ('/' in v) v.split('/').let { (a, b) -> b.toDouble().takeIf { it != 0.0 }?.let { a.toDouble() / it } } else v.toDoubleOrNull()
}.toList()

/**
 * Instant check without the model: the same text, or both sides hold exactly one number and it is
 * equal. Anything else goes to the model, which can judge equivalent forms.
 */
fun obviouslyCorrect(answer: String, expected: String): Boolean {
    val a = norm(answer); val e = norm(expected)
    if (a.isEmpty()) return false
    if (a == e || a.replace(" ", "") == e.replace(" ", "")) return true
    if (e.removePrefix("the ") == a.removePrefix("the ")) return true
    val na = numbers(a); val ne = numbers(e)
    val wordsA = a.replace(NUM, "").replace(Regex("[^a-z]"), "")
    val wordsE = e.replace(NUM, "").replace(Regex("[^a-z]"), "")
    val unitsOk = wordsA.isEmpty() || wordsA == wordsE
    return na.size == 1 && ne.size == 1 && kotlin.math.abs(na[0] - ne[0]) < 1e-6 && unitsOk
}
