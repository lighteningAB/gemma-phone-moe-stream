package dev.moeflash.demo.arena

/** A mechanical check on an answer (word count, a banned letter, an order). Never a judgement of quality. */
data class Check(val passed: Boolean, val note: String)

/**
 * One challenge. [prompt] is what both models get, word for word. [key] is shown after the run so
 * the person can judge; [check] runs on each answer when the constraint can be checked by code.
 * [fakeSmall] / [fakeBig] are the canned answers for fake mode only.
 */
data class Challenge(
    val id: String,
    val title: String,
    val kind: String,
    val prompt: String,
    val maxTokens: Int,
    val key: String?,
    val code: Boolean = false,
    val check: ((String) -> Check)? = null,
    val fakeSmall: String,
    val fakeBig: String,
)

/** Shared system line: plain text keeps both answers comparable and readable without markdown. */
const val SYSTEM_PROMPT =
    "Answer the user's request. Plain text only: no markdown, no headings, no bold. Be concise."

private fun words(text: String) =
    text.replace(Regex("[^\\p{L}\\p{N}'\\s-]"), " ").split(Regex("\\s+")).filter { it.isNotBlank() }

private val PLANETS = listOf("neptune", "uranus", "saturn", "jupiter", "mars", "earth", "venus", "mercury")

val CHALLENGES = listOf(
    Challenge(
        id = "sisters", title = "Sisters", kind = "Perspective logic",
        prompt = "Alice has 4 brothers and 1 sister. How many sisters does one of Alice's brothers have? " +
            "Give the number first, then explain in at most two sentences.",
        maxTokens = 90,
        key = "2: Alice and her sister.",
        fakeSmall = "1. Alice has one sister, so each of her brothers also has one sister.",
        fakeBig = "2. A brother's sisters are Alice herself and Alice's sister, so each brother has two sisters.",
    ),
    Challenge(
        id = "change", title = "Change", kind = "Multi-step arithmetic",
        prompt = "I buy 3 coffees at £2.80 each and 2 croissants at £1.95 each. A 10% discount applies to the " +
            "coffees only. I pay with a £20 note. How much change do I get? Show the working in at most four short lines.",
        maxTokens = 140,
        key = "£8.54 (coffees £7.56 after discount + croissants £3.90 = £11.46).",
        fakeSmall = "Coffees: 3 x 2.80 = 8.40\nCroissants: 2 x 1.95 = 3.90\nTotal with 10% off: 12.30 x 0.9 = 11.07\nChange: 20 - 11.07 = £8.93",
        fakeBig = "Coffees: 3 x £2.80 = £8.40, less 10% (£0.84) = £7.56\nCroissants: 2 x £1.95 = £3.90\n" +
            "Total: £7.56 + £3.90 = £11.46\nChange: £20.00 - £11.46 = £8.54",
    ),
    Challenge(
        id = "five", title = "Five words", kind = "Exact instruction",
        prompt = "Describe the sea in exactly five words. Reply with only those five words, no punctuation.",
        maxTokens = 30,
        key = null,
        check = { a ->
            val n = words(a).size
            Check(n == 5, if (n == 5) "5 words" else "$n words, asked for 5")
        },
        fakeSmall = "The vast blue sea stretches endlessly",
        fakeBig = "Restless salt water under moonlight",
    ),
    Challenge(
        id = "noe", title = "No letter e", kind = "Constrained writing",
        prompt = "Write one sentence about a cat without using the letter e anywhere in it.",
        maxTokens = 50,
        key = null,
        check = { a ->
            val bad = words(a).filter { it.contains('e', ignoreCase = true) }
            if (a.isBlank()) Check(false, "empty answer")
            else Check(bad.isEmpty(), if (bad.isEmpty()) "no letter e" else "letter e in: ${bad.distinct().take(3).joinToString(", ")}")
        },
        fakeSmall = "A fluffy cat naps on the warm windowsill.",
        fakeBig = "A small cat naps on a warm rug, purring softly as rain falls.",
    ),
    Challenge(
        id = "mean", title = "Empty list", kind = "Code edge case",
        prompt = "Write a Python function mean(xs) that returns the average of a list of numbers. " +
            "For an empty list it must return None instead of crashing. Code only, no explanation.",
        maxTokens = 90,
        key = "Needs a guard such as `if not xs: return None` before dividing by len(xs).",
        code = true,
        check = { a ->
            val guarded = Regex("if\\s+(not\\s+xs|len\\(xs\\)\\s*==\\s*0|xs\\s*==\\s*\\[\\])").containsMatchIn(a) && a.contains("None")
            Check(guarded, if (guarded) "guards the empty list" else "no empty-list guard found")
        },
        fakeSmall = "def mean(xs):\n    return sum(xs) / len(xs)",
        fakeBig = "def mean(xs):\n    if not xs:\n        return None\n    return sum(xs) / len(xs)",
    ),
    Challenge(
        id = "knights", title = "Knights", kind = "Logic puzzle",
        prompt = "On an island, knights always tell the truth and knaves always lie. A says: \"B is a knave.\" " +
            "B says: \"A and I are the same kind.\" What are A and B? Answer first, then explain in at most three sentences.",
        maxTokens = 130,
        key = "A is a knight, B is a knave.",
        fakeSmall = "A is a knight and B is a knave. If B were a knight, both would be knights, but then A's claim " +
            "that B is a knave would be false. So B is a knave and A tells the truth.",
        fakeBig = "A is a knight and B is a knave. If B were a knight, A would be a knight too, and a knight could not " +
            "say that B is a knave. So B lies, which means A is the other kind: a knight, and his statement is true.",
    ),
    Challenge(
        id = "planets", title = "Planets", kind = "Ordering",
        prompt = "List the eight planets from farthest to closest to the Sun, one per line, numbered, nothing else.",
        maxTokens = 70,
        key = null,
        check = { a ->
            val found = Regex("[A-Za-z]+").findAll(a.lowercase()).map { it.value }.filter { it in PLANETS }.toList()
            Check(found == PLANETS, if (found == PLANETS) "all eight, right order" else "order or names differ")
        },
        fakeSmall = "1. Neptune\n2. Uranus\n3. Saturn\n4. Jupiter\n5. Mars\n6. Earth\n7. Venus\n8. Mercury",
        fakeBig = "1. Neptune\n2. Uranus\n3. Saturn\n4. Jupiter\n5. Mars\n6. Earth\n7. Venus\n8. Mercury",
    ),
    Challenge(
        id = "letters", title = "Strawberry", kind = "Counting",
        prompt = "How many times does the letter r appear in the phrase \"strawberry raspberry\"? " +
            "Count word by word, then give the total.",
        maxTokens = 90,
        key = "6 (3 in each word).",
        fakeSmall = "Strawberry has 2 r's and raspberry has 3 r's, so the total is 5.",
        fakeBig = "strawberry: s-t-r-a-w-b-e-r-r-y has 3. raspberry: r-a-s-p-b-e-r-r-y has 3. Total: 6.",
    ),
)

/** Free input: the prompt comes from the person. */
fun customChallenge(prompt: String) = Challenge(
    id = "custom", title = "Your own", kind = "Free input",
    prompt = prompt, maxTokens = 180, key = null,
    fakeSmall = "This is a canned answer standing in for the 4B model. With the engine installed, this panel " +
        "streams what the dense 4B model writes for your prompt, usually faster and shorter.",
    fakeBig = "This is a canned answer standing in for the 26B model. With the engine installed, this panel " +
        "streams what the 26B mixture-of-experts model writes, its experts read from flash as it goes.",
)

/** What to show: markdown emphasis and fences removed, since both answers are rendered as plain text. */
fun cleanAnswer(text: String): String =
    text.lines().filterNot { it.trimStart().startsWith("```") }.joinToString("\n")
        .replace("**", "").replace("__", "")
        .replace(Regex("(?m)^#{1,6}\\s+"), "")
        .trim('\n')
