package dev.moeflash.demo.extract

/**
 * Code-side type detection: keyword and pattern cues per type. When one type clearly leads, the
 * app skips the model's detect call (about 11 s on the phone, of which only part is reused by the
 * prompt cache). When it is unsure, the model decides. The person can always change the type.
 */
data class RuleGuess(val type: DocType?, val cues: List<String>, val scores: Map<DocType, Int>) {
    val sure get() = type != null
}

private class Cue(val label: String, val weight: Int, val re: Regex)

private fun cue(label: String, weight: Int, pattern: String) =
    Cue(label, weight, Regex(pattern, setOf(RegexOption.IGNORE_CASE, RegexOption.MULTILINE)))

private const val WEEKDAY = "(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)(?:day|sday|nesday|rsday|urday)?"
private const val MONTH = "(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"

private val CUES: Map<DocType, List<Cue>> = mapOf(
    DocType.RECEIPT to listOf(
        cue("total", 2, "\\b(sub)?total\\b"),
        cue("VAT / tax", 1, "\\b(vat|tax|gst)\\b"),
        cue("receipt", 2, "\\breceipt\\b"),
        cue("card payment", 1, "\\*{4}|\\bcontactless\\b|\\bchange due\\b|\\bcash\\b"),
        cue("till", 1, "\\btill\\b|\\bcashier\\b"),
        cue("price lines", 2, "(?:.*\\d+[.,]\\d{2}\\s*$\\n?){3,}"),
    ),
    DocType.EVENT to listOf(
        cue("a weekday", 1, "\\b$WEEKDAY\\b"),
        cue("a date", 1, "\\b\\d{1,2}(st|nd|rd|th)?\\s+(of\\s+)?$MONTH\\b|\\b$MONTH\\s+\\d{1,2}(st|nd|rd|th)?\\b"),
        cue("a time", 1, "\\b\\d{1,2}(:\\d{2})?\\s?(am|pm)\\b|\\b\\d{1,2} o'?clock\\b|\\bfrom \\d{1,2}[:.]\\d{2}\\b"),
        cue("RSVP", 2, "\\brsvp\\b"),
        cue("invite", 2, "\\binvit(e|ation|ed)\\b|\\bsave the date\\b|\\bjoin us\\b"),
        cue("appointment", 2, "\\bappt\\b|\\bappointment\\b|\\bmeeting\\b|\\bbooking\\b|\\bbooked\\b"),
        cue("party", 1, "\\bparty\\b|\\bceremony\\b|\\bbirthday\\b|\\bclub\\b|\\bwedding\\b|\\bdinner\\b|\\bdrinks\\b"),
    ),
    DocType.CONTACT to listOf(
        cue("an email address", 2, "[\\w.+-]+@[\\w-]+(\\.[\\w-]+)+"),
        cue("a phone number", 1, "(\\+\\d{1,3}[\\s-]?)?\\(?0?\\d{2,5}\\)?[\\s-]?\\d{3,4}[\\s-]?\\d{3,4}"),
        cue("a website", 1, "\\bwww\\.|\\b[\\w-]+\\.(com|co\\.uk|org|net|io|example)\\b(?!@)"),
        cue("a job title", 2, "\\b(head of|manager|director|lead|engineer|officer|founder|partner|consultant|technician|designer|ceo|cto)\\b"),
        cue("a company", 1, "\\b(ltd|limited|inc|llc|gmbh|plc|logistics|studio|works)\\b"),
        cue("phone labels", 1, "^\\s*(m|t|e|w|mob|mobile|tel|direct|fax)\\b\\.?\\s*[:+\\d]"),
    ),
    DocType.SHIPMENT to listOf(
        cue("tracking", 2, "\\btrack(ing)?\\b"),
        cue("parcel", 2, "\\bparcel\\b|\\bpackage\\b|\\bcourier\\b|\\bdepot\\b"),
        cue("delivery status", 2, "\\bout for delivery\\b|\\bdispatched\\b|\\bin transit\\b|\\bshipped\\b|\\bships\\b|\\bdelivered\\b"),
        cue("a carrier", 2, "\\b(dpd|evri|hermes|yodel|ups|dhl|fedex|royal mail|parcelforce|usps|gls)\\b"),
        cue("an order number", 1, "\\border\\s*(no\\.?|number|#)|\\border #?\\d"),
    ),
    DocType.RECIPE to listOf(
        cue("quantities", 2, "\\b\\d+(\\.\\d+)?\\s?(g|kg|ml|l|tsp|tbsp|cups?|oz|lb)\\b"),
        cue("serves", 2, "\\bserves\\b|\\bmakes\\b|\\bportions\\b"),
        cue("cooking steps", 2, "\\b(simmer|bake|roast|oven|chop(ped)?|stir|whisk|boil|fry|preheat|blitz|season)\\b"),
        cue("ingredients", 1, "\\bingredients\\b|\\bmethod\\b|\\bpinch\\b|\\bglug\\b"),
    ),
)

/** Scores every type; "sure" when the leader has at least 3 points and leads by at least 2. */
fun detectByRules(text: String): RuleGuess {
    val hits = CUES.mapValues { (_, cues) -> cues.filter { it.re.containsMatchIn(text) } }
    val scores = hits.mapValues { (_, c) -> c.sumOf { it.weight } }
    val ranked = scores.entries.sortedByDescending { it.value }
    val best = ranked[0]; val second = ranked[1]
    val sure = best.value >= 3 && best.value - second.value >= 2
    return RuleGuess(if (sure) best.key else null, hits[best.key].orEmpty().map { it.label }, scores)
}

/** "tracking, a carrier and delivery status" */
fun cueList(cues: List<String>): String = when (cues.size) {
    0 -> ""
    1 -> cues[0]
    else -> cues.dropLast(1).joinToString(", ") + " and " + cues.last()
}
