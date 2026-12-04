package dev.moeflash.demo.agent

/**
 * The closing report, built by the app from the real state of each card rather than by a second
 * model turn. On the phone the model's report claimed alarms were "set" after a rehearsal and after
 * a calendar screen was only opened; this cannot, and it appears at once instead of after ~15 s.
 */
object Summary {
    enum class Kind { SAVED, OPENED, REHEARSED, SKIPPED, FAILED, LEFT_OUT }

    data class Line(val tool: Tool?, val what: String, val kind: Kind, val status: String)
    data class Report(val headline: String, val lines: List<Line>)

    /** Short name of a step: "06:40 alarm · Wake up", "Dinner with Sam · Fri 11 Dec 19:00". */
    fun what(s: PlannedStep): String = when (val a = s.action) {
        is Action.Alarm -> "${Executor.hm(a.time)} alarm · ${a.label}"
        is Action.Timer -> "${Executor.duration(a.minutes)} timer" + if (a.label.isNotBlank()) " · ${a.label}" else ""
        is Action.Event -> "${a.title} · ${Checks.day(a.start.toLocalDate())} ${Executor.hm(a.start.toLocalTime())}"
        is Action.Sms -> "Text to ${a.to.ifBlank { "someone" }}"
        is Action.Email -> "Email to ${a.to.ifBlank { "someone" }}"
        is Action.MapSearch -> "Map · ${a.query}"
        is Action.Note -> "Note · ${a.text}"
        null -> (s.tool?.label ?: "Step") + " (unusable)"
    }

    fun build(steps: List<PlannedStep>, outcomes: Map<Int, Outcome>): Report {
        val lines = steps.mapIndexed { i, s ->
            val (kind, status) = when (val o = outcomes[i]) {
                is Outcome.Saved -> Kind.SAVED to "Saved on this phone"
                is Outcome.Opened -> Kind.OPENED to buildString {
                    append("Opened in ${o.app}, not confirmed")
                    if (o.todo.isNotBlank()) append(": ${o.todo}")
                }
                Outcome.Rehearsed -> Kind.REHEARSED to "Rehearsed, not set"
                Outcome.Skipped -> Kind.SKIPPED to "Skipped"
                is Outcome.Failed -> Kind.FAILED to "Failed: ${o.shown.replaceFirstChar { it.lowercase() }}"
                is Outcome.Rejected -> Kind.LEFT_OUT to "Left out: ${o.reason.replaceFirstChar { it.lowercase() }}"
                null -> Kind.SKIPPED to "Not decided"
            }
            Line(s.tool, what(s), kind, status)
        }
        val n = lines.groupingBy { it.kind }.eachCount()
        val headline = when {
            lines.all { it.kind == Kind.LEFT_OUT } -> "Nothing in this plan could be used."
            lines.all { it.kind == Kind.REHEARSED || it.kind == Kind.LEFT_OUT } -> "Rehearsal only. Nothing was set or sent."
            lines.all { it.kind == Kind.SKIPPED || it.kind == Kind.LEFT_OUT } -> "Nothing was done. Every step was skipped."
            else -> buildList {
                n[Kind.SAVED]?.let { add("$it saved here") }
                n[Kind.OPENED]?.let { add("$it opened in other apps, not confirmed") }
                n[Kind.REHEARSED]?.let { add("$it only rehearsed") }
                n[Kind.SKIPPED]?.let { add("$it skipped") }
                n[Kind.FAILED]?.let { add("$it failed") }
                n[Kind.LEFT_OUT]?.let { add("$it left out") }
            }.joinToString(", ").replaceFirstChar { it.uppercase() } + "."
        }
        return Report(headline, lines)
    }
}
