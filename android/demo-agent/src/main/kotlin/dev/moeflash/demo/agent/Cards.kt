package dev.moeflash.demo.agent

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import java.time.LocalDate
import java.time.LocalDateTime
import java.time.temporal.ChronoUnit

// ------------------------------------------------------------------------------------------ step cards

@Composable
fun StepCard(
    step: PlannedStep, index: Int, total: Int, now: LocalDateTime, outcome: Outcome?,
    onRun: (Action) -> Unit, onSkip: () -> Unit,
) {
    var shown by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { shown = true }
    val doubted = step.doubts.isNotEmpty()
    AnimatedVisibility(shown, enter = fadeIn(tween(260)) + slideInVertically(tween(320)) { it / 6 }) {
        CardFrame(Modifier.animateContentSize(), border = if (doubted) MaterialTheme.colorScheme.error.copy(alpha = 0.55f) else MaterialTheme.colorScheme.outlineVariant) {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    ToolBadge(step.tool.takeIf { step.action != null })
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        Text(step.tool?.label ?: "Unknown step", style = MaterialTheme.typography.labelLarge,
                            color = step.tool?.takeIf { step.action != null }?.let { hueFor(it).ink } ?: MaterialTheme.colorScheme.error)
                        Text("Step ${index + 1} of $total", style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
                val a = step.action
                if (a == null) Rejected(step) else ActionBody(a, now, step.doubts.map { it.field }.toSet())
                if (doubted) DoubtBox(step.doubts)
                if (a != null) when (outcome) {
                    null -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Button(onClick = { onRun(a) }, contentPadding = PaddingValues(horizontal = 18.dp, vertical = 10.dp)) {
                            Icon(painterResource(R.drawable.ic_check), null, Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp)); Text(a.tool.verb)
                        }
                        TextButton(onClick = onSkip) { Text("Skip") }
                    }
                    Outcome.Rehearsed -> Row(verticalAlignment = Alignment.CenterVertically) {
                        OutcomeLine(R.drawable.ic_check, "Rehearsed · not run", MaterialTheme.colorScheme.onSurfaceVariant, Modifier.weight(1f))
                        OutlinedButton(onClick = { onRun(a) }, contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)) { Text("Do it now") }
                    }
                    is Outcome.Saved -> OutcomeLine(R.drawable.ic_check, outcome.shown, hueFor(a.tool).ink)
                    // handed to another app: an arrow-out state, never a tick, because nothing confirms it
                    is Outcome.Opened -> OutcomeLine(R.drawable.ic_send, outcome.shown, MaterialTheme.colorScheme.onSurface)
                    Outcome.Skipped -> OutcomeLine(R.drawable.ic_skip, "Skipped", MaterialTheme.colorScheme.onSurfaceVariant)
                    is Outcome.Failed -> OutcomeLine(R.drawable.ic_warn, outcome.shown, MaterialTheme.colorScheme.error)
                    is Outcome.Rejected -> Unit
                }
            }
        }
    }
}

@Composable
private fun DoubtBox(doubts: List<Doubt>) {
    Column(
        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.55f), MaterialTheme.shapes.small)
            .padding(horizontal = 12.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(painterResource(R.drawable.ic_warn), null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.error)
            Spacer(Modifier.width(6.dp))
            Text("Check this", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onErrorContainer)
        }
        doubts.forEach { Text(it.message, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onErrorContainer) }
    }
}

@Composable
private fun OutcomeLine(icon: Int, text: String, color: Color, modifier: Modifier = Modifier) {
    Row(modifier.padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(painterResource(icon), null, Modifier.size(18.dp), tint = color)
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.labelLarge, color = color)
    }
}

/** "today", "tomorrow", "in 7 days": the resolved date said plainly next to the weekday and date. */
fun relativeDay(d: LocalDate, today: LocalDate): String = when (val n = ChronoUnit.DAYS.between(today, d)) {
    0L -> "Today"
    1L -> "Tomorrow"
    -1L -> "Yesterday"
    in 2..60 -> "In $n days"
    in -60..-2 -> "${-n} days ago"
    else -> ""
}

/** Big tabular numbers with a small unit, so "11 min" never reads as the clock time 11:00. */
@Composable
internal fun DurationText(minutes: Int, color: Color = Color.Unspecified) {
    val parts = buildList {
        if (minutes >= 60) add("${minutes / 60}" to "h")
        if (minutes < 60 || minutes % 60 != 0) add("${minutes % 60}" to "min")
    }
    Row(verticalAlignment = Alignment.Bottom) {
        parts.forEachIndexed { i, (n, unit) ->
            if (i > 0) Spacer(Modifier.width(8.dp))
            Text(n, style = ClockStyle, color = color)
            Text(" $unit", style = MaterialTheme.typography.titleMedium, color = color, modifier = Modifier.padding(bottom = 4.dp))
        }
    }
}

@Composable
private fun ActionBody(a: Action, now: LocalDateTime, doubted: Set<Field>) {
    val sub = MaterialTheme.colorScheme.onSurfaceVariant
    val err = MaterialTheme.colorScheme.error
    fun c(f: Field, normal: Color = Color.Unspecified) = if (f in doubted) err else normal
    val today = now.toLocalDate()
    when (a) {
        is Action.Alarm -> Row(verticalAlignment = Alignment.Bottom) {
            Text(Executor.hm(a.time), style = ClockStyle, color = c(Field.TIME))
            Spacer(Modifier.width(12.dp))
            Column(Modifier.padding(bottom = 3.dp)) {
                Text(a.label, style = MaterialTheme.typography.titleMedium)
                val day = if (a.time.isAfter(now.toLocalTime())) today else today.plusDays(1)
                Text("${relativeDay(day, today)} · ${Checks.day(day)}", style = TabularLabel, color = sub)
            }
        }
        is Action.Timer -> Column {
            DurationText(a.minutes, c(Field.MINUTES))
            Text(a.label.ifBlank { "Timer" }, style = MaterialTheme.typography.titleMedium)
            Text("Countdown from when Clock starts it", style = TabularLabel, color = sub)
        }
        is Action.Event -> Column {
            val d = a.start.toLocalDate()
            Row(verticalAlignment = Alignment.Bottom) {
                Text(Executor.hm(a.start.toLocalTime()), style = ClockStyle, color = c(Field.TIME))
                Spacer(Modifier.width(12.dp))
                Column(Modifier.padding(bottom = 3.dp)) {
                    // the weekday is computed here from the date, not taken from the model
                    Text(Checks.day(d), style = MaterialTheme.typography.titleMedium, color = c(Field.DATE))
                    Text(relativeDay(d, today), style = TabularLabel, color = if (Field.DATE in doubted) err else sub)
                }
            }
            Spacer(Modifier.height(6.dp))
            Text(a.title, style = MaterialTheme.typography.titleMedium)
            Row {
                Text(Executor.duration(a.minutes), style = MaterialTheme.typography.bodyMedium, color = c(Field.MINUTES, sub))
                if (a.place.isNotBlank()) Text(" · ${a.place}", style = MaterialTheme.typography.bodyMedium, color = sub)
            }
        }
        is Action.Sms -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("To ${a.to.ifBlank { "(choose in Messages)" }}", style = MaterialTheme.typography.titleMedium)
            Quote(a.body)
            Text("Opens as a draft. You press send.", style = TabularLabel, color = sub)
        }
        is Action.Email -> Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("To ${a.to.ifBlank { "(add in Mail)" }}", style = MaterialTheme.typography.titleMedium)
            Quote((if (a.subject.isNotBlank()) a.subject + "\n\n" else "") + a.body)
            Text("Opens as a draft. You press send.", style = TabularLabel, color = sub)
        }
        is Action.MapSearch -> Column {
            Text(a.query, style = MaterialTheme.typography.titleMedium)
            Text("Search in your maps app", style = TabularLabel, color = sub)
        }
        is Action.Note -> Column {
            Text(a.text, style = MaterialTheme.typography.bodyLarge)
            Text("Kept in this app, on this phone", style = TabularLabel, color = sub)
        }
    }
}

@Composable
private fun Quote(text: String) {
    Text(
        text, style = MaterialTheme.typography.bodyMedium,
        modifier = Modifier.fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(4.dp, 14.dp, 14.dp, 14.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp),
    )
}

@Composable
private fun Rejected(step: PlannedStep) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("Left out: ${step.problem}", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
        Text(step.raw.toString().take(200), style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
            color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

// ------------------------------------------------------------------------------------------ the report

/** What really happened, one line per card, from the card states (no model call). */
@Composable
fun ReportBlock(rep: Summary.Report) {
    Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Spacer(Modifier.height(2.dp))
        Text("Errand · what happened", style = TabularLabel, color = MaterialTheme.colorScheme.primary)
        Text(rep.headline, style = MaterialTheme.typography.titleLarge)
        rep.lines.forEach { l ->
            Row(verticalAlignment = Alignment.Top) {
                ToolBadge(l.tool, 24)
                Spacer(Modifier.width(10.dp))
                Column(Modifier.weight(1f)) {
                    Text(l.what, style = MaterialTheme.typography.bodyMedium, maxLines = 2)
                    Text(
                        l.status, style = TabularLabel,
                        color = when (l.kind) {
                            Summary.Kind.SAVED -> MaterialTheme.colorScheme.primary
                            Summary.Kind.FAILED, Summary.Kind.LEFT_OUT -> MaterialTheme.colorScheme.error
                            Summary.Kind.OPENED -> MaterialTheme.colorScheme.onSurface
                            else -> MaterialTheme.colorScheme.onSurfaceVariant
                        },
                    )
                }
            }
        }
        Text(
            "Written by the app from the cards, not by the model. Other apps do not report back, so “opened” is all Errand can know.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}
