package dev.moeflash.demo.agent

import android.util.Log
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.union
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.SuggestionChipDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.assistant
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import dev.moeflash.demokit.statsLabel
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

private const val TAG = "MoeDemo"

/** One request and everything that followed from it. */
@Stable
class AgentRun(val request: String, val sample: Int?, val rehearse: Boolean, val now: LocalDateTime) {
    val system = Agent.systemPrompt(now)
    var steps by mutableStateOf<List<PlannedStep>>(emptyList())
    val outcomes = mutableStateMapOf<Int, Outcome>()
    var planRaw by mutableStateOf("")
    var planStats by mutableStateOf<Stats?>(null)
    var planProblem by mutableStateOf<String?>(null)
    var replyStarted by mutableStateOf(false)
    val askedAt: String = now.format(DateTimeFormatter.ofPattern("HH:mm"))

    val settled get() = steps.isNotEmpty() && steps.indices.all { outcomes.containsKey(it) }
}

@Composable
fun AgentScreen(engine: Engine, autorun: MainActivity.AutoRun?, onAutorunTaken: () -> Unit) {
    val context = LocalContext.current
    val engineState by rememberEngineState(engine)
    val planGen = rememberGeneration(engine)
    val replyGen = rememberGeneration(engine)
    val scope = rememberCoroutineScope()
    val keyboard = LocalSoftwareKeyboardController.current
    var run by remember { mutableStateOf<AgentRun?>(null) }
    var input by remember { mutableStateOf("") }
    var notesVersion by remember { mutableIntStateOf(0) }
    val listState = rememberLazyListState()

    fun startPlan(request: String, sample: Int?, rehearse: Boolean) {
        val now = LocalDateTime.now().withSecond(0).withNano(0)
        val r = AgentRun(request, sample, rehearse, now)
        run = r
        replyGen.reset()
        val fake = sample?.let { Agent.samples[it].fakePlan(now) } ?: Agent.fakePlanFor(request)
        planGen.start(
            GenRequest(
                messages = listOf(system(r.system), user(request)),
                maxTokens = 280, temperature = 0f, jsonSchema = Agent.schema, fakeResponse = fake,
            ),
        ) { text, stats ->
            r.planRaw = text; r.planStats = stats
            Log.i(TAG, "[agent] plan reason=${stats.stopReason} gen=${stats.generatedTokens} prompt=${stats.promptTokens} " +
                "decode_tps=%.2f prompt_tps=%.2f json=%s".format(stats.decodeTps, stats.promptTps, text.replace('\n', ' ')))
            try {
                val steps = Agent.parse(text, now)
                r.steps = steps
                steps.forEachIndexed { i, s -> if (s.action == null) r.outcomes[i] = Outcome.Rejected(s.problem ?: "unusable") }
                if (rehearse) scope.launch {
                    delay(1400)
                    steps.indices.forEach { i -> if (!r.outcomes.containsKey(i)) { r.outcomes[i] = Outcome.Rehearsed(); delay(450) } }
                }
            } catch (e: IllegalStateException) {
                r.planProblem = (e.message ?: "The plan could not be read.") +
                    if (stats.stopReason == "length") " It ran out of room before it finished." else ""
            }
        }
    }

    fun startReply(r: AgentRun) {
        if (r.replyStarted) return
        r.replyStarted = true
        val lines = r.steps.mapIndexed { i, s -> describe(s) + ": " + (r.outcomes[i]?.forModel ?: "pending") }
        val allRehearsed = r.outcomes.values.all { it is Outcome.Rehearsed || it is Outcome.Rejected }
        val fake = when {
            allRehearsed && r.sample == 0 -> Agent.FAKE_REPLY_REHEARSAL
            allRehearsed -> "This was a rehearsal, so nothing ran yet. Tap each card to do it for real."
            r.outcomes.values.all { it is Outcome.Done } && r.sample != null -> Agent.samples[r.sample].fakeReply
            else -> fakeSummary(r)
        }
        replyGen.start(
            GenRequest(
                messages = listOf(system(r.system), user(r.request), assistant(r.planRaw), user(Agent.resultsPrompt(lines))),
                maxTokens = 90, temperature = 0.3f, fakeResponse = fake,
            ),
        ) { text, stats ->
            Log.i(TAG, "[agent] reply gen=${stats.generatedTokens} decode_tps=%.2f text=%s".format(stats.decodeTps, text.replace('\n', ' ')))
        }
    }

    fun submit(text: String, sample: Int? = null) {
        val t = text.trim(); if (t.isEmpty() || planGen.isRunning) return
        keyboard?.hide(); input = ""
        // a typed request that matches a sample word for word still gets its canned fake answer
        startPlan(t, sample ?: Agent.samples.indexOfFirst { it.request == t }.takeIf { it >= 0 }, rehearse = false)
    }

    LaunchedEffect(autorun) {
        autorun?.let { startPlan(it.request, it.sample, it.rehearse); onAutorunTaken() }
    }
    // turn 2 starts by itself once every card is decided
    LaunchedEffect(run) {
        val r = run ?: return@LaunchedEffect
        snapshotFlow { r.settled && r.steps.any { it.action != null } }.first { it }
        delay(500)
        startReply(r)
    }

    val r = run
    val itemCount = listState.layoutInfo.totalItemsCount
    // phase keys: scroll once more when a generation ends, so the last lines and the stats row are in view
    LaunchedEffect(itemCount, r?.steps?.size, r?.outcomes?.size, replyGen.text.length / 48, planGen.text.length / 60, replyGen.phase, planGen.phase) {
        if (r != null && itemCount > 0) listState.animateScrollToItem(itemCount - 1, 100_000)
    }

    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal)),
    ) {
        TopBar(engineState)
        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth(),
            contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (r == null) {
                item { Intro() }
                item(key = "notes$notesVersion") { SavedNotes(remember(notesVersion) { Notes.all(context) }) }
            } else {
                item { RequestBlock(r) }
                item { PlanStatus(planGen, r) }
                if (r.steps.isEmpty() && planGen.isRunning) {
                    val tools = Agent.toolsSoFar(planGen.text)
                    itemsIndexed(tools) { i, t -> GhostCard(t, i, writing = i == tools.lastIndex) }
                    if (planGen.text.isNotEmpty()) item { JsonTail(planGen.text) }
                }
                if (r.rehearse && r.steps.isNotEmpty()) item { RehearsalNote() }
                itemsIndexed(r.steps, key = { i, _ -> "step$i" }) { i, s ->
                    StepCard(
                        step = s, index = i, total = r.steps.size, now = r.now, outcome = r.outcomes[i],
                        onRun = { a ->
                            val o = Executor.run(context, a)
                            r.outcomes[i] = o
                            if (a is Action.Note) notesVersion++
                            Log.i(TAG, "[agent] step ${i + 1} ${a.tool.key} -> ${o.forModel}")
                        },
                        onSkip = { r.outcomes[i] = Outcome.Skipped() },
                    )
                }
                r.planProblem?.let { p -> item { ProblemBlock(p, r.planRaw) { startPlan(r.request, r.sample, r.rehearse) } } }
                if (planGen.phase == Phase.ERROR) item {
                    ProblemBlock(planGen.error ?: "The engine stopped.", null) { startPlan(r.request, r.sample, r.rehearse) }
                }
                r.planStats?.let { s -> item { StatsLine("Plan", s) } }
                if (r.steps.isNotEmpty() && !r.replyStarted && !r.settled) item { WaitingForYou(r) }
                if (r.replyStarted) item { ReplyBlock(replyGen) }
            }
        }
        Composer(
            input = input, onInput = { input = it },
            running = planGen.isRunning || replyGen.isRunning,
            showSamples = r == null || !(planGen.isRunning || replyGen.isRunning),
            onSend = { submit(input) },
            onSample = { i -> submit(Agent.samples[i].request, i) },
            onStop = { planGen.cancel(); replyGen.cancel() },
        )
    }
}

private fun describe(s: PlannedStep): String = when (val a = s.action) {
    is Action.Alarm -> "alarm ${Executor.hm(a.time)} ${a.label}"
    is Action.Timer -> "timer ${a.minutes} min ${a.label}"
    is Action.Event -> "event ${a.title} ${a.start.toLocalDate()} ${Executor.hm(a.start.toLocalTime())}"
    is Action.Sms -> "text to ${a.to.ifBlank { "someone" }}"
    is Action.Email -> "email to ${a.to.ifBlank { "someone" }}"
    is Action.MapSearch -> "map search ${a.query}"
    is Action.Note -> "note"
    null -> (s.tool?.key ?: "step")
}

private fun fakeSummary(r: AgentRun): String {
    val done = mutableListOf<String>(); val open = mutableListOf<String>()
    r.steps.forEachIndexed { i, s ->
        val what = describe(s).replaceFirstChar { it.uppercase() }
        when (r.outcomes[i]) { is Outcome.Done -> done += what; else -> open += what }
    }
    return buildString {
        if (done.isNotEmpty()) append("Done: ${done.joinToString("; ")}. ")
        if (open.isNotEmpty()) append("Still open: ${open.joinToString("; ")}.")
    }.trim()
}

// ------------------------------------------------------------------------------------------ chrome

@Composable
private fun TopBar(state: EngineState) {
    Column(Modifier.statusBarsPadding().padding(start = 20.dp, end = 16.dp, top = 10.dp, bottom = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Errand", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.weight(1f))
            EngineStatusChip(
                state,
                containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                busyColor = MaterialTheme.colorScheme.primary,
                idleColor = Color(0xFF4F9A5A),
                textStyle = TabularLabel,
            )
        }
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 2.dp)) {
            Icon(painterResource(R.drawable.ic_offline), null, Modifier.size(14.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.width(6.dp))
            Text(
                modelLine(state), style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
        }
    }
    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
}

private fun modelLine(s: EngineState): String {
    val id = s.modelId ?: "gemma-4-26B_q4_0-it"
    val name = when {
        id.contains("26B", true) -> "Gemma 4 26B MoE"
        id.contains("E4B", true) -> "Gemma 4 E4B"
        else -> id.substringAfterLast('/')
    }
    val how = if (s.moeFlash || id.contains("26B", true)) "experts streamed from flash" else "in memory"
    return "$name · $how · no network"
}

@Composable
private fun ToolBadge(tool: Tool?, size: Int = 36) {
    val hue = tool?.let { hueFor(it) }
    Box(
        Modifier.size(size.dp).background(hue?.tint ?: MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape((size * 0.3f).dp)),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painterResource(tool?.icon ?: R.drawable.ic_warn), null, Modifier.size((size * 0.56f).dp),
            tint = hue?.ink ?: MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

// ------------------------------------------------------------------------------------------ idle

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Intro() {
    Column(Modifier.padding(top = 20.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Text("Say what you need set up.\nI'll plan it here, on the phone.", style = MaterialTheme.typography.titleLarge)
        Text(
            "A 26-billion-parameter model turns your words into steps. You see every step first: " +
                "nothing runs until you tap it, and nothing leaves this phone.",
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Tool.entries.forEach { t ->
                val hue = hueFor(t)
                Row(
                    Modifier.background(hue.tint, CircleShape).padding(start = 8.dp, end = 12.dp, top = 6.dp, bottom = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(painterResource(t.icon), null, Modifier.size(16.dp), tint = hue.ink)
                    Spacer(Modifier.width(6.dp))
                    Text(t.label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurface)
                }
            }
        }
    }
}

@Composable
private fun SavedNotes(notes: List<Pair<String, String>>) {
    if (notes.isEmpty()) return
    Column(Modifier.padding(top = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Notes saved here", style = MaterialTheme.typography.titleMedium)
        notes.take(5).forEach { (at, text) ->
            Row(verticalAlignment = Alignment.Top) {
                ToolBadge(Tool.NOTE, 28)
                Spacer(Modifier.width(10.dp))
                Column {
                    Text(text, style = MaterialTheme.typography.bodyMedium)
                    Text(Notes.pretty(at), style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ run

@Composable
private fun RequestBlock(r: AgentRun) {
    Column(Modifier.padding(top = 12.dp)) {
        Text("You · ${r.askedAt}", style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(4.dp))
        Text("“${r.request}”", style = MaterialTheme.typography.titleLarge)
    }
}

@Composable
private fun PlanStatus(g: Generation, r: AgentRun) {
    val running = g.isRunning
    // estimated prompt-reading time: ~4 characters a token, ~15 tokens a second on the phone
    val estS = ((r.system.length + r.request.length) / 4 / 15.0).coerceAtLeast(2.0)
    val elapsed by produceState(0.0, g.phase) {
        val t0 = System.nanoTime()
        while (g.phase == Phase.PROMPT) { value = (System.nanoTime() - t0) / 1e9; delay(200) }
    }
    val label = when (g.phase) {
        Phase.QUEUED -> if (g.queuePosition > 0) "Waiting for the engine · ${g.queuePosition} ahead" else "Handing it to the engine"
        Phase.LOADING -> "Loading the model into memory"
        Phase.PROMPT -> "Reading your request · %.0f s of about %.0f s".format(elapsed, estS)
        Phase.THINKING -> "Thinking"
        Phase.ANSWERING -> "Planning · ${g.pieces} tokens" + if (g.liveTps > 0) " · %.1f tok/s".format(g.liveTps) else ""
        Phase.DONE -> if (r.steps.isNotEmpty()) "Plan ready · ${r.steps.size} step${if (r.steps.size == 1) "" else "s"} · check each one" else "Plan finished"
        Phase.CANCELLED -> "Stopped"
        Phase.ERROR -> "The engine could not plan this"
        Phase.IDLE -> ""
    }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (running) PulseDot() else Box(Modifier.size(8.dp).background(MaterialTheme.colorScheme.outline, CircleShape))
            Spacer(Modifier.width(8.dp))
            Text(label, style = TabularLabel, color = if (g.phase == Phase.ERROR) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (running) {
            val track = MaterialTheme.colorScheme.surfaceVariant
            when (g.phase) {
                Phase.PROMPT -> LinearProgressIndicator(
                    progress = { (elapsed / estS).toFloat().coerceIn(0.02f, 0.95f) },
                    modifier = Modifier.fillMaxWidth().height(3.dp), trackColor = track, drawStopIndicator = {},
                )
                Phase.ANSWERING -> LinearProgressIndicator(
                    // a plan step is ~35 tokens; the bar fills per step as it is written
                    progress = { ((g.pieces % 35) / 35f).coerceIn(0.05f, 1f) },
                    modifier = Modifier.fillMaxWidth().height(3.dp), trackColor = track, drawStopIndicator = {},
                )
                else -> LinearProgressIndicator(Modifier.fillMaxWidth().height(3.dp), trackColor = track)
            }
        }
    }
}

@Composable
private fun PulseDot() {
    val a by rememberInfiniteTransition(label = "pulse").animateFloat(1f, 0.25f, infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "a")
    Box(Modifier.size(8.dp).alpha(a).background(MaterialTheme.colorScheme.primary, CircleShape))
}

@Composable
private fun CardFrame(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) { Box(Modifier.padding(16.dp)) { content() } }
}

@Composable
private fun GhostCard(tool: Tool?, index: Int, writing: Boolean) {
    val a by rememberInfiniteTransition(label = "ghost").animateFloat(0.55f, 1f, infiniteRepeatable(tween(800), RepeatMode.Reverse), label = "g")
    CardFrame(Modifier.alpha(if (writing) a else 1f)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            ToolBadge(tool)
            Spacer(Modifier.width(12.dp))
            Column {
                Text(tool?.label ?: "Step", style = MaterialTheme.typography.labelLarge, color = tool?.let { hueFor(it).ink } ?: MaterialTheme.colorScheme.onSurface)
                Text(if (writing) "Step ${index + 1} · being written" else "Step ${index + 1} · written",
                    style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun JsonTail(text: String) {
    Text(
        text.takeLast(150), maxLines = 3, overflow = TextOverflow.Clip,
        style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
        color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.75f),
        modifier = Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer, MaterialTheme.shapes.small).padding(10.dp),
    )
}

@Composable
private fun RehearsalNote() {
    Row(
        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.primaryContainer, MaterialTheme.shapes.small).padding(12.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            "Rehearsal. Started without a tap, so nothing was set and nothing was sent. Tap “Do it now” on a card to run it for real.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onPrimaryContainer,
        )
    }
}

private val DAY = DateTimeFormatter.ofPattern("EEE d MMM", Locale.ENGLISH)

@Composable
private fun StepCard(
    step: PlannedStep, index: Int, total: Int, now: LocalDateTime, outcome: Outcome?,
    onRun: (Action) -> Unit, onSkip: () -> Unit,
) {
    var shown by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { shown = true }
    AnimatedVisibility(shown, enter = fadeIn(tween(260)) + slideInVertically(tween(320)) { it / 6 }) {
        CardFrame(Modifier.animateContentSize()) {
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
                if (a == null) Rejected(step) else ActionBody(a, now)
                if (a != null) when (outcome) {
                    null -> Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Button(onClick = { onRun(a) }, contentPadding = PaddingValues(horizontal = 18.dp, vertical = 10.dp)) {
                            Icon(painterResource(R.drawable.ic_check), null, Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp)); Text(a.tool.verb)
                        }
                        TextButton(onClick = onSkip) { Text("Skip") }
                    }
                    is Outcome.Rehearsed -> Row(verticalAlignment = Alignment.CenterVertically) {
                        OutcomeLine(R.drawable.ic_check, "Rehearsed · not run", MaterialTheme.colorScheme.onSurfaceVariant, Modifier.weight(1f))
                        OutlinedButton(onClick = { onRun(a) }, contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)) { Text("Do it now") }
                    }
                    is Outcome.Done -> OutcomeLine(R.drawable.ic_check, outcome.shown, hueFor(a.tool).ink)
                    is Outcome.Skipped -> OutcomeLine(R.drawable.ic_skip, "Skipped", MaterialTheme.colorScheme.onSurfaceVariant)
                    is Outcome.Failed -> OutcomeLine(R.drawable.ic_warn, outcome.shown, MaterialTheme.colorScheme.error)
                    is Outcome.Rejected -> Unit
                }
            }
        }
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

@Composable
private fun ActionBody(a: Action, now: LocalDateTime) {
    val sub = MaterialTheme.colorScheme.onSurfaceVariant
    when (a) {
        is Action.Alarm -> Row(verticalAlignment = Alignment.Bottom) {
            Text(Executor.hm(a.time), style = ClockStyle)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.padding(bottom = 3.dp)) {
                Text(a.label, style = MaterialTheme.typography.titleMedium)
                Text(if (a.time.isAfter(now.toLocalTime())) "Today" else "Tomorrow, ${now.toLocalDate().plusDays(1).format(DAY)}",
                    style = TabularLabel, color = sub)
            }
        }
        is Action.Timer -> Row(verticalAlignment = Alignment.Bottom) {
            Text("%d:00".format(a.minutes), style = ClockStyle)
            Spacer(Modifier.width(12.dp))
            Column(Modifier.padding(bottom = 3.dp)) {
                Text(a.label.ifBlank { "Timer" }, style = MaterialTheme.typography.titleMedium)
                Text("${a.minutes} min countdown", style = TabularLabel, color = sub)
            }
        }
        is Action.Event -> Column {
            Row(verticalAlignment = Alignment.Bottom) {
                Text(Executor.hm(a.start.toLocalTime()), style = ClockStyle)
                Spacer(Modifier.width(12.dp))
                Text(a.start.toLocalDate().format(DAY), style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(bottom = 3.dp))
            }
            Spacer(Modifier.height(6.dp))
            Text(a.title, style = MaterialTheme.typography.titleMedium)
            val len = if (a.minutes % 60 == 0) "${a.minutes / 60} h" else "${a.minutes} min"
            Text(listOf(len, a.place).filter { it.isNotBlank() }.joinToString(" · "), style = MaterialTheme.typography.bodyMedium, color = sub)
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

@Composable
private fun ProblemBlock(message: String, raw: String?, onRetry: () -> Unit) {
    Column(
        Modifier.fillMaxWidth().border(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.5f), MaterialTheme.shapes.medium).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(painterResource(R.drawable.ic_warn), null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.error)
            Spacer(Modifier.width(8.dp))
            Text(message, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
        }
        if (!raw.isNullOrBlank()) Text(raw.take(240), style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        OutlinedButton(onClick = onRetry) { Text("Plan again") }
    }
}

@Composable
private fun StatsLine(what: String, s: Stats) {
    Text("$what · ${statsLabel(s)}", style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun WaitingForYou(r: AgentRun) {
    val left = r.steps.indices.count { !r.outcomes.containsKey(it) }
    Text(
        "$left step${if (left == 1) "" else "s"} waiting for you. When every card is done or skipped, Errand reports back.",
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
}

@Composable
private fun ReplyBlock(g: Generation) {
    Column(Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Spacer(Modifier.height(6.dp))
        Text("Errand", style = TabularLabel, color = MaterialTheme.colorScheme.primary)
        val status = when (g.phase) {
            Phase.QUEUED -> if (g.queuePosition > 0) "Waiting for the engine · ${g.queuePosition} ahead" else "Handing the results back"
            Phase.LOADING -> "Loading the model into memory"
            Phase.PROMPT -> "Reading the results"
            Phase.ERROR -> g.error ?: "The engine stopped"
            Phase.CANCELLED -> "Stopped"
            else -> null
        }
        if (g.text.isNotEmpty()) {
            StreamingText(g.text.replace("**", ""), streaming = g.isRunning, style = MaterialTheme.typography.titleLarge)
        }
        if (status != null) Row(verticalAlignment = Alignment.CenterVertically) {
            if (g.isRunning) { PulseDot(); Spacer(Modifier.width(8.dp)) }
            Text(status, style = TabularLabel, color = if (g.phase == Phase.ERROR) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
        }
        g.stats?.let { StatsLine("Reply", it) }
    }
}

// ------------------------------------------------------------------------------------------ composer

@Composable
private fun Composer(
    input: String, onInput: (String) -> Unit, running: Boolean, showSamples: Boolean,
    onSend: () -> Unit, onSample: (Int) -> Unit, onStop: () -> Unit,
) {
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, tonalElevation = 0.dp) {
        Column(
            Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.ime.union(WindowInsets.navigationBars).only(WindowInsetsSides.Bottom)),
        ) {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            if (showSamples) LazyRow(
                contentPadding = PaddingValues(horizontal = 16.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.padding(top = 10.dp),
            ) {
                items(Agent.samples.size) { i ->
                    SuggestionChip(
                        onClick = { onSample(i) }, label = { Text(Agent.samples[i].chip) },
                        shape = CircleShape,
                        colors = SuggestionChipDefaults.suggestionChipColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLowest),
                        border = SuggestionChipDefaults.suggestionChipBorder(true, borderColor = MaterialTheme.colorScheme.outlineVariant),
                    )
                }
            }
            Row(
                Modifier.padding(start = 16.dp, end = 12.dp, top = 8.dp, bottom = 12.dp),
                verticalAlignment = Alignment.Bottom,
            ) {
                OutlinedTextField(
                    value = input, onValueChange = onInput,
                    modifier = Modifier.weight(1f),
                    placeholder = { Text("Wake me at 6:40, then…") },
                    maxLines = 4, shape = MaterialTheme.shapes.large,
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                    keyboardActions = KeyboardActions(onSend = { onSend() }),
                    colors = OutlinedTextFieldDefaults.colors(
                        unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                        focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
                        unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant,
                    ),
                )
                Spacer(Modifier.width(8.dp))
                if (running) {
                    OutlinedButton(onClick = onStop, modifier = Modifier.height(56.dp), shape = MaterialTheme.shapes.large) { Text("Stop") }
                } else {
                    FilledIconButton(
                        onClick = onSend, enabled = input.isNotBlank(), modifier = Modifier.size(56.dp),
                        shape = MaterialTheme.shapes.large,
                        colors = IconButtonDefaults.filledIconButtonColors(containerColor = MaterialTheme.colorScheme.primary),
                    ) { Icon(painterResource(R.drawable.ic_send), "Plan it", Modifier.size(22.dp)) }
                }
            }
        }
    }
}
