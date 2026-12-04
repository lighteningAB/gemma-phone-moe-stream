package dev.moeflash.demo.agent

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.DemoLog
import dev.moeflash.demokit.EngineHolder
import dev.moeflash.demokit.WrapItems
import dev.moeflash.demokit.modelLabel
import dev.moeflash.demokit.statsDetailItems
import dev.moeflash.demokit.statsItems
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.Stats
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter

/** Kit logger: splits long lines, never uses the text as a format string, never throws. Tag MoeDemo. */
internal fun logInfo(msg: String) = DemoLog.i(msg)

/** Screen state kept in the kit's [EngineHolder], so it outlives the activity on a configuration change. */
@Stable
class ScreenState {
    var run by mutableStateOf<AgentRun?>(null)
    var input by mutableStateOf("")
    var notesVersion by mutableIntStateOf(0)
    var smallModel by mutableStateOf(Agent.SMALL_MODEL)
}

/** A plan from one model: the 26B's own, or the E4B's for the comparison. */
@Stable
class PlanState(val model: String?) {
    val startedNs = System.nanoTime()
    var steps by mutableStateOf<List<PlannedStep>>(emptyList())
    var raw by mutableStateOf("")
    var stats by mutableStateOf<Stats?>(null)
    var problem by mutableStateOf<String?>(null)
    /** submit to last token, as the person waited for it (queue and model switch included) */
    var wallMs by mutableLongStateOf(0L)
    val finished get() = stats != null || problem != null
}

/** One request and everything that followed from it. Kept in the [EngineHolder] (via [ScreenState]). */
@Stable
class AgentRun(val request: String, val sample: Int?, val rehearse: Boolean, val autoCompare: Boolean, val now: LocalDateTime) {
    val system = Agent.systemPrompt(now)
    val plan = PlanState(null)
    val outcomes = mutableStateMapOf<Int, Outcome>()
    var small by mutableStateOf<PlanState?>(null)
    val askedAt: String = now.format(DateTimeFormatter.ofPattern("HH:mm"))
    val steps get() = plan.steps
    val settled get() = steps.isNotEmpty() && steps.indices.all { outcomes.containsKey(it) }
}

private fun parseInto(p: PlanState, text: String, stats: Stats, request: String, now: LocalDateTime) {
    p.wallMs = (System.nanoTime() - p.startedNs) / 1_000_000
    p.raw = text; p.stats = stats
    logInfo("[agent] plan model=${stats.model ?: p.model ?: "default"} reason=${stats.stopReason} gen=${stats.generatedTokens} " +
        "prompt=${stats.promptTokens} load_ms=${stats.loadMs} wall_ms=${p.wallMs} decode_tps=${DemoLog.num(stats.decodeTps)} " +
        "prompt_tps=${DemoLog.num(stats.promptTps)} json=${DemoLog.oneLine(text, 2000)}")
    try {
        p.steps = Agent.parse(text, request, now)
        p.steps.forEachIndexed { i, s -> if (s.doubts.isNotEmpty()) logInfo("[agent] check step ${i + 1}: " + s.doubts.joinToString(" | ") { it.message }) }
    } catch (e: IllegalStateException) {
        p.problem = (e.message ?: "The plan could not be read.") +
            if (stats.stopReason == "length") " It ran out of room before it finished." else ""
    }
}

@Composable
fun AgentScreen(holder: EngineHolder, autorun: MainActivity.AutoRun?, onAutorunTaken: () -> Unit) {
    val context = LocalContext.current
    val engine = holder.engine
    val engineState by rememberEngineState(engine)
    // generations, the run and the input live in the holder: a rotation or theme switch keeps them
    val planGen = holder.generation("plan")
    val smallGen = holder.generation("small")
    val scope = holder.scope
    val st = holder.retained("errand.screen") { ScreenState() }
    val keyboard = LocalSoftwareKeyboardController.current
    var run by st::run
    var input by st::input
    var notesVersion by st::notesVersion
    val smallModel = st.smallModel
    val listState = rememberLazyListState()

    LaunchedEffect(engine) {
        try {
            engine.models().firstOrNull { !it.moeFlash && !it.isDefault }?.name?.let { st.smallModel = it }
        } catch (e: CancellationException) { throw e } catch (e: Exception) { /* keep the fallback name */ }
    }

    fun startSmall(r: AgentRun) {
        if (r.small != null || smallGen.isRunning) return
        val p = PlanState(smallModel); r.small = p
        val fake = r.sample?.let { Agent.samples[it].small(r.now.toLocalDate()) } ?: Agent.fakePlanFor(r.request)
        smallGen.start(
            GenRequest(
                messages = listOf(system(r.system), user(r.request)),
                // the E4B indents its JSON (1.8x the tokens on the scored set): more room so a 4-step plan is not cut
                maxTokens = 400, temperature = 0f, jsonSchema = Agent.schema, model = smallModel, fakeResponse = fake,
            ),
        ) { text, stats -> parseInto(p, text, stats, r.request, r.now) }
    }

    fun startPlan(request: String, sample: Int?, rehearse: Boolean, compare: Boolean = false) {
        val now = LocalDateTime.now().withSecond(0).withNano(0)
        val r = AgentRun(request, sample, rehearse, compare, now)
        run = r
        smallGen.reset()
        val fake = sample?.let { Agent.samples[it].big(now.toLocalDate()) } ?: Agent.fakePlanFor(request)
        planGen.start(
            GenRequest(
                messages = listOf(system(r.system), user(request)),
                maxTokens = 280, temperature = 0f, jsonSchema = Agent.schema, fakeResponse = fake,
            ),
        ) { text, stats ->
            parseInto(r.plan, text, stats, request, now)
            r.steps.forEachIndexed { i, s -> if (s.action == null) r.outcomes[i] = Outcome.Rejected(s.problem ?: "unusable") }
            if (rehearse && r.steps.isNotEmpty()) scope.launch {
                delay(1400)
                r.steps.indices.forEach { i -> if (!r.outcomes.containsKey(i)) { r.outcomes[i] = Outcome.Rehearsed; delay(450) } }
            }
            if (compare && r.steps.isNotEmpty()) startSmall(r)
        }
    }

    fun submit(text: String, sample: Int? = null) {
        val t = text.trim(); if (t.isEmpty() || planGen.isRunning) return
        keyboard?.hide(); input = ""
        // a typed request that matches a sample word for word still gets its canned fake answer
        startPlan(t, sample ?: Agent.samples.indexOfFirst { it.request == t }.takeIf { it >= 0 }, rehearse = false)
    }

    LaunchedEffect(autorun) {
        autorun?.let { startPlan(it.request, it.sample, it.rehearse, it.compare); onAutorunTaken() }
    }
    // report the final state once, in the log, when every card is decided
    LaunchedEffect(run) {
        val r = run ?: return@LaunchedEffect
        snapshotFlow { r.settled }.collect { if (it) {
            val rep = Summary.build(r.steps, r.outcomes)
            logInfo("[agent] report ${rep.headline} " + rep.lines.joinToString(" | ") { "${it.what}: ${it.status}" })
        } }
    }

    val r = run
    val itemCount = listState.layoutInfo.totalItemsCount
    // phase keys: scroll once more when a generation ends, so the last lines are in view.
    // `settled`, not the number of decided cards: deciding one card must not jump away from the cards still waiting
    LaunchedEffect(itemCount, r?.steps?.size, r?.settled, planGen.text.length / 60, planGen.phase, smallGen.phase, r?.small?.steps?.size) {
        if (r != null && itemCount > 0) listState.animateScrollToItem(itemCount - 1, 100_000)
    }

    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal)),
    ) {
        TopBar(engineState)
        LazyColumn(
            state = listState,
            modifier = Modifier.weight(1f).fillMaxWidth().fadeTopEdge(),
            contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 32.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (r == null) {
                item { Intro() }
                item(key = "notes$notesVersion") { SavedNotes(remember(notesVersion) { Notes.all(context) }) }
            } else {
                item { RequestBlock(r) }
                val waiting = r.steps.isEmpty() && r.plan.problem == null && planGen.phase != Phase.ERROR && planGen.phase != Phase.CANCELLED
                if (waiting) {
                    item { WaitPanel(planGen, r.plan, estPromptTokens(r), promptTps = 15.0, modelName = "Gemma 4 26B") }
                    val partial = Agent.partialSteps(planGen.text)
                    itemsIndexed(partial) { i, ps -> GhostCard(ps, i, writing = i == partial.lastIndex) }
                    if (planGen.isRunning) item { SkeletonCard(if (partial.isEmpty()) null else "Next step, if there is one") }
                    if (partial.isEmpty() && planGen.isRunning) item { SkeletonCard(null, faint = true) }
                    if (planGen.text.isNotEmpty()) item { JsonTail(planGen.text) }
                } else if (r.steps.isNotEmpty()) {
                    item { PlanReady(r) }
                }
                if (r.rehearse && r.steps.isNotEmpty()) item { RehearsalNote() }
                itemsIndexed(r.steps, key = { i, _ -> "step$i" }) { i, s ->
                    StepCard(
                        step = s, index = i, total = r.steps.size, now = r.now, outcome = r.outcomes[i],
                        onRun = { a ->
                            val o = Executor.run(context, a)
                            r.outcomes[i] = o
                            if (a is Action.Note) notesVersion++
                            logInfo("[agent] step ${i + 1} ${a.tool.key} -> $o")
                        },
                        onSkip = { r.outcomes[i] = Outcome.Skipped },
                    )
                }
                r.plan.problem?.let { p -> item { ProblemBlock(p, r.plan.raw) { startPlan(r.request, r.sample, r.rehearse) } } }
                if (planGen.phase == Phase.ERROR) item {
                    ProblemBlock(planGen.error ?: "The engine stopped.", null) { startPlan(r.request, r.sample, r.rehearse) }
                }
                if (planGen.phase == Phase.CANCELLED && r.steps.isEmpty()) item {
                    ProblemBlock("Stopped before the plan was finished.", null) { startPlan(r.request, r.sample, r.rehearse) }
                }
                r.plan.stats?.let { s -> item { StatsLine("Plan", s, r.plan.wallMs) } }
                if (r.steps.isNotEmpty() && !r.settled) item { WaitingForYou(r) }
                if (r.settled) item { ReportBlock(Summary.build(r.steps, r.outcomes)) }
                if (r.steps.isNotEmpty()) item {
                    CompareSection(
                        run = r, gen = smallGen, smallModel = smallModel, fake = engineState.fake,
                        canStart = !planGen.isRunning, onStart = { startSmall(r) },
                    )
                }
                if (!planGen.isRunning && !smallGen.isRunning && (r.settled || r.plan.finished)) item {
                    TextButton(onClick = { run = null; planGen.reset(); smallGen.reset() }) { Text("New request") }
                }
            }
        }
        Composer(
            input = input, onInput = { input = it },
            running = planGen.isRunning || smallGen.isRunning,
            // the chips only show on the idle screen, so they never cover the end of a run
            showSamples = r == null,
            onSend = { submit(input) },
            onSample = { i -> submit(Agent.samples[i].request, i) },
            onStop = { planGen.cancel(); smallGen.cancel() },
        )
    }
}

/** Gemma's tokenizer splits digits: the dated prompt plus chat template measured about 2.6 characters a token. */
internal fun estPromptTokens(r: AgentRun) = (r.system.length + r.request.length) / 2.6

/** Scrolled content fades out under the header instead of showing a clipped sliver. */
private fun Modifier.fadeTopEdge(): Modifier = this
    .graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)
    .drawWithContent {
        drawContent()
        drawRect(
            Brush.verticalGradient(0f to Color.Transparent, 18.dp.toPx() to Color.Black, startY = 0f, endY = 18.dp.toPx()),
            size = size.copy(height = 18.dp.toPx()), blendMode = BlendMode.DstIn,
        )
    }

// ------------------------------------------------------------------------------------------ chrome

@Composable
private fun TopBar(state: EngineState) {
    Column(Modifier.statusBarsPadding().padding(start = 20.dp, end = 16.dp, top = 10.dp, bottom = 10.dp)) {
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

/** Short enough for a 360 dp phone: "Gemma 4 26B · on this phone · no network". */
private fun modelLine(s: EngineState): String = "${modelName(s.modelId)} · on this phone · no network"

fun modelName(id: String?): String = modelLabel(id, default = "Gemma 4 26B")

@Composable
internal fun ToolBadge(tool: Tool?, size: Int = 36) {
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
                "nothing runs until you tap it, and nothing leaves this phone. Then you can run the same words on the 4B model and compare.",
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

/** Seconds since [startedNs], ticking while [running]; frozen at [finalMs] afterwards. */
@Composable
internal fun elapsedSeconds(startedNs: Long, running: Boolean, finalMs: Long): Double {
    val v by produceState((System.nanoTime() - startedNs) / 1e9, startedNs, running) {
        while (running) { value = (System.nanoTime() - startedNs) / 1e9; delay(250) }
    }
    return if (!running && finalMs > 0) finalMs / 1000.0 else v
}

private enum class Stage(val label: String) { WAIT("Engine"), READ("Read"), PLAN("Plan"), CHECK("Check") }

/**
 * The wait, told honestly: which stage the job is in (queue, model load, reading the prompt, writing
 * the plan), how long it has taken, and for the reading stage an estimate from the measured phone
 * speed. Real planning on the 26B takes about 30 s, mostly reading.
 */
@Composable
internal fun WaitPanel(g: Generation, p: PlanState, estTokens: Double, promptTps: Double, modelName: String, compact: Boolean = false) {
    val elapsed = elapsedSeconds(p.startedNs, g.isRunning, p.wallMs)
    // time spent in the reading stage, for the estimate
    var promptStart by remember(p) { mutableLongStateOf(0L) }
    LaunchedEffect(g.phase) { if (g.phase == Phase.PROMPT && promptStart == 0L) promptStart = System.nanoTime() }
    val readS = if (promptStart > 0) elapsedSeconds(promptStart, g.phase == Phase.PROMPT, 0) else 0.0
    val estS = (estTokens / promptTps).coerceAtLeast(2.0)
    val stage = when (g.phase) {
        Phase.QUEUED, Phase.LOADING, Phase.IDLE -> Stage.WAIT
        Phase.PROMPT -> Stage.READ
        Phase.THINKING, Phase.ANSWERING -> Stage.PLAN
        else -> Stage.CHECK
    }
    val step = Agent.partialSteps(g.text).size
    val label = when (g.phase) {
        Phase.QUEUED -> if (g.queuePosition > 0) "Queued behind ${g.queuePosition} other job${if (g.queuePosition == 1) "" else "s"}" else "Handing it to the engine"
        Phase.LOADING -> "Loading $modelName into memory · 3-5 s when switching models"
        Phase.PROMPT -> "Reading your request · %.0f s of about %.0f s".format(readS, estS)
        Phase.THINKING -> "Thinking"
        Phase.ANSWERING -> "Writing step ${step.coerceAtLeast(1)} · ${g.pieces} tokens" + if (g.liveTps > 0) " · %.1f tok/s".format(g.liveTps) else ""
        Phase.DONE -> "Plan written · checking dates and times"
        Phase.CANCELLED -> "Stopped"
        Phase.ERROR -> g.error ?: "The engine stopped"
        Phase.IDLE -> "Starting"
    }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.padding(top = if (compact) 0.dp else 4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Stage.entries.forEachIndexed { i, s ->
                    if (i > 0) Box(Modifier.width(10.dp).height(1.dp).background(MaterialTheme.colorScheme.outlineVariant))
                    StagePill(s.label, done = s.ordinal < stage.ordinal, active = s == stage && g.isRunning)
                }
            }
            Text("%.0f s".format(elapsed), style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Text(label, style = TabularLabel, color = if (g.phase == Phase.ERROR) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface)
        if (g.phase == Phase.PROMPT) LinearProgressIndicator(
            progress = { (readS / estS).toFloat().coerceIn(0.02f, 0.95f) },
            modifier = Modifier.fillMaxWidth().height(4.dp), trackColor = MaterialTheme.colorScheme.surfaceVariant,
            strokeCap = androidx.compose.ui.graphics.StrokeCap.Round, drawStopIndicator = {},
        )
        if (!compact && g.phase == Phase.ANSWERING) Text(
            "A step is about 30 tokens; most plans are 1-4 steps.",
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun StagePill(label: String, done: Boolean, active: Boolean) {
    val c = MaterialTheme.colorScheme
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        when {
            active -> PulseDot()
            done -> Icon(painterResource(R.drawable.ic_check), null, Modifier.size(12.dp), tint = c.primary)
            else -> Box(Modifier.size(7.dp).background(c.outlineVariant, CircleShape))
        }
        Text(label, style = TabularLabel, color = when { active -> c.primary; done -> c.onSurface; else -> c.onSurfaceVariant.copy(alpha = 0.7f) })
    }
}

@Composable
internal fun PulseDot() {
    val a by rememberInfiniteTransition(label = "pulse").animateFloat(1f, 0.25f, infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "a")
    Box(Modifier.size(8.dp).alpha(a).background(MaterialTheme.colorScheme.primary, CircleShape))
}

@Composable
private fun PlanReady(r: AgentRun) {
    val n = r.steps.size
    val doubts = r.steps.count { it.doubts.isNotEmpty() }
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
        Icon(painterResource(R.drawable.ic_check), null, Modifier.size(16.dp), tint = MaterialTheme.colorScheme.primary)
        Spacer(Modifier.width(8.dp))
        Text(
            "Plan ready · $n step${if (n == 1) "" else "s"}" +
                (if (doubts > 0) " · $doubts to check" else "") + " · %.0f s".format(r.plan.wallMs / 1000.0),
            style = TabularLabel, color = MaterialTheme.colorScheme.onSurface,
        )
    }
}

@Composable
internal fun CardFrame(modifier: Modifier = Modifier, padding: Int = 16, border: Color = MaterialTheme.colorScheme.outlineVariant, content: @Composable () -> Unit) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        border = BorderStroke(1.dp, border),
    ) { Box(Modifier.padding(padding.dp)) { content() } }
}

/** Placeholder bar that breathes while the model works. */
@Composable
internal fun SkeletonBar(width: Float, height: Int = 12, alpha: Float) {
    Box(
        Modifier.fillMaxWidth(width).height(height.dp).alpha(alpha)
            .background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(height.dp / 2)),
    )
}

@Composable
internal fun breathing(): Float =
    rememberInfiniteTransition(label = "skeleton").animateFloat(0.45f, 1f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "s").value

/** A step that has not been written yet. */
@Composable
private fun SkeletonCard(caption: String?, faint: Boolean = false) {
    val a = breathing()
    CardFrame(Modifier.alpha(if (faint) 0.5f else 1f)) {
        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(36.dp).alpha(a).background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(11.dp)))
                Spacer(Modifier.width(12.dp))
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    SkeletonBar(0.32f, 12, a)
                    SkeletonBar(0.2f, 10, a)
                }
            }
            SkeletonBar(0.55f, 26, a)
            if (caption != null) Text(caption, style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/** A step being written: its tool and the values streamed so far. */
@Composable
private fun GhostCard(ps: Agent.PartialStep, index: Int, writing: Boolean) {
    val a = breathing()
    CardFrame {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ToolBadge(ps.tool)
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(ps.tool?.label ?: "Step", style = MaterialTheme.typography.labelLarge, color = ps.tool?.let { hueFor(it).ink } ?: MaterialTheme.colorScheme.onSurface)
                    Text(if (writing) "Step ${index + 1} · being written" else "Step ${index + 1} · written, checked when the plan is done",
                        style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                if (writing) PulseDot()
            }
            if (ps.values.isNotEmpty()) Text(
                ps.values.joinToString("  ·  "), maxLines = 2, overflow = TextOverflow.Ellipsis,
                style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onSurface.copy(alpha = if (writing) 0.85f else 1f),
            ) else SkeletonBar(0.5f, 20, a)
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
    Text(
        "Rehearsal. Started without a tap, so nothing was set and nothing was sent. Tap “Do it now” on a card to run it for real.",
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onPrimaryContainer,
        modifier = Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.primaryContainer, MaterialTheme.shapes.small).padding(12.dp),
    )
}

@Composable
private fun ProblemBlock(message: String, raw: String?, onRetry: () -> Unit) {
    Column(
        Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLowest, MaterialTheme.shapes.medium)
            .padding(16.dp),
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

/** Metrics as unbreakable pieces that wrap whole ("load 3.4 s" never splits across lines). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun StatsLine(what: String, s: Stats, wallMs: Long) {
    // kit WrapItems: items wrap whole, no separator left dangling at a line end
    val items = listOf(what, "${DemoLog.num(wallMs / 1000.0, 0)} s in all") + statsItems(s).filterNot { it.endsWith(" s") } + statsDetailItems(s)
    WrapItems(items, style = TabularLabel, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun WaitingForYou(r: AgentRun) {
    val left = r.steps.indices.count { !r.outcomes.containsKey(it) }
    Text(
        "$left step${if (left == 1) "" else "s"} waiting for you. When every card is done or skipped, Errand lists what happened.",
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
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
