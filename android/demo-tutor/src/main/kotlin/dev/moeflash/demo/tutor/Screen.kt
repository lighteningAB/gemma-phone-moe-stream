package dev.moeflash.demo.tutor

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.GenStatsFooter
import dev.moeflash.demokit.Generation
import dev.moeflash.demokit.Phase
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.generationLabel
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.rememberGeneration
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

@Composable
fun TutorScreen(engine: Engine, autorun: MainActivity.AutoRun?, onAutorunTaken: () -> Unit) {
    val engineState by rememberEngineState(engine)
    val planGen = rememberGeneration(engine)
    val lessonGen = rememberGeneration(engine)
    val sideGen = rememberGeneration(engine)
    val scope = rememberCoroutineScope()
    val tutor = remember(engine) { Tutor(planGen, lessonGen, sideGen, scope, engine.isFake) }
    var driver by remember { mutableStateOf<Job?>(null) }

    LaunchedEffect(autorun) {
        val a = autorun ?: return@LaunchedEffect
        onAutorunTaken()
        driver?.cancel()
        driver = scope.launch {
            val s = if (a.problem != null) null else SAMPLES[a.sample]
            tutor.thinkingOn = a.thinking
            tutor.backToCompose()
            tutor.draft = a.problem ?: s!!.problem
            delay(700)
            tutor.start(tutor.draft, s)
            autoDrive(tutor, s)
        }
    }
    BackHandler(enabled = tutor.screen == Screen.LESSON) { driver?.cancel(); tutor.backToCompose() }

    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).statusBarsPadding().imePadding(),
    ) {
        TopBar(tutor, engineState, onBack = { driver?.cancel(); tutor.backToCompose() })
        Box(Modifier.weight(1f)) {
            when (tutor.screen) {
                Screen.COMPOSE -> ComposePane(tutor) { text, s -> driver?.cancel(); tutor.start(text, s) }
                Screen.LESSON -> LessonPane(tutor)
            }
        }
        Footer(tutor, engineState)
    }
}

/** Drives the main scenario for --ez autorun true: no tapping needed, in fake or real mode. */
private suspend fun autoDrive(t: Tutor, s: Sample?) {
    suspend fun type(u: StepUi, text: String) { u.answer = ""; for (c in text) { u.answer += c; delay(70) } }
    suspend fun sideIdle() = snapshotFlow { t.sideGen.isRunning }.first { !it }
    var i = 0
    while (true) {
        snapshotFlow { t.lesson.steps.size > i || (t.lessonStarted && !t.lessonWriting) }.first { it }
        if (t.screen != Screen.LESSON || t.lesson.steps.size <= i) break
        t.current = i
        delay(2200)
        val step = t.lesson.steps[i]
        val u = t.ui(i)
        if (i == 0 && s != null) {
            type(u, s.wrongAnswer); t.check(0); delay(300); sideIdle(); delay(2600)
            t.explain(0); delay(300); sideIdle(); delay(3200)
        }
        u.workingShown = true
        delay(2400)
        type(u, step.expected); t.check(i); delay(300); sideIdle()
        delay(2200)
        i++
    }
    if (t.screen == Screen.LESSON && t.lesson.steps.isNotEmpty()) t.finished = true
}

// ---------------------------------------------------------------------------------------------
// Chrome
// ---------------------------------------------------------------------------------------------

@Composable
private fun TopBar(tutor: Tutor, state: EngineState, onBack: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().height(60.dp).padding(start = if (tutor.screen == Screen.LESSON) 4.dp else 20.dp, end = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (tutor.screen == Screen.LESSON) {
            IconButton(onClick = onBack) { GlyphIcon(Glyph.BACK, MaterialTheme.colorScheme.onSurface, size = 22.dp) }
        }
        Text("Step tutor", style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
        EngineStatusChip(
            state,
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            busyColor = MaterialTheme.colorScheme.secondary,
            idleColor = LocalTutorColors.current.correct,
        )
    }
}

private fun modelLabel(state: EngineState): String {
    val id = state.modelId ?: return if (state.fake) "Fake engine" else "On-device engine"
    val name = when {
        "26B" in id -> "Gemma 4 26B MoE"
        "E4B" in id -> "Gemma 4 E4B"
        else -> id
    }
    return if (state.fake) "$name · fake mode, canned text" else "$name · on this phone"
}

@Composable
private fun Footer(tutor: Tutor, state: EngineState) {
    val gen = tutor.footerGen
    Surface(color = MaterialTheme.colorScheme.surfaceContainer) {
        Row(
            Modifier.fillMaxWidth().navigationBarsPadding().padding(start = 20.dp, end = 8.dp, top = 8.dp, bottom = 8.dp).heightIn(min = 48.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(modelLabel(state), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurface)
                if (gen != null) {
                    val role = when (gen) {
                        tutor.planGen -> "Scratchpad"
                        tutor.lessonGen -> "Lesson"
                        else -> if (tutor.sideTarget?.second == SideKind.EXPLAIN) "Explaining" else "Marking"
                    }
                    if (gen.isRunning || gen.phase == Phase.ERROR || gen.stats == null) {
                        val label = generationLabel(gen)
                        if (label.isNotEmpty()) Text(
                            "$role · $label", style = MaterialTheme.typography.labelSmall, maxLines = 2, overflow = TextOverflow.Ellipsis,
                            color = if (gen.phase == Phase.ERROR) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    } else Row {
                        Text("$role · ", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        GenStatsFooter(gen.stats, Modifier.weight(1f, fill = false))
                    }
                } else {
                    Text("Nothing leaves the phone", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            val running = tutor.planGen.isRunning || tutor.lessonGen.isRunning || tutor.sideGen.isRunning
            if (running) TextButton(onClick = tutor::cancelAll) { Text("Stop") }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Compose: type a problem or pick one
// ---------------------------------------------------------------------------------------------

@Composable
private fun ComposePane(tutor: Tutor, onStart: (String, Sample?) -> Unit) {
    val cs = MaterialTheme.colorScheme
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 8.dp, bottom = 24.dp)) {
        item {
            Text("What are you stuck on?", style = MaterialTheme.typography.headlineMedium)
            Spacer(Modifier.height(8.dp))
            Text(
                "A 26-billion-parameter model on this phone works the problem out, then teaches it back one step at a time. It checks your answers as you go.",
                style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant,
            )
            Spacer(Modifier.height(20.dp))
        }
        item {
            OutlinedTextField(
                value = tutor.draft, onValueChange = { tutor.draft = it.take(1500) },
                modifier = Modifier.fillMaxWidth(), minLines = 4, maxLines = 9,
                textStyle = MaterialTheme.typography.bodyLarge,
                placeholder = { Text("A maths word problem, a few lines of buggy code, a physics or logic question") },
                colors = OutlinedTextFieldDefaults.colors(
                    focusedContainerColor = cs.surfaceContainerLowest, unfocusedContainerColor = cs.surfaceContainerLowest,
                ),
            )
            Spacer(Modifier.height(12.dp))
        }
        item {
            Row(
                Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium)
                    .clickable(role = Role.Switch) { tutor.thinkingOn = !tutor.thinkingOn }.padding(vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f).padding(end = 12.dp)) {
                    Text("Think it through first", style = MaterialTheme.typography.titleSmall)
                    Text(
                        if (tutor.thinkingOn) "The model reasons in a scratchpad you can open. Slower, more careful."
                        else "Straight to the lesson. Faster, no scratchpad.",
                        style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = tutor.thinkingOn, onCheckedChange = { tutor.thinkingOn = it },
                    colors = SwitchDefaults.colors(checkedTrackColor = cs.primary, checkedThumbColor = cs.onPrimary),
                )
            }
            Spacer(Modifier.height(12.dp))
            Button(
                onClick = { onStart(tutor.draft, SAMPLES.firstOrNull { it.problem == tutor.draft.trim() }) },
                enabled = tutor.draft.isNotBlank(),
                modifier = Modifier.fillMaxWidth().height(52.dp),
            ) { Text("Teach me", style = MaterialTheme.typography.titleSmall) }
            Spacer(Modifier.height(32.dp))
            Text("Or start from one of these", style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(4.dp))
        }
        itemsIndexed(SAMPLES) { i, s ->
            if (i > 0) HorizontalDivider(color = cs.outlineVariant)
            Row(
                Modifier.fillMaxWidth().clickable { tutor.draft = s.problem; onStart(s.problem, s) }.padding(vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text(s.title, style = MaterialTheme.typography.titleMedium)
                    Text(
                        s.problem.lineSequence().first(), style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant,
                        maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.width(12.dp))
                Text(s.subject, style = MaterialTheme.typography.labelMedium, color = cs.secondary)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Lesson
// ---------------------------------------------------------------------------------------------

@Composable
private fun LessonPane(tutor: Tutor) {
    val listState = rememberLazyListState()
    val steps = tutor.lesson.steps
    val shown = steps.take(maxOf(tutor.current, tutor.reached) + 1)
    // fixed items before the steps: problem, scratchpad (optional), lesson header
    val before = if (tutor.usedThinking || tutor.thoughtKept.isNotEmpty()) 3 else 2

    LaunchedEffect(steps.size) { if (steps.isNotEmpty()) tutor.ui(steps.size - 1) }
    LaunchedEffect(tutor.current, tutor.finished, steps.isNotEmpty()) {
        if (steps.isEmpty()) return@LaunchedEffect
        val target = if (tutor.finished) before + shown.size else before + tutor.current
        delay(120)
        listState.animateScrollToItem(target.coerceAtMost(listState.layoutInfo.totalItemsCount - 1).coerceAtLeast(0))
    }

    LazyColumn(
        Modifier.fillMaxSize(), state = listState,
        contentPadding = PaddingValues(start = 20.dp, end = 20.dp, top = 4.dp, bottom = 32.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        item(key = "problem") { ProblemBlock(tutor) }
        if (before == 3) item(key = "scratch") { Scratchpad(tutor) }
        item(key = "header") { LessonHeader(tutor) }
        itemsIndexed(shown, key = { i, _ -> "step$i" }) { i, step ->
            if (i == tutor.current && !tutor.finished) CurrentStep(tutor, i, step)
            else PastStep(tutor, i, step)
        }
        val waitingForStep = !tutor.finished && tutor.lessonWriting && tutor.reached >= steps.size - 1 && tutor.lessonStarted
        val beforeLesson = !tutor.lessonStarted && !tutor.lessonFailed
        if (waitingForStep || beforeLesson) item(key = "writing") { WritingCard(tutor) }
        if (tutor.lessonFailed) item(key = "error") { LessonError(tutor) }
        if (tutor.finished) item(key = "final") { FinalCard(tutor) }
    }
}

private fun looksLikeCode(p: String) = p.lines().any { l ->
    l.startsWith("    ") || l.startsWith("\t") || l.trimStart().startsWith("def ") || l.trimStart().startsWith("return ") ||
        l.trimEnd().endsWith(";") || l.trimEnd().endsWith("{")
}

@Composable
private fun ProblemBlock(tutor: Tutor) {
    val tc = LocalTutorColors.current
    Column(Modifier.fillMaxWidth().padding(top = 4.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        tutor.problem.split(Regex("\\n\\s*\\n")).forEach { para ->
            if (looksLikeCode(para)) {
                Text(
                    para.trimEnd(), style = WorkingStyle, color = MaterialTheme.colorScheme.onSurface,
                    modifier = Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small)
                        .background(MaterialTheme.colorScheme.surfaceContainerLowest).drawBehind { squaredPaper(tc.grid) }
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                )
            } else Text(para.trim(), style = ProblemStyle, color = MaterialTheme.colorScheme.onSurface)
        }
        tutor.sample?.let {
            Text("${it.subject} · ${it.title}", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
        }
    }
}

@Composable
private fun Scratchpad(tutor: Tutor) {
    val tc = LocalTutorColors.current
    val gen = tutor.planGen
    val running = gen.isRunning
    val thought = gen.thought.ifEmpty { tutor.thoughtKept }
    var userOpen by remember(tutor.problem) { mutableStateOf<Boolean?>(null) }
    val open = userOpen ?: (running && gen.phase != Phase.ANSWERING || gen.phase == Phase.THINKING)

    var now by remember { mutableLongStateOf(System.nanoTime()) }
    val startedAt = remember(tutor.problem, tutor.usedThinking) { System.nanoTime() }
    LaunchedEffect(running) { while (running) { now = System.nanoTime(); delay(500) } }
    val secs = ((if (running) now else System.nanoTime()) - startedAt) / 1e9

    val status = when {
        gen.phase == Phase.THINKING -> "Thinking · ~${thought.length / 4} tokens · ${secs.toInt()} s"
        gen.phase == Phase.ANSWERING -> "Writing the plan"
        running -> generationLabel(gen).let { if (it == "Reading the prompt") "Reading the problem" else it }
        gen.phase == Phase.CANCELLED -> "Stopped early"
        gen.phase == Phase.ERROR -> gen.error ?: "Error"
        tutor.plan != null -> "${tutor.thoughtTokens} thought tokens · ${"%.0f".format(tutor.planSeconds)} s · holds the answer, so peek only if stuck"
        else -> ""
    }

    Surface(color = tc.scratch, shape = MaterialTheme.shapes.medium, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.animateContentSize(tween(220))) {
            Row(
                Modifier.fillMaxWidth().clickable { userOpen = !open }.padding(start = 16.dp, end = 12.dp, top = 12.dp, bottom = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(Modifier.weight(1f)) {
                    Text("Scratchpad", style = MaterialTheme.typography.titleSmall.copy(fontFamily = Serif), color = MaterialTheme.colorScheme.onSurface)
                    Text(status, style = MaterialTheme.typography.labelMedium,
                        color = if (gen.phase == Phase.ERROR) MaterialTheme.colorScheme.error else tc.onScratch)
                }
                GlyphIcon(if (open) Glyph.CHEVRON_UP else Glyph.CHEVRON_DOWN, tc.onScratch, size = 22.dp)
            }
            AnimatedVisibility(open, enter = expandVertically() + fadeIn(), exit = shrinkVertically() + fadeOut()) {
                Column(Modifier.padding(start = 16.dp, end = 16.dp, bottom = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    val sc = rememberScrollState()
                    LaunchedEffect(thought.length) { if (running) sc.scrollTo(sc.maxValue) }
                    if (thought.isNotEmpty()) {
                        Box(Modifier.heightIn(max = 240.dp).verticalScroll(sc)) {
                            StreamingText(plainMath(thought), streaming = gen.phase == Phase.THINKING, style = ScratchStyle, color = tc.onScratch,
                                cursorColor = MaterialTheme.colorScheme.secondary)
                        }
                    } else if (running) {
                        Text("The first thoughts appear once the problem has been read.", style = ScratchStyle, color = tc.onScratch)
                    }
                    tutor.plan?.let { plan ->
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                        Text(plan, style = ScratchStyle, color = MaterialTheme.colorScheme.onSurface)
                    }
                    if (gen.phase == Phase.ANSWERING) StreamingText(plainMath(gen.text), true, style = ScratchStyle, color = MaterialTheme.colorScheme.onSurface)
                    tutor.planNote?.let { Text(it, style = MaterialTheme.typography.bodySmall.copy(fontStyle = FontStyle.Italic), color = tc.onScratch) }
                }
            }
            if (running) {
                TextButton(onClick = tutor::skipPlan, modifier = Modifier.padding(start = 4.dp, bottom = 4.dp)) {
                    Text("Skip the scratchpad, teach now")
                }
            }
        }
    }
}

@Composable
private fun LessonHeader(tutor: Tutor) {
    val cs = MaterialTheme.colorScheme
    val tc = LocalTutorColors.current
    val l = tutor.lesson
    val n = l.steps.size
    Column(Modifier.fillMaxWidth().padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(l.topic ?: if (tutor.lessonStarted) "Writing the lesson" else "Planning the lesson", style = MaterialTheme.typography.headlineSmall)
        if (n > 0) {
            val slots = if (tutor.lessonWriting) n + 1 else n
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                for (i in 0 until slots) {
                    val v = tutor.stepUi.getOrNull(i)?.verdict
                    val color = when {
                        i >= n -> Color.Transparent
                        tutor.finished || i < tutor.current -> if (v?.kind == VerdictKind.CORRECT) tc.correct else cs.primary
                        i == tutor.current -> cs.secondary
                        else -> cs.outlineVariant
                    }
                    Box(
                        Modifier.weight(1f).height(6.dp).clip(CircleShape).background(color)
                            .then(if (i >= n) Modifier.border(1.dp, cs.outline, CircleShape) else Modifier),
                    )
                }
            }
            Text(
                when {
                    tutor.finished -> "All $n steps done"
                    tutor.lessonWriting -> "Step ${tutor.current + 1} · more steps on the way"
                    else -> "Step ${tutor.current + 1} of $n"
                },
                style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant,
            )
        }
    }
}

/** The step being written: the field the model is on, streaming, so the wait is never blank. */
@Composable
private fun WritingCard(tutor: Tutor) {
    val tc = LocalTutorColors.current
    val gen = if (tutor.lessonStarted) tutor.lessonGen else tutor.planGen
    val tail = if (tutor.lessonStarted) partialField(tutor.lessonGen.text) else null
    val n = tutor.lesson.steps.size
    Column(
        Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium)
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.medium)
            .drawBehind { squaredPaper(tc.grid) }.padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        val title = when {
            !tutor.lessonStarted -> "The lesson starts once the plan is ready"
            n == 0 -> "Writing step 1"
            else -> "Writing step ${n + 1}"
        }
        Text(title, style = MaterialTheme.typography.titleSmall.copy(fontFamily = Serif))
        if (tail != null) {
            Text(tail.first, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.secondary)
            StreamingText(plainMath(tail.second), streaming = true, style = WorkingStyle, color = MaterialTheme.colorScheme.onSurface)
        }
        val label = generationLabel(gen)
        Text(
            when (gen.phase) {
                Phase.PROMPT -> "Reading the problem" + (if (tutor.plan != null) " and the plan" else "") + " · about ${readSeconds(tutor)} s at 15 tokens/s"
                else -> label
            },
            style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private fun readSeconds(t: Tutor): Int = ((250 + (t.problem.length + (t.plan?.length ?: 0)) / 4) / 15.0).toInt().coerceAtLeast(2)

private val FIELD_LABELS = mapOf("topic" to "topic", "title" to "title", "hint" to "hint", "working" to "working",
    "check" to "check", "expected" to "expects", "answer" to "answer")

/** The field the model is writing right now and its text so far, or null between fields. */
fun partialField(text: String): Pair<String, String>? {
    val m = Regex("\"(topic|title|hint|working|check|expected|answer)\"\\s*:\\s*\"").findAll(text).lastOrNull() ?: return null
    val rest = text.substring(m.range.last + 1)
    var esc = false
    for (c in rest) { if (esc) esc = false else if (c == '\\') esc = true else if (c == '"') return null }
    val value = rest.replace("\\n", "\n").replace("\\/", "/").replace("\\\"", "\"").replace("\\\\", "\\").trimEnd('\\')
    return (FIELD_LABELS[m.groupValues[1]] ?: m.groupValues[1]) to value
}

@Composable
private fun NumberBadge(n: Int, verdict: Verdict?, current: Boolean) {
    val cs = MaterialTheme.colorScheme
    val tc = LocalTutorColors.current
    val done = verdict?.kind == VerdictKind.CORRECT
    val bg = when { done -> tc.correct; current -> cs.secondaryContainer; else -> cs.surfaceContainerHigh }
    val fg = when { done -> cs.surface; current -> cs.onSecondaryContainer; else -> cs.onSurfaceVariant }
    Box(Modifier.size(32.dp).clip(CircleShape).background(bg), contentAlignment = Alignment.Center) {
        if (done) GlyphIcon(Glyph.CHECK, fg, size = 18.dp)
        else Text("$n", style = MaterialTheme.typography.titleMedium, color = fg)
    }
}

@Composable
private fun PastStep(tutor: Tutor, i: Int, step: Step) {
    Row(
        Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium).clickable { tutor.finished = false; tutor.current = i }.padding(vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        NumberBadge(i + 1, tutor.stepUi.getOrNull(i)?.verdict, current = false)
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(step.title, style = MaterialTheme.typography.titleMedium)
            Text(step.working, style = WorkingStyle.copy(fontSize = WorkingStyle.fontSize * 0.9f), color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun CurrentStep(tutor: Tutor, i: Int, step: Step) {
    val cs = MaterialTheme.colorScheme
    val tc = LocalTutorColors.current
    val u = tutor.stepUi.getOrNull(i) ?: return
    val side = tutor.sideGen
    val judging = tutor.sideTarget == (i to SideKind.JUDGE) && side.isRunning
    val explaining = tutor.sideTarget == (i to SideKind.EXPLAIN) && side.isRunning

    Surface(color = cs.surfaceContainerLowest, shape = MaterialTheme.shapes.large, shadowElevation = 1.dp, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(18.dp).animateContentSize(tween(220)), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
                NumberBadge(i + 1, u.verdict, current = true)
                Text(step.title, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
            }
            // the hint, marked with a highlighter
            if (step.hint.isNotBlank()) Text(
                buildAnnotatedString {
                    withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append("Hint  ") }
                    append(step.hint)
                },
                style = MaterialTheme.typography.bodyLarge, color = cs.onSecondaryContainer,
                modifier = Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small).background(cs.secondaryContainer)
                    .padding(horizontal = 12.dp, vertical = 10.dp),
            )

            if (u.workingShown) {
                Text(
                    step.working, style = WorkingStyle, color = cs.onSurface,
                    modifier = Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small)
                        .border(1.dp, cs.outlineVariant, MaterialTheme.shapes.small)
                        .drawBehind { squaredPaper(tc.grid) }.padding(horizontal = 14.dp, vertical = 12.dp),
                )
            } else {
                OutlinedButton(onClick = { u.workingShown = true }, modifier = Modifier.fillMaxWidth()) { Text("Show the working") }
            }

            HorizontalDivider(color = cs.outlineVariant)
            Text(step.check, style = MaterialTheme.typography.bodyLarge.copy(fontWeight = FontWeight.Medium))
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(
                    value = u.answer, onValueChange = { u.answer = it.take(120); if (u.verdict != null && !judging) u.verdict = null },
                    modifier = Modifier.weight(1f), singleLine = true,
                    placeholder = { Text("Your answer") },
                    textStyle = WorkingStyle,
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { tutor.check(i) }),
                )
                Button(
                    onClick = { tutor.check(i) }, enabled = u.answer.isNotBlank() && !judging,
                    modifier = Modifier.height(52.dp),
                ) { Text("Check") }
            }
            if (judging) {
                Text(
                    "Marking your answer · " + generationLabel(side).let {
                        if (side.phase == Phase.QUEUED && side.queuePosition > 0) "$it (the lesson is still being written)" else it
                    },
                    style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant,
                )
            }
            u.verdict?.let { VerdictRow(it) }
            if (u.verdict != null && u.verdict?.kind != VerdictKind.CORRECT) {
                if (u.expectedShown) Text(
                    buildAnnotatedString {
                        withStyle(SpanStyle(color = cs.onSurfaceVariant)) { append("Expected  ") }
                        append(step.expected)
                    }, style = WorkingStyle,
                ) else TextButton(onClick = { u.expectedShown = true }, contentPadding = PaddingValues(horizontal = 0.dp)) {
                    Text("Show the expected answer")
                }
            }

            // explain differently
            val explanation = if (explaining) side.text else u.explanation
            if (explaining || explanation != null) {
                Column(
                    Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small).background(cs.primaryContainer.copy(alpha = 0.55f)).padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text("Another way to see it", style = MaterialTheme.typography.titleSmall.copy(fontFamily = Serif), color = cs.onPrimaryContainer)
                    if (explaining && side.text.isEmpty()) Text(generationLabel(side), style = MaterialTheme.typography.labelMedium, color = cs.onPrimaryContainer)
                    else StreamingText(plainMath(explanation ?: ""), streaming = explaining, style = MaterialTheme.typography.bodyLarge, color = cs.onPrimaryContainer)
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { tutor.explain(i) }, enabled = !side.isRunning, contentPadding = PaddingValues(horizontal = 0.dp)) {
                    Text("Explain differently")
                }
                Spacer(Modifier.weight(1f))
                val n = tutor.lesson.steps.size
                val hasNext = i + 1 < n
                val waiting = !hasNext && tutor.lessonWriting
                Button(onClick = tutor::next, enabled = !waiting) {
                    Text(when { hasNext -> "Next step"; waiting -> "Writing step ${i + 2}"; else -> "See the answer" })
                    if (!waiting) { Spacer(Modifier.width(6.dp)); GlyphIcon(Glyph.ARROW_RIGHT, androidx.compose.material3.LocalContentColor.current, size = 16.dp) }
                }
            }
        }
    }
}

@Composable
private fun VerdictRow(v: Verdict) {
    val tc = LocalTutorColors.current
    val (fg, bg, glyph, word) = when (v.kind) {
        VerdictKind.CORRECT -> Quad(tc.correct, tc.correctContainer, Glyph.CHECK, "Right")
        VerdictKind.CLOSE -> Quad(tc.close, tc.closeContainer, Glyph.TILDE, "Nearly")
        VerdictKind.WRONG -> Quad(tc.wrong, tc.wrongContainer, Glyph.CROSS, "Not yet")
    }
    Row(
        Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small).background(bg).padding(12.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(Modifier.size(24.dp).border(1.5.dp, fg, CircleShape), contentAlignment = Alignment.Center) { GlyphIcon(glyph, fg, size = 16.dp) }
        Column(Modifier.weight(1f)) {
            Text(
                buildAnnotatedString {
                    withStyle(SpanStyle(fontWeight = FontWeight.SemiBold, color = fg)) { append("$word  ") }
                    append(v.feedback)
                },
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                if (v.byModel) "Marked by the model" else "Matched instantly, no model call",
                style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private data class Quad(val a: Color, val b: Color, val c: Glyph, val d: String)

@Composable
private fun FinalCard(tutor: Tutor) {
    val cs = MaterialTheme.colorScheme
    val l = tutor.lesson
    val answer = l.answer ?: tutor.plan?.lineSequence()?.firstOrNull { it.startsWith("Answer:") }?.removePrefix("Answer:")?.trim()
    val n = l.steps.size
    val right = tutor.stepUi.take(n).count { it.verdict?.kind == VerdictKind.CORRECT }
    Column(Modifier.fillMaxWidth().padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        HorizontalDivider(color = cs.outlineVariant)
        Text("So the answer is", style = MaterialTheme.typography.titleMedium, color = cs.onSurfaceVariant)
        Text(
            answer ?: "The model did not state a final answer.",
            style = MaterialTheme.typography.headlineSmall, color = cs.onSurface,
            modifier = Modifier.clip(MaterialTheme.shapes.small).background(cs.secondaryContainer).padding(horizontal = 10.dp, vertical = 6.dp),
        )
        Text(
            "You checked $right of $n steps correctly." +
                if (tutor.lessonGen.stats?.stopReason == "length") " The lesson was cut at the token limit, so it may be missing a step." else "",
            style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant,
        )
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Button(onClick = tutor::backToCompose) { Text("Try another problem") }
            OutlinedButton(onClick = { tutor.finished = false; tutor.current = 0 }) { Text("Go over it again") }
        }
    }
}

@Composable
private fun LessonError(tutor: Tutor) {
    val cs = MaterialTheme.colorScheme
    val tc = LocalTutorColors.current
    Column(
        Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium).background(tc.wrongContainer).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text("The lesson did not come through", style = MaterialTheme.typography.titleMedium, color = cs.onSurface)
        val g = if (tutor.lessonStarted) tutor.lessonGen else tutor.planGen
        Text(
            when (g.phase) {
                Phase.CANCELLED -> if (tutor.lessonStarted) "You stopped it before the first step was finished." else "You stopped the scratchpad before the lesson began."
                Phase.ERROR -> (g.error ?: "The engine reported an error.") + engineHint(g.error)
                else -> "The reply had no usable steps. Trying again usually works."
            },
            style = MaterialTheme.typography.bodyMedium, color = cs.onSurface,
        )
        Button(onClick = tutor::retryLesson, enabled = !tutor.lessonGen.isRunning,
            colors = ButtonDefaults.buttonColors(containerColor = tc.wrong, contentColor = cs.surface)) { Text("Try again") }
    }
}

private fun engineHint(err: String?): String = when {
    err == null -> ""
    "not installed" in err || "bind" in err.lowercase() ->
        "\n\nInstall the engine service app, or start this app with --ez fake true to see a canned run."
    else -> ""
}
