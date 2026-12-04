package dev.moeflash.demo.digest

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Intent
import android.os.PersistableBundle
import android.provider.Settings
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import dev.moeflash.demokit.Engine
import dev.moeflash.demokit.EngineState
import dev.moeflash.demokit.EngineStatusChip
import dev.moeflash.demokit.StreamingText
import dev.moeflash.demokit.heatLabel
import dev.moeflash.demokit.rememberEngineState
import dev.moeflash.demokit.statsLabel
import kotlinx.coroutines.delay
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private val Gutter = 20.dp
private val Tnum = TextStyle(fontFeatureSettings = "tnum")
/** collected notifications sorted per run, newest first: four batches */
private const val MAX_MINE = 32

@Composable
fun DigestScreen(
    engine: Engine,
    access: Boolean,
    collected: List<Notif>,
    autorunToken: Int,
    autorunMine: Boolean,
    batchSize: Int,
    onForgetCollected: () -> Unit,
    onReloadCollected: () -> Unit,
) {
    val engineState by rememberEngineState(engine)
    val scope = rememberCoroutineScope()
    val run = remember(engine) { DigestRun(engine, scope) }
    var useMine by rememberSaveable { mutableStateOf(false) }
    val sample = remember { Samples.notifications() }
    val input = if (!useMine) sample else if (access) collected.take(MAX_MINE) else emptyList()

    fun sortNow() {
        if (useMine && access) onReloadCollected()
        run.start(input, batchSize)
    }

    LaunchedEffect(autorunToken) {
        if (autorunToken > 0) {
            useMine = autorunMine && access
            run.start(if (useMine) collected.take(MAX_MINE) else Samples.notifications(), batchSize)
        }
    }

    val list = rememberLazyListState()
    Column(
        Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Horizontal)),
    ) {
        LazyColumn(
            state = list,
            modifier = Modifier.weight(1f).fillMaxWidth().statusBarsPadding(), // keep scrolled rows out of the status bar
            contentPadding = PaddingValues(bottom = 24.dp),
        ) {
            item(key = "masthead") { Masthead(engineState, Modifier) }
            item(key = "privacy") { PrivacyLine(engineState) }
            item(key = "source") {
                SourcePicker(
                    useMine = useMine, access = access, collected = collected.size, locked = run.isRunning,
                    onPick = { mine -> useMine = mine; if (run.phase != RunPhase.IDLE && !run.isRunning) run.reset() },
                    onForget = onForgetCollected,
                )
            }

            val showDigest = run.phase != RunPhase.IDLE
            if (!showDigest) {
                if (useMine && (!access || collected.isEmpty())) return@LazyColumn
                item(key = "inbox-head") { InboxHeading(input.size, if (useMine) "Collected on this phone" else "A sample morning") }
                items(input, key = { "in-" + it.key }) { RawRow(it, Modifier.animateItem()) }
                return@LazyColumn
            }

            item(key = "tally") { Tally(run) }
            if (run.isRunning) item(key = "ticker") { Ticker(run, Modifier.animateItem()) }
            if (run.phase == RunPhase.ERROR) item(key = "error") { ErrorBlock(run.error, engine.isFake) { run.resume() } }

            val all = run.items + run.liveItems
            for (tier in Tier.entries) {
                val inTier = all.filter { it.tier == tier }
                if (inTier.isEmpty()) continue
                item(key = "h-$tier") { SectionHeading(tier, inTier.sumOf { it.sources.size }, Modifier.animateItem()) }
                items(inTier, key = { it.key }) { DigestRow(it, Modifier.animateItem()) }
            }

            val pending = run.batches.withIndex()
                .filter { (i, _) -> run.batchState.getOrNull(i) != BatchState.DONE && run.batchState.getOrNull(i) != BatchState.FAILED }
                .flatMap { it.value }
                .let { rest -> val live = run.liveItems.flatMap { it.sources }.toSet(); rest.filter { it !in live } }
            if (pending.isNotEmpty()) {
                item(key = "rest-head") { RestHeading(pending.size, Modifier.animateItem()) }
                items(pending.take(4), key = { "rest-" + it.key }) { RawRow(it, Modifier.animateItem(), dim = true) }
                if (pending.size > 4) item(key = "rest-more") {
                    Text("and ${pending.size - 4} more", Modifier.padding(horizontal = Gutter, vertical = 8.dp),
                        style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            if (run.stats.isNotEmpty()) item(key = "stats") { RunStats(run, engineState) }
        }
        Dock(run, input.size, batchSize, enabled = input.isNotEmpty(), onSort = ::sortNow)
    }
}

// ---------------------------------------------------------------------------------------------

@Composable
private fun Masthead(state: EngineState, modifier: Modifier = Modifier) {
    Column(modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                SimpleDateFormat("EEEE d MMMM", Locale.UK).format(Date()),
                style = MaterialTheme.typography.labelLarge.merge(Tnum),
                color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f),
            )
            EngineStatusChip(
                state,
                modifier = Modifier.border(1.dp, MaterialTheme.colorScheme.outlineVariant, CircleShape),
                containerColor = Color.Transparent,
                busyColor = LocalInks.current.now,
                idleColor = LocalInks.current.later,
            )
        }
        Text("Digest", style = MaterialTheme.typography.displaySmall, modifier = Modifier.padding(top = 10.dp).semantics { heading() })
        HorizontalDivider(Modifier.padding(top = 10.dp), thickness = 2.dp, color = MaterialTheme.colorScheme.onBackground)
    }
}

/** "gemma-4-26B_q4_0-it" -> "Gemma 4 26B" */
fun prettyModel(id: String?): String {
    val m = id?.let { Regex("gemma-?(\\d+)-([A-Za-z0-9]+)").find(it) } ?: return "Gemma 4 26B"
    return "Gemma ${m.groupValues[1]} ${m.groupValues[2]}"
}

@Composable
private fun PrivacyLine(state: EngineState) {
    Row(
        Modifier.fillMaxWidth().padding(horizontal = Gutter, vertical = 14.dp),
        verticalAlignment = Alignment.Top,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(painterResource(R.drawable.ic_lock), null, Modifier.size(20.dp).padding(top = 1.dp), tint = MaterialTheme.colorScheme.onSurface)
        Text(
            buildAnnotatedString {
                withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append("Nothing leaves this phone. ") }
                append("${prettyModel(state.modelId)} reads your notifications here, offline, and sorts them by what needs you.")
            },
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurface,
        )
    }
}

@Composable
private fun SourcePicker(
    useMine: Boolean, access: Boolean, collected: Int, locked: Boolean,
    onPick: (Boolean) -> Unit, onForget: () -> Unit,
) {
    val context = LocalContext.current
    Column(Modifier.fillMaxWidth().padding(horizontal = Gutter).padding(bottom = 8.dp)) {
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            val colors = SegmentedButtonDefaults.colors(
                activeContainerColor = MaterialTheme.colorScheme.primaryContainer,
                activeContentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                inactiveContainerColor = Color.Transparent,
                activeBorderColor = MaterialTheme.colorScheme.outline,
                inactiveBorderColor = MaterialTheme.colorScheme.outline,
            )
            SegmentedButton(!useMine, { onPick(false) }, SegmentedButtonDefaults.itemShape(0, 2), enabled = !locked, colors = colors, icon = {}) {
                Text("Sample morning")
            }
            SegmentedButton(useMine, { onPick(true) }, SegmentedButtonDefaults.itemShape(1, 2), enabled = !locked, colors = colors, icon = {}) {
                Text("My notifications")
            }
        }
        if (useMine) {
            Column(Modifier.padding(top = 14.dp).animateContentSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                when {
                    !access -> {
                        Text(
                            "To sort your own notifications, allow Digest to read them. It copies title, text, app and time " +
                                "into its private storage on this phone. It never replies, dismisses or sends anything.",
                            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        Button(
                            onClick = {
                                runCatching { context.startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)) }
                            },
                            modifier = Modifier.heightIn(min = 48.dp),
                        ) { Text("Allow notification access") }
                    }
                    collected == 0 -> Text(
                        "Access granted. Nothing collected yet: notifications that arrive from now on gather here.",
                        style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    else -> Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            "$collected collected in the last 24 hours" + if (collected > MAX_MINE) ", sorting the newest $MAX_MINE" else "",
                            style = MaterialTheme.typography.bodyMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = onForget, enabled = !locked) { Text("Forget them") }
                    }
                }
            }
        }
    }
}

@Composable
private fun InboxHeading(count: Int, label: String) {
    Row(
        Modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 18.dp, bottom = 4.dp),
        verticalAlignment = Alignment.Bottom,
    ) {
        Text("$count unsorted", style = MaterialTheme.typography.titleLarge.merge(Tnum), modifier = Modifier.weight(1f).semantics { heading() })
        Text(label, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

fun ago(t: Long, now: Long = System.currentTimeMillis()): String {
    val m = ((now - t) / 60_000).coerceAtLeast(0)
    return when {
        m < 1 -> "just now"
        m < 60 -> "$m min ago"
        m < 24 * 60 -> "${m / 60} h ago"
        else -> SimpleDateFormat("d MMM", Locale.UK).format(Date(t))
    }
}

/** A notification as it arrived: app, time, title and text, before the model has read it. */
@Composable
private fun RawRow(n: Notif, modifier: Modifier = Modifier, dim: Boolean = false) {
    val fg = MaterialTheme.colorScheme.onSurface.copy(alpha = if (dim) 0.62f else 1f)
    Column(modifier.fillMaxWidth().padding(horizontal = Gutter)) {
        Row(Modifier.padding(top = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(n.app, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f), maxLines = 1)
            Text(ago(n.time), style = MaterialTheme.typography.labelSmall.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Text(
            buildAnnotatedString {
                if (n.title.isNotBlank()) withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append(n.title) }
                if (n.title.isNotBlank() && n.text.isNotBlank()) append("  ")
                append(n.text)
            },
            style = MaterialTheme.typography.bodyMedium, color = fg, maxLines = 2, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(top = 2.dp, bottom = 10.dp),
        )
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
    }
}

/** "5 need you now, 7 for today, 9 can wait." with the counts in their tier inks. */
@Composable
private fun Tally(run: DigestRun) {
    val inks = LocalInks.current
    val all = run.items + run.liveItems
    val now = all.filter { it.tier == Tier.NOW }.sumOf { it.sources.size }
    val today = all.filter { it.tier == Tier.TODAY }.sumOf { it.sources.size }
    val later = all.filter { it.tier == Tier.LATER }.sumOf { it.sources.size }
    val left = run.notifs.size - now - today - later
    Text(
        buildAnnotatedString {
            if (now + today + later == 0) {
                append("Reading ${run.notifs.size} notifications")
                return@buildAnnotatedString
            }
            fun n(v: Int, c: Color) = withStyle(SpanStyle(color = c, fontWeight = FontWeight.SemiBold)) { append(v.toString()) }
            n(now, inks.now); append(if (now == 1) " needs you now, " else " need you now, ")
            n(today, inks.today); append(" for today, ")
            n(later, inks.later); append(" can wait")
            if (left > 0 && run.phase != RunPhase.DONE) append(". $left still to read") else append(".")
        },
        style = MaterialTheme.typography.headlineSmall.merge(Tnum),
        modifier = Modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 16.dp, bottom = 6.dp).animateContentSize(),
    )
}

/** The line the model is writing right now, in italic, with the kit's cursor. */
@Composable
private fun Ticker(run: DigestRun, modifier: Modifier = Modifier) {
    Column(
        modifier.fillMaxWidth().padding(horizontal = Gutter, vertical = 8.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .padding(horizontal = 16.dp, vertical = 14.dp)
            .animateContentSize(),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            "Batch ${run.current + 1} of ${run.batches.size} · ${phaseLabel(run)}",
            style = MaterialTheme.typography.labelMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        val placeholder = when (run.phase) {
            RunPhase.QUEUED -> "Another app is using the model. Your batch is next in line."
            RunPhase.LOADING -> "Loading the model into memory."
            RunPhase.READING -> "Reading ${run.batches.getOrNull(run.current)?.size ?: 0} notifications."
            else -> ""
        }
        if (run.tickerLine.isEmpty() && run.phase != RunPhase.WRITING) {
            Text(placeholder, style = TickerStyle, color = MaterialTheme.colorScheme.onSurfaceVariant)
        } else {
            StreamingText(run.tickerLine, streaming = run.tickerReply.isEmpty(), style = TickerStyle,
                color = MaterialTheme.colorScheme.onSurface, cursorColor = LocalInks.current.now)
            if (run.tickerReply.isNotEmpty()) {
                StreamingText("Reply: " + run.tickerReply, streaming = true, style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, cursorColor = LocalInks.current.now)
            }
        }
    }
}

fun phaseLabel(run: DigestRun): String = when (run.phase) {
    RunPhase.IDLE -> ""
    RunPhase.QUEUED -> if (run.queuePosition > 0) "Waiting · ${run.queuePosition} ahead in the queue" else "Starting"
    RunPhase.LOADING -> "Loading model"
    RunPhase.READING -> "Reading the prompt"
    RunPhase.WRITING -> if (run.liveTps > 0) "Writing · %.1f tok/s".format(run.liveTps) else "Writing"
    RunPhase.DONE -> "Done"
    RunPhase.STOPPED -> "Stopped"
    RunPhase.ERROR -> "Stopped by an error"
}

@Composable
private fun SectionHeading(tier: Tier, count: Int, modifier: Modifier = Modifier) {
    val ink = LocalInks.current.of(tier)
    Column(modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 26.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(10.dp).background(ink, if (tier == Tier.NOW) CircleShape else RoundedCornerShape(2.dp)))
            Spacer(Modifier.width(10.dp))
            Text(tier.heading, style = MaterialTheme.typography.titleLarge, color = ink, modifier = Modifier.weight(1f).semantics { heading() })
            Text("$count", style = MaterialTheme.typography.labelLarge.merge(Tnum), color = ink)
        }
        HorizontalDivider(Modifier.padding(top = 8.dp), color = ink.copy(alpha = 0.5f))
    }
}

@Composable
private fun DigestRow(item: DigestItem, modifier: Modifier = Modifier) {
    var open by rememberSaveable(item.key) { mutableStateOf(false) }
    val turn by animateFloatAsState(if (open) 180f else 0f, tween(220), label = "chevron")
    Column(modifier.fillMaxWidth().padding(horizontal = Gutter)) {
        Column(
            Modifier.fillMaxWidth().clickable { open = !open }.padding(vertical = 14.dp).animateContentSize(),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Text(item.line, style = LineStyle, color = MaterialTheme.colorScheme.onSurface)
            Row(verticalAlignment = Alignment.CenterVertically) {
                val apps = item.sources.map { it.app }.distinct().joinToString(", ")
                val count = item.sources.size
                val meta = buildString {
                    append(apps)
                    if (count > 1) append(" · $count notifications")
                    append(" · ").append(ago(item.sources.maxOf { it.time }))
                    if (item.unsorted) append(" · left as it came")
                }
                Text(meta, style = MaterialTheme.typography.labelMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.weight(1f), maxLines = 2, overflow = TextOverflow.Ellipsis)
                Icon(painterResource(R.drawable.ic_chevron), if (open) "Hide originals" else "Show originals",
                    Modifier.size(20.dp).rotate(turn), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (open) {
                Column(
                    Modifier.fillMaxWidth().padding(top = 4.dp)
                        .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(10.dp))
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    item.sources.forEach { n ->
                        Text(
                            buildAnnotatedString {
                                withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append(n.title.ifBlank { n.app }) }
                                append("  "); append(n.text)
                            },
                            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }
        if (item.reply.isNotEmpty()) ReplySlip(item.reply, Modifier.padding(bottom = 14.dp))
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
    }
}

/** A suggested reply. Copy only: the app never sends anything. */
@Composable
private fun ReplySlip(reply: String, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    var copied by remember(reply) { mutableStateOf(false) }
    LaunchedEffect(copied) { if (copied) { delay(2200); copied = false } }
    Row(
        modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh)
            .padding(start = 14.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text("“$reply”", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurface,
            modifier = Modifier.weight(1f).padding(vertical = 8.dp))
        TextButton(
            onClick = {
                val cm = context.getSystemService(ClipboardManager::class.java)
                val clip = ClipData.newPlainText("Suggested reply", reply)
                clip.description.extras = PersistableBundle().apply { putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, false) }
                cm?.setPrimaryClip(clip)
                copied = true
            },
            modifier = Modifier.heightIn(min = 48.dp),
            colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.onSurface),
        ) {
            Icon(painterResource(if (copied) R.drawable.ic_check else R.drawable.ic_copy), null, Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text(if (copied) "Copied" else "Copy")
        }
    }
}

@Composable
private fun RestHeading(count: Int, modifier: Modifier = Modifier) {
    Text(
        "Still to read · $count",
        style = MaterialTheme.typography.titleMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 26.dp, bottom = 2.dp),
    )
}

@Composable
private fun ErrorBlock(message: String?, fake: Boolean, onRetry: () -> Unit) {
    val m = message.orEmpty()
    val unreachable = !fake && (m.contains("not installed", true) || m.contains("bind", true) || m.contains("unavailable", true))
    Column(
        Modifier.fillMaxWidth().padding(horizontal = Gutter, vertical = 10.dp)
            .border(1.dp, MaterialTheme.colorScheme.error, RoundedCornerShape(14.dp)).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Text(
            if (unreachable) "The engine service is not reachable on this phone." else "The model stopped before finishing.",
            style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.error,
        )
        Text(
            (if (unreachable) "Install the engine service app, then try again. To see a canned run without it, start Digest with --ez fake true.\n" else "") + m,
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        OutlinedButton(onClick = onRetry, modifier = Modifier.heightIn(min = 48.dp)) { Text("Try again") }
    }
}

@Composable
private fun RunStats(run: DigestRun, state: EngineState) {
    val s = run.stats
    val gen = s.sumOf { it.generatedTokens }
    val prompt = s.sumOf { it.promptTokens }
    val decode = s.filter { it.decodeTps > 0 }.map { it.decodeTps }.average().takeIf { !it.isNaN() } ?: 0.0
    val promptTps = s.filter { it.promptTps > 0 }.map { it.promptTps }.average().takeIf { !it.isNaN() } ?: 0.0
    val wall = ((if (run.finishedAt > 0) run.finishedAt else System.currentTimeMillis()) - run.startedAt) / 1000
    Column(
        Modifier.fillMaxWidth().padding(start = Gutter, end = Gutter, top = 30.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
        Text(
            "On this phone: ${prettyModel(s.lastOrNull()?.model ?: state.modelId)}${if (state.fake) " (fake engine)" else ""}",
            style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurface, modifier = Modifier.padding(top = 10.dp),
        )
        val tail = if (state.heat.ordinal > 0) " · phone ${heatLabel(state.heat)}" else ""
        Text(
            "${s.size} of ${run.batches.size} batches · $prompt tokens read at %.1f tok/s · $gen written at %.1f tok/s · %d min %02d s$tail"
                .format(promptTps, decode, wall / 60, wall % 60),
            style = MaterialTheme.typography.labelMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        s.lastOrNull()?.let {
            Text("Last batch: " + statsLabel(it), style = MaterialTheme.typography.labelSmall.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

// ---------------------------------------------------------------------------------------------

/** rough wall time on the phone: prompt at 15 tok/s, ~25 output tokens per notification at 7 tok/s */
private fun estimateSeconds(n: Int, batchSize: Int): Int {
    val b = batches(List(n) { Notif("e$it", "App $it", "T$it", "x".repeat(70), 0L) }, batchSize)
    return b.sumOf { batch -> (170 + 30 * batch.size) / 15 + (25 * batch.size) / 7 }
}

private fun minutes(sec: Int) = if (sec < 90) "$sec s" else "${(sec + 30) / 60} min"

@Composable
private fun Dock(run: DigestRun, inputCount: Int, batchSize: Int, enabled: Boolean, onSort: () -> Unit) {
    Surface(color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxWidth().navigationBarsPadding()) {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            Column(Modifier.padding(horizontal = Gutter, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                when {
                    run.isRunning -> {
                        BatchBar(run)
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                "${run.sortedCount} of ${run.notifs.size} sorted · ${phaseLabel(run)}",
                                style = MaterialTheme.typography.labelLarge.merge(Tnum), modifier = Modifier.weight(1f), maxLines = 2,
                            )
                            OutlinedButton(onClick = run::stop, modifier = Modifier.heightIn(min = 48.dp)) {
                                Icon(painterResource(R.drawable.ic_stop), null, Modifier.size(16.dp)); Spacer(Modifier.width(6.dp)); Text("Stop")
                            }
                        }
                    }
                    run.phase == RunPhase.STOPPED || run.phase == RunPhase.ERROR -> {
                        BatchBar(run)
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("${run.sortedCount} of ${run.notifs.size} sorted", style = MaterialTheme.typography.labelLarge.merge(Tnum), modifier = Modifier.weight(1f))
                            TextButton(onClick = onSort, modifier = Modifier.heightIn(min = 48.dp)) { Text("Start over") }
                            Button(onClick = run::resume, modifier = Modifier.heightIn(min = 48.dp)) { Text("Continue") }
                        }
                    }
                    run.phase == RunPhase.DONE -> {
                        val sec = ((run.finishedAt - run.startedAt) / 1000).toInt()
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(
                                "Sorted ${run.notifs.size} in ${sec / 60} min %02d s, offline".format(sec % 60),
                                style = MaterialTheme.typography.labelLarge.merge(Tnum), modifier = Modifier.weight(1f),
                            )
                            OutlinedButton(onClick = onSort, enabled = enabled, modifier = Modifier.heightIn(min = 48.dp)) { Text("Sort again") }
                        }
                    }
                    else -> {
                        val nb = batches(List(inputCount) { Notif("e$it", "a$it", "t$it", "", 0L) }, batchSize).size
                        Button(
                            onClick = onSort, enabled = enabled,
                            modifier = Modifier.fillMaxWidth().height(52.dp),
                            shape = RoundedCornerShape(14.dp),
                        ) { Text(if (inputCount > 0) "Sort $inputCount notifications" else "Nothing to sort yet", style = MaterialTheme.typography.titleMedium) }
                        if (inputCount > 0) Text(
                            "$nb batches of up to $batchSize · about ${minutes(estimateSeconds(inputCount, batchSize))} on this phone · results appear line by line",
                            style = MaterialTheme.typography.labelMedium.merge(Tnum), color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }
    }
}

/** One segment per batch: full when done, filling while it runs (prompt reading, then writing). */
@Composable
private fun BatchBar(run: DigestRun) {
    val inks = LocalInks.current
    val tick by produceState(0L, run.isRunning) {
        while (run.isRunning) { value = System.nanoTime(); delay(200) }
    }
    Row(Modifier.fillMaxWidth().height(6.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        run.batches.forEachIndexed { i, batch ->
            val st = run.batchState.getOrNull(i)
            val target = when {
                st == BatchState.DONE || st == BatchState.FAILED -> 1f
                i == run.current && run.isRunning -> {
                    when (run.phase) {
                        RunPhase.QUEUED, RunPhase.LOADING -> 0.03f
                        RunPhase.READING -> {
                            val est = promptTokenEstimate(batch, System.currentTimeMillis()) / 15.0
                            val el = (tick - run.readingSince).coerceAtLeast(0) / 1e9
                            0.04f + 0.36f * (el / est).toFloat().coerceIn(0f, 1f)
                        }
                        RunPhase.WRITING -> 0.4f + 0.6f * (run.pieces / (24f * batch.size)).coerceIn(0f, 0.97f)
                        else -> 0f
                    }
                }
                else -> 0f
            }
            val f by animateFloatAsState(target, tween(400), label = "seg$i")
            val color = if (st == BatchState.FAILED) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onBackground
            Box(
                Modifier.weight(batch.size.toFloat()).fillMaxHeight().clip(CircleShape)
                    .background(MaterialTheme.colorScheme.outlineVariant),
            ) {
                Box(Modifier.fillMaxHeight().fillMaxWidth(f).background(if (i == run.current && run.isRunning) inks.now else color))
            }
        }
    }
}
