package dev.moeflash.demo.share

import dev.moeflash.demokit.GenRequest
import dev.moeflash.demokit.system
import dev.moeflash.demokit.user

enum class Action(val id: String, val label: String, val maxTokens: Int, val temperature: Float) {
    SUMMARISE("summarise", "Summarise", 120, 0.3f),
    REWRITE("rewrite", "Rewrite", 220, 0.4f),
    REPLY("reply", "Reply", 140, 0.6f),
    TRANSLATE("translate", "Translate", 220, 0.2f),
    EXPLAIN("explain", "Explain", 160, 0.4f);

    companion object {
        fun from(id: String?) = entries.firstOrNull { it.id.equals(id, ignoreCase = true) }
    }
}

enum class Tone(val label: String, val instruction: String) {
    CLEARER("Clearer", "clearer and easier to read, in plain words"),
    SHORTER("Shorter", "about half as long, keeping every fact that matters"),
    FRIENDLIER("Friendlier", "warmer and friendlier, still polite"),
    FORMAL("Formal", "formal and polite, suitable for work");

    companion object {
        fun from(id: String?) = entries.firstOrNull { it.name.equals(id, ignoreCase = true) }
    }
}

enum class Lang(val label: String) {
    SPANISH("Spanish"), FRENCH("French"), GERMAN("German"), JAPANESE("Japanese"), CHINESE("Chinese"), ENGLISH("English");

    companion object {
        fun from(id: String?) = entries.firstOrNull { it.name.equals(id, ignoreCase = true) || it.label.equals(id, ignoreCase = true) }
    }
}

/** What the result is called above the text. */
fun resultTitle(a: Action, tone: Tone, lang: Lang) = when (a) {
    Action.SUMMARISE -> "Summary"
    Action.REWRITE -> "Rewritten · ${tone.label.lowercase()}"
    Action.REPLY -> "Reply draft"
    Action.TRANSLATE -> "In ${lang.label}"
    Action.EXPLAIN -> "In plain words"
}

// About 35 tokens. The model is told to output only the text so it can be copied or put back as is.
private const val SYSTEM =
    "You are a writing assistant inside a phone's share menu. Reply with only the requested text: " +
        "no preamble, no notes, no quotation marks around it, no markdown."

/** The instruction line for one action (15-40 tokens). */
fun instruction(a: Action, tone: Tone, lang: Lang): String = when (a) {
    Action.SUMMARISE -> "Summarise the text below in 2 or 3 short sentences. Keep names, numbers, dates and deadlines."
    Action.REWRITE -> "Rewrite the text below to be ${tone.instruction}. Keep its meaning, its language and every fact."
    Action.REPLY -> "Write a short reply to the message below, as the person who received it. 2 to 4 sentences, " +
        "concrete and friendly. Where you would need a detail you do not know, write a placeholder in square brackets, like [time]."
    Action.TRANSLATE -> "Translate the text below into ${lang.label}. Keep names, numbers and line breaks. Output only the translation."
    Action.EXPLAIN -> "Explain the text below in plain words for someone outside the field: what it says, and any term or " +
        "reference they may not know. At most 4 short sentences."
}

/**
 * One request. Prompt = system (~35 tokens) + instruction (~15-40) + the text (at most ~350 after
 * [clip]), so at most about 430 tokens: under 30 s of reading at 15 tok/s.
 */
fun buildRequest(a: Action, tone: Tone, lang: Lang, text: String, isSample: Boolean): GenRequest = GenRequest(
    messages = listOf(system(SYSTEM), user("${instruction(a, tone, lang)}\n\nText:\n\"\"\"\n$text\n\"\"\"")),
    maxTokens = a.maxTokens,
    temperature = a.temperature,
    fakeResponse = if (isSample) Samples.fake(a, tone, lang) else Samples.fakeGeneric(a, tone, lang),
)

/** A short job that stands in for "another app" in fake mode, so the queue is visible on screen. */
fun otherAppRequest() = GenRequest(
    messages = listOf(user("Sort these five notifications by urgency and give each a one-line reason.")),
    maxTokens = 28,
    fakeResponse = "1. Bank alert, a payment needs approval today. 2. Calendar, meeting moved to 15:00. " +
        "3. Delivery arriving tomorrow. 4. Newsletter. 5. Game reward.",
)

// ---------------------------------------------------------------------------------------------
// Long input: keep about 350 tokens' worth of text.

const val TOKEN_BUDGET = 350

private fun isCjk(c: Char) = c.code in 0x3000..0x9FFF || c.code in 0xAC00..0xD7AF || c.code in 0xF900..0xFAFF || c.code in 0xFF00..0xFFEF

/** Rough token count: ~4 characters per token for Latin text, ~1 per CJK character. */
fun estimateTokens(s: String): Int {
    var cjk = 0
    var other = 0
    for (c in s) if (isCjk(c)) cjk++ else other++
    return cjk + (other + 3) / 4
}

data class Clipped(val text: String, val truncated: Boolean, val originalChars: Int, val tokens: Int)

/** Tidies whitespace and cuts at about [TOKEN_BUDGET] tokens, at a sentence or word end where possible. */
fun clip(raw: String): Clipped {
    val norm = raw.replace("\r\n", "\n").replace(Regex("[ \\t]+"), " ").replace(Regex("\n{3,}"), "\n\n").trim()
    if (estimateTokens(norm) <= TOKEN_BUDGET) return Clipped(norm, false, norm.length, estimateTokens(norm))
    var cost = 0.0
    var end = 0
    while (end < norm.length) {
        cost += if (isCjk(norm[end])) 1.0 else 0.25
        if (cost > TOKEN_BUDGET) break
        end++
    }
    val head = norm.substring(0, end)
    val sentence = maxOf(head.lastIndexOf(". "), head.lastIndexOf("。"), head.lastIndexOf("\n"))
    val word = head.lastIndexOf(' ')
    val cut = when {
        sentence > end * 0.75 -> sentence + 1
        word > end * 0.85 -> word
        else -> end
    }
    val text = head.substring(0, cut).trimEnd() + " …"
    return Clipped(text, true, norm.length, estimateTokens(text))
}

/**
 * Display cleanup for what the model writes: drops markdown emphasis and headings, a "Here is ...:"
 * preamble line, and quotation marks wrapped round the whole answer.
 */
fun cleanOutput(s: String, finished: Boolean): String {
    var t = s.replace("**", "").replace("__", "")
        .replace(Regex("(?m)^#{1,6}\\s+"), "")
        .replace(Regex("(?m)^\\s*[*-]\\s+"), "• ")
    t = t.replace(Regex("^\\s*(here'?s|here is|sure[,!.]?)[^\\n]{0,80}:\\s*\\n+", RegexOption.IGNORE_CASE), "")
    t = t.trimStart()
    if (finished) {
        t = t.trimEnd()
        val pairs = listOf('"' to '"', '“' to '”', '「' to '」')
        for ((o, c) in pairs) if (t.length > 2 && t.first() == o && t.last() == c && t.count { it == o } == 1) t = t.substring(1, t.length - 1).trim()
    }
    return t
}

// ---------------------------------------------------------------------------------------------
// Built-in sample and the fake-mode answers for it.

object Samples {
    const val SOURCE = "From Mail · sample"

    val EMAIL = """
        Hi all, quick update on the office move. The movers arrive on Thursday 14 March at 8:00, so please have your desk packed into the labelled crates by Wednesday evening. IT will disconnect monitors and docks on Wednesday from 16:00; laptops go home with you.

        The new floor (level 4, east wing) opens on Monday 18 March. Parking passes for the new garage are at reception from Tuesday, and the old passes stop working on Friday. If you need extra crates or have anything fragile, reply to this email by Tuesday noon.

        Thanks for bearing with us. It should be a much better space, with proper meeting rooms and a kitchen that isn't a corridor.

        Dana, Facilities
    """.trimIndent()

    fun fake(a: Action, tone: Tone, lang: Lang): String = when (a) {
        Action.SUMMARISE ->
            "The office moves to level 4, east wing, which opens on Monday 18 March. Pack your desk into the labelled crates by " +
                "Wednesday evening; IT unplugs monitors from 16:00 that day and you take your laptop home. Pick up a new parking " +
                "pass at reception from Tuesday, and ask for extra crates by Tuesday noon."
        Action.REWRITE -> when (tone) {
            Tone.CLEARER ->
                "Hi all,\n\nWe are moving to the new office. Here is what you need to do:\n\n" +
                    "• By Tuesday noon: reply if you need extra crates or have fragile items.\n" +
                    "• Tuesday: collect your new parking pass at reception.\n" +
                    "• Wednesday from 16:00: IT disconnects monitors and docks. Take your laptop home.\n" +
                    "• Wednesday evening: have your desk packed into the labelled crates.\n" +
                    "• Thursday 14 March, 8:00: the movers arrive.\n" +
                    "• Friday: old parking passes stop working.\n" +
                    "• Monday 18 March: the new floor (level 4, east wing) opens.\n\n" +
                    "Thanks for your patience. The new space has proper meeting rooms and a real kitchen.\n\nDana, Facilities"
            Tone.SHORTER ->
                "Hi all, the office moves on Thursday 14 March. Pack your desk into the labelled crates by Wednesday evening; IT " +
                    "unplugs monitors from 16:00 that day, and laptops go home with you. Level 4, east wing, opens Monday 18 March. " +
                    "New parking passes are at reception from Tuesday (old ones stop Friday). Need crates or have fragile items? " +
                    "Reply by Tuesday noon.\n\nDana, Facilities"
            Tone.FRIENDLIER ->
                "Hi everyone! The big move is nearly here. The movers come on Thursday 14 March at 8:00, so if you could pack " +
                    "your desk into the labelled crates by Wednesday evening, that would be wonderful. IT will unplug monitors and " +
                    "docks from 16:00 on Wednesday, so take your laptop home with you.\n\nOur new home on level 4, east wing, opens " +
                    "on Monday 18 March. Grab your new parking pass from reception any time from Tuesday (the old ones retire on " +
                    "Friday). Need more crates, or have something fragile? Just reply by Tuesday noon.\n\nThank you all for your " +
                    "patience. Real meeting rooms and a kitchen that isn't a corridor are worth it!\n\nDana"
            Tone.FORMAL ->
                "Dear colleagues,\n\nPlease note the arrangements for the office relocation. The removal company will arrive on " +
                    "Thursday 14 March at 08:00; we ask that all desks be packed into the labelled crates by Wednesday evening. IT " +
                    "will disconnect monitors and docking stations from 16:00 on Wednesday. Laptops should be taken home.\n\nThe new " +
                    "premises on level 4, east wing, will open on Monday 18 March. New parking passes may be collected from reception " +
                    "from Tuesday; current passes will expire on Friday. Requests for additional crates or assistance with fragile " +
                    "items should be sent by reply before 12:00 on Tuesday.\n\nThank you for your cooperation.\n\nKind regards,\nDana, Facilities"
        }
        Action.REPLY ->
            "Hi Dana, thanks for the clear plan. Could I get [2] extra crates? I also have a framed print and a desk plant that " +
                "will need careful handling. I'll pick up my parking pass on Tuesday. Looking forward to the new kitchen!"
        Action.TRANSLATE -> when (lang) {
            Lang.SPANISH ->
                "Hola a todos, una actualización rápida sobre la mudanza de la oficina. Los transportistas llegan el jueves 14 de " +
                    "marzo a las 8:00, así que tened vuestro escritorio empaquetado en las cajas etiquetadas antes del miércoles por " +
                    "la tarde. IT desconectará los monitores y las bases el miércoles a partir de las 16:00; los portátiles os los " +
                    "lleváis a casa.\n\nLa nueva planta (nivel 4, ala este) abre el lunes 18 de marzo. Los pases del nuevo aparcamiento " +
                    "estarán en recepción desde el martes, y los antiguos dejan de funcionar el viernes. Si necesitáis más cajas o " +
                    "tenéis algo frágil, responded a este correo antes del martes a mediodía.\n\nGracias por vuestra paciencia. Será un " +
                    "espacio mucho mejor, con salas de reuniones de verdad y una cocina que no es un pasillo.\n\nDana, Instalaciones"
            Lang.FRENCH ->
                "Bonjour à tous, petit point sur le déménagement du bureau. Les déménageurs arrivent le jeudi 14 mars à 8 h ; merci " +
                    "d'avoir rangé votre bureau dans les caisses étiquetées d'ici mercredi soir. L'informatique débranchera écrans et " +
                    "stations d'accueil mercredi à partir de 16 h ; les portables rentrent avec vous.\n\nLe nouvel étage (niveau 4, aile " +
                    "est) ouvre le lundi 18 mars. Les badges du nouveau parking sont à l'accueil dès mardi, et les anciens ne " +
                    "fonctionneront plus vendredi. Besoin de caisses supplémentaires ou d'objets fragiles ? Répondez à ce mail avant " +
                    "mardi midi.\n\nMerci de votre patience. Ce sera un bien meilleur espace, avec de vraies salles de réunion et une " +
                    "cuisine qui n'est pas un couloir.\n\nDana, Services généraux"
            Lang.GERMAN ->
                "Hallo zusammen, kurzes Update zum Büroumzug. Die Umzugsfirma kommt am Donnerstag, 14. März, um 8:00 Uhr. Bitte packt " +
                    "euren Schreibtisch bis Mittwochabend in die beschrifteten Kisten. Die IT trennt Monitore und Docks am Mittwoch ab " +
                    "16:00 Uhr; Laptops nehmt ihr mit nach Hause.\n\nDie neue Etage (Ebene 4, Ostflügel) öffnet am Montag, 18. März. " +
                    "Parkausweise für die neue Garage liegen ab Dienstag am Empfang, die alten gelten ab Freitag nicht mehr. Wer " +
                    "zusätzliche Kisten braucht oder Zerbrechliches hat, antwortet bitte bis Dienstagmittag auf diese Mail.\n\nDanke " +
                    "für eure Geduld. Es wird ein viel besserer Ort, mit echten Besprechungsräumen und einer Küche, die kein Flur " +
                    "ist.\n\nDana, Facility Management"
            Lang.JAPANESE ->
                "皆さん、オフィス移転についての簡単なお知らせです。引越し業者は3月14日（木）8:00に到着しますので、水曜日の夜までに" +
                    "デスクの荷物をラベル付きの箱に詰めておいてください。ITが水曜日16:00からモニターとドックを取り外します。" +
                    "ノートPCは各自お持ち帰りください。\n\n新しいフロア（4階東棟）は3月18日（月）にオープンします。新しい駐車場の" +
                    "パスは火曜日から受付で受け取れます。古いパスは金曜日で使えなくなります。追加の箱が必要な方や壊れ物がある方は、" +
                    "火曜日の正午までにこのメールに返信してください。\n\nご協力ありがとうございます。ちゃんとした会議室と、" +
                    "廊下ではないキッチンのある、ずっと良い空間になるはずです。\n\nファシリティ担当 ダナ"
            Lang.CHINESE ->
                "大家好，简单通报一下办公室搬迁的情况。搬家公司将于3月14日（周四）8:00到达，请在周三晚上之前把办公桌物品装进" +
                    "贴好标签的箱子。IT 将于周三16:00起拆下显示器和扩展坞，笔记本电脑请各自带回家。\n\n新楼层（4层东翼）将于3月18日" +
                    "（周一）启用。新车库的停车证从周二起可在前台领取，旧停车证周五起失效。如需额外的箱子或有易碎物品，请在周二" +
                    "中午前回复此邮件。\n\n感谢大家的耐心。新空间会好很多，有像样的会议室，厨房也不再是一条走廊。\n\n行政部 Dana"
            Lang.ENGLISH ->
                "The text is already in English, so here it is unchanged: the movers arrive on Thursday 14 March at 8:00, desks " +
                    "packed by Wednesday evening, and the new floor opens on Monday 18 March."
        }
        Action.EXPLAIN ->
            "Your team is moving to a new floor of the building. You need to pack your own desk into the crates the movers " +
                "provide, before IT unplugs the screens on Wednesday afternoon. \"Docks\" are the stands that connect a laptop to " +
                "screens and keyboards. The new car-park passes replace the old ones, which stop working on Friday."
    }

    fun fakeGeneric(a: Action, tone: Tone, lang: Lang): String =
        "Fake mode: no model is running, so this is placeholder text for \"${resultTitle(a, tone, lang)}\". In real mode " +
            "Gemma 4 26B reads your text on the phone and writes the answer here, a few words at a time."
}
