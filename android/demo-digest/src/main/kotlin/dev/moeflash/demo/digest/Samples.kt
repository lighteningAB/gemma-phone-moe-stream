package dev.moeflash.demo.digest

import org.json.JSONArray
import org.json.JSONObject

/**
 * A realistic morning of notifications, all invented (people, shops and banks are fictional).
 * Used when notification access is not granted, in fake mode and for autorun. Each sample carries
 * the digest a good model should produce for it; fake mode answers with that.
 */
object Samples {
    private class S(
        val minutesAgo: Int, val app: String, val title: String, val text: String,
        /** samples with the same group become one digest line */
        val group: String, val tier: Tier, val line: String, val reply: String = "",
    )

    private val all = listOf(
        S(6, "Messages", "Mum", "Can you call me when you're up? It's about Saturday.",
            "mum", Tier.NOW, "Mum wants a call this morning about Saturday.", "Morning! I'll call you in ten minutes."),
        S(41, "Northwind Bank", "Card payment declined", "A payment of £64.20 at RAILWAY TICKETS was declined. Was this you? Check in the app.",
            "declined", Tier.NOW, "A £64.20 rail ticket payment was declined; check it in the bank app."),
        S(12, "Calendar", "Dentist in 1 hour", "10:30 · Elm Street Dental, 14 Elm Street",
            "dentist", Tier.NOW, "Dentist at 10:30 on Elm Street, in about an hour."),
        S(18, "Slate", "Dana Okafor", "Could you send me the Q3 deck before the 2pm? Want to read it on the train.",
            "dana", Tier.NOW, "Dana needs the Q3 deck before the 2pm meeting.", "Sending the Q3 deck over within the hour."),
        S(3, "Messages", "Ben", "running 10 min late, save me a seat?",
            "ben", Tier.NOW, "Ben is ten minutes late and asks you to save a seat.", "No problem, seat saved."),

        S(54, "Chat", "Flat 4B", "Priya: who's taking the bins out tonight",
            "flat", Tier.TODAY, "Flat chat: Priya takes the bins; the boiler engineer comes Thursday 8 to 12 and someone must be in.", "I can be in on Thursday morning for the boiler."),
        S(51, "Chat", "Flat 4B", "Tom: not me, did it last week", "flat", Tier.TODAY, ""),
        S(47, "Chat", "Flat 4B", "Priya: fine I'll do it but someone owes me", "flat", Tier.TODAY, ""),
        S(39, "Chat", "Flat 4B", "Sam: also the boiler guy comes Thurs 8-12, can someone be in?", "flat", Tier.TODAY, ""),
        S(35, "Chat", "Flat 4B", "Tom: I'm in the office all Thursday", "flat", Tier.TODAY, ""),
        S(28, "Mail", "Lena Fischer", "Re: flat viewing Saturday. 11:00 works for us, can you confirm by tonight?",
            "lena", Tier.TODAY, "Lena can do the Saturday viewing at 11 and wants a yes by tonight.", "Confirmed, see you on Saturday at 11."),
        S(64, "Calendar", "Design review moved", "Now 15:00 to 15:45 · Room 3",
            "review", Tier.TODAY, "The design review moved to 15:00 in Room 3."),
        S(22, "Parcelpoint", "Out for delivery", "Arriving 13:00 to 15:00. A signature is needed.",
            "parcel", Tier.TODAY, "A parcel needing a signature arrives between 13:00 and 15:00."),
        S(15, "Weather", "Rain from 16:00", "Heavy showers this afternoon, 8 °C. Take an umbrella.",
            "rain", Tier.TODAY, "Heavy rain from 16:00, take an umbrella."),
        S(33, "News", "Rail strike called for Monday", "Most regional lines will not run on Monday, the union said.",
            "strike", Tier.TODAY, "Rail strike on Monday; most regional lines will not run."),
        S(95, "Northwind Bank", "Direct debit tomorrow", "£45.00 to Riverside Gym will leave your account tomorrow.",
            "dd", Tier.TODAY, "The £45 gym direct debit leaves tomorrow."),

        S(120, "Northwind Bank", "Money in", "You received £2,140.00 from ACME PAYROLL.",
            "salary", Tier.LATER, "Your salary of £2,140 arrived."),
        S(180, "Parcelpoint", "Delivered to a neighbour", "Your parcel was left with No. 12.",
            "neighbour", Tier.LATER, "Yesterday's parcel is with the neighbour at No. 12."),
        S(70, "Slate", "#general", "Mo: Pizza Friday is back this week!",
            "pizza", Tier.LATER, "Pizza Friday is back at work this week."),
        S(140, "Mail", "The Weekly Byte", "10 tools that changed how we work this year",
            "letters", Tier.LATER, "Two newsletters: The Weekly Byte and Field Notes."),
        S(160, "Mail", "Field Notes", "The December issue: winter walks and a reading list",
            "letters", Tier.LATER, ""),
        S(110, "Harbor & Pine", "48-hour sale", "30% off all winter coats, ends Friday.",
            "sale", Tier.LATER, "A 30% coat sale ends Friday."),
        S(200, "Stride", "Almost there", "You're 2,000 steps from yesterday's goal.",
            "steps", Tier.LATER, "You were 2,000 steps short of yesterday's goal."),
        S(85, "Podcasts", "New episode", "The Long Table: Bread, slowly (48 min)",
            "pod", Tier.LATER, "A new episode of The Long Table is out."),
        S(130, "Chat", "Family", "Dad sent a photo", "family", Tier.LATER, "Dad shared a photo in the family chat."),
    )

    /** the sample notifications, timed relative to [now] */
    fun notifications(now: Long = System.currentTimeMillis()): List<Notif> = all.mapIndexed { i, s ->
        Notif("sample-%02d".format(i + 1), s.app, s.title, s.text, now - s.minutesAgo * 60_000L)
    }

    private fun sampleOf(n: Notif): S? = n.key.removePrefix("sample-").toIntOrNull()?.let { all.getOrNull(it - 1) }

    /**
     * What fake mode answers for one batch: the canned digest of its samples in the same JSON shape
     * the real model is asked for. Notifications that are not samples get a plain "later" item.
     */
    fun fakeResponse(batch: List<Notif>): String {
        data class G(val ids: MutableList<Int>, val tier: Tier, var line: String, var reply: String)
        val groups = LinkedHashMap<String, G>()
        batch.forEachIndexed { i, n ->
            val s = sampleOf(n)
            val key = s?.group ?: n.key
            val g = groups.getOrPut(key) {
                G(mutableListOf(), s?.tier ?: Tier.LATER, s?.line ?: "${n.app}: ${n.title}", s?.reply ?: "")
            }
            g.ids += i + 1
            if (g.line.isEmpty() && s != null) g.line = s.line
            if (g.reply.isEmpty() && s != null) g.reply = s.reply
        }
        val items = JSONArray()
        groups.values.sortedBy { it.tier.ordinal }.forEach { g ->
            items.put(JSONObject().put("ids", JSONArray(g.ids)).put("tier", g.tier.wire).put("line", g.line).put("reply", g.reply))
        }
        // spaces after separators, like the real model's output
        return JSONObject().put("items", items).toString().replace("\",\"", "\", \"").replace("\":", "\": ").replace("],\"", "], \"")
    }
}
