package dev.moeflash.demo.interpreter

import org.json.JSONArray
import org.json.JSONObject

/**
 * Built-in sample scenario: a traveller who speaks English asks a pharmacist in Japan for headache
 * tablets. The same lines drive autorun in real mode (the model translates them) and in fake mode
 * (the canned answers below are streamed instead).
 */
object Samples {
    data class Line(val side: Side, val text: String)

    val conversation = listOf(
        Line(Side.A, "Hi, do you have something for a headache? I'm allergic to ibuprofen."),
        Line(Side.B, "それでしたら、アセトアミノフェンのお薬がございます。1回2錠、1日3回までです。"),
        Line(Side.A, "Can I take it on an empty stomach?"),
        Line(Side.B, "大丈夫ですが、できればお食事の後のほうがよろしいかと思います。"),
    )

    /** the line whose cultural note autorun opens */
    val noteLine get() = conversation[3].text

    val translations = mapOf(
        conversation[0].text to "すみません、頭痛に効く薬はありますか？イブプロフェンにアレルギーがあります。",
        conversation[1].text to "In that case, we have an acetaminophen medicine. Two tablets at a time, up to three times a day.",
        conversation[2].text to "空腹時に飲んでも大丈夫でしょうか？",
        conversation[3].text to "That's fine, but if possible it would be better to take it after a meal.",
    )

    val notes = mapOf(
        conversation[3].text to "\"Yoroshii ka to omoimasu\" is a soft, indirect way of giving advice. The pharmacist is " +
            "really recommending you take it after eating; in Japan this polite hedging usually means \"please do this\".",
        conversation[1].text to "\"Gozaimasu\" is the very polite form shop staff use with customers. The dose is a clear " +
            "instruction: two tablets each time, no more than three times a day.",
        conversation[0].text to "率直なお願いです。最初にアレルギーを伝えているので、薬を選ぶための大事な情報です。",
        conversation[2].text to "丁寧で分かりやすい質問です。特に裏の意味はありません。",
    )

    data class Situation(val label: String, val text: String)

    val situations = listOf(
        Situation("Allergy at a restaurant", "At a restaurant. I have a severe peanut allergy and need to check the food."),
        Situation("Pharmacy", "At a pharmacy. I have a headache and I am allergic to ibuprofen."),
        Situation("Train ticket", "At a train station ticket counter. I want one ticket to Kyoto."),
        Situation("Lost luggage", "At the airport. My suitcase did not arrive on the carousel."),
        Situation("Hotel check-in", "Checking in at a small hotel. I booked one room for two nights."),
    )

    private fun set(vararg p: Triple<String, String, String>): String = JSONObject().put(
        "phrases",
        JSONArray().apply { p.forEach { (a, b, c) -> put(JSONObject().put("phrase", a).put("translation", b).put("pronunciation", c)) } },
    ).toString()

    private val allergy = set(
        Triple("I have a severe peanut allergy.", "ピーナッツの重いアレルギーがあります。", "pee-nuts no omoi arerugii ga arimasu"),
        Triple("Does this dish contain peanuts or peanut oil?", "この料理にピーナッツやピーナッツオイルは入っていますか？", "kono ryouri ni pee-nuts ya pee-nuts oiru wa haitte imasu ka?"),
        Triple("Could you make it without peanuts, please?", "ピーナッツ抜きで作っていただけますか？", "pee-nuts nuki de tsukutte itadakemasu ka?"),
        Triple("If I eat peanuts, I need a hospital.", "ピーナッツを食べると病院に行く必要があります。", "pee-nuts o taberu to byouin ni iku hitsuyou ga arimasu"),
    )
    private val pharmacy = set(
        Triple("I need something for a headache.", "頭痛薬をください。", "zutsuu-yaku o kudasai"),
        Triple("I am allergic to ibuprofen.", "イブプロフェンにアレルギーがあります。", "ibupurofen ni arerugii ga arimasu"),
        Triple("How many tablets should I take?", "何錠飲めばいいですか？", "nan-jou nomeba ii desu ka?"),
        Triple("Can I take it after meals?", "食後に飲んでもいいですか？", "shokugo ni nonde mo ii desu ka?"),
    )
    private val train = set(
        Triple("One ticket to Kyoto, please.", "京都まで一枚お願いします。", "Kyouto made ichi-mai onegai shimasu"),
        Triple("Which platform does it leave from?", "何番線から出ますか？", "nan-ban-sen kara demasu ka?"),
        Triple("Is this a reserved seat?", "これは指定席ですか？", "kore wa shitei-seki desu ka?"),
        Triple("Do I need to change trains?", "乗り換えは必要ですか？", "norikae wa hitsuyou desu ka?"),
    )
    private val luggage = set(
        Triple("My suitcase did not arrive.", "スーツケースが届いていません。", "suutsukeesu ga todoite imasen"),
        Triple("It is a large blue suitcase.", "大きい青いスーツケースです。", "ookii aoi suutsukeesu desu"),
        Triple("Here is my baggage tag.", "これが手荷物引換証です。", "kore ga tenimotsu hikikae-shou desu"),
        Triple("Can you send it to my hotel?", "ホテルに送ってもらえますか？", "hoteru ni okutte moraemasu ka?"),
    )
    private val hotel = set(
        Triple("I have a reservation for two nights.", "二泊の予約をしています。", "ni-haku no yoyaku o shite imasu"),
        Triple("What time is breakfast?", "朝食は何時ですか？", "choushoku wa nan-ji desu ka?"),
        Triple("Can I leave my bags here?", "荷物を預けてもいいですか？", "nimotsu o azukete mo ii desu ka?"),
        Triple("What time is check-out?", "チェックアウトは何時ですか？", "chekku-auto wa nan-ji desu ka?"),
    )

    /** canned phrase book for fake mode (English -> Japanese), picked by a keyword in the situation */
    fun phraseSetFor(situation: String): String {
        val s = situation.lowercase()
        return when {
            "pharm" in s || "headache" in s || "medic" in s -> pharmacy
            "train" in s || "ticket" in s || "station" in s -> train
            "luggage" in s || "suitcase" in s || "bag" in s && "airport" in s -> luggage
            "hotel" in s || "check-in" in s || "room" in s -> hotel
            else -> allergy
        }
    }
}
