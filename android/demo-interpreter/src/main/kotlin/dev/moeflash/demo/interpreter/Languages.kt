package dev.moeflash.demo.interpreter

import java.util.Locale

/**
 * One language the interpreter offers. [promptName] is what the model reads; [native] is what a
 * speaker of it recognises at a glance; [hint] and [placeholder] are shown to that speaker in their
 * own language in face-to-face mode.
 */
data class Lang(
    val code: String,
    val english: String,
    val native: String,
    val tag: String,
    val promptName: String,
    val hint: String,
    val placeholder: String,
    /** what fake mode answers when there is no canned translation for a message */
    val fakeFallback: String,
) {
    val locale: Locale get() = Locale.forLanguageTag(tag)
    val badge: String get() = code.uppercase(Locale.ROOT)
}

object Langs {
    val EN = Lang("en", "English", "English", "en-US", "English",
        "Tap the mic and speak, or type.", "Type in English", "(Demo) The translation appears here.")
    val ES = Lang("es", "Spanish", "Español", "es-ES", "Spanish",
        "Toca el micrófono y habla, o escribe.", "Escribe en español", "(Demo) Aquí aparece la traducción.")
    val FR = Lang("fr", "French", "Français", "fr-FR", "French",
        "Touchez le micro et parlez, ou écrivez.", "Écrivez en français", "(Démo) La traduction s'affiche ici.")
    val DE = Lang("de", "German", "Deutsch", "de-DE", "German",
        "Mikrofon antippen und sprechen, oder tippen.", "Auf Deutsch schreiben", "(Demo) Hier erscheint die Übersetzung.")
    val IT = Lang("it", "Italian", "Italiano", "it-IT", "Italian",
        "Tocca il microfono e parla, oppure scrivi.", "Scrivi in italiano", "(Demo) Qui appare la traduzione.")
    val PT = Lang("pt", "Portuguese", "Português", "pt-PT", "Portuguese",
        "Toque no microfone e fale, ou escreva.", "Escreva em português", "(Demo) A tradução aparece aqui.")
    val JA = Lang("ja", "Japanese", "日本語", "ja-JP", "Japanese",
        "マイクをタップして話すか、入力してください。", "日本語で入力", "（デモ）ここに翻訳が表示されます。")
    val ZH = Lang("zh", "Chinese", "中文", "zh-CN", "Mandarin Chinese (simplified characters)",
        "点击麦克风说话，或直接输入。", "用中文输入", "（演示）译文显示在这里。")
    val KO = Lang("ko", "Korean", "한국어", "ko-KR", "Korean",
        "마이크를 누르고 말하거나 입력하세요.", "한국어로 입력", "(데모) 여기에 번역이 표시됩니다.")
    val AR = Lang("ar", "Arabic", "العربية", "ar", "Arabic (Modern Standard)",
        "اضغط على الميكروفون وتحدث، أو اكتب.", "اكتب بالعربية", "(تجريبي) تظهر الترجمة هنا.")
    val HI = Lang("hi", "Hindi", "हिन्दी", "hi-IN", "Hindi (Devanagari script)",
        "माइक दबाकर बोलें, या लिखें।", "हिन्दी में लिखें", "(डेमो) अनुवाद यहाँ दिखाई देता है।")
    val TH = Lang("th", "Thai", "ไทย", "th-TH", "Thai",
        "แตะไมค์แล้วพูด หรือพิมพ์", "พิมพ์เป็นภาษาไทย", "(ตัวอย่าง) คำแปลจะแสดงที่นี่")

    val all = listOf(EN, ES, FR, DE, IT, PT, JA, ZH, KO, AR, HI, TH)

    fun byCode(code: String?): Lang? = all.firstOrNull { it.code.equals(code?.trim(), ignoreCase = true) }
}

enum class Side { A, B }

enum class Tone(val label: String, val instruction: String) {
    CASUAL("Casual", "casual and friendly"),
    NEUTRAL("Neutral", "natural and neutral"),
    POLITE("Polite", "polite and formal, using formal address and honorifics where the language has them");

    companion object {
        fun parse(s: String?): Tone? = entries.firstOrNull { it.name.equals(s?.trim(), ignoreCase = true) }
    }
}
