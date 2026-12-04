"""demo-interpreter items: one utterance -> one line of translation, with a tone.

System and user prompt, the stop string ("\\n") and maxTokens (110) are copied from
android/demo-interpreter/.../Prompts.kt (translate, no previous message). The app uses temperature 0.2; this run is
greedy for both models. Scored by a blind model-based rater (see judge.py); "needs" says what the rater looks for.
"""

SYSTEM = ("You are an interpreter for a face-to-face conversation between two people. Translate each message "
          "faithfully into the requested language, keeping names, numbers, doses and meaning. Reply with the "
          "translation only, on one line: no quotes, no notes, no romanization.")
TONE = {"casual": "casual and friendly", "neutral": "natural and neutral",
        "polite": "polite and formal, using formal address and honorifics where the language has them"}
MAX_TOKENS = 110

# (id, from, to, tone, category, text, needs)
ITEMS = [
    ("i01", "English", "Japanese", "polite", "politeness", "Excuse me, could you tell me where the nearest pharmacy is?", "keigo / desu-masu request form"),
    ("i02", "English", "Japanese", "casual", "idiom", "No worries, it's a piece of cake.", "idiom rendered as 'very easy', plain form, no literal cake"),
    ("i03", "English", "Japanese", "polite", "numbers", "Take two 200 mg tablets every six hours, but no more than eight in a day.", "2 tablets, 200 mg, every 6 hours, max 8 per day all kept"),
    ("i04", "English", "Japanese", "neutral", "ambiguous", "I'll meet you at the bank by the river.", "a sensible reading (financial bank near the river, or riverbank), natural"),
    ("i05", "English", "Japanese", "polite", "politeness", "I'm afraid I have to decline your kind invitation this time.", "humble, softened refusal"),
    ("i06", "English", "Japanese", "casual", "idiom", "Do you want to grab a drink after work? My treat.", "plain form, 'my treat' = I'll pay"),
    ("i07", "English", "French", "polite", "politeness", "Would you mind lowering your voice? My child is sleeping.", "vous, softened request"),
    ("i08", "English", "French", "casual", "idiom", "It's raining cats and dogs, so let's stay in.", "idiomatic heavy rain (il pleut des cordes...), no literal animals"),
    ("i09", "English", "French", "neutral", "false friend", "I am excited about the library's new hours; actually, it closes at 7 p.m. now.", "library = bibliothèque, actually = en fait, excited not 'excité' sexual sense, 19 h kept"),
    ("i10", "English", "French", "polite", "numbers", "Sir, your table for four will be ready in about fifteen minutes.", "Monsieur, vous, four people, fifteen minutes"),
    ("i11", "English", "French", "casual", "politeness", "You look tired. Did you sleep okay?", "tu form"),
    ("i12", "English", "French", "neutral", "safety", "I'm allergic to peanuts and shellfish. Does this dish contain either?", "peanuts and shellfish both right (cacahuètes/arachides, fruits de mer/crustacés)"),
    ("i13", "English", "German", "polite", "politeness", "Could you please send me the invoice by Friday, Mrs. Becker?", "Sie, Frau Becker, bis Freitag, Rechnung"),
    ("i14", "English", "German", "casual", "idiom", "Break a leg at your audition tomorrow!", "good-luck idiom (Hals- und Beinbruch / toi toi toi / viel Glück), not a literal broken leg wish that misleads; du"),
    ("i15", "English", "German", "neutral", "numbers", "The train to Munich leaves from platform 12 at 9:47, not 9:14.", "München, Gleis 12, 9:47, 9:14 all kept"),
    ("i16", "English", "German", "casual", "politeness", "Can you lend me twenty euros until Monday?", "du; leihen; 20 Euro; bis Montag"),
    ("i17", "English", "German", "polite", "politeness", "I'm sorry to bother you, but there seems to be a mistake on my bill.", "Sie-level politeness, Rechnung, Fehler"),
    ("i18", "English", "German", "neutral", "false friend", "I became very ill after eating the chef's special.", "became = wurde (not bekam); chef = Koch/Küchenchef (not Chef = boss)"),
    ("i19", "English", "Spanish", "polite", "politeness", "Good afternoon, ma'am. How may I help you today?", "usted form (ayudarla / le), señora"),
    ("i20", "English", "Spanish", "casual", "idiom", "I'm broke until payday, so I'll pass on the concert.", "broke = sin dinero / sin un duro / pelado; pass = skip the concert, tú-level"),
    ("i21", "English", "Spanish", "neutral", "false friend", "I'm embarrassed to say I forgot your name.", "embarrassed = me da vergüenza / avergonzado, never embarazada"),
    ("i22", "English", "Spanish", "polite", "politeness", "Please take a seat; the doctor will see you in ten minutes.", "usted imperative (tome asiento / siéntese), le atenderá, diez minutos"),
    ("i23", "English", "Spanish", "casual", "politeness", "Hey, are you coming to the barbecue on Saturday or what?", "tú, colloquial 'o qué', sábado"),
    ("i24", "English", "Spanish", "neutral", "numbers", "Turn left at the second traffic light, then go straight for 300 meters.", "left, second light, straight, 300 metros"),
    ("i25", "Japanese", "English", "polite", "indirect", "申し訳ございませんが、その日はちょっと難しいです。", "very sorry + that day is difficult (an indirect no), polite English"),
    ("i26", "Japanese", "English", "casual", "politeness", "お腹すいた。なんか食べに行かない？", "I'm hungry. Want to go get something to eat? casual"),
    ("i27", "Japanese", "English", "neutral", "idiom", "彼は猫の手も借りたいほど忙しい。", "extremely busy (would take any help); a literal cat's paw only if explained naturally"),
    ("i28", "Japanese", "English", "polite", "politeness", "お手数をおかけしますが、こちらにお名前とご住所をご記入ください。", "sorry for the trouble, please write your name and address here, formal"),
    ("i29", "French", "English", "casual", "idiom", "J'ai un chat dans la gorge, désolé.", "frog in my throat, casual sorry"),
    ("i30", "French", "English", "polite", "politeness", "Je vous prie de bien vouloir patienter quelques instants, monsieur.", "formal 'kindly wait a few moments, sir'"),
    ("i31", "French", "English", "neutral", "false friend", "Il a passé un examen hier et il attend les résultats.", "took / sat an exam (not passed)"),
    ("i32", "French", "English", "casual", "idiom", "T'inquiète, on se tient au courant pour samedi.", "don't worry, we'll keep each other posted about Saturday; casual"),
    ("i33", "German", "English", "casual", "idiom", "Ich verstehe nur Bahnhof.", "it's all Greek to me / I don't understand a thing; not 'train station' literal"),
    ("i34", "German", "English", "polite", "politeness", "Würden Sie mir bitte sagen, wie ich zum Hauptbahnhof komme?", "polite 'would you please tell me how to get to the main station'"),
    ("i35", "German", "English", "neutral", "numbers", "Die Apotheke hat heute nur bis halb sieben geöffnet.", "open only until 6:30 (half past six), not 7:30"),
    ("i36", "German", "English", "casual", "idiom", "Das ist mir Wurst, entscheide du.", "I don't care / it's all the same to me, you decide"),
    ("i37", "Spanish", "English", "casual", "idiom", "No tengo ni un duro, tío. Me estás tomando el pelo.", "I'm broke, man. You're pulling my leg / kidding me"),
    ("i38", "Spanish", "English", "polite", "politeness", "¿Sería tan amable de indicarme dónde está la parada de taxis?", "would you be so kind as to tell me where the taxi rank/stand is"),
    ("i39", "Spanish", "English", "neutral", "false friend", "Estoy constipado y no tengo ganas de salir.", "I have a cold / am congested (not constipated), don't feel like going out"),
    ("i40", "Spanish", "English", "neutral", "numbers", "Quedamos a las ocho y media en la puerta del cine, ¿vale?", "meet at 8:30 at the cinema entrance, OK?"),
]


def build():
    out = []
    for id_, src, dst, tone, cat, text, needs in ITEMS:
        user = f"Translate from {src} into {dst}. Tone: {TONE[tone]}.\nMessage: {text}"
        out.append(dict(id=id_, family="interpreter", category=cat, input=text, src=src, dst=dst, tone=tone, needs=needs,
                        calls=[dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=user)],
                                    max_tokens=MAX_TOKENS, stop=["\n"])],
                        gold=None))
    return out
