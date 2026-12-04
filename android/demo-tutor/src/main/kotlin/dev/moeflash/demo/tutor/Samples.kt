package dev.moeflash.demo.tutor

import org.json.JSONArray
import org.json.JSONObject

/**
 * Built-in problems. Each carries the canned output the fake engine plays back: the scratchpad
 * (thought), the plan, the lesson JSON, plus a wrong answer for step 1 and its feedback so the
 * autorun can show the judge at work.
 */
data class Sample(
    val subject: String,
    val title: String,
    val problem: String,
    val thought: String,
    val plan: String,
    val topic: String,
    val steps: List<Step>,
    val answer: String,
    /** a plausible wrong answer to step 1's check question, used by autorun */
    val wrongAnswer: String,
    /** fake-mode feedback for [wrongAnswer] */
    val wrongFeedback: String,
    /** fake-mode "explain differently" for step 1 */
    val altExplain: String,
) {
    fun lessonJson(): String = JSONObject().apply {
        put("topic", topic)
        put("steps", JSONArray().apply {
            steps.forEach { s ->
                put(JSONObject().apply {
                    put("title", s.title); put("hint", s.hint); put("working", s.working)
                    put("check", s.check); put("expected", s.expected)
                })
            }
        })
        put("answer", answer)
    }.toString()
}

val SAMPLES = listOf(
    Sample(
        subject = "Word problem", title = "Café order",
        problem = "A café sells coffee for £2.50 and muffins for £1.50. Sam buys two more coffees than muffins and pays £17 in total. How many muffins did Sam buy?",
        thought = "Let m be the number of muffins, so coffees are m + 2. Cost: 2.5(m + 2) + 1.5m = 17. Expand: 2.5m + 5 + 1.5m = 17, so 4m + 5 = 17, 4m = 12, m = 3. Check: 3 muffins cost 4.50, 5 coffees cost 12.50, total 17. Good. To teach it: name the unknown, write the coffees in terms of m, build the cost equation, solve, check. The usual slip is forgetting to multiply the 2 extra coffees by 2.50.",
        plan = "Answer: 3 muffins (and 5 coffees).\nSteps: 1) Let m = muffins, coffees = m + 2. 2) Cost equation 2.50(m + 2) + 1.50m = 17. 3) Expand and collect: 4m + 5 = 17. 4) Solve m = 3 and check the bill.",
        topic = "Linear equations from a story",
        steps = listOf(
            Step("Name the unknown", "Pick a letter for what you are asked to find, then describe the coffees using it.",
                "Let m = number of muffins. Sam buys two more coffees, so coffees = m + 2.",
                "If Sam bought 4 muffins, how many coffees would that be?", "6"),
            Step("Turn prices into an equation", "Each item costs its price times how many were bought; the costs add up to the total.",
                "Muffins cost 1.50 × m. Coffees cost 2.50 × (m + 2). Together: 2.50(m + 2) + 1.50m = 17",
                "Write the cost of the coffees using m.", "2.50(m + 2)"),
            Step("Expand and collect", "Multiply 2.50 into the bracket, then add the m terms together.",
                "2.50m + 5 + 1.50m = 17  →  4m + 5 = 17",
                "What do 2.50m and 1.50m add up to?", "4m"),
            Step("Solve and check", "Undo the + 5 first, then the × 4. Then check the bill adds up.",
                "4m = 12  →  m = 3\nCheck: 3 × 1.50 + 5 × 2.50 = 4.50 + 12.50 = 17 ✓",
                "How many coffees did Sam buy?", "5"),
        ),
        answer = "3 muffins (and 5 coffees)",
        wrongAnswer = "5",
        wrongFeedback = "Not quite: the coffees are two more than the muffins, so add 2 to the 4 muffins.",
        altExplain = "Picture two queues at the counter. The coffee queue always has exactly two extra people in it. Whatever number stands in the muffin queue, call it m, the coffee queue is that number plus two: m + 2. Naming one queue lets you describe the other without a second letter.",
    ),
    Sample(
        subject = "Algebra", title = "Brackets both sides",
        problem = "Solve for x: 3(x − 4) + 7 = 2x + 9",
        thought = "Expand: 3x − 12 + 7 = 2x + 9, so 3x − 5 = 2x + 9. Subtract 2x: x − 5 = 9. Add 5: x = 14. Check: 3(10) + 7 = 37 and 2(14) + 9 = 37. Good. Watch the sign when expanding 3 × (−4). Steps: expand, tidy the left, gather x, solve and check.",
        plan = "Answer: x = 14\nSteps: 1) Expand 3(x − 4) to 3x − 12. 2) Tidy the left: 3x − 5. 3) Subtract 2x: x − 5 = 9. 4) Add 5: x = 14, then check.",
        topic = "Solving a linear equation",
        steps = listOf(
            Step("Open the bracket", "Multiply the 3 by both terms inside, keeping the minus sign.",
                "3(x − 4) = 3x − 12, so the equation becomes 3x − 12 + 7 = 2x + 9",
                "What is 3 × (−4)?", "-12"),
            Step("Tidy the left side", "Combine the plain numbers on the left.",
                "−12 + 7 = −5, so 3x − 5 = 2x + 9",
                "What is −12 + 7?", "-5"),
            Step("Gather the x terms", "Take 2x away from both sides so x appears only once.",
                "3x − 2x − 5 = 9  →  x − 5 = 9",
                "After subtracting 2x, what is left on the left side?", "x − 5"),
            Step("Solve and check", "Undo the − 5, then put your x back into both sides.",
                "x = 9 + 5 = 14\nCheck: 3(14 − 4) + 7 = 37 and 2 × 14 + 9 = 37 ✓",
                "What value of x makes both sides equal?", "14"),
        ),
        answer = "x = 14",
        wrongAnswer = "12",
        wrongFeedback = "Close: 3 × 4 is 12, but the bracket holds − 4, so the minus sign carries through.",
        altExplain = "Think of 3(x − 4) as three identical bags, each holding x sweets with 4 taken out. Three bags hold 3x sweets, and 4 are missing from each, so 12 are missing in all: 3x − 12.",
    ),
    Sample(
        subject = "Percentages", title = "Sale, then markup",
        problem = "A jacket costs £80. It is reduced by 25% in a sale, then the sale price is increased by 25%. What does it cost now?",
        thought = "The trap: it feels like it should return to 80. 25% of 80 is 20, so 60. 25% of 60 is 15, so 75. Answer £75. Same thing in one line: 80 × 0.75 × 1.25 = 75. The second 25% is taken from a smaller number. Steps: discount, sale price, increase, final price and why it is not 80.",
        plan = "Answer: £75\nSteps: 1) 25% of 80 = 20. 2) Sale price 60. 3) 25% of 60 = 15. 4) 60 + 15 = 75; the rise is on a smaller base.",
        topic = "Successive percentage changes",
        steps = listOf(
            Step("Find the discount", "25% is a quarter.", "25% of £80 = 80 ÷ 4 = £20", "What is 25% of £80?", "20"),
            Step("Sale price", "Take the discount off the original price.", "£80 − £20 = £60", "What is the sale price?", "60"),
            Step("Find the increase", "The new 25% is a quarter of the sale price, not of £80.", "25% of £60 = 60 ÷ 4 = £15", "What is 25% of £60?", "15"),
            Step("Final price", "Add the increase to the sale price, then compare with £80.",
                "£60 + £15 = £75\nIt does not get back to £80: the rise was taken from a smaller amount.\nIn one line: 80 × 0.75 × 1.25 = 75",
                "What does the jacket cost now?", "75"),
        ),
        answer = "£75",
        wrongAnswer = "25",
        wrongFeedback = "Not quite: 25% means a quarter of the price, so divide £80 by 4.",
        altExplain = "Cut the £80 into four equal slices of £20. A 25% discount removes one slice. Later, 25% of the new price is a quarter of £60, a smaller slice, which is why the price never climbs all the way back.",
    ),
    Sample(
        subject = "Physics", title = "Dropped ball",
        problem = "A ball is dropped from a height of 20 m. Ignoring air resistance and taking g = 10 m/s², how long does it take to reach the ground, and how fast is it going just before it lands?",
        thought = "Starts at rest, u = 0. s = ½gt², so 20 = 5t², t² = 4, t = 2 s. Then v = u + gt = 0 + 10 × 2 = 20 m/s. Cross-check: v² = 2gs = 400, v = 20. Good. Steps: list the knowns, choose the equation for t, solve for t, then find v.",
        plan = "Answer: 2 s, landing at 20 m/s\nSteps: 1) Knowns: u = 0, g = 10, s = 20. 2) s = ½gt². 3) t = 2 s. 4) v = gt = 20 m/s.",
        topic = "Free fall with constant acceleration",
        steps = listOf(
            Step("Write down what you know", "Dropped means it starts from rest.",
                "u = 0 m/s, a = g = 10 m/s², s = 20 m. Unknowns: t and v.", "What is the starting speed u?", "0"),
            Step("Pick an equation for time", "You know s, u and a and want t: use the equation without v.",
                "s = ut + ½at². With u = 0: 20 = ½ × 10 × t² = 5t²", "What is ½ × 10?", "5"),
            Step("Solve for t", "Divide by 5, then take the square root.",
                "t² = 20 ÷ 5 = 4  →  t = √4 = 2 s", "How long does the fall take, in seconds?", "2 s"),
            Step("Find the landing speed", "Speed grows by g every second.",
                "v = u + at = 0 + 10 × 2 = 20 m/s\nCheck: v² = 2as = 2 × 10 × 20 = 400, √400 = 20 ✓",
                "How fast is it going just before it lands?", "20 m/s"),
        ),
        answer = "2 s to land, arriving at 20 m/s",
        wrongAnswer = "10",
        wrongFeedback = "Not quite: dropped means let go, not thrown, so the ball starts from rest.",
        altExplain = "Hold a ball still above the floor and open your hand. At the moment you let go it is not moving at all; gravity only starts it. That is why u = 0. The 10 m/s² is how fast its speed then grows, not where it starts.",
    ),
    Sample(
        subject = "Code", title = "Average bug",
        problem = "This Python function should return the average of a list, but mean([1, 2]) gives 1 and mean([]) crashes. Fix it.\n\ndef mean(xs):\n    return sum(xs) // len(xs)",
        thought = "// is floor division: 3 // 2 = 1, but the mean is 1.5, so use /. Empty list: len is 0, ZeroDivisionError. Decide the behaviour: raise a clear ValueError (or return None). Teach it by tracing the example by hand, spotting the operator, handling the empty case, then testing the fix.",
        plan = "Answer: use / instead of //, and handle an empty list before dividing.\nSteps: 1) Trace mean([1, 2]). 2) // versus /. 3) Empty list. 4) Fixed function and a test.",
        topic = "Integer division and edge cases",
        steps = listOf(
            Step("Trace the example by hand", "Work out sum and len for [1, 2], then apply the operator.",
                "sum([1, 2]) = 3, len([1, 2]) = 2, and 3 // 2 = 1", "What does 3 // 2 give in Python?", "1"),
            Step("Spot the wrong operator", "// rounds down to a whole number; another operator keeps the fraction.",
                "/ is true division: 3 / 2 = 1.5. Replace // with /.", "What does 3 / 2 give?", "1.5"),
            Step("Handle the empty list", "What is len([])? What happens when you divide by it?",
                "len([]) = 0, so dividing raises ZeroDivisionError. Check first:\nif not xs:\n    raise ValueError(\"mean of empty list\")",
                "What is len([])?", "0"),
            Step("Put it together", "Guard first, then divide.",
                "def mean(xs):\n    if not xs:\n        raise ValueError(\"mean of empty list\")\n    return sum(xs) / len(xs)\n\nmean([1, 2])  →  1.5",
                "What does the fixed mean([2, 3, 4]) return?", "3.0"),
        ),
        answer = "Use / instead of //, and raise a clear error (or return None) for an empty list.",
        wrongAnswer = "1.5",
        wrongFeedback = "Not quite: // throws the fraction away, so 3 // 2 rounds down to a whole number.",
        altExplain = "Think of // as sharing whole sweets: 3 sweets between 2 people is 1 each, and the spare one is left over. / is sharing cake: you can cut it, so each person gets 1.5. An average needs the cake version.",
    ),
    Sample(
        subject = "Logic", title = "Mislabelled boxes",
        problem = "Three boxes are labelled Apples, Oranges and Mixed. Every label is wrong. You may take one fruit from one box without looking inside. Which box should you pick from to relabel all three correctly?",
        thought = "Key fact: the Mixed label is wrong, so that box is pure, all apples or all oranges. One fruit from it tells which. Say it is an apple: that box is Apples. The box labelled Oranges cannot be oranges (wrong label) and cannot be apples (taken), so it is Mixed. The box labelled Apples holds Oranges. Steps: use the all-wrong fact, why the Mixed box, deduce the first box, deduce the other two.",
        plan = "Answer: pick from the box labelled Mixed.\nSteps: 1) Every label is wrong. 2) The Mixed box is pure. 3) One fruit names it. 4) The other two follow.",
        topic = "Deduction from constraints",
        steps = listOf(
            Step("Use the key fact", "If every label is wrong, what can the box labelled Mixed not contain?",
                "The box labelled Mixed is not mixed, so it holds only apples or only oranges.",
                "Can the box labelled Mixed contain both fruits? (yes or no)", "no"),
            Step("Choose the box", "Which box tells you everything from a single fruit?",
                "A pure box is identified by one fruit. A truly mixed box could show either fruit and tell you little. So pick from the box labelled Mixed.",
                "Which box do you take the fruit from?", "the box labelled Mixed"),
            Step("Name the first box", "Suppose the fruit is an apple.",
                "Then the box labelled Mixed really holds Apples.",
                "If you pull out an apple, what does the box labelled Mixed really contain?", "apples"),
            Step("Finish the other two", "Each remaining label is still wrong, and apples are already placed.",
                "The box labelled Oranges is not oranges and not apples, so it is Mixed. That leaves the box labelled Apples holding Oranges.",
                "In that case, what is in the box labelled Apples?", "oranges"),
        ),
        answer = "Pick from the box labelled Mixed: one fruit identifies it, and the other two follow.",
        wrongAnswer = "yes",
        wrongFeedback = "Not quite: every label is wrong, and this one says Mixed, so the box cannot be mixed.",
        altExplain = "Treat each label as a liar. A liar saying 'I am mixed' must be pure. So that box is the only one where a single fruit tells you its whole contents.",
    ),
    Sample(
        subject = "Probability", title = "Two dice",
        problem = "Two fair six-sided dice are rolled. What is the probability that the total is 8?",
        thought = "36 equally likely ordered outcomes. Pairs summing to 8: (2,6), (3,5), (4,4), (5,3), (6,2), that is 5. P = 5/36, about 0.139. Common slips: counting (3,5) and (5,3) once, or treating the 11 totals as equally likely. Steps: count outcomes, list pairs, order matters, divide.",
        plan = "Answer: 5/36 (about 0.14)\nSteps: 1) 6 × 6 = 36 outcomes. 2) List pairs totalling 8. 3) Order counts: 5 ways. 4) 5/36.",
        topic = "Counting equally likely outcomes",
        steps = listOf(
            Step("Count all outcomes", "Each die has 6 faces and they land independently.",
                "6 × 6 = 36 equally likely ordered outcomes", "How many outcomes are there?", "36"),
            Step("List the ways to make 8", "Start with the first die at 2 and count up.",
                "(2, 6), (3, 5), (4, 4), (5, 3), (6, 2)", "Can the first die show a 1 and still total 8? (yes or no)", "no"),
            Step("Order matters", "Imagine one die is red and the other blue.",
                "Red 3 + blue 5 differs from red 5 + blue 3, so both count. (4, 4) happens once. Total: 5 ways.",
                "How many ways make 8?", "5"),
            Step("Divide", "Probability = favourable ÷ total.", "P(total = 8) = 5/36 ≈ 0.139",
                "What is the probability, as a fraction?", "5/36"),
        ),
        answer = "5/36, about 0.14",
        wrongAnswer = "12",
        wrongFeedback = "Not quite: multiply rather than add, since every face of one die pairs with every face of the other.",
        altExplain = "Draw a 6 by 6 grid: the red die picks the row, the blue die the column. Every square is one outcome, and there are 36 squares, all equally likely.",
    ),
    Sample(
        subject = "Geometry", title = "Ladder on a wall",
        problem = "A 5 m ladder leans against a vertical wall. Its foot is 3 m from the wall. How high up the wall does the top of the ladder reach?",
        thought = "Right triangle: wall vertical, ground horizontal, ladder is the hypotenuse, 5. h² + 3² = 5², h² = 25 − 9 = 16, h = 4 m. A 3-4-5 triple. Steps: draw it, find the hypotenuse, write Pythagoras, solve, sense check.",
        plan = "Answer: 4 m\nSteps: 1) Right angle where wall meets ground. 2) Ladder = hypotenuse = 5. 3) h² + 3² = 5². 4) h = 4 m.",
        topic = "Pythagoras' theorem",
        steps = listOf(
            Step("Draw the triangle", "Wall and ground meet at a right angle.",
                "Wall = height h, ground = 3 m, ladder = 5 m, right angle at the foot of the wall.",
                "Which side is the longest (the hypotenuse)?", "the ladder"),
            Step("Write Pythagoras", "The two shorter sides squared add up to the longest side squared.",
                "h² + 3² = 5²", "What is 5²?", "25"),
            Step("Solve", "Subtract 3² from both sides, then take the square root.",
                "h² = 25 − 9 = 16  →  h = √16 = 4", "What is h²?", "16"),
            Step("Sense check", "The height must be shorter than the ladder.",
                "4 m < 5 m ✓, and 3, 4, 5 is a well-known right-triangle triple.",
                "How high does the ladder reach?", "4 m"),
        ),
        answer = "4 m",
        wrongAnswer = "the wall",
        wrongFeedback = "Not quite: the hypotenuse sits opposite the right angle, which is where the wall meets the ground.",
        altExplain = "Lean a ruler against a book: the ruler, the book's side and the table make a triangle with a square corner at the bottom. The ruler, slanting across, is always the longest side. That slanting side is the hypotenuse.",
    ),
)

/** Fake mode cannot solve a typed problem: it plays this clearly-labelled generic lesson instead. */
val FAKE_GENERIC = Sample(
    subject = "Your problem", title = "Fake mode",
    problem = "",
    thought = "Fake mode: no model is running, so this scratchpad is canned. On the phone with the engine installed, Gemma 4 26B reasons about your exact problem here before it plans the lesson.",
    plan = "Answer: (fake mode has no model to solve your problem)\nSteps: 1) Restate. 2) Set up. 3) Work. 4) Check.",
    topic = "Fake mode: a generic lesson",
    steps = listOf(
        Step("Restate the question", "Say in your own words what is being asked.", "Underline the quantity you must find and list what you are given.", "What exactly are you asked to find?", "the unknown"),
        Step("Set it up", "Turn the words into a relation between the givens and the unknown.", "Write one equation, rule or test that links what you know to what you want.", "Which relation did you pick?", "a relation"),
        Step("Work it through", "Change one thing at a time and write each line.", "Apply the relation and simplify until the unknown stands alone.", "What did you get?", "a result"),
        Step("Check", "Put the result back into the original question.", "If the check fails, find the first line that changed the meaning.", "Does your result satisfy the question? (yes or no)", "yes"),
    ),
    answer = "Fake mode cannot solve a typed problem: run with the engine for a real lesson.",
    wrongAnswer = "", wrongFeedback = "Fake mode: canned marking.", altExplain = "Fake mode: canned explanation. With the engine, the model rewrites this step another way.",
)
