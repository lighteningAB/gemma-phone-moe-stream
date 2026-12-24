package dev.moeflash.engine;

import dev.moeflash.engine.ChatMessage;

/** One generation request. Set exactly one of rawPrompt and messages. */
parcelable Request {
    /** Sent to the model as is (special tokens are parsed); the caller writes the turn markers. */
    @nullable String rawPrompt;
    /** Formatted with the model's own chat template. */
    @nullable ChatMessage[] messages;
    int maxTokens = 256;
    /** 0 or less = greedy */
    float temperature = 0.7f;
    /** negative = random */
    int seed = -1;
    @nullable String[] stop;
    /** GBNF grammar; wins over jsonSchema */
    @nullable String grammar;
    /** JSON schema, converted to a grammar */
    @nullable String jsonSchema;
    /** Keep the context memory of the previous job where the token prefix matches (multi-turn chat). Also when the
     *  prompt is the previous one with one run of 64+ tokens cut out after a shared start (old messages dropped after
     *  the opener): the tokens after the cut stay in place (their positions keep a gap) and only new tokens are read.
     *  Those kept tokens were computed while the cut text was still there, so they still carry some of it. */
    boolean cachePrompt = false;
    /** ModelInfo.name of the model to run this job on; null = the service's default model. If another
     *  model is loaded, the service unloads it and loads this one first (one model in memory at a time). */
    @nullable String model;
    /** Let the model reason before it answers and deliver that text through onThought. Thought tokens
     *  count towards maxTokens. Ignored when grammar or jsonSchema is set. Default: no thinking; onToken
     *  carries only the answer in both cases. */
    boolean thinking = false;
}
