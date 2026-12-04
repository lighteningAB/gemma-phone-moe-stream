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
    /** Keep the context memory of the previous job where the token prefix matches (multi-turn chat). */
    boolean cachePrompt = false;
}
