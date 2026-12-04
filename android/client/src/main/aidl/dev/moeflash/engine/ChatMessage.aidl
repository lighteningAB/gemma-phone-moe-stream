package dev.moeflash.engine;

parcelable ChatMessage {
    /** "system", "user" or "assistant" */
    String role;
    String content;
}
