package dev.moeflash.engine;

/** A model file the service can load. Request.model takes [name]. */
parcelable ModelInfo {
    /** file name without ".gguf", e.g. "gemma-4-26B_q4_0-it" */
    String name;
    String path;
    /** true: MoE model, loaded with the moe-flash engine (experts streamed from flash through the pool).
     *  false: dense model, loaded whole into memory without the engine. */
    boolean moeFlash;
    long sizeBytes;
    /** the model used when Request.model is null */
    boolean isDefault;
    /** currently in memory */
    boolean loaded;
}
