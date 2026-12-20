package dev.moeflash.engine;

parcelable GenStats {
    int promptTokens;
    /** prompt tokens actually evaluated (less than promptTokens when a cached prefix was reused) */
    int promptTokensEvaluated;
    int generatedTokens;
    double promptTps;
    double decodeTps;
    /** time between submit and the moment the worker picked the job up (excludes loadMs) */
    long queueWaitMs;
    /** generation time: onStart to done (excludes loadMs) */
    long runMs;
    /** "end", "length", "stop" or "cancelled" */
    String stopReason;
    /** share of the routed experts of this job's decode steps that were already in the pool; -1 if unknown */
    double poolHitRate = -1.0;
    /** resident set of the service process after the job, kB */
    long rssKb;
    /** generated tokens that were inside a thought channel (included in generatedTokens) */
    int thoughtTokens;
    /** time this job spent unloading/loading a model before it started; 0 if its model was already loaded */
    long loadMs;
    /** ModelInfo.name of the model that ran the job */
    @nullable String model;
    /** cachePrompt: old tokens the service cut out of its chat state in place, because the new prompt is the previous
     *  one with that run removed (old messages dropped); the tokens after the run were kept, not read again. 0 = none */
    int promptTokensCut;
}
