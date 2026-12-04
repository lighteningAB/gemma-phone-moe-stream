package dev.moeflash.engine;

parcelable GenStats {
    int promptTokens;
    /** prompt tokens actually evaluated (less than promptTokens when a cached prefix was reused) */
    int promptTokensEvaluated;
    int generatedTokens;
    double promptTps;
    double decodeTps;
    /** time between submit and start */
    long queueWaitMs;
    /** time between start and done */
    long runMs;
    /** "end", "length", "stop" or "cancelled" */
    String stopReason;
    /** share of the routed experts of this job's decode steps that were already in the pool; -1 if unknown */
    double poolHitRate = -1.0;
    /** resident set of the service process after the job, kB */
    long rssKb;
}
