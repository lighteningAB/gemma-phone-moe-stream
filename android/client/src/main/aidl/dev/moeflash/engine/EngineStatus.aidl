package dev.moeflash.engine;

parcelable EngineStatus {
    boolean loaded;
    boolean loading;
    @nullable String modelName;
    @nullable String modelPath;
    /** jobs waiting, not counting the running one */
    int queueLength;
    /** 0 = idle */
    long currentJobId;
    double lastDecodeTps;
    double lastPromptTps;
    /** cumulative decode hit rate of the pool since load; -1 if unknown */
    double poolHitRate = -1.0;
    long rssKb;
    long peakRssKb;
    long memAvailableKb;
    int poolMib;
    int expertsPerToken;
    int threads;
    float batteryTempC;
    /** PowerManager.THERMAL_STATUS_* */
    int thermalStatus;
    @nullable String lastError;
}
