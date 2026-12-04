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
    /** ModelInfo.name of the loaded (or loading) model */
    @nullable String modelId;
    /** the loaded model runs on the moe-flash engine (false: dense model or nothing loaded) */
    boolean moeFlash;
    /** times the memory guard has stopped a job or unloaded the model since the service started */
    int memoryGuardTrips;
}
