package dev.moeflash.engine;

import dev.moeflash.engine.EngineStatus;
import dev.moeflash.engine.IResultCallback;
import dev.moeflash.engine.ModelInfo;
import dev.moeflash.engine.Request;

interface IEngineService {
    /** Queues a job and returns its id. Jobs run one at a time in submit order. The model is loaded
     *  on demand. If the process that owns cb dies, its jobs are cancelled. */
    long submit(in Request req, IResultCallback cb);
    /** Cancels a queued or running job of the calling app; the job ends with onDone(stopReason "cancelled"). */
    void cancel(long jobId);
    EngineStatus status();
    /** Model files the service found (its own files/models directories and /data/local/tmp/gemma/models). */
    ModelInfo[] listModels();
}
