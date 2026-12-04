package dev.moeflash.engine;

import dev.moeflash.engine.GenStats;

/** Per job. Order: onQueued (once at submit, again whenever the position changes), onStart,
 *  onToken*, then exactly one of onDone / onError. */
oneway interface IResultCallback {
    /** position = number of jobs ahead of this one, including the running one; 0 = next */
    void onQueued(long jobId, int position);
    void onStart(long jobId);
    void onToken(long jobId, String text);
    void onDone(long jobId, in GenStats stats);
    void onError(long jobId, String message);
}
