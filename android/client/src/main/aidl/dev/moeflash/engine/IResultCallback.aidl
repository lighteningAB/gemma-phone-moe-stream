package dev.moeflash.engine;

import dev.moeflash.engine.GenStats;

/** Per job. Order: onQueued (once at submit, again whenever the position changes), onStart (after the
 *  model is loaded), onThought* / onToken*, then exactly one of onDone / onError. onToken carries only
 *  answer text: no channel markers, no special tokens, no thought text. */
oneway interface IResultCallback {
    /** position = number of jobs ahead of this one, including the running one; 0 = next */
    void onQueued(long jobId, int position);
    void onStart(long jobId);
    void onToken(long jobId, String text);
    void onDone(long jobId, in GenStats stats);
    void onError(long jobId, String message);
    /** Text of the model's thought channel. Only sent for requests with thinking = true, before the
     *  first onToken (the model may also think again between parts of the answer). */
    void onThought(long jobId, String text);
}
