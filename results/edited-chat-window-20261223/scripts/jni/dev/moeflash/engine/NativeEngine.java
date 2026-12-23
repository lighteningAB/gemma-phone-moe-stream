package dev.moeflash.engine;

import java.nio.file.*;

/** The app's own native calls (NativeEngine.kt) from a Java program on the Mac: load as EngineHost.kt does with default settings for a
 *  dense model, then a long chat and a new one, each request as MoeFlashClient.chatRequest + ChatActivity's Send button make it.
 *  java -cp . dev.moeflash.engine.NativeEngine LIBRARY MODEL TEXT_FILE THREADS */
public class NativeEngine {
    public interface TokenSink { void onToken(byte[] utf8); void onThought(byte[] utf8); }
    native long nativeLoad(String path, int poolMib, int k, int threads, int nCtx, int gpuMode, String stagePath, int device);
    native void nativeUnload(long handle);
    native double[] nativeGenerate(long handle, byte[] rawPrompt, String[] roles, byte[][] contents, int maxTokens, float temperature, int seed,
        byte[][] stops, byte[] grammar, byte[] jsonSchema, boolean cachePrompt, boolean thinking, TokenSink sink);

    void send(long h, String text, int maxTokens) {
        StringBuilder reply = new StringBuilder();
        double[] o = nativeGenerate(h, null, new String[] {"user"}, new byte[][] {text.getBytes()}, maxTokens, 0.7f, -1, null, null, null, true, false,
            new TokenSink() { public void onToken(byte[] b) { reply.append(new String(b)); } public void onThought(byte[] b) { } });
        System.out.printf("REQUEST  user: %s%n         maxTokens=%d temperature=0.7 seed=-1 cachePrompt=true thinking=false%n", text.length() > 80 ? text.substring(0, 80).replace('\n', ' ') + "... (" + text.length() + " characters)" : text, maxTokens);
        System.out.printf("RESPONSE prompt %.0f tokens, read %.0f, wrote %.0f%n%s%n%n", o[0], o[1], o[5], reply);
    }

    public static void main(String[] a) throws Exception {
        System.load(Path.of(a[0]).toAbsolutePath().toString());
        NativeEngine e = new NativeEngine();
        long h = e.nativeLoad(a[1], 0, 8, Integer.parseInt(a[3]), 4096, 0, "", 0 /* CPU */);
        e.send(h, Files.readString(Path.of(a[2])), 64);
        e.send(h, "Write a short poem about the sea.", 512);
        e.nativeUnload(h);
        System.out.flush();
        Runtime.getRuntime().halt(0); // the library's log thread never ends
    }
}
