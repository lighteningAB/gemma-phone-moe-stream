# JNI entry points are looked up by name from libmoeflash_jni.so
-keep class dev.moeflash.engine.NativeEngine { *; }
-keep class dev.moeflash.engine.** { native <methods>; }
