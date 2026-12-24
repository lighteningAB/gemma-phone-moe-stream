plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}
// The engine itself: native library, EngineHost (queue, memory guard, settings) and EngineService. The engine-service
// app wraps it with a status screen and shares it with other apps; another app can instead include this
// library (plus :client) and run the engine in its own process (see docs/android-service.md, "Running inside your app").
android {
    namespace = "dev.moeflash.engine.core"
    compileSdk = 36
    defaultConfig {
        minSdk = 34
        ndk { abiFilters += "arm64-v8a" }
        consumerProguardFiles("consumer-rules.pro")
    }
    // libmoeflash_jni.so, libomp.so and the NPU-side libggml-htp-v*.so come prebuilt from ../build-native.sh
    // (src/main/jniLibs). Keep Hexagon ELF libraries unstripped when packaging the AAR.
    packaging { jniLibs { keepDebugSymbols += "**/libggml-htp-*.so" } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
kotlin { jvmToolchain(17) }
dependencies {
    api(project(":client"))
    testImplementation("junit:junit:4.13.2") // JVM unit tests of pure policy / guard code (NpuPolicyTest, NpuRunGuardTest)
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach {
    doFirst {
        check(file("src/main/jniLibs/arm64-v8a/libmoeflash_jni.so").exists()) { "run android/build-native.sh first" }
    }
}
