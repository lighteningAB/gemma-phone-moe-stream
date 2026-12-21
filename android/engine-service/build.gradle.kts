plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "dev.moeflash.engine"
    compileSdk = 36
    defaultConfig {
        applicationId = "dev.moeflash.engine"
        minSdk = 34
        targetSdk = 34
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }
    // libmoeflash_jni.so, libomp.so and the NPU-side libggml-htp-v*.so come prebuilt from ../build-native.sh
    // (src/main/jniLibs). Extracted at install (legacy packaging): FastRPC loads the NPU library from a real file, and
    // the Hexagon backend finds it next to libmoeflash_jni.so in nativeLibraryDir. Not stripped: Hexagon ELF files.
    packaging { jniLibs { useLegacyPackaging = true; keepDebugSymbols += "**/libggml-htp-*.so" } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
kotlin { jvmToolchain(17) }
dependencies {
    implementation(project(":client"))
    testImplementation("junit:junit:4.13.2") // JVM unit tests of the pure policy code (NpuPolicyTest)
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach {
    doFirst {
        check(file("src/main/jniLibs/arm64-v8a/libmoeflash_jni.so").exists()) { "run android/build-native.sh first" }
    }
}
