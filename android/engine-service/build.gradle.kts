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
    // libmoeflash_jni.so and libomp.so come prebuilt from ../build-native.sh (src/main/jniLibs)
    packaging { jniLibs { useLegacyPackaging = false } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
kotlin { jvmToolchain(17) }
dependencies {
    implementation(project(":client"))
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach {
    doFirst {
        check(file("src/main/jniLibs/arm64-v8a/libmoeflash_jni.so").exists()) { "run android/build-native.sh first" }
    }
}
