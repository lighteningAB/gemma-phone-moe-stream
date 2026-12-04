// Overnight batch: runs a pile of notes through the on-device model one by one, from a foreground
// service, keeping only one or two jobs in the shared engine queue so other apps can interleave.
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}
android {
    namespace = "dev.moeflash.demo.batch"
    compileSdk = libs.versions.compileSdk.get().toInt()
    defaultConfig {
        applicationId = "dev.moeflash.demo.batch"
        minSdk = libs.versions.minSdk.get().toInt()
        targetSdk = libs.versions.targetSdk.get().toInt()
        versionCode = 1
        versionName = "0.1"
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
kotlin { jvmToolchain(17) }
dependencies {
    // Compose, Material 3, activity-compose (and through it androidx.core's FileProvider) and the engine client
    implementation(project(":demo-kit"))
}
