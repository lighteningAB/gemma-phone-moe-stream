// Template for a demo app. Copy the directory to demo-<name>, then change the three "template"
// names below and the package in the sources (see ../DEMO-GUIDE.md). settings.gradle.kts picks up
// every demo-* directory on its own.
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}
android {
    namespace = "dev.moeflash.demo.template"
    compileSdk = libs.versions.compileSdk.get().toInt()
    defaultConfig {
        applicationId = "dev.moeflash.demo.template"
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
    // brings Compose, Material 3, activity-compose and the engine client; versions in gradle/libs.versions.toml
    implementation(project(":demo-kit"))
}
