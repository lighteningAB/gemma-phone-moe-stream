pluginManagement {
    repositories { google(); mavenCentral(); gradlePluginPortal() }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "moeflash-android"
include(":client", ":engine-core", ":engine-service")
// Every directory demo-* with a build.gradle.kts is a module (:demo-kit, :demo-template, :demo-chat
// and each demo app), so adding an app never means editing this file.
rootDir.listFiles()
    ?.filter { it.isDirectory && it.name.startsWith("demo-") && File(it, "build.gradle.kts").isFile }
    ?.sortedBy { it.name }
    ?.forEach { include(":${it.name}") }
