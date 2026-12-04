package dev.moeflash.engine

import android.app.Application

class EngineApp : Application() {
    override fun onCreate() {
        super.onCreate()
        EngineHost.init(this)
    }
}
