package dev.moeflash.engine

import android.app.Application
import android.system.Os
import java.io.File

class EngineApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // compiled OpenCL programs are cached here (ggml-opencl reads it when the GPU side starts); an app has no
        // usable default temp directory, without this the cache would be off
        runCatching { Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", File(cacheDir, "opencl-kernels").absolutePath, true) }
        EngineHost.init(this)
    }

    /** memory pressure: the GPU-side model goes (thread-safe in the engine; never called from a destructor) */
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        EngineHost.onTrimMemory(level)
    }
}
