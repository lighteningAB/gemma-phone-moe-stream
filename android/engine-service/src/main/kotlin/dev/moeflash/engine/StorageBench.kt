package dev.moeflash.engine

import android.content.Context
import java.io.File
import java.io.RandomAccessFile
import java.util.Random

/**
 * In-app version of tools/flash-bench: 3 MiB random reads with O_DIRECT (what the engine does) and
 * buffered, from the places a model file could live. For the app-private directories a scratch file
 * is written first (incompressible data) and deleted afterwards, so no second model copy is needed.
 */
object StorageBench {
    private const val READ = 3L * 1024 * 1024
    private const val SCRATCH_BYTES = 2L * 1024 * 1024 * 1024

    fun run(ctx: Context, log: (String) -> Unit) {
        val s = Settings(ctx)
        val places = listOfNotNull(
            "internal (filesDir)" to File(ctx.filesDir, "bench.scratch"),
            ctx.getExternalFilesDir(null)?.let { "external app-specific (FUSE path)" to File(it, "bench.scratch") },
        )
        s.candidates().filter { it.exists() }.forEach { f ->
            log("model file ${f.path}: canRead=${f.canRead()} size=${f.length()}")
            if (f.canRead()) measure("model in place ${f.parent}", f, log, buffered = false)
        }
        for ((name, f) in places) {
            try {
                f.parentFile?.mkdirs()
                val t0 = System.nanoTime()
                writeScratch(f)
                log("$name: wrote ${SCRATCH_BYTES shr 20} MiB scratch in %.1f s".format((System.nanoTime() - t0) / 1e9))
                measure(name, f, log, buffered = false)
            } catch (t: Throwable) {
                log("$name: failed: $t")
            } finally {
                f.delete()
            }
        }
        log("storage bench done")
    }

    private fun measure(name: String, f: File, log: (String) -> Unit, buffered: Boolean) {
        for (threads in intArrayOf(1, 4)) {
            val r = NativeEngine.nativeReadBench(f.path, READ, 256, threads, true)
            log("$name: direct 3MiB rand x${r[5].toInt()} threads=$threads -> %.0f MB/s p50 %.2f ms p99 %.2f ms errors=${r[3].toInt()} errno=${r[4].toInt()}"
                .format(r[0], r[1], r[2]))
        }
        if (buffered) {
            val r = NativeEngine.nativeReadBench(f.path, READ, 64, 4, false)
            log("$name: buffered 3MiB rand x64 threads=4 -> %.0f MB/s errors=${r[3].toInt()}".format(r[0]))
        }
    }

    private fun writeScratch(f: File) {
        val buf = ByteArray(4 * 1024 * 1024).also { Random(1).nextBytes(it) }
        RandomAccessFile(f, "rw").use { raf ->
            var done = 0L
            while (done < SCRATCH_BYTES) { raf.write(buf); done += buf.size }
            raf.fd.sync()
        }
    }
}
