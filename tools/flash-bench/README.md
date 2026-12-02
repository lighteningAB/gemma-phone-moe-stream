# flash-bench

Single-file C++17 storage micro-benchmark (libc + pthreads only) for the
expert-slab read path in `docs/design.md` ("Read path", "Unknowns to settle in
M0" item 2). It reads ~3 MiB ranges at random, 32-byte-aligned (deliberately
not 4096-aligned) offsets from an existing large file. The file is only ever
opened `O_RDONLY`.

Modes: `direct` (O_DIRECT on Linux/Android, `F_NOCACHE` on macOS; reads the
enclosing 4096-aligned range into an aligned bounce buffer, then memcpy),
`pread_dontneed` (pread + `posix_fadvise(DONTNEED)`; skipped on macOS, which
has no equivalent), `pread` (buffered), `mmap` (MADV_RANDOM, touch every
page). Patterns: `rand` and `seq`. Threads: 1,2,4,8 pulling offsets from a
shared atomic queue. Run `flash-bench --help` for all options
(`--sizes 1,2,3,6`, `--n`, `--threads`, `--modes`, `--patterns`, `--seed`,
`--max-resident`).

## Build

    tools/flash-bench/build.sh host      # clang++ on macOS -> build/flash-bench-host
    tools/flash-bench/build.sh android   # NDK 27.1.12297006, arm64-v8a, android-28, static
                                         # (override with ANDROID_NDK / NDK_VERSION / ANDROID_SDK)

## Output

CSV on stdout, one row per configuration: `mode,pattern,read_size(bytes),
threads,n_reads,total_bytes,wall_seconds,MB_per_s,p50_ms,p95_ms,p99_ms,max_ms,
errors,first_errno,reused_offsets,resident_pct_before`. Warnings go to stderr.
MB/s is 1e6 bytes/s of requested payload.

If `O_DIRECT` open or any read fails, the row has `errors > 0` and the first
`errno` (e.g. 22 = EINVAL) instead of crashing; on Android that is itself a
finding for the phone's `/data/local/tmp`.

## Cold-cache honesty

- Offsets are generated from a fixed seed (`--seed`, default 12345), so runs
  repeat. No offset range overlaps another within a configuration, and
  cache-populating modes (`pread`, `mmap`) get fresh non-overlapping ranges
  across configurations while the file has room.
- Before each run the tool calls `mincore()` on the chosen ranges and reports
  `resident_pct_before`. It also prefers ranges that are at most 5% resident
  (`--max-resident`). **Only rows with `resident_pct_before` near 0 are cold
  numbers.** `reused_offsets > 0` means the file ran out of untouched ranges
  (400 x 3 MiB = 1.2 GB per config; a 5 GB file runs out after a few
  buffered configs), so later buffered rows are warm. Use a bigger file or
  fewer `--n` for a full cold sweep.
- Linux/Android: drop the cache first if rooted
  (`echo 3 > /proc/sys/vm/drop_caches`); otherwise rely on `direct` and
  `pread_dontneed`, which do not leave pages behind.
- macOS: no page-cache drop without `sudo purge`, and `F_NOCACHE` only stops
  new pages being cached, it does not evict resident ones. Cold is therefore
  achieved by choosing ranges that `mincore` says are not resident.

## Phone run (do not run while another benchmark is active)

The model file must already be on the device; example uses a 14 GB file in
`/data/local/tmp`. Replace `MODEL` with its path.

    adb push tools/flash-bench/build/flash-bench-android /data/local/tmp/flash-bench
    adb shell chmod +x /data/local/tmp/flash-bench
    adb shell /data/local/tmp/flash-bench /data/local/tmp/MODEL.gguf \
        --sizes 1,2,3,6 > results/flash-bench/phone-$(date +%F).csv
    # optional, rooted only: adb shell su -c 'echo 3 > /proc/sys/vm/drop_caches'
    adb shell rm /data/local/tmp/flash-bench

(`adb shell` stdout is the CSV; stderr warnings are interleaved on the
terminal, so add `2>/data/local/tmp/fb.log` inside the shell command if you
want them separate.)

## Mac result notes (Mac16,8, 24 GB RAM)

See `results/flash-bench/mac-<date>.csv`. The 5.15 GB model fits wholly in
page cache and was partly cached already, so no run is guaranteed cold; the
`resident_pct_before` column is the authority.
