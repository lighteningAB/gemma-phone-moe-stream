#!/usr/bin/env python3
"""Table of a bench/run.py result directory of gpu-moe-bench: one line per run id, medians over the repeats.

usage: summarize.py results/gpu-moe-bench-<timestamp>
Reads raw/<run>/rep*/stdout.txt (`metric: name=value` lines). Columns are ms unless named otherwise.
"""
import glob
import os
import re
import statistics as st
import sys

COLS = ["n_rows", "k", "gpu_kernel_path", "gpu_ms", "gpu_upload_ms", "gpu_upload_writebuffer_ms", "zc_refill_ms", "gpuzc_ms", "cpu_ms",
        "cpur_ms", "err_gpu_gate_up_rel_rms", "err_gpu_out_rel_rms", "err_gpuzc_out_rel_rms", "gpu_set_inputs_ms", "gpu_get_out_ms",
        "memcpy_total_ms", "rss_hwm_mb",
        # backend patches (gpu-moe-bench-patched): workarounds compiled in or not, fills through ggml_backend_opencl_moe_q4_0_map
        "tool_workarounds", "gpu_dp4a_api", "gpu_roundtrip_gate_up_diff_bytes", "gpu_roundtrip_down_diff_bytes",
        "p3_upload_vs_cpu_convert_diff_bytes", "p3_refill_ms", "gpup3_ms", "err_p3_vs_gpu_out_maxabs", "p3new_refill_ms", "gpup3new_ms",
        "err_p3new_out_rel_rms", "err_p3new_vs_gpu_out_maxabs", "err_p3stale_out_rel_rms", "err_p3direct_out_rel_rms"]
# Gate 1.5 (gpu-moe-bench-fill): shown instead when the directory holds none of the columns above except n_rows / k / rss
FILL = ["n_rows", "k", "pack_layers", "pack_total_s", "pack_convert_ms", "cvt_t1_ms", "cvt_t6_ms", "cvt_vs_gpu_diff_bytes", "file_vs_gpu_diff_bytes",
        "fio_direct_host_ms", "fio_direct_map_ms", "fio_bounce_map_ms", "fio_buffered_map_ms", "fio_memcpy_map_1t_ms", "fio_convert_into_map_t6_ms",
        "proof_fill_a_vs_cpu_a_rel_rms", "proof_fill_a_vs_cpu_b_rel_rms", "proof_b_quants_only_vs_cpu_b_rel_rms", "partial_trace_fill_ms",
        "partial_trace_bytes_frac", "partial_vs_full_out_maxabs", "sustain_cycles", "sustain_overlap", "sustain_used_only", "sustain_busy",
        "sustain_total_ms", "sustain_cycle_ms", "sustain_fill_ms", "sustain_gemm_ms", "sustain_cycle_drift_pct", "sustain_gemm_drift_pct",
        "sustain_verify_mismatch", "sustain_end_gpu_max_c", "sustain_end_shell_max_c", "busy_cpu_alone_ms", "busy_cpu_loaded_ms", "rss_hwm_mb"]
root = sys.argv[1]
if not glob.glob(os.path.join(root, "raw", "*", "rep*", "stdout.txt")):
    sys.exit("no raw/*/rep*/stdout.txt under " + root)
if not any(re.search(r"^metric:\s*(gpu_ms|cpu_ms|cpur_ms)=", open(f).read(), re.M) for f in glob.glob(os.path.join(root, "raw", "*", "rep*", "stdout.txt"))):
    COLS = FILL
print("run\treps\t" + "\t".join(COLS))
for d in sorted(glob.glob(os.path.join(root, "raw", "*"))):
    vals = {}
    reps = 0
    for f in sorted(glob.glob(os.path.join(d, "rep*", "stdout.txt"))):
        reps += 1
        for k, v in re.findall(r"^metric:\s*(\w+)=(\S+)\s*$", open(f).read(), re.M):
            try:
                vals.setdefault(k, []).append(float(v))
            except ValueError:
                pass
    row = []
    for c in COLS:
        v = vals.get(c)
        row.append("-" if not v else ("%.4g" % st.median(v)) + ("" if len(v) < 2 or max(v) == min(v) else " (%.4g-%.4g)" % (min(v), max(v))))
    print(os.path.basename(d) + "\t" + str(reps) + "\t" + "\t".join(row))
