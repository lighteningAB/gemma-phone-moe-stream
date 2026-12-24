// battery-run: the phone-side supervisor of the battery test. It runs detached from adb, waits until the cable is out, starts
// split-gate once per run, samples the battery all the time, stops at the limits and always puts the screen settings back.
//
//   battery-run --modes cpu,gpu,npu [--rounds N]                    REAL
//   battery-run --rehearsal --modes split-cpu                       REHEARSAL: as REAL, but a person tries out the unplugging; no energy numbers
//   battery-run --test --modes ... [--phases a,b,c,d,e,f] ...       TEST (see usage): every file and line says TEST
//   battery-run --probe SECONDS HZ                                  prints battery readings, nothing else
//
// Processes: watchdog (parent, own session) -> supervisor -> split-gate. If the supervisor dies or hangs, the watchdog kills
// split-gate, restores the settings and shows the failure sign. split-gate dies with the supervisor (PR_SET_PDEATHSIG).
// Clocks: every time in a log is CLOCK_BOOTTIME, here and in split-gate. Waiting and "is it still alive" use CLOCK_MONOTONIC, which
// stands still while the phone sleeps: a sleeping phone is not a hung program. The difference of the two = how long it slept.
#define _GNU_SOURCE
#include <android/binder_ibinder.h>
#include <android/binder_parcel.h>
#include <android/binder_status.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include "order.h"

#define BASE "/data/local/tmp/gemma/npu-battery"
#define MODEL "/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf"
#define HEAT_LIMIT_MC 45000   // hard stop, no option changes it
#define MEM_LIMIT_KB 500000
#define LEVEL_LIMIT 30
#define LEAK_UA 1500000       // nothing loaded, yet more than this leaves the battery: the phone is feeding something (6 W)
#define TICK_MS 200           // limits are checked 5 times a second
#define POWER_EVERY 2         // the battery is read every 2nd tick
#define HANG_MS 60000
#define BAD_MAX 3             // this many readings without an answer, one after the other, end the test; fewer are skipped
#define KILL_WAIT_MS 30000    // a model program that is still there this long after the kill is stuck in a driver: give up on it

typedef struct {
    double phases[6];         // settle, idle, prompt, gap, reply, idle2 (seconds)
    int start_max_mc;         // start band: a run waits until the battery is at or below this
    int start_slack_mc;       // after the wait limit a run may still start up to this much above the band (flagged)
    int cool_limit_s, ready_cool_limit_s, unplug_limit_s, run_limit_s, total_limit_s, stable_s, min_level, sign_s;
} conf_t;
static const conf_t REAL = {{15, 45, 45, 15, 45, 30}, 35000, 3000, 600, 900, 7200, 600, 10800, 10, 65, 1200};
static const conf_t TEST = {{3, 5, 8, 2, 8, 3}, 40000, 3000, 60, 1, 120, 240, 1200, 3, 30, 20};
static const conf_t REAL_IDLE = {{10, 60, 0, 0, 0, 0}, 35000, 3000, 180, 300, 7200, 300, 1800, 10, 45, 1200};
static const conf_t TEST_IDLE = {{2, 4, 0, 0, 0, 0}, 40000, 3000, 60, 1, 120, 180, 1200, 3, 30, 20};

static conf_t C; static bool test, rehearse, no_preflight, idle_wake; static const char * K = "REAL"; // K: first word of every line
static char base_dir[256] = BASE; static const char * prompt_path = NULL; static int reply_n = 0;
static char dir[256]; static FILE * ev, * smp;
static char * bpath(char * dst, size_t n, const char * rel) { snprintf(dst, n, "%s/%s", base_dir, rel); return dst; }
static volatile sig_atomic_t got_sig;
typedef struct { volatile double beat; volatile int child; volatile int clean; } shared_t;
static shared_t * sh;

static double clk(clockid_t c) { struct timespec t; clock_gettime(c, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static double boot(void) { return clk(CLOCK_BOOTTIME); }
static double mono(void) { return clk(CLOCK_MONOTONIC); }
static void beat(void) { if (sh) sh->beat = mono(); }
static int slurp(const char * p, char * b, int n) { int f = open(p, O_RDONLY | O_CLOEXEC); if (f < 0) return -1; int r = (int) read(f, b, n - 1); close(f); if (r < 0) return -1; b[r] = 0; return r; }
static void on_sig(int s) { got_sig = s; }

static void event(const char * f, ...) { // KIND boot_ms wall-clock text ; on disk before it returns
    char b[1024]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a);
    time_t t = time(NULL); struct tm m; localtime_r(&t, &m); char w[32]; strftime(w, sizeof w, "%Y-%m-%dT%H:%M:%S", &m);
    if (ev) { fprintf(ev, "%s %.0f %s %s\n", K, boot(), w, b); fflush(ev); fdatasync(fileno(ev)); }
}

static bool live; static double tick_next; static void tick(void); // live: the limits are watched, also while a command runs
static void nap(double ms) { for (double e = mono() + ms; mono() < e; ) { if (live) tick(); else { usleep((useconds_t) ((ms < 200 ? ms : 200) * 1e3)); beat(); } } }
static bool reap(pid_t p, int * st, double ms) { for (double e = mono() + ms; ; usleep(20000)) { if (waitpid(p, st, WNOHANG) != 0) return true; beat(); if (mono() > e) return false; } }

// ---- running small commands: never blocks for longer than limit_s
static int cmd(double limit_s, const char * f, ...) {
    char b[2048]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a);
    pid_t p = fork(); if (p < 0) return -1;
    if (!p) { setpgid(0, 0); int n = open("/dev/null", O_RDWR); dup2(n, 0); dup2(n, 1); dup2(n, 2); execl("/system/bin/sh", "sh", "-c", b, (char *) NULL); _exit(127); }
    for (double t0 = mono(); ; usleep(20000)) {
        int st; beat(); if (live && mono() >= tick_next) tick(); pid_t r = waitpid(p, &st, WNOHANG);
        if (r == p) return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (r < 0) return -1;
        if (mono() - t0 > limit_s * 1e3) { kill(-p, SIGKILL); reap(p, &st, 2000); event("command_timeout cmd=\"%.80s\"", b); return -2; }
    }
}

// ---- battery readings over binder (the sysfs files are closed to the shell user)
static AIBinder * bp, * bs; static AIBinder_Class * bp_class;
static void * nop_create(void * a) { return a; } static void nop_destroy(void * a) { (void) a; }
static binder_status_t nop_tx(AIBinder * b, transaction_code_t c, const AParcel * i, AParcel * o) { (void) b; (void) c; (void) i; (void) o; return STATUS_UNKNOWN_TRANSACTION; }
static bool binder_open(void) { // also opens them again after a service was restarted
    if (bp) AIBinder_decStrong(bp);
    if (bs) AIBinder_decStrong(bs);
    bp = bs = NULL;
    AIBinder * (*check)(const char *) = (AIBinder * (*)(const char *)) dlsym(dlopen("libbinder_ndk.so", RTLD_NOW), "AServiceManager_checkService");
    if (!check) return false;
    bp = check("batteryproperties"); bs = check("battery"); if (!bp || !bs) return false;
    if (!bp_class) bp_class = AIBinder_Class_define("android.os.IBatteryPropertiesRegistrar", nop_create, nop_destroy, nop_tx);
    return AIBinder_associateClass(bp, bp_class);
}
#define NOVAL INT64_MIN
static int64_t prop(int id) { // BatteryManager property, read from the charger chip: 1 charge counter (uAh), 2 current now (uA), 6 status
    AParcel * in = NULL, * out = NULL; int64_t v = NOVAL; int32_t ex = -1, rc = -1, has = 0; if (!bp) return NOVAL;
    if (AIBinder_prepareTransaction(bp, &in) != STATUS_OK) return NOVAL;
    AParcel_writeInt32(in, id);
    if (AIBinder_transact(bp, 1, &in, &out, 0) == STATUS_OK && AParcel_readInt32(out, &ex) == STATUS_OK && ex == 0 &&
        AParcel_readInt32(out, &rc) == STATUS_OK && rc == 0 && AParcel_readInt32(out, &has) == STATUS_OK && has) { if (AParcel_readInt64(out, &v) != STATUS_OK) v = NOVAL; }
    if (out) AParcel_delete(out);
    return v;
}
typedef struct { int plugged, level, mv, counter; } fw_t; // Android's own battery service (what the status bar shows)
static fw_t framework(void) {
    fw_t r = {-1, -1, -1, -1}; int p[2]; if (!bs || pipe2(p, O_CLOEXEC)) return r;
    fcntl(p[1], F_SETPIPE_SZ, 65536);
    const int st = AIBinder_dump(bs, p[1], NULL, 0); close(p[1]);
    char b[8192]; int n = 0, k; while (n < (int) sizeof b - 1 && (k = (int) read(p[0], b + n, sizeof b - 1 - n)) > 0) n += k;
    close(p[0]); b[n] = 0; if (st != STATUS_OK) return r;
    if (!strstr(b, "AC powered:") || !strstr(b, "USB powered:")) return r;
    r.plugged = strstr(b, "AC powered: true") || strstr(b, "USB powered: true") || strstr(b, "Wireless powered: true") || strstr(b, "Dock powered: true");
    const char * s; if ((s = strstr(b, "\n  level: "))) r.level = atoi(s + 10);
    if ((s = strstr(b, "\n  voltage: "))) r.mv = atoi(s + 12);
    if ((s = strstr(b, "\n  Charge counter: "))) r.counter = atoi(s + 19);
    return r;
}

// ---- thermal zones and memory
static char zbat[96], zvbat[96], zskin[96], zg[96], zn[96], zc[96];
static void zones(void) {
    for (int i = 0; i < 150; i++) {
        char p[96], t[64]; snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/type", i); if (slurp(p, t, sizeof t) <= 0) continue;
        t[strcspn(t, "\n")] = 0; snprintf(p, sizeof p, "/sys/class/thermal/thermal_zone%d/temp", i);
        if (!strcmp(t, "battery")) strcpy(zbat, p); else if (!strcmp(t, "vbat")) strcpy(zvbat, p); else if (!strcmp(t, "shell_max")) strcpy(zskin, p);
        else if (!strncmp(t, "gpu", 3) && !zg[0]) strcpy(zg, p); else if (!strncmp(t, "nsp", 3) && !zn[0]) strcpy(zn, p); else if (!strncmp(t, "cpu-1", 5) && !zc[0]) strcpy(zc, p);
    }
}
static long num(const char * p) { char b[32]; return p[0] && slurp(p, b, sizeof b) > 0 ? atol(b) : -1; }
static long memavail(void) { char b[4096]; const char * s; return slurp("/proc/meminfo", b, sizeof b) > 0 && (s = strstr(b, "MemAvailable:")) ? atol(s + 13) : -1; }

// ---- one sample; checks the limits. In TEST mode the file TEST-inject can make things worse, never better.
typedef struct { double t, m; int64_t ua, uah, st; long bat, mem, vbat; fw_t f; int power, screen_off; } sample_t; // bat, f.level: the last good answer
enum { OUT, IN, UNKNOWN }; // power. UNKNOWN = the phone did not answer: neither "the cable is in" nor "it is out"
static sample_t S; static int bad_bat, bad_temp; static bool need_out; static int run_no; static long tick_n; static int low_mem; // need_out: power coming back ends the test
static const char * stop_why; static char stop_buf[128];
static void stop(const char * w) { if (!stop_why) { snprintf(stop_buf, sizeof stop_buf, "%s", w); stop_why = stop_buf; event("stop reason=%s battery_mc=%ld level=%d memavail_kb=%ld plugged=%d status=%lld", w, S.bat, S.f.level, S.mem, S.f.plugged, (long long) S.st); } }
static bool inject(const char * key, char * v, int n) {
    char b[512], k[32], p[320]; if (!test || slurp(bpath(p, sizeof p, "TEST-inject"), b, sizeof b) <= 0) return false;
    snprintf(k, sizeof k, "%s=", key); const char * s = strstr(b, k); if (!s || (s != b && s[-1] != '\n')) return false;
    s += strlen(k); int l = (int) strcspn(s, "\n"); if (l >= n) l = n - 1; memcpy(v, s, l); v[l] = 0; return true;
}
static bool faked(const char * key, char * last, int * left) { // TEST-inject "bad_battery=3 (any text)": the next 3 readings get no answer; new text = again
    char v[32]; if (!inject(key, v, sizeof v)) { last[0] = 0; return false; }
    if (strcmp(v, last)) { strcpy(last, v); *left = atoi(v); }
    return *left > 0 && (*left)--;
}
static long battery_mc(long * raw) { // 0 or less = no answer
    static char last[32]; static int left; char v[32]; long t = num(zbat); if (faked("bad_temp", last, &left)) t = -1;
    if (raw) *raw = t;
    return t > 0 && inject("temp", v, sizeof v) && atol(v) > t ? atol(v) : t;
}
static void put_num(int64_t v, bool ok) { if (ok) fprintf(smp, ",%lld", (long long) v); else fputc(',', smp); } // no answer = an empty field, never 0
static double t_total; // boot ms at which the total time limit ends, 0 = not started
static void sample(void) {
    beat(); S.t = boot(); S.m = mono(); S.mem = memavail();
    long rb; const long b = battery_mc(&rb), rm = S.mem; if (b > 0) { S.bat = b; bad_temp = 0; } else { bad_temp++; event("no_answer what=temperature in_a_row=%d", bad_temp); }
    const bool pw = tick_n++ % POWER_EVERY == 0; char v[32];
    if (pw) {
        static char last[32]; static int left; const bool fake = faked("bad_battery", last, &left);
        S.ua = fake ? NOVAL : prop(2); S.uah = prop(1); S.vbat = num(zvbat); S.st = fake ? NOVAL : prop(6);
        const fw_t f = framework(); if (f.plugged >= 0 && !fake) S.f = f; else S.f.plugged = -1;
        if (S.ua == NOVAL || S.f.plugged < 0) { bad_bat++; event("no_answer what=%s in_a_row=%d", S.f.plugged < 0 ? "battery_service" : "current", bad_bat); if (!fake) binder_open(); } else bad_bat = 0;
        S.power = S.f.plugged == 1 || S.st == 2 || S.st == 5 ? IN : S.f.plugged == 0 ? OUT : UNKNOWN; // status 2 = charging, 5 = full
        if (test) { // charging check off, unless a fault is played
            if (inject("power", v, sizeof v)) S.power = !strcmp(v, "out") ? OUT : IN; else S.power = OUT;
            if (inject("ua", v, sizeof v) && S.ua != NOVAL && atoll(v) < S.ua) S.ua = atoll(v);
        }
    }
    if (test) {
        if (inject("mem", v, sizeof v) && atol(v) < S.mem) S.mem = atol(v);
        if (inject("level", v, sizeof v) && atoi(v) < S.f.level) S.f.level = atoi(v);
        S.screen_off = inject("screen", v, sizeof v) && !strcmp(v, "off");
        if (inject("hang", v, sizeof v)) { event("test_hang"); for (;;) pause(); }
    }
    if (pw && smp) {
        fprintf(smp, "%s,%.0f,%.0f,%d", K, S.t, S.m, run_no); put_num(S.ua, S.ua != NOVAL); put_num(S.uah, S.uah != NOVAL); put_num(S.vbat, S.vbat > 0); put_num(S.st, S.st != NOVAL);
        fprintf(smp, ",%d,%d,%d,%ld,%ld,%ld,%ld,%ld,%ld\n", S.f.plugged, S.f.level, S.f.mv, rb, num(zskin), num(zc), num(zg), num(zn), rm);
        fflush(smp); if (tick_n % 50 == 1) fdatasync(fileno(smp));
    }
    low_mem = S.mem < MEM_LIMIT_KB ? low_mem + 1 : 0;
    if (S.bat >= HEAT_LIMIT_MC) stop("battery_45C");
    if (bad_temp >= BAD_MAX) stop("battery_temperature_unreadable"); // 3 x 0.2 s
    if (need_out && S.power == IN) stop("power_returned");
    if (bad_bat >= BAD_MAX) stop("battery_service_silent");          // 3 x 0.4 s
    if (low_mem * TICK_MS >= 1000) stop(S.mem < 0 ? "memory_unreadable" : "memory_below_500MB");
    if (S.f.level >= 0 && S.f.level < LEVEL_LIMIT) stop("battery_below_30_percent");
    if (t_total && S.t > t_total) stop("total_time_limit");
    if (got_sig) stop(got_sig == SIGTERM ? "stopped_by_command" : "signal");
}
static void tick(void) { const double n = mono(); if (tick_next < n) tick_next = n; usleep((useconds_t) ((tick_next - n) * 1e3)); tick_next += TICK_MS; sample(); }
// Nothing is loaded here. If the phone still loses much current, something hangs on its USB port and takes power (a computer
// with an empty battery did that in a dry run: 3 A). 30 s means; the first 10 s after a run are left out.
static double leak_t0, leak_sum; static int leak_n;
static void leak_reset(void) { leak_t0 = mono() + 10e3; leak_sum = 0; leak_n = 0; }
static void idle_tick(void) {
    tick(); if (S.m < leak_t0) return;
    if (S.ua != NOVAL) { leak_sum += (double) S.ua; leak_n++; }
    if (S.m - leak_t0 > 30e3 && leak_n) { if (leak_sum / leak_n < -LEAK_UA) stop("power_leaves_the_phone"); leak_t0 = S.m; leak_sum = 0; leak_n = 0; }
}
static bool wait_s(double s) { for (double e = mono() + s * 1e3; mono() < e && !stop_why; ) tick(); return !stop_why; }

// ---- signs for the person: a full-screen page and a buzz (no notification: Nothing OS makes a new sound file for each one)
static char pg[3][1024]; // the page on show, to put it back in front
static void page(const char * color, const char * title, const char * body) {
    if (color != pg[0]) { snprintf(pg[0], sizeof pg[0], "%s", color); snprintf(pg[1], sizeof pg[1], "%s", title); snprintf(pg[2], sizeof pg[2], "%s", body); }
    char p[320]; bpath(p, sizeof p, "page.html");
    FILE * f = fopen(p, "w"); if (!f) return;
    fprintf(f, "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>%sBattery test</title>"
               "<body style='margin:0;background:%s;color:%s;font:20px/1.45 sans-serif;padding:28px 22px'><div style='font-size:38px;font-weight:700;line-height:1.15;margin-bottom:18px'>%s</div>%s%s</body>\n",
            test ? "TEST " : "", color, strcmp(color, "#000") ? "#000" : "#ddd", title, body, test ? "<p style='margin-top:40px'>TEST MODE: numbers from this run are not used.</p>" : rehearse ? "<p style='margin-top:40px'>REHEARSAL: we only try out the steps. Nothing is measured.</p>" : "");
    fclose(f); chmod(p, 0644);
    cmd(10, "am start --activity-clear-task --activity-no-animation -n com.android.htmlviewer/.HTMLViewerActivity -a android.intent.action.VIEW -t text/html -d file://%s", p);
    event("page \"%s\"", title);
}
static void buzz(int n) { for (int i = 0; i < n; i++) { cmd(5, "cmd vibrator_manager synced -f oneshot 600"); nap(900); } }
static bool screen_on(void) { char v[PROP_VALUE_MAX] = ""; __system_property_get("debug.tracing.screen_state", v); return !v[0] || !strcmp(v, "2"); } // cheap: no process started
static bool screen_ok(void) { // on and unlocked
    return cmd(5, "dumpsys power | grep -q mWakefulness=Awake") == 0 && cmd(5, "dumpsys window | grep -q 'mIsShowing=false'") == 0;
}
static bool screen_back(void) { // the screen went dark (power button) or got locked: light it at once, so the phone does not fall asleep; ask for help for 5 minutes at most
    if (screen_ok()) return true;
    event("screen_lost slept_ms=%.0f", boot() - mono());
    for (double e = mono() + 300e3; ; ) {
        cmd(5, "input keyevent KEYCODE_WAKEUP"); cmd(5, "wm dismiss-keyguard"); wait_s(1); if (stop_why) return false;
        if (screen_ok()) break;
        if (mono() > e) { stop("screen_locked"); return false; }
        buzz(1); wait_s(5);
    }
    event("screen_back slept_ms=%.0f", boot() - mono()); page(pg[0], pg[1], pg[2]); return true;
}
static int settings(const char * what) { const int r = cmd(30, "NPB_DIR=%s sh %s/settings.sh %s%s", base_dir, base_dir, what, test ? " test" : ""); event("settings %s rc=%d", what, r); return r; }
static void final_sign(bool ok, const char * title, const char * body) { // settings are already back; an empty key press every 10 s keeps the page lit
    char rp[320]; bpath(rp, sizeof rp, "result-page");
    got_sig = 0; close(open(rp, O_WRONLY | O_CREAT | O_CLOEXEC, 0644)); // tells stop.sh and restore.sh: the test is over, only the page is left
    page(ok ? "#3fdc6a" : "#ff6b5e", title, body);
    const double t0 = boot(); int k = 0;
    while (boot() - t0 < C.sign_s * 1e3 && !got_sig) {
        beat(); if (bs && k % 5 == 4) { fw_t f = framework(); if (!test && f.plugged == 1 && boot() - t0 > 20e3) break; }
        if (k % 10 == 0) cmd(5, "input keyevent KEYCODE_WAKEUP; input keyevent 0"); // 0 = no key: only counts as a touch
        if (k % 30 == 0) buzz(ok ? 1 : 3);
        k++; usleep(1000000);
    }
    unlink(rp); event("sign_end%s", got_sig ? " closed_by_command" : "");
}

static const char * plain(const char * w) {
    static const char * T[][2] = {{"power_returned", "the cable was plugged in, or a charger touched the phone"}, {"battery_45C", "the battery reached 45 C"}, {"battery_below", "the battery fell under 30%"},
        {"memory_below", "the phone ran out of memory"}, {"total_time_limit", "the time limit was reached"}, {"too_hot", "the phone did not cool down"}, {"screen", "the screen was off or locked"},
        {"power_leaves", "something plugged into the phone was taking power from it"}, {"cable_never", "the cable was not unplugged"}, {"stopped_by", "it was stopped from the computer"}, {"program_failed", "the model program failed"},
        {"battery_service", "the phone stopped answering questions about its battery"}, {"battery_temperature", "the phone stopped telling its battery temperature"}, {"memory_unreadable", "the phone stopped telling its free memory"},
        {"model_program_stuck", "the model program got stuck and could not be ended. The phone needs a restart"}, {"phone_slept", "the phone fell asleep"}, {"run_time_limit", "a run took too long"},
        {"too_many_failed", "too many runs failed"}, {"settings_failed", "the screen settings could not be changed"}};
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++) if (!strncmp(w, T[i][0], strlen(T[i][0]))) return T[i][1];
    return w;
}

// ---- what is in front of the measured phases? Asked just after each start and end mark, beside the run, not in it: the first 3 s of a
// phase are not used anyway, and an end mark lies in the pause after the phase.
static pid_t fr_pid; static double fr_t; static char fr_at[160], fr_next[160]; static int fr_on, covered;
static void front_want(const char * line) { // "E phase=prompt start=123" -> "prompt:start"
    char ph[16], ed[8]; if (sscanf(line, "E phase=%15s %5[a-z]", ph, ed) != 2 || (strcmp(ph, "idle") && strcmp(ph, "prompt") && strcmp(ph, "reply") && strcmp(ph, "idle2") && strcmp(ph, "wake"))) return;
    snprintf(fr_next + strlen(fr_next), sizeof fr_next - strlen(fr_next), "%s%s:%s", fr_next[0] ? "+" : "", ph, ed);
}
static void front_poll(void) {
    char fp[320]; bpath(fp, sizeof fp, "front.txt");
    if (fr_pid) {
        int st; char w[160] = ""; if (waitpid(fr_pid, &st, WNOHANG) == 0) { if (mono() - fr_t < 5000) return; kill(-fr_pid, SIGKILL); reap(fr_pid, &st, 500); }
        slurp(fp, w, sizeof w); w[strcspn(w, "\n")] = 0; const char * r = !fr_on ? "screen_off" : !w[0] ? "unknown" : strstr(w, "com.android.htmlviewer") ? "ok" : "covered";
        if (!strcmp(r, "covered") || !fr_on) covered = 1;
        event("front run=%d at=%s screen=%s window=%s page=%s", run_no, fr_at, fr_on ? "on" : "off", w[0] ? w : "?", r); fr_pid = 0;
    }
    if (!fr_next[0]) return;
    strcpy(fr_at, fr_next); fr_next[0] = 0; fr_on = screen_on() && !S.screen_off; fr_t = mono(); unlink(fp); fr_pid = fork();
    if (!fr_pid) { setpgid(0, 0); int n = open("/dev/null", O_RDWR); dup2(n, 0); dup2(n, 1); dup2(n, 2);
        char c[512]; snprintf(c, sizeof c, "dumpsys window | sed -n 's/.*mCurrentFocus=Window{[^ ]* [^ ]* \\([^}]*\\)}.*/\\1/p' | head -n 1 | tr ' ' _ > %s", fp);
        execl("/system/bin/sh", "sh", "-c", c, (char *) NULL); _exit(127); }
    if (fr_pid < 0) fr_pid = 0;
}

// ---- one run of split-gate
static bool run(int no, const char * mode, const double * ph, const char * tag, char * why, size_t nwhy) {
    char out[320], tok_out[320], en[128], nbuf[32], line[8192]; int ln = 0;
    snprintf(out, sizeof out, "%s/%s-%s-%02d-%s.log", dir, K, tag, no, mode);
    snprintf(tok_out, sizeof tok_out, "%s/%s-%s-%02d-%s.tokens", dir, K, tag, no, mode);
    if (idle_wake) snprintf(en, sizeof en, "%g,%g", ph[0], ph[1]);
    else snprintf(en, sizeof en, "%g,%g,%g,%g,%g,%g", ph[0], ph[1], ph[2], ph[3], ph[4], ph[5]);
    snprintf(nbuf, sizeof nbuf, "%d", reply_n);
    FILE * o = fopen(out, "w"); int p[2]; if (!o || pipe2(p, O_CLOEXEC)) { snprintf(why, nwhy, "cannot_write_log"); if (o) fclose(o); return false; }
    fcntl(p[1], F_SETPIPE_SZ, 1 << 20); fcntl(p[0], F_SETFL, O_NONBLOCK);
    const pid_t me = getpid(), c = fork();
    if (c == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL); if (getppid() != me) _exit(98);
        int n = open("/dev/null", O_RDONLY); dup2(n, 0); dup2(p[1], 1); dup2(p[1], 2); chdir(base_dir);
        setenv("LD_LIBRARY_PATH", base_dir, 1); setenv("GGML_HEXAGON_NHMX", "0", 1);          // matrix unit off, always
        unsetenv("GGML_HEXAGON_POWER_MODE"); setenv("GGML_HEXAGON_IDLE_MS", "0", 1); // keep baseline modes off even when app default is 1000
        if (!strcmp(mode, "npu-lowclock")) { setenv("GGML_HEXAGON_POWER_MODE", "low_power_saver", 1); }
        else if (!strcmp(mode, "npu-idle")) { setenv("GGML_HEXAGON_IDLE_MS", "1000", 1); }
        if (strcmp(mode, "cpu") && strcmp(mode, "npu") && strcmp(mode, "npu-lowclock") && strcmp(mode, "npu-idle")) setenv("LLAMA_ARG_LOAD_MODE", "mmap", 1); else unsetenv("LLAMA_ARG_LOAD_MODE"); // cpu, npu*: as the app (PR #20)
        execl("./split-gate", "split-gate", "--mode", mode, "-m", MODEL, "-f", prompt_path, "-n", nbuf, idle_wake ? "--idle-wake" : "--energy", en, (char *) NULL); _exit(127);
    }
    close(p[1]); sh->child = c; const double t0 = mono(), off0 = boot() - mono(); int st = 0; double t_kill = 0; bool stuck = false; const bool measured = strcmp(tag, "preflight"); covered = 0; fr_next[0] = 0; bool done = false, end = false, killed = false; why[0] = 0; bool dead = false; double t_dead = 0;
    while (!end) {
        tick();
        for (;;) { // every line gets the KIND in front
            char b[4096]; const int r = (int) read(p[0], b, sizeof b); if (r == 0) { end = true; break; } if (r < 0) break;
            for (int i = 0; i < r; i++) {
                if (b[i] == '\n' || ln == (int) sizeof line - 1) {
                    line[ln] = 0; fprintf(o, "%s %s\n", K, line);
                    if (!strncmp(line, "E done ", 7)) done = true;
                    if (!strncmp(line, "E reply_tokens ", 15)) {
                        FILE * tf = fopen(tok_out, "w");
                        if (tf) { fprintf(tf, "%s %s\n", K, line + 15); fflush(tf); fsync(fileno(tf)); fclose(tf); }
                    }
                    if (measured) front_want(line);
                    ln = 0; if (b[i] != '\n') line[ln++] = b[i];
                } else line[ln++] = b[i];
            }
            fflush(o);
        }
        front_poll();
        if (!dead && waitpid(c, &st, WNOHANG) == c) { dead = true; t_dead = mono(); }
        if (dead && mono() - t_dead > 2000) end = true;
        if (killed && !dead && mono() - t_kill > KILL_WAIT_MS) { stuck = end = true; event("model_program_stuck pid=%d first_reason=%s", c, why); }
        if (killed || dead) continue;
        if (stop_why) snprintf(why, nwhy, "%s", stop_why);
        else if (mono() - t0 > C.run_limit_s * 1e3) snprintf(why, nwhy, "run_time_limit");
        else if (boot() - mono() - off0 > 100) snprintf(why, nwhy, "phone_slept");
        else if (measured && (S.screen_off || !screen_on())) snprintf(why, nwhy, "screen_off");
        char v[8]; if (why[0]) { killed = true; t_kill = mono(); if (!inject("stuck", v, sizeof v)) kill(c, SIGKILL); }
    }
    if (ln) { line[ln] = 0; fprintf(o, "%s %s\n", K, line); }
    if (!stuck && !dead && !reap(c, &st, KILL_WAIT_MS)) { stuck = true; event("model_program_stuck pid=%d first_reason=closed_its_output", c); }
    if (stuck) { if (stop_why) { snprintf(stop_buf, sizeof stop_buf, "model_program_stuck_after_%s", why); snprintf(why, nwhy, "%s", stop_buf); } else { snprintf(why, nwhy, "model_program_stuck"); stop(why); } } // the memory and the chip are still taken: no further run
    for (double e = mono() + 6e3; !why[0] && (fr_pid || fr_next[0]) && mono() < e; ) { front_poll(); tick(); }
    if (boot() - mono() - off0 > 100 && (!why[0] || !strcmp(why, "screen_off"))) snprintf(why, nwhy, "phone_slept"); // also a sleep at the very end
    sh->child = 0; close(p[0]); fflush(o); fsync(fileno(o)); fclose(o); if (smp) { fflush(smp); fdatasync(fileno(smp)); }
    if (!why[0] && (!WIFEXITED(st) || WEXITSTATUS(st) || !done)) snprintf(why, nwhy, "program_failed_status_%d", st);
    return !why[0];
}

static void phone_state(int no) { // what else could draw power: recorded, not changed
    char f[320]; snprintf(f, sizeof f, "%s/%s-phone-state.log", dir, K);
    cmd(20, "{ echo run=%d; for k in airplane_mode_on wifi_on mobile_data bluetooth_on low_power; do echo $k=$(settings get global $k); done; echo location=$(settings get secure location_mode); "
            "for k in screen_brightness screen_brightness_mode screen_off_timeout; do echo $k=$(settings get system $k); done; echo stay_on=$(settings get global stay_on_while_plugged_in); "
            "dumpsys display | grep -oE 'mActiveModeId=[0-9]+| Display Brightness=.*' | head -n 2; echo top_cpu; top -b -n2 -d1 -q -m40 -s1 -o %%CPU,ARGS | tail -n 40 | head -n 8 | cut -c1-90; } 2>&1 | sed 's/^/%s /' >> %s", no, K, f);
}

#define MAXRUN 64
static int supervise(char modes[][16], int nm, int rounds) {
    char why[128] = "", b[1024]; bool ok = true; pid_t parent = getppid(); live = true;
    // 1. cable in: does every mode still work today? (not measured)
    page("#000", "Checking the phone", "<p>Leave the cable <b>in</b>. This takes 4 to 15 minutes.</p>");
    if (settings("save") || settings("apply")) { snprintf(why, sizeof why, "settings_failed"); ok = false; goto fail_before; }
    const double pre_energy[6] = {0, 1, 8, 1, 13, 0}; // two repetitions or more of each
    const double pre_idle[6]   = {0, 2, 0, 0, 0, 0};  // 2 s idle exercises idle drop (>1 s) + wake
    const double * pre = idle_wake ? pre_idle : pre_energy;
    for (int i = 0; i < nm && ok && !no_preflight; i++) { ok = run(i + 1, modes[i], pre, "preflight", why, sizeof why); event("preflight mode=%s ok=%d why=%s", modes[i], ok, why); }
    if (!ok) goto fail_before;
    if (!screen_ok()) { snprintf(why, sizeof why, "screen_off_or_locked"); goto fail_before; }
    for (double e = boot() + C.ready_cool_limit_s * 1e3; S.bat > C.start_max_mc && boot() < e && !stop_why; ) { tick(); if (!screen_on()) screen_back(); } // cool while time is free
    // 2. wait for the cable to go
    if (!stop_why) {
        page("#ffd54a", "Ready: unplug the cable now", "<p>Then put the phone down on a hard table, screen up, and do not touch it.</p><p>The screen turns black with grey text a few seconds after you unplug. That means it has started.</p>");
        event("waiting_for_unplug level=%d battery_mc=%ld", S.f.level, S.bat); buzz(2);
        double e = boot() + C.unplug_limit_s * 1e3, since = 0, sum = 0; int n = 0; bool told = false;
        for (;;) { // out means: no power comes in AND none runs out through a cable that is still there
            tick(); if (stop_why) break;
            if (!screen_on()) { screen_back(); since = 0; continue; }
            if (S.power == IN) since = 0; else if (S.power == OUT && !since) { since = mono(); sum = 0; n = 0; } else if (S.power == OUT && S.ua != NOVAL) { sum += (double) S.ua; n++; }
            if (since && n && mono() - since > C.stable_s * 1e3) { if (sum / n > -LEAK_UA) break; if (!told) event("no_start mean_ua=%.0f: power leaves the phone, cable still in?", sum / n); told = true; since = 0; }
            if (boot() > e) { stop("cable_never_unplugged"); break; }
        }
    }
    if (stop_why) { snprintf(why, sizeof why, "%s", stop_why); goto fail_before; }
    // 3. the runs, in the order of order.h
    event("unplugged level=%d battery_mc=%ld charge_uah=%lld", S.f.level, S.bat, (long long) S.uah); need_out = true; buzz(1);
    t_total = boot() + C.total_limit_s * 1e3;
    char plan[MAXRUN][16]; int np = 0, good = 0, failed = 0; const int want = nm * rounds;
    int ord[ORDER_MAX]; order_make(nm, rounds, ord); b[0] = 0;
    for (np = 0; np < want; np++) { strcpy(plan[np], modes[ord[np]]); snprintf(b + strlen(b), sizeof b - strlen(b), "%s%s", np ? "," : "", plan[np]); }
    event("order runs=%s", b);
    for (int i = 0; i < np && !stop_why; i++) {
        run_no = 0; const double w0 = boot();
        if (!screen_back()) break;
        if (rehearse && !i) { // the person tries the one thing that must not hurt a real test: a press on the power button
            page("#000", "Press the power button once", "<p>Now, please. The screen goes dark and must come back by itself.</p><p>Do nothing else yet, and leave the cable out.</p>"); event("press_the_power_button"); leak_reset();
            for (double e = mono() + 180e3; mono() < e && !stop_why; ) { idle_tick(); if (!screen_on()) { screen_back(); wait_s(10); break; } }
            if (stop_why) break;
        }
        snprintf(b, sizeof b, "<p>Run %d of %d.</p><p>Leave the phone alone and the cable out. Do not press any button.</p><p>It buzzes and the screen turns <b>green</b> when it is finished, or <b>red</b> if it had to stop.</p>%s", i + 1, np, rehearse ? "<p><b>REHEARSAL: wait 4 minutes, then plug the cable in.</b> The screen must turn red.</p>" : "");
        page("#000", "Battery test running", b); phone_state(i + 1); leak_reset();
        if (getppid() != parent && parent > 0) { event("watchdog_lost"); parent = 0; } // the runner still restores by itself
        while (S.bat > C.start_max_mc && boot() - w0 < C.cool_limit_s * 1e3 && !stop_why) { idle_tick(); if (!screen_on()) screen_back(); }
        if (S.bat > C.start_max_mc + C.start_slack_mc) stop("too_hot_to_start");
        if (stop_why) break;
        wait_s(test ? 1 : 15); // nothing loaded, page still: the bare idle draw just before the load
        if (!stop_why && !screen_on() && screen_back()) wait_s(15);
        if (stop_why) break;
        run_no = i + 1; const double off = boot() - mono();
        event("run_start n=%d mode=%s start_mc=%ld in_band=%d waited_s=%.0f level=%d charge_uah=%lld memavail_kb=%ld plugged=%d", run_no, plan[i], S.bat, S.bat <= C.start_max_mc, (boot() - w0) / 1e3, S.f.level, (long long) S.uah, S.mem, S.f.plugged);
        const bool k = run(run_no, plan[i], C.phases, "run", why, sizeof why);
        event("run_end n=%d mode=%s valid=%d why=%s end_mc=%ld level=%d slept_ms=%.0f covered=%d", run_no, plan[i], k, k ? "-" : why, S.bat, S.f.level, boot() - mono() - off, covered);
        if (k) good++; else if (!stop_why && ++failed <= 3 && np < MAXRUN) strcpy(plan[np++], plan[i]); // one more try at the end
        else if (!stop_why) stop("too_many_failed_runs");
        run_no = 0;
    }
    run_no = 0; t_total = 0; need_out = live = false;
    const int rr = settings("restore");
    event("end good=%d wanted=%d reason=%s settings_restored=%d", good, want, stop_why ? stop_why : "finished", rr == 0); sh->clean = 1;
    const bool all = good >= want;
    snprintf(b, sizeof b, "<p>%d of %d runs are good and saved.</p><p><b>Plug the cable back in.</b></p>%s%s%s", good, want, all ? "" : "<p>Reason: ", all ? "" : stop_why ? plain(stop_why) : "some runs failed", rr ? "<p>The screen settings could not be put back. Tell the person who gave you this test.</p>" : "");
    if (rehearse && stop_why && !strcmp(stop_why, "power_returned")) snprintf(b + strlen(b), sizeof b - strlen(b), "<p>This was the rehearsal: <b>red is right</b>.</p>");
    final_sign(all, all ? "Finished" : "Stopped early", b);
    return all ? 0 : 1;
fail_before:
    need_out = live = false;
    if (stop_why && !why[0]) snprintf(why, sizeof why, "%s", stop_why);
    settings("restore"); event("end good=0 wanted=%d reason=%s", nm * rounds, why); sh->clean = 1;
    snprintf(b, sizeof b, "<p>Nothing was measured. You do not need to unplug.</p><p>Reason: %s.</p>", plain(why)); final_sign(false, "The test did not start", b);
    return 1;
}

static int probe(double s, double hz) {
    printf("boot_ms,current_ua,counter_uah,vbat_mv,status,plugged,level,fw_mv,fw_counter,battery_mc,read_ms\n");
    for (double e = boot() + s * 1e3; boot() < e; usleep((useconds_t) (1e6 / hz))) { const double t = boot(); int64_t a = prop(2), q = prop(1), st = prop(6); long v = num(zvbat); fw_t f = framework();
        printf("%.0f,%lld,%lld,%ld,%lld,%d,%d,%d,%d,%ld,%.1f\n", t, (long long) a, (long long) q, v, (long long) st, f.plugged, f.level, f.mv, f.counter, num(zbat), boot() - t); fflush(stdout); }
    return 0;
}
static int usage(const char * w) { fprintf(stderr, "battery-run: %s\nREAL: battery-run [--dir DIR] [--idle-wake] --modes cpu,gpu,npu,npu-lowclock,npu-idle [--rounds N]\nREHEARSAL: battery-run --rehearsal --modes ...\nTEST: battery-run --test [--dir DIR] [--idle-wake] --modes ... [--rounds N] [--phases ...] [--total S] [--sign S] [--band MILLI_C] [--full] [--no-preflight]\nprobe: battery-run --probe S HZ\n", w); return 2; }

int main(int argc, char ** argv) {
    char modes[8][16]; int nm = 0, rounds = 0; bool full = false; const char * phases = NULL, * total = NULL, * sign = NULL, * band = NULL;
    zones(); const bool detached = argc > 2 && !strcmp(argv[1], "--detached"); // second stage, see below
    if (detached) { snprintf(dir, sizeof dir, "%s", argv[2]); argv += 2; argc -= 2; }
    else if (!binder_open()) { fprintf(stderr, "battery service not reachable\n"); return 3; }
    if (argc == 4 && !strcmp(argv[1], "--probe")) return probe(atof(argv[2]), atof(argv[3]));
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--test")) { test = true; K = "TEST"; continue; }
        if (!strcmp(argv[i], "--rehearsal")) { rehearse = true; K = "REHEARSAL"; continue; }
        if (!strcmp(argv[i], "--full")) { full = true; continue; }
        if (!strcmp(argv[i], "--no-preflight")) { no_preflight = true; continue; }
        if (!strcmp(argv[i], "--idle-wake")) { idle_wake = true; continue; }
        if (i + 1 >= argc) return usage(argv[i]);
        const char * a = argv[i], * v = argv[++i];
        if (!strcmp(a, "--modes")) { char t[128]; snprintf(t, sizeof t, "%s", v); for (char * s = strtok(t, ", "); s; s = strtok(NULL, ", ")) {
            if (strcmp(s, "cpu") && strcmp(s, "gpu") && strcmp(s, "npu") && strcmp(s, "npu-lowclock") && strcmp(s, "npu-idle") && strcmp(s, "split-cpu") && strcmp(s, "split-gpu")) return usage("unknown mode"); if (nm == 8) return usage("too many modes"); snprintf(modes[nm++], 16, "%s", s); } }
        else if (!strcmp(a, "--dir")) snprintf(base_dir, sizeof base_dir, "%s", v);
        else if (!strcmp(a, "--prompt")) prompt_path = v;
        else if (!strcmp(a, "--reply")) reply_n = atoi(v);
        else if (!strcmp(a, "--rounds")) rounds = atoi(v); else if (!strcmp(a, "--phases")) phases = v; else if (!strcmp(a, "--total")) total = v; else if (!strcmp(a, "--sign")) sign = v; else if (!strcmp(a, "--band")) band = v;
        else return usage(a);
    }
    if (!prompt_path) prompt_path = idle_wake ? "prompts/p40.txt" : "prompts/p600.txt";
    if (reply_n < 1) reply_n = idle_wake ? 40 : 150;
    if (!test && (phases || total || sign || band || full || no_preflight)) return usage("this option needs --test");
    char inj[320]; if (!test && !access(bpath(inj, sizeof inj, "TEST-inject"), F_OK)) return usage("TEST-inject is still there: delete it before a real run");
    if (test && rehearse) return usage("--test or --rehearsal, not both");
    if (!nm) return usage("no --modes");
    C = idle_wake ? (test && !full ? TEST_IDLE : REAL_IDLE) : (test && !full ? TEST : REAL);
    if (full) { C.sign_s = TEST.sign_s; C.stable_s = TEST.stable_s; C.min_level = TEST.min_level; } if (rehearse) C.min_level = 40; if (rounds < 1) rounds = 3; if (nm * rounds > MAXRUN - 4) return usage("too many runs");
    if (phases) {
        if (idle_wake) { if (sscanf(phases, "%lf,%lf", &C.phases[0], &C.phases[1]) != 2) return usage("--phases"); }
        else if (sscanf(phases, "%lf,%lf,%lf,%lf,%lf,%lf", &C.phases[0], &C.phases[1], &C.phases[2], &C.phases[3], &C.phases[4], &C.phases[5]) != 6) return usage("--phases");
    }
    if (total) C.total_limit_s = atoi(total);
    if (sign) C.sign_s = atoi(sign);
    if (band) C.start_max_mc = atoi(band);

    // refuse early, while a computer is still there to read it
    char lp[320]; const int lock = open(bpath(lp, sizeof lp, "lock"), O_RDWR | O_CREAT | O_CLOEXEC, 0644); if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB)) { fprintf(stderr, "battery-run: a test is already running\n"); return 4; }
    char b[256], p[320]; if (detached) goto stage2;
    sample();
    if (S.bat <= 0 || S.ua == NOVAL || S.uah == NOVAL || S.vbat <= 0 || S.f.plugged < 0 || S.f.level < 0) { fprintf(stderr, "battery-run: battery readings missing\n"); return 3; }
    if (stop_why) { fprintf(stderr, "battery-run: refused: %s\n", stop_why); return 5; }
    if (S.f.level < C.min_level) { fprintf(stderr, "battery-run: battery at %d%%, needs %d%%\n", S.f.level, C.min_level); return 5; }
    long need = 7000000; for (int i = 0; i < nm; i++) if (!strncmp(modes[i], "split", 5)) need = 9000000; // two copies loaded: about 6 GB
    if (S.mem < need) { fprintf(stderr, "battery-run: only %ld MB of memory available, needs %ld\n", S.mem / 1000, need / 1000); return 5; }
    if (!screen_ok()) { fprintf(stderr, "battery-run: the screen is off or locked: unlock the phone first\n"); return 5; }

    time_t t = time(NULL); struct tm m; localtime_r(&t, &m); strftime(b, sizeof b, "%Y%m%d-%H%M%S", &m); snprintf(dir, sizeof dir, "%s/logs/%s-%s", base_dir, K, b);
    char ld[320]; mkdir(bpath(ld, sizeof ld, "logs"), 0777); if (mkdir(dir, 0777)) { perror(dir); return 2; }
stage2:
    snprintf(p, sizeof p, "%s/%s-events.log", dir, K); ev = fopen(p, "ae"); snprintf(p, sizeof p, "%s/%s-samples.csv", dir, K); smp = fopen(p, "ae"); if (!ev || !smp) { perror(p); return 2; }
    if (!detached) {
    fprintf(smp, "kind,boot_ms,mono_ms,run,current_ua,charge_uah,vbat_mv,status,plugged,level,fw_mv,battery_mc,skin_mc,cpu_mc,gpu_mc,nsp_mc,memavail_kb\n"); fflush(smp);
    snprintf(b, sizeof b, "%s", ""); for (int i = 0; i < nm; i++) { strcat(b, i ? "," : ""); strcat(b, modes[i]); }
    char phs[128]; if (idle_wake) snprintf(phs, sizeof phs, "%g,%g", C.phases[0], C.phases[1]); else snprintf(phs, sizeof phs, "%g,%g,%g,%g,%g,%g", C.phases[0], C.phases[1], C.phases[2], C.phases[3], C.phases[4], C.phases[5]);
    event("begin kind=%s protocol=%s modes=%s rounds=%d phases=%s start_max_mc=%d total_limit_s=%d level=%d battery_mc=%ld prompt=%s reply=%d", K, idle_wake ? "idle-wake" : "energy", b, rounds, phs, C.start_max_mc, C.total_limit_s, S.f.level, S.bat, prompt_path, reply_n);
    printf("%s\n", dir); fflush(stdout);

    // detach from adb: own session, no terminal, no inherited pipes
    signal(SIGPIPE, SIG_IGN); signal(SIGHUP, SIG_IGN);
        if (fork()) _exit(0);
        setsid(); int n = open("/dev/null", O_RDWR); dup2(n, 0); dup2(n, 1); dup2(n, 2);
        char * av[40]; int k = 0; av[k++] = argv[0]; av[k++] = "--detached"; av[k++] = dir; for (int i = 1; i < argc && k < 39; i++) av[k++] = argv[i];
        av[k] = NULL; close(lock); execv("/proc/self/exe", av); _exit(127); // binder must not be used after a fork: start afresh
    }
    char rp[320], pp[320]; unlink(bpath(rp, sizeof rp, "result-page")); bpath(pp, sizeof pp, "pid");
    sh = mmap(NULL, sizeof *sh, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0); beat();
    const pid_t sup = fork();
    if (sup == 0) {
        setsid(); prctl(PR_SET_NAME, "battery-sup"); if (!binder_open()) _exit(3); sample();
        struct sigaction sa = {0}; sa.sa_handler = on_sig; sigaction(SIGTERM, &sa, NULL); sigaction(SIGINT, &sa, NULL);
        const int f = open(pp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644); dprintf(f, "%d\n", getpid()); close(f);
        const int rc = supervise(modes, nm, rounds); event("exit rc=%d", rc); unlink(pp); _exit(rc);
    }
    prctl(PR_SET_NAME, "battery-dog"); signal(SIGTERM, SIG_IGN); signal(SIGINT, SIG_IGN); // the watchdog
    fclose(smp); smp = NULL; int st; bool hung = false;
    for (int hot = 0; ; ) {
        usleep(500000); if (waitpid(sup, &st, WNOHANG) == sup) break;
        const double quiet = mono() - sh->beat; // in time the phone was awake
        if (quiet > HANG_MS) { hung = true; kill(sup, SIGKILL); if (!reap(sup, &st, KILL_WAIT_MS)) event("watchdog supervisor_ignores_kill"); break; }
        if (quiet > 2000 && sh->child > 0) { // the runner does not look: watch the heat in its place
            const long t = battery_mc(NULL); hot = t >= HEAT_LIMIT_MC ? BAD_MAX : t <= 0 ? hot + 1 : 0;
            if (hot >= BAD_MAX) { event("watchdog_heat_stop battery_mc=%ld", t); kill(sh->child, SIGKILL); sh->child = 0; }
        } else hot = 0;
    }
    if (sh->child > 0) kill(sh->child, SIGKILL);
    if (!sh->clean) {
        event("watchdog supervisor_%s status=%d", hung ? "hung" : "died", st); const int r = settings("restore");
        event("end good=-1 wanted=%d reason=watchdog settings_restored=%d", nm * rounds, r == 0); binder_open(); // first use in this process
        struct sigaction sa = {0}; sa.sa_handler = on_sig; sigaction(SIGTERM, &sa, NULL); // from here on stop.sh talks to this process
        const int f = open(pp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644); dprintf(f, "%d\n", getpid()); close(f);
        final_sign(false, "Stopped early", "<p>The test program broke down. Runs that had finished are saved.</p><p><b>Plug the cable back in.</b></p>"); unlink(pp);
    }
    event("watchdog_exit"); return 0;
}
