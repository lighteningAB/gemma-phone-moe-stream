// stand-in for Android's log header, so that the service's JNI library builds on the Mac: log lines go to stdout
#pragma once
#include <cstdarg>
#include <cstdio>
enum { ANDROID_LOG_INFO = 4, ANDROID_LOG_WARN = 5, ANDROID_LOG_ERROR = 6 };
inline int __android_log_write(int p, const char * tag, const char * s) { if (p == 4) { printf("logcat %s: %s\n", tag, s); fflush(stdout); } return 0; }
inline int __android_log_print(int p, const char * tag, const char * f, ...) { char b[4096]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); return __android_log_write(p, tag, b); }
