/* Video capture for `use rt` in native programs: cameras, video files and network streams (RTSP, HTTP, ...) read
   through an ffmpeg process as raw RGB frames on a pipe. A reader thread keeps only the newest frame, so latency
   never builds up when the program is slower than the source; frames that were replaced before being taken are
   counted as dropped. Included at the end of apsi_tensor.c.
     __rt_cap_open(args, width, height, every_frame) -> handle   (args: the ffmpeg command line)
     __rt_cap_read(handle, timeout_s)       -> [frame or none, t_ns, ended, dropped]
     __rt_cap_close(handle)
     __rt_run(args)                         -> [exit code, output text]   (stdout and stderr together; for probes)
     __rt_exec(args)                        -> exit code  (the program in the foreground, on this one's terminal) */
#define RT_CAPS 16
typedef struct {
    int used, ended, closing, lossless;
    int64_t w, h, bytes, seq, taken, t_ns, dropped;
    uint8_t *buf[2]; int latest, have;
#ifdef _WIN32
    HANDLE proc, rd, thread; CRITICAL_SECTION mu; CONDITION_VARIABLE cv;
#else
    pid_t pid; int fd; pthread_t thread; pthread_mutex_t mu; pthread_cond_t cv;
#endif
} RtCap;
static RtCap rt_caps[RT_CAPS];

static char **rt_argv(AV list, int *count) {
    AV l = list; int64_t n = a_len(l);
    char **argv = (char **)calloc((size_t)n + 1, sizeof(char *));
    for (int64_t i = 0; i < n; i++) {
        AV s = a_to_str(a_getitem(l, a_int(i)));
        argv[i] = strdup(STR(s)->s);
    }
    *count = (int)n;
    return argv;
}
static void rt_argv_free(char **argv, int n) { for (int i = 0; i < n; i++) free(argv[i]); free(argv); }

#ifdef _WIN32
static char *rt_cmdline(char **argv, int n) {        /* Windows quoting rules for CreateProcess */
    size_t cap = 16; for (int i = 0; i < n; i++) cap += strlen(argv[i]) * 2 + 3;
    char *s = (char *)malloc(cap), *p = s;
    for (int i = 0; i < n; i++) {
        if (i) *p++ = ' ';
        *p++ = '"';
        int bs = 0;
        for (const char *c = argv[i]; *c; c++) {
            if (*c == '\\') { bs++; continue; }
            if (*c == '"') { for (int k = 0; k < bs * 2 + 1; k++) *p++ = '\\'; bs = 0; *p++ = '"'; continue; }
            for (int k = 0; k < bs; k++) *p++ = '\\';
            bs = 0; *p++ = *c;
        }
        for (int k = 0; k < bs * 2; k++) *p++ = '\\';
        *p++ = '"';
    }
    *p = 0;
    return s;
}
static int rt_spawn(char **argv, int n, HANDLE *proc, HANDLE *rd, int merge_err) {
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE r, w;
    if (!CreatePipe(&r, &w, &sa, 1 << 20)) return 0;
    SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si; PROCESS_INFORMATION pi; memset(&si, 0, sizeof si); si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES; si.hStdOutput = w;
    si.hStdError = merge_err ? w : GetStdHandle(STD_ERROR_HANDLE); si.hStdInput = NULL;
    char *cmd = rt_cmdline(argv, n);
    BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    free(cmd); CloseHandle(w);
    if (!ok) { CloseHandle(r); return 0; }
    CloseHandle(pi.hThread);
    *proc = pi.hProcess; *rd = r;
    return 1;
}
static int64_t rt_read_full(RtCap *c, uint8_t *dst, int64_t n) {
    int64_t got = 0;
    while (got < n) {
        DWORD k = 0; DWORD want = (DWORD)((n - got) > (1 << 30) ? (1 << 30) : (n - got));
        if (!ReadFile(c->rd, dst + got, want, &k, NULL) || k == 0) break;
        got += k;
    }
    return got;
}
#define RT_LOCK(c) EnterCriticalSection(&(c)->mu)
#define RT_UNLOCK(c) LeaveCriticalSection(&(c)->mu)
#define RT_SIGNAL(c) WakeAllConditionVariable(&(c)->cv)
#else
#include <spawn.h>
#include <sys/wait.h>
#include <signal.h>
#include <errno.h>
extern char **environ;
static int rt_spawn(char **argv, int n, pid_t *pid, int *rd, int merge_err) {
    (void)n;
    int p[2];
    if (pipe(p) != 0) return 0;
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    if (merge_err) posix_spawn_file_actions_adddup2(&fa, p[1], 2);
    posix_spawn_file_actions_addclose(&fa, p[0]);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", 0, 0);
    int rc = posix_spawnp(pid, argv[0], &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(p[1]);
    if (rc != 0) { close(p[0]); return 0; }
    *rd = p[0];
    return 1;
}
static int64_t rt_read_full(RtCap *c, uint8_t *dst, int64_t n) {
    int64_t got = 0;
    while (got < n) {
        ssize_t k = read(c->fd, dst + got, (size_t)(n - got));
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        got += k;
    }
    return got;
}
#define RT_LOCK(c) pthread_mutex_lock(&(c)->mu)
#define RT_UNLOCK(c) pthread_mutex_unlock(&(c)->mu)
#define RT_SIGNAL(c) pthread_cond_broadcast(&(c)->cv)
#endif

#ifdef _WIN32
static DWORD WINAPI rt_cap_reader(LPVOID p) {
#else
static void *rt_cap_reader(void *p) {
#endif
    RtCap *c = (RtCap *)p;
    for (;;) {
        RT_LOCK(c);
        while (c->lossless && c->seq > c->taken && !c->closing) {   /* every frame: wait until the last one was taken */
#ifdef _WIN32
            SleepConditionVariableCS(&c->cv, &c->mu, 50);
#else
            struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); ts.tv_nsec += 50000000;
            if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
            pthread_cond_timedwait(&c->cv, &c->mu, &ts);
#endif
        }
        int w = c->have ? 1 - c->latest : 0; int stop = c->closing; RT_UNLOCK(c);
        if (stop) break;
        if (rt_read_full(c, c->buf[w], c->bytes) < c->bytes) break;
        RT_LOCK(c);
        if (c->seq > c->taken) c->dropped++;              /* the newest frame replaces one nobody took */
        c->latest = w; c->have = 1; c->seq++; c->t_ns = mono_ns();
        RT_SIGNAL(c); RT_UNLOCK(c);
    }
    RT_LOCK(c); c->ended = 1; RT_SIGNAL(c); RT_UNLOCK(c);
    return 0;
}

BI(tb_rt_cap_open) {
    UNUSED;
    a_need(A_PERM_FFI, "rt.camera / rt.stream (runs ffmpeg)");
    int slot = -1; for (int i = 0; i < RT_CAPS; i++) if (!rt_caps[i].used) { slot = i; break; }
    if (slot < 0) a_error("RuntimeError", "rt: too many video sources open at once (16)");
    RtCap *c = &rt_caps[slot]; memset(c, 0, sizeof *c);
    c->w = rt_int(a[1]); c->h = rt_int(a[2]); c->bytes = c->w * c->h * 3;
    c->lossless = n > 3 && a[3].t == T_BOOL ? a[3].i != 0 : 0;
    if (c->w <= 0 || c->h <= 0) a_error("ValueError", "rt: the frame size is not known");
    int argc_; char **argv = rt_argv(a[0], &argc_);
#ifdef _WIN32
    int ok = rt_spawn(argv, argc_, &c->proc, &c->rd, 0);
#else
    int ok = rt_spawn(argv, argc_, &c->pid, &c->fd, 0);
#endif
    rt_argv_free(argv, argc_);
    if (!ok) a_error("RuntimeError", "rt: could not start ffmpeg; install it (Windows: winget install ffmpeg, Linux: apt install ffmpeg, macOS: brew install ffmpeg) or put it on PATH");
    c->buf[0] = (uint8_t *)malloc((size_t)c->bytes); c->buf[1] = (uint8_t *)malloc((size_t)c->bytes);
    c->used = 1;
#ifdef _WIN32
    InitializeCriticalSection(&c->mu); InitializeConditionVariable(&c->cv);
    c->thread = CreateThread(NULL, 0, rt_cap_reader, c, 0, NULL);
#else
    pthread_mutex_init(&c->mu, NULL); pthread_cond_init(&c->cv, NULL);
    pthread_create(&c->thread, NULL, rt_cap_reader, c);
#endif
    return a_int(slot);
}
static RtCap *rt_cap_get(AV h) {
    int64_t i = rt_int(h);
    if (i < 0 || i >= RT_CAPS || !rt_caps[i].used) a_error("ValueError", "rt: this video source is closed");
    return &rt_caps[i];
}
typedef struct { const uint8_t *b; float *r; int64_t n, per; } RtConv;
static void rt_conv_part(void *p, int64_t q) {
    RtConv *C = (RtConv *)p; int64_t i0 = q * C->per, i1 = i0 + C->per; if (i1 > C->n) i1 = C->n;
    for (int64_t i = i0; i < i1; i++) C->r[i] = (float)C->b[i];
}
BI(tb_rt_cap_read) {
    UNUSED;
    RtCap *c = rt_cap_get(a[0]);
    double timeout = n > 1 ? rt_num(a[1]) : 1.0;
    int64_t deadline = mono_ns() + (int64_t)(timeout * 1e9);
    int64_t sh[3] = {c->h, c->w, 3};
    ATensor *o = NULL; int64_t t = 0; int ended = 0;
    uint8_t *tmp = NULL;
    RT_LOCK(c);
    while (c->seq == c->taken && !c->ended) {
        int64_t left = deadline - mono_ns();
        if (left <= 0) break;
#ifdef _WIN32
        SleepConditionVariableCS(&c->cv, &c->mu, (DWORD)(left / 1000000 + 1));
#else
        struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
        int64_t ns = ts.tv_nsec + (left < 50000000 ? left : 50000000);
        ts.tv_sec += ns / 1000000000; ts.tv_nsec = ns % 1000000000;
        pthread_cond_timedwait(&c->cv, &c->mu, &ts);
#endif
    }
    if (c->seq > c->taken) {
        tmp = (uint8_t *)malloc((size_t)c->bytes);
        memcpy(tmp, c->buf[c->latest], (size_t)c->bytes);  /* copy out quickly; convert outside the lock */
        c->taken = c->seq; t = c->t_ns;
        RT_SIGNAL(c);                                     /* room for the reader (every-frame mode) */
    }
    ended = c->ended && c->seq == c->taken;
    int64_t dropped = c->dropped;
    RT_UNLOCK(c);
    AV fr = A_NONE;
    if (tmp) {
        o = t_new(DT_F32, 3, sh);
        RtConv cv = {tmp, (float *)o->p, c->bytes, 0};
        int64_t parts = c->bytes > (1 << 18) ? a_threads() * 2 : 1; if (parts < 1) parts = 1;
        cv.per = (c->bytes + parts - 1) / parts;
        if (parts > 1) a_parallel(rt_conv_part, &cv, parts); else rt_conv_part(&cv, 0);   /* bytes to floats on every core */
        free(tmp);
        fr = a_obj(o);
    }
    int sp = a_ntmp; A_PUSH(fr);
    AV it[4] = {fr, a_int(t), a_bool(ended && !tmp), a_int(dropped)};
    AV out = a_list(4, it);
    a_ntmp = sp;
    return out;
}
BI(tb_rt_cap_close) {
    UNUSED;
    int64_t i = rt_int(a[0]);
    if (i < 0 || i >= RT_CAPS || !rt_caps[i].used) return A_NONE;
    RtCap *c = &rt_caps[i];
    RT_LOCK(c); c->closing = 1; RT_SIGNAL(c); RT_UNLOCK(c);
#ifdef _WIN32
    TerminateProcess(c->proc, 0);
    WaitForSingleObject(c->thread, 2000); CloseHandle(c->thread); CloseHandle(c->rd);
    WaitForSingleObject(c->proc, 2000); CloseHandle(c->proc);
    DeleteCriticalSection(&c->mu);
#else
    kill(c->pid, SIGTERM);
    pthread_join(c->thread, NULL); close(c->fd);
    int st; waitpid(c->pid, &st, 0);
    pthread_mutex_destroy(&c->mu); pthread_cond_destroy(&c->cv);
#endif
    free(c->buf[0]); free(c->buf[1]);
    c->used = 0;
    return A_NONE;
}
BI(tb_rt_run) {               /* a short helper process (ffprobe, ffmpeg -list_devices): its exit code and output */
    UNUSED;
    a_need(A_PERM_FFI, "rt.camera / rt.stream (runs ffmpeg)");
    int argc_; char **argv = rt_argv(a[0], &argc_);
    RtCap c; memset(&c, 0, sizeof c);
#ifdef _WIN32
    int ok = rt_spawn(argv, argc_, &c.proc, &c.rd, 1);
#else
    int ok = rt_spawn(argv, argc_, &c.pid, &c.fd, 1);
#endif
    rt_argv_free(argv, argc_);
    if (!ok) { AV it[2] = {a_int(-1), a_str("")}; return a_list(2, it); }
    size_t cap = 4096, len = 0; char *s = (char *)malloc(cap);
    for (;;) {
        if (len + 4096 > cap) { cap *= 2; s = (char *)realloc(s, cap); }
#ifdef _WIN32
        DWORD k = 0; if (!ReadFile(c.rd, s + len, 4096, &k, NULL) || k == 0) break;
#else
        ssize_t k = read(c.fd, s + len, 4096); if (k < 0 && errno == EINTR) continue; if (k <= 0) break;
#endif
        len += (size_t)k;
        if (len > (64u << 20)) break;
    }
    s[len] = 0;
    int code;
#ifdef _WIN32
    CloseHandle(c.rd); WaitForSingleObject(c.proc, 10000); DWORD ec = 0; GetExitCodeProcess(c.proc, &ec); CloseHandle(c.proc); code = (int)ec;
#else
    close(c.fd); int st = 0; waitpid(c.pid, &st, 0); code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
    AV txt = a_str(s); free(s);
    int sp = a_ntmp; A_PUSH(txt);
    AV it[2] = {a_int(code), txt};
    AV out = a_list(2, it);
    a_ntmp = sp;
    return out;
}

/* a long-running helper process with both pipes (the Python bridge of pyimport in native programs):
     __rt_spawn(args) -> handle (-1: it did not start)   its standard error stays the program's
     __rt_write(handle, text)    __rt_readline(handle) -> the next line (without "\n"), none at the end
     __rt_kill(handle) */
#define RT_PROCS 64
typedef struct {
    int used;
#ifdef _WIN32
    HANDLE proc, rd, wr;
#else
    pid_t pid; int rd, wr;
#endif
    char *buf; size_t len, cap;
} RtProc;
static RtProc rt_procs[RT_PROCS];
BI(tb_rt_spawn) {
    UNUSED;
    a_need(A_PERM_FFI, "pyimport() of a Python library in a native program (runs Python)");
    int k = -1; for (int i = 0; i < RT_PROCS; i++) if (!rt_procs[i].used) { k = i; break; }
    if (k < 0) a_error("RuntimeError", "too many helper processes");
    int argc_; char **argv = rt_argv(a[0], &argc_);
    RtProc *c = &rt_procs[k]; memset(c, 0, sizeof *c);
    int ok = 0;
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE or_, ow, ir, iw;
    if (CreatePipe(&or_, &ow, &sa, 1 << 20)) {
        if (CreatePipe(&ir, &iw, &sa, 1 << 20)) {
            SetHandleInformation(or_, HANDLE_FLAG_INHERIT, 0); SetHandleInformation(iw, HANDLE_FLAG_INHERIT, 0);
            STARTUPINFOA si; PROCESS_INFORMATION pi; memset(&si, 0, sizeof si); si.cb = sizeof si;
            si.dwFlags = STARTF_USESTDHANDLES; si.hStdOutput = ow; si.hStdInput = ir; si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
            char *cmd = rt_cmdline(argv, argc_);
            ok = CreateProcessA(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi) ? 1 : 0;
            free(cmd); CloseHandle(ow); CloseHandle(ir);
            if (ok) { CloseHandle(pi.hThread); c->proc = pi.hProcess; c->rd = or_; c->wr = iw; }
            else { CloseHandle(or_); CloseHandle(iw); }
        } else { CloseHandle(or_); CloseHandle(ow); }
    }
#else
    int po[2], pin[2];
    if (pipe(po) == 0) {
        if (pipe(pin) == 0) {
            posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
            posix_spawn_file_actions_adddup2(&fa, po[1], 1); posix_spawn_file_actions_adddup2(&fa, pin[0], 0);
            posix_spawn_file_actions_addclose(&fa, po[0]); posix_spawn_file_actions_addclose(&fa, pin[1]);
            int rc = posix_spawnp(&c->pid, argv[0], &fa, NULL, argv, environ);
            posix_spawn_file_actions_destroy(&fa);
            close(po[1]); close(pin[0]);
            if (rc == 0) { ok = 1; c->rd = po[0]; c->wr = pin[1]; } else { close(po[0]); close(pin[1]); }
        } else { close(po[0]); close(po[1]); }
    }
#endif
    rt_argv_free(argv, argc_);
    if (!ok) return a_int(-1);
    c->used = 1;
    return a_int(k);
}
static RtProc *rt_proc(AV h) {
    int k = h.t == T_INT ? (int)h.i : -1;
    if (k < 0 || k >= RT_PROCS || !rt_procs[k].used) a_error("ValueError", "not a running helper process");
    return &rt_procs[k];
}
BI(tb_rt_write) {
    UNUSED;
    RtProc *c = rt_proc(a[0]); AV t = a_is(a[1], O_STR) || a_is(a[1], O_BYTES) ? a[1] : a_to_str(a[1]);
    const char *p = STR(t)->s; size_t n_ = (size_t)STR(t)->len;
    while (n_) {
#ifdef _WIN32
        DWORD k = 0; if (!WriteFile(c->wr, p, (DWORD)(n_ > (1u << 30) ? (1u << 30) : n_), &k, NULL) || k == 0) a_error("BrokenPipeError", "the helper process has ended");
#else
        ssize_t k = write(c->wr, p, n_); if (k < 0 && errno == EINTR) continue; if (k <= 0) a_error("BrokenPipeError", "the helper process has ended");
#endif
        p += k; n_ -= (size_t)k;
    }
    return A_NONE;
}
BI(tb_rt_readline) {
    UNUSED;
    RtProc *c = rt_proc(a[0]);
    for (;;) {
        for (size_t i = 0; i < c->len; i++) if (c->buf[i] == '\n') {
            AV r = a_strn(c->buf, (int64_t)i);
            memmove(c->buf, c->buf + i + 1, c->len - i - 1); c->len -= i + 1;
            return r;
        }
        if (c->len + 65536 > c->cap) { c->cap = c->cap ? c->cap * 2 : 131072; c->buf = (char *)realloc(c->buf, c->cap); }
#ifdef _WIN32
        DWORD k = 0; if (!ReadFile(c->rd, c->buf + c->len, 65536, &k, NULL) || k == 0) break;
#else
        ssize_t k = read(c->rd, c->buf + c->len, 65536); if (k < 0 && errno == EINTR) continue; if (k <= 0) break;
#endif
        c->len += (size_t)k;
    }
    if (c->len) { AV r = a_strn(c->buf, (int64_t)c->len); c->len = 0; return r; }
    return A_NONE;
}
/* __rt_exec(args) -> exit code: a program run with this one's standard input, output and error, waited for
   (apsi_native run: the built program in the foreground; -1 when it did not start) */
BI(tb_rt_exec) {
    UNUSED;
    a_need(A_PERM_FFI, "running another program");
    int argc_; char **argv = rt_argv(a[0], &argc_);
    int code = -1;
    fflush(NULL);
#ifdef _WIN32
    STARTUPINFOA si; PROCESS_INFORMATION pi; memset(&si, 0, sizeof si); si.cb = sizeof si;
    char *cmd = rt_cmdline(argv, argc_);
    if (CreateProcessA(NULL, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        CloseHandle(pi.hThread); WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD ec = 0; GetExitCodeProcess(pi.hProcess, &ec); CloseHandle(pi.hProcess); code = (int)ec;
    }
    free(cmd);
#else
    pid_t pid;
    if (argc_ > 0 && posix_spawnp(&pid, argv[0], NULL, NULL, argv, environ) == 0) {
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        code = WIFEXITED(st) ? WEXITSTATUS(st) : WIFSIGNALED(st) ? 128 + WTERMSIG(st) : -1;
    }
#endif
    rt_argv_free(argv, argc_);
    return a_int(code);
}
/* os.getpid() and os.kill(pid, sig) of native programs (lib/_py/os.apsi) */
BI(tb_os_pid) {
    UNUSED;
#ifdef _WIN32
    return a_int((int64_t)GetCurrentProcessId());
#else
    return a_int((int64_t)getpid());
#endif
}
BI(tb_os_kill) {
    UNUSED;
    a_need(A_PERM_FFI, "os.kill() of a process");
    if (a[0].t != T_INT || a[1].t != T_INT) a_error("TypeError", "os.kill(pid, sig) takes two ints");
#ifdef _WIN32
#ifndef PROCESS_TERMINATE
#define PROCESS_TERMINATE 0x0001
#endif
    if (a[0].i == (int64_t)GetCurrentProcessId()) { fflush(NULL); ExitProcess((UINT)(128 + a[1].i)); }
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)a[0].i);
    if (!h || !TerminateProcess(h, (UINT)(128 + a[1].i))) { if (h) CloseHandle(h); a_error("OSError", "cannot stop the process %lld", (long long)a[0].i); }
    CloseHandle(h);
#else
    fflush(NULL);
    if (kill((pid_t)a[0].i, (int)a[1].i)) a_error("OSError", "cannot signal the process %lld: %s", (long long)a[0].i, strerror(errno));
#endif
    return A_NONE;
}
/* __rt_kill(handle[, wait]) -> exit code: the helper ends (stopped after 0.2 s; with wait: when it ends by itself) */
BI(tb_rt_kill) {
    UNUSED;
    if (a[0].t != T_INT || a[0].i < 0 || a[0].i >= RT_PROCS || !rt_procs[a[0].i].used) return A_NONE;
    RtProc *c = &rt_procs[a[0].i];
    int wait_ = n > 1 && a_truthy(a[1]);
    int64_t code = -1;
#ifdef _WIN32
    CloseHandle(c->wr); WaitForSingleObject(c->proc, wait_ ? INFINITE : 2000);
    DWORD ec = 0;
    if (GetExitCodeProcess(c->proc, &ec) && ec != 259) code = (int64_t)ec; else TerminateProcess(c->proc, 0);
    CloseHandle(c->rd); CloseHandle(c->proc);
#else
    close(c->wr); int st = 0; pid_t got = 0;
    if (wait_) { while ((got = waitpid(c->pid, &st, 0)) < 0 && errno == EINTR) {} }
    else if ((got = waitpid(c->pid, &st, WNOHANG)) == 0) { usleep(200000); if ((got = waitpid(c->pid, &st, WNOHANG)) == 0) { kill(c->pid, SIGTERM); got = waitpid(c->pid, &st, 0); } }
    if (got > 0) code = WIFEXITED(st) ? WEXITSTATUS(st) : WIFSIGNALED(st) ? 128 + WTERMSIG(st) : -1;
    close(c->rd);
#endif
    free(c->buf); c->used = 0;
    return a_int(code);
}
