/* Windows for gfx: a native window (X11 on Linux and the BSDs, Win32 on Windows), keyboard and mouse input, and a
   Vulkan swap chain that a draw is presented to. Included by apsi_vkgfx.c. No toolkit: libX11 is opened at run
   time, so a program without a window never needs it.

   A frame is drawn into the same float (HDR) target as an offscreen draw and copied to the window's image; with an
   sRGB window format the copy also converts linear colours to sRGB (tone-map HDR in the shader first). */

typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceSurfaceSupportKHR)(VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32 *);
typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR *);
typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)(VkPhysicalDevice, VkSurfaceKHR, uint32_t *, VkSurfaceFormatKHR *);
typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)(VkPhysicalDevice, VkSurfaceKHR, uint32_t *, int32_t *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateSwapchainKHR)(VkDevice, const VkSwapchainCreateInfoKHR *, const VkAllocationCallbacks *, VkSwapchainKHR *);
typedef void (VKAPI_PTR *PFN_vkDestroySwapchainKHR)(VkDevice, VkSwapchainKHR, const VkAllocationCallbacks *);
typedef VkResult (VKAPI_PTR *PFN_vkGetSwapchainImagesKHR)(VkDevice, VkSwapchainKHR, uint32_t *, VkImage *);
typedef VkResult (VKAPI_PTR *PFN_vkAcquireNextImageKHR)(VkDevice, VkSwapchainKHR, uint64_t, VkSemaphore, VkFence, uint32_t *);
typedef VkResult (VKAPI_PTR *PFN_vkQueuePresentKHR)(VkQueue, const VkPresentInfoKHR *);
typedef void (VKAPI_PTR *PFN_vkDestroySurfaceKHR)(VkInstance, VkSurfaceKHR, const VkAllocationCallbacks *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateXlibSurfaceKHR)(VkInstance, const VkXlibSurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateWin32SurfaceKHR)(VkInstance, const VkWin32SurfaceCreateInfoKHR *, const VkAllocationCallbacks *, VkSurfaceKHR *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo *, const VkAllocationCallbacks *, VkSemaphore *);
typedef void (VKAPI_PTR *PFN_vkDestroySemaphore)(VkDevice, VkSemaphore, const VkAllocationCallbacks *);
typedef void (VKAPI_PTR *PFN_vkCmdBlitImage)(VkCommandBuffer, VkImage, int32_t, VkImage, int32_t, uint32_t, const VkImageBlit *, int32_t);
typedef VkResult (VKAPI_PTR *PFN_vkDeviceWaitIdle)(VkDevice);
VKF(vkGetPhysicalDeviceSurfaceSupportKHR); VKF(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
VKF(vkGetPhysicalDeviceSurfaceFormatsKHR); VKF(vkGetPhysicalDeviceSurfacePresentModesKHR); VKF(vkCreateSwapchainKHR);
VKF(vkDestroySwapchainKHR); VKF(vkGetSwapchainImagesKHR); VKF(vkAcquireNextImageKHR); VKF(vkQueuePresentKHR);
VKF(vkDestroySurfaceKHR); VKF(vkCreateSemaphore); VKF(vkDestroySemaphore); VKF(vkCmdBlitImage); VKF(vkDeviceWaitIdle);

/* ---- keys by name: the X11 keysym and the Windows virtual-key code */
typedef struct { const char *name; unsigned long xsym; int vk; } GKey;
static const GKey gkeys[] = {
    {"escape", 0xff1b, 0x1B}, {"enter", 0xff0d, 0x0D}, {"space", 0x20, 0x20}, {"tab", 0xff09, 0x09},
    {"backspace", 0xff08, 0x08}, {"left", 0xff51, 0x25}, {"up", 0xff52, 0x26}, {"right", 0xff53, 0x27},
    {"down", 0xff54, 0x28}, {"shift", 0xffe1, 0x10}, {"ctrl", 0xffe3, 0x11}, {"alt", 0xffe9, 0x12},
    {"f1", 0xffbe, 0x70}, {"f2", 0xffbf, 0x71}, {"f3", 0xffc0, 0x72}, {"f4", 0xffc1, 0x73}, {"f5", 0xffc2, 0x74},
    {"f6", 0xffc3, 0x75}, {"f7", 0xffc4, 0x76}, {"f8", 0xffc5, 0x77}, {"f9", 0xffc6, 0x78}, {"f10", 0xffc7, 0x79},
    {"f11", 0xffc8, 0x7A}, {"f12", 0xffc9, 0x7B}, {"delete", 0xffff, 0x2E}, {"home", 0xff50, 0x24},
    {"end", 0xff57, 0x23}, {"pageup", 0xff55, 0x21}, {"pagedown", 0xff56, 0x22},
    {"a", 'a', 'A'}, {"b", 'b', 'B'}, {"c", 'c', 'C'}, {"d", 'd', 'D'}, {"e", 'e', 'E'}, {"f", 'f', 'F'},
    {"g", 'g', 'G'}, {"h", 'h', 'H'}, {"i", 'i', 'I'}, {"j", 'j', 'J'}, {"k", 'k', 'K'}, {"l", 'l', 'L'},
    {"m", 'm', 'M'}, {"n", 'n', 'N'}, {"o", 'o', 'O'}, {"p", 'p', 'P'}, {"q", 'q', 'Q'}, {"r", 'r', 'R'},
    {"s", 's', 'S'}, {"t", 't', 'T'}, {"u", 'u', 'U'}, {"v", 'v', 'V'}, {"w", 'w', 'W'}, {"x", 'x', 'X'},
    {"y", 'y', 'Y'}, {"z", 'z', 'Z'}, {"0", '0', '0'}, {"1", '1', '1'}, {"2", '2', '2'}, {"3", '3', '3'},
    {"4", '4', '4'}, {"5", '5', '5'}, {"6", '6', '6'}, {"7", '7', '7'}, {"8", '8', '8'}, {"9", '9', '9'},
    {NULL, 0, 0}};
#define GKEYS (sizeof gkeys / sizeof gkeys[0])

typedef struct {
    int used, closed, w, h, vsync, fullscreen, borderless;
    int saved[4];                                         /* the window's place and size before full screen */
    unsigned char down[GKEYS], pressed[GKEYS], released[GKEYS];
    double mx, my, wheel;
    int buttons, buttons_pressed;
    void *dpy; unsigned long xwin; unsigned long wm_delete;          /* X11 */
    void *hwnd;                                                      /* Win32 */
    VkSurfaceKHR surface; VkSwapchainKHR swap; VkImage imgs[8]; uint32_t nimg; int32_t fmt; uint32_t sw, sh;
    VkSemaphore acquired[8], done[8]; int stale;          /* per frame in flight; per window image */
    int hz; long long hz_at;                              /* (the screen's refresh rate, and when it was looked up) */
} GWin;
static GWin gwins[8];

static void gwin_key(GWin *g, int idx, int is_down) {
    if (idx < 0) return;
    if (is_down && !g->down[idx]) g->pressed[idx] = 1;
    if (!is_down && g->down[idx]) g->released[idx] = 1;
    g->down[idx] = (unsigned char)is_down;
}

#if defined(_WIN32)
/* ---- Win32 */
/* F11: full screen (borderless, every pixel of the screen) and back to the window it was, frame and all; the swap
   chain follows the new size at the next frame, so the picture stays at the screen's own pixels either way */
static void gwin_toggle_fullscreen(GWin *g) {
    HMODULE u = LoadLibraryA("user32.dll");
    if (!u) return;
    typedef int (*Metric)(int);
    typedef BOOL (*GetRect)(HWND, RECT *);
    typedef BOOL (*SetPos)(HWND, HWND, int, int, int, int, UINT);
    typedef LONG_PTR (*SetLong)(HWND, int, LONG_PTR);
    Metric gsm = (Metric)GetProcAddress(u, "GetSystemMetrics");
    GetRect grect = (GetRect)GetProcAddress(u, "GetWindowRect");
    SetPos spos = (SetPos)GetProcAddress(u, "SetWindowPos");
    SetLong slong = (SetLong)GetProcAddress(u, "SetWindowLongPtrW");
    if (!gsm || !grect || !spos || !slong) return;
    HWND hw = (HWND)g->hwnd;
    if (!g->fullscreen) {
        RECT r;
        if (grect(hw, &r)) { g->saved[0] = r.left; g->saved[1] = r.top; g->saved[2] = r.right - r.left; g->saved[3] = r.bottom - r.top; }
        slong(hw, -16 /* GWL_STYLE */, (LONG_PTR)(0x80000000L | WS_VISIBLE));          /* WS_POPUP */
        spos(hw, NULL, 0, 0, gsm(0), gsm(1), 0x0020 | 0x0040 | 0x0004);   /* FRAMECHANGED | SHOWWINDOW | NOZORDER */
        g->fullscreen = 1;
    } else {
        slong(hw, -16, (LONG_PTR)(WS_OVERLAPPEDWINDOW | WS_VISIBLE));
        int w = g->saved[2] > 0 ? g->saved[2] : 1280, h = g->saved[3] > 0 ? g->saved[3] : 720;
        spos(hw, NULL, g->saved[2] > 0 ? g->saved[0] : 100, g->saved[3] > 0 ? g->saved[1] : 100, w, h, 0x0020 | 0x0040 | 0x0004);
        g->fullscreen = 0;
    }
}

static LRESULT CALLBACK gwin_proc(HWND h, UINT m, WPARAM wp, LPARAM lp) {
    GWin *g = (GWin *)GetWindowLongPtrW(h, GWLP_USERDATA);
    if (g) switch (m) {
    case WM_CLOSE: g->closed = 1; return 0;
    case WM_SIZE: g->w = LOWORD(lp); g->h = HIWORD(lp); g->stale = 1; return 0;
    case WM_KEYDOWN: case WM_SYSKEYDOWN: case WM_KEYUP: case WM_SYSKEYUP:
        if (m == WM_KEYDOWN && wp == 0x7A /* F11 */ && !(lp & (1L << 30))) gwin_toggle_fullscreen(g);   /* (not repeats) */
        for (int i = 0; gkeys[i].name; i++) if (gkeys[i].vk == (int)wp) gwin_key(g, i, m == WM_KEYDOWN || m == WM_SYSKEYDOWN);
        return 0;
    case WM_MOUSEMOVE: g->mx = (double)(short)LOWORD(lp); g->my = (double)(short)HIWORD(lp); return 0;
    case WM_LBUTTONDOWN: g->buttons |= 1; g->buttons_pressed |= 1; return 0;
    case WM_LBUTTONUP: g->buttons &= ~1; return 0;
    case WM_RBUTTONDOWN: g->buttons |= 2; g->buttons_pressed |= 2; return 0;
    case WM_RBUTTONUP: g->buttons &= ~2; return 0;
    case WM_MBUTTONDOWN: g->buttons |= 4; g->buttons_pressed |= 4; return 0;
    case WM_MBUTTONUP: g->buttons &= ~4; return 0;
    case WM_MOUSEWHEEL: g->wheel += (double)GET_WHEEL_DELTA_WPARAM(wp) / 120.0; return 0;
    }
    return DefWindowProcW(h, m, wp, lp);
}

/* sharp on every screen: the process says it draws per-monitor DPI itself (Windows 10 1703+; else system DPI),
   so Windows does not stretch a small picture; the window's size is in 96-DPI units, as on a 100 % screen, and
   becomes that many more pixels on a scaled one (win.size() gives the pixels) */
static double gwin_dpi_scale(void) {
    static double scale;
    if (scale > 0) return scale;
    scale = 1.0;
    HMODULE u = LoadLibraryA("user32.dll");
    if (!u) return scale;
    typedef BOOL (*SetCtx)(HANDLE);
    typedef BOOL (*SetAware)(void);
    typedef UINT (*GetDpi)(void);
    SetCtx set_ctx = (SetCtx)GetProcAddress(u, "SetProcessDpiAwarenessContext");
    if (!set_ctx || !set_ctx((HANDLE)(intptr_t)-4)) {         /* PER_MONITOR_AWARE_V2, else Windows 8.1's, else
                                                                 the oldest */
        int done = 0;
        HMODULE sh = LoadLibraryA("shcore.dll");
        typedef long (*SetAw)(int);
        SetAw set_aw = sh ? (SetAw)GetProcAddress(sh, "SetProcessDpiAwareness") : NULL;
        if (set_aw && set_aw(2 /* PROCESS_PER_MONITOR_DPI_AWARE */) == 0) done = 1;
        if (!done) {
            SetAware set_aware = (SetAware)GetProcAddress(u, "SetProcessDPIAware");
            if (set_aware) set_aware();
        }
    }
    GetDpi get_dpi = (GetDpi)GetProcAddress(u, "GetDpiForSystem");
    if (get_dpi) { UINT d = get_dpi(); if (d >= 96 && d <= 960) scale = d / 96.0; }
    return scale;
}

/* the screen's refresh rate (Hz) where the window is, or 0 */
static int gwin_refresh(GWin *g) {
    typedef HDC (*GetDCf)(HWND);
    typedef int (*RelDCf)(HWND, HDC);
    typedef int (*Capsf)(HDC, int);
    static GetDCf getdc; static RelDCf reldc; static Capsf caps;
    if (!getdc) {
        HMODULE u = LoadLibraryA("user32.dll"), gd = LoadLibraryA("gdi32.dll");
        if (!u || !gd) return 0;
        getdc = (GetDCf)GetProcAddress(u, "GetDC");
        reldc = (RelDCf)GetProcAddress(u, "ReleaseDC");
        caps = (Capsf)GetProcAddress(gd, "GetDeviceCaps");
    }
    if (!getdc || !reldc || !caps) return 0;
    HDC dc = getdc((HWND)g->hwnd);
    if (!dc) return 0;
    int hz = caps(dc, 116 /* VREFRESH */);
    reldc((HWND)g->hwnd, dc);
    return hz > 1 ? hz : 0;
}

static int gwin_create(GWin *g, const char *title, int w, int h) {
    static int registered;
    HINSTANCE inst = GetModuleHandleW(NULL);
    double ds = gwin_dpi_scale();
    w = (int)(w * ds + 0.5); h = (int)(h * ds + 0.5);
    if (!registered) {
        WNDCLASSEXW wc;
        memset(&wc, 0, sizeof wc);
        wc.cbSize = sizeof wc; wc.style = CS_OWNDC; wc.lpfnWndProc = gwin_proc; wc.hInstance = inst;
        wc.hCursor = LoadCursor(NULL, IDC_ARROW); wc.lpszClassName = L"ApsiWindow";
        if (!RegisterClassExW(&wc)) { snprintf(vk_err, sizeof vk_err, "window: RegisterClassEx failed"); return 0; }
        registered = 1;
    }
    RECT r = {0, 0, w, h};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    wchar_t wt[256];
    MultiByteToWideChar(CP_UTF8, 0, title, -1, wt, 256);
    DWORD style = WS_OVERLAPPEDWINDOW;
    int x = CW_USEDEFAULT, y = CW_USEDEFAULT, ww = r.right - r.left, wh = r.bottom - r.top;
    if (g->borderless && !g->fullscreen) {            /* a window with no frame, centred on the primary screen */
        HMODULE u = LoadLibraryA("user32.dll");
        typedef int (*Metric)(int);
        Metric gsm = u ? (Metric)GetProcAddress(u, "GetSystemMetrics") : NULL;
        style = 0x80000000L;                           /* WS_POPUP */
        ww = w; wh = h;
        x = gsm ? (gsm(0) - w) / 2 : 0; y = gsm ? (gsm(1) - h) / 2 : 0;
        if (x < 0) x = 0;
        if (y < 0) y = 0;
    }
    if (g->fullscreen) {                               /* borderless over the whole primary screen: every pixel of it
                                                          (1920 x 1080 on a 1080p screen), no frame, no taskbar */
        HMODULE u = LoadLibraryA("user32.dll");
        typedef int (*Metric)(int);
        Metric gsm = u ? (Metric)GetProcAddress(u, "GetSystemMetrics") : NULL;
        style = 0x80000000L;                           /* WS_POPUP */
        x = 0; y = 0;
        ww = gsm ? gsm(0) : w; wh = gsm ? gsm(1) : h;  /* SM_CXSCREEN, SM_CYSCREEN (physical: DPI aware) */
        w = ww; h = wh;
    }
    HWND hw = CreateWindowExW(0, L"ApsiWindow", wt, style, x, y, ww, wh, NULL, NULL, inst, NULL);
    if (!hw) { snprintf(vk_err, sizeof vk_err, "window: CreateWindowEx failed"); return 0; }
    SetWindowLongPtrW(hw, GWLP_USERDATA, (LONG_PTR)g);
    ShowWindow(hw, SW_SHOW);
    g->hwnd = hw; g->w = w; g->h = h;
    PFN_vkCreateWin32SurfaceKHR create = (PFN_vkCreateWin32SurfaceKHR)vk_gipa(vk_inst, "vkCreateWin32SurfaceKHR");
    VkWin32SurfaceCreateInfoKHR ci = {VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR, NULL, 0, inst, hw};
    if (!create || create(vk_inst, &ci, NULL, &g->surface) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "window: no Vulkan surface"); return 0; }
    return 1;
}

static void gwin_poll(GWin *g) {
    MSG msg;
    while (PeekMessageW(&msg, (HWND)g->hwnd, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
    /* the client area as it is now (maximised, restored, moved to a screen with another scale, F11): a size that
       differs from the swap chain's rebuilds it at once, so the picture is never stretched */
    static BOOL (*client_rect)(HWND, RECT *);
    if (!client_rect) { HMODULE u = LoadLibraryA("user32.dll"); if (u) client_rect = (BOOL (*)(HWND, RECT *))GetProcAddress(u, "GetClientRect"); }
    RECT cr;
    if (client_rect && client_rect((HWND)g->hwnd, &cr)) {
        int cw = cr.right - cr.left, ch = cr.bottom - cr.top;
        /* only a change of the client size rebuilds: the surface's own extent may differ from it for good (a scaled
           screen), and comparing against that rebuilt the swap chain, waiting for the card, every frame */
        if (cw > 0 && ch > 0 && (cw != g->w || ch != g->h)) {
            g->w = cw; g->h = ch; g->stale = 1;
        }
    }
}

static void gwin_destroy(GWin *g) { if (g->hwnd) DestroyWindow((HWND)g->hwnd); g->hwnd = NULL; }

static void gwin_title(GWin *g, const char *t) {
    wchar_t wt[256];
    MultiByteToWideChar(CP_UTF8, 0, t, -1, wt, 256);
    SetWindowTextW((HWND)g->hwnd, wt);
}
#elif !defined(__APPLE__)
/* ---- X11 (libX11 opened at run time; these structs are Xlib's, checked by tests/test_gfx_window.py) */
typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long window, root, subwindow,
                 time; int x, y, x_root, y_root; unsigned int state, code; int same_screen; } AXInput;
typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long event, window;
                 int x, y, width, height, border_width; unsigned long above; int override_redirect; } AXConfigure;
typedef struct { int type; unsigned long serial; int send_event; void *display; unsigned long window, message_type;
                 int format; long l[5]; } AXClient;
typedef union { int type; AXInput in; AXConfigure conf; AXClient client; long pad[24]; } AXEvent;

static struct {
    void *lib;
    void *(*OpenDisplay)(const char *);
    int (*DefaultScreen)(void *);
    unsigned long (*RootWindow)(void *, int);
    unsigned long (*BlackPixel)(void *, int);
    unsigned long (*CreateSimpleWindow)(void *, unsigned long, int, int, unsigned, unsigned, unsigned, unsigned long, unsigned long);
    int (*SelectInput)(void *, unsigned long, long);
    int (*MapWindow)(void *, unsigned long);
    int (*StoreName)(void *, unsigned long, const char *);
    unsigned long (*InternAtom)(void *, const char *, int);
    int (*SetWMProtocols)(void *, unsigned long, unsigned long *, int);
    int (*Pending)(void *);
    int (*EventsQueued)(void *, int);
    int (*NextEvent)(void *, AXEvent *);
    unsigned long (*LookupKeysym)(AXInput *, int);
    int (*DestroyWindow)(void *, unsigned long);
    int (*CloseDisplay)(void *);
    int (*Flush)(void *);
    int (*ChangeProperty)(void *, unsigned long, unsigned long, unsigned long, int, int, const unsigned char *, int);
} X;

static int x11_load(void) {
    if (X.lib) return 1;
    X.lib = dlopen("libX11.so.6", RTLD_NOW | RTLD_LOCAL);
    if (!X.lib) X.lib = dlopen("libX11.so", RTLD_NOW | RTLD_LOCAL);
    if (!X.lib) { snprintf(vk_err, sizeof vk_err, "window: no libX11 (install X11 or run under a desktop)"); return 0; }
#define XL(n) *(void **)&X.n = dlsym(X.lib, "X" #n); if (!X.n) { snprintf(vk_err, sizeof vk_err, "window: libX11 has no X%s", #n); X.lib = NULL; return 0; }
    XL(OpenDisplay) XL(DefaultScreen) XL(RootWindow) XL(BlackPixel) XL(CreateSimpleWindow) XL(SelectInput)
    XL(MapWindow) XL(StoreName) XL(InternAtom) XL(SetWMProtocols) XL(Pending) XL(EventsQueued) XL(NextEvent) XL(LookupKeysym)
    XL(DestroyWindow) XL(CloseDisplay) XL(Flush)
#undef XL
    *(void **)&X.ChangeProperty = dlsym(X.lib, "XChangeProperty");     /* (optional: frameless / full screen) */
    return 1;
}

static int gwin_create(GWin *g, const char *title, int w, int h) {
    if (!x11_load()) return 0;
    void *d = X.OpenDisplay(NULL);
    if (!d) { snprintf(vk_err, sizeof vk_err, "window: cannot open the display (is DISPLAY set?)"); return 0; }
    int scr = X.DefaultScreen(d);
    unsigned long win = X.CreateSimpleWindow(d, X.RootWindow(d, scr), 0, 0, (unsigned)w, (unsigned)h, 0,
                                             X.BlackPixel(d, scr), X.BlackPixel(d, scr));
    X.SelectInput(d, win, 1L | 2L | 4L | 8L | 64L | (1L << 17));   /* keys, buttons, motion, structure */
    X.StoreName(d, win, title);
    g->wm_delete = X.InternAtom(d, "WM_DELETE_WINDOW", 0);
    X.SetWMProtocols(d, win, &g->wm_delete, 1);
    if (X.ChangeProperty && g->borderless) {           /* no frame: the Motif hints every window manager reads */
        long hints[5] = {2 /* decorations given */, 0, 0 /* none */, 0, 0};
        unsigned long a = X.InternAtom(d, "_MOTIF_WM_HINTS", 0);
        X.ChangeProperty(d, win, a, a, 32, 0 /* PropModeReplace */, (const unsigned char *)hints, 5);
    }
    if (X.ChangeProperty && g->fullscreen) {           /* the whole screen (EWMH), asked for before the window shows */
        unsigned long st = X.InternAtom(d, "_NET_WM_STATE", 0), fs = X.InternAtom(d, "_NET_WM_STATE_FULLSCREEN", 0);
        X.ChangeProperty(d, win, st, 4 /* XA_ATOM */, 32, 0, (const unsigned char *)&fs, 1);
    }
    X.MapWindow(d, win);
    X.Flush(d);
    g->dpy = d; g->xwin = win; g->w = w; g->h = h;
    PFN_vkCreateXlibSurfaceKHR create = (PFN_vkCreateXlibSurfaceKHR)vk_gipa(vk_inst, "vkCreateXlibSurfaceKHR");
    VkXlibSurfaceCreateInfoKHR ci = {VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR, NULL, 0, d, win};
    if (!create || create(vk_inst, &ci, NULL, &g->surface) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "window: no Vulkan surface"); return 0; }
    return 1;
}

static void gwin_poll(GWin *g) {
    /* events already read, then what has arrived on the socket (QueuedAfterReading): no flush of the request
       buffer each frame (XPending's flush waited on the display's lock, which the swap chain's presenting holds) */
    while (X.EventsQueued(g->dpy, 1)) {
        AXEvent e;
        X.NextEvent(g->dpy, &e);
        switch (e.type) {
        case 2: case 3: {                                  /* KeyPress, KeyRelease */
            unsigned long sym = X.LookupKeysym(&e.in, 0);
            if (sym >= 'A' && sym <= 'Z') sym += 32;
            if (sym == 0xffe2) sym = 0xffe1;              /* right shift / ctrl / alt count as the left ones */
            else if (sym == 0xffe4) sym = 0xffe3;
            else if (sym == 0xffea) sym = 0xffe9;
            for (int i = 0; gkeys[i].name; i++) if (gkeys[i].xsym == sym) gwin_key(g, i, e.type == 2);
            break;
        }
        case 4: case 5: {                                  /* ButtonPress, ButtonRelease (4/5: the wheel) */
            unsigned b = e.in.code;
            if (b == 4 || b == 5) { if (e.type == 4) g->wheel += b == 4 ? 1.0 : -1.0; break; }
            int bit = b == 1 ? 1 : b == 3 ? 2 : b == 2 ? 4 : 0;
            if (e.type == 4) { g->buttons |= bit; g->buttons_pressed |= bit; } else g->buttons &= ~bit;
            break;
        }
        case 6: g->mx = e.in.x; g->my = e.in.y; break;    /* MotionNotify */
        case 22:                                           /* ConfigureNotify */
            if (e.conf.width != g->w || e.conf.height != g->h) { g->w = e.conf.width; g->h = e.conf.height; g->stale = 1; }
            break;
        case 33: if ((unsigned long)e.client.l[0] == g->wm_delete) g->closed = 1; break;   /* ClientMessage */
        }
    }
}

static void gwin_destroy(GWin *g) {
    if (g->dpy) { X.DestroyWindow(g->dpy, g->xwin); X.CloseDisplay(g->dpy); }
    g->dpy = NULL;
}

static void gwin_title(GWin *g, const char *t) { X.StoreName(g->dpy, g->xwin, t); X.Flush(g->dpy); }
#else
static int gwin_create(GWin *g, const char *title, int w, int h) {
    (void)g; (void)title; (void)w; (void)h;
    snprintf(vk_err, sizeof vk_err, "window: not on macOS yet (draw offscreen with gfx.draw)"); return 0;
}
static void gwin_poll(GWin *g) { (void)g; }
static void gwin_destroy(GWin *g) { (void)g; }
static void gwin_title(GWin *g, const char *t) { (void)g; (void)t; }
#endif

static int wsi_load(void) {
    static int done;
    if (done) return done > 0;
    done = -1;
    if (!vk_wsi) { snprintf(vk_err, sizeof vk_err, "window: this Vulkan driver cannot present to windows"); return 0; }
    LOADI(vkGetPhysicalDeviceSurfaceSupportKHR) LOADI(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)
    LOADI(vkGetPhysicalDeviceSurfaceFormatsKHR) LOADI(vkGetPhysicalDeviceSurfacePresentModesKHR)
    LOADI(vkCreateSwapchainKHR) LOADI(vkDestroySwapchainKHR) LOADI(vkGetSwapchainImagesKHR)
    LOADI(vkAcquireNextImageKHR) LOADI(vkQueuePresentKHR) LOADI(vkDestroySurfaceKHR) LOADI(vkCreateSemaphore)
    LOADI(vkDestroySemaphore) LOADI(vkCmdBlitImage) LOADI(vkDeviceWaitIdle)
    done = 1;
    return 1;
}

/* the swap chain at the window's size: vsync (FIFO) or the lowest latency the driver has (MAILBOX, else IMMEDIATE) */
static int gwin_swapchain(GWin *g) {
    if (g->swap && !g->stale) return 1;
    if (g->swap) gfx_prof_rebuilds++;
    vkDeviceWaitIdle(vk_dev);
    gfx_drain();
    VkSurfaceCapabilitiesKHR cap;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk_phys, g->surface, &cap) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "window: surface capabilities"); return 0; }
    uint32_t w = cap.currentExtent.width != 0xFFFFFFFFu ? cap.currentExtent.width : (uint32_t)g->w;
    uint32_t h = cap.currentExtent.height != 0xFFFFFFFFu ? cap.currentExtent.height : (uint32_t)g->h;
    if (!w || !h) return 0;                                /* minimised: nothing to draw */
    if (!(cap.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) { snprintf(vk_err, sizeof vk_err, "window: the surface cannot be copied to"); return 0; }
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(vk_phys, g->surface, &nf, NULL);
    VkSurfaceFormatKHR fm[64];
    if (nf > 64) nf = 64;
    vkGetPhysicalDeviceSurfaceFormatsKHR(vk_phys, g->surface, &nf, fm);
    VkSurfaceFormatKHR pick = fm[0];
    for (uint32_t i = 0; i < nf; i++)
        if (fm[i].format == VK_FORMAT_B8G8R8A8_SRGB || fm[i].format == VK_FORMAT_R8G8B8A8_SRGB) { pick = fm[i]; break; }
    uint32_t nm = 0;
    int32_t modes[16];
    vkGetPhysicalDeviceSurfacePresentModesKHR(vk_phys, g->surface, &nm, NULL);
    if (nm > 16) nm = 16;
    vkGetPhysicalDeviceSurfacePresentModesKHR(vk_phys, g->surface, &nm, modes);
    int32_t mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!g->vsync) {
        for (uint32_t i = 0; i < nm; i++) if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) mode = VK_PRESENT_MODE_MAILBOX_KHR;
        if (mode == VK_PRESENT_MODE_FIFO_KHR) for (uint32_t i = 0; i < nm; i++) if (modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    uint32_t count = cap.minImageCount + 1;
    if (cap.maxImageCount && count > cap.maxImageCount) count = cap.maxImageCount;
    VkSwapchainCreateInfoKHR ci;
    memset(&ci, 0, sizeof ci);
    ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR; ci.surface = g->surface; ci.minImageCount = count;
    ci.imageFormat = pick.format; ci.imageColorSpace = pick.colorSpace; ci.imageExtent.width = w; ci.imageExtent.height = h;
    ci.imageArrayLayers = 1; ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE; ci.preTransform = cap.currentTransform;
    ci.compositeAlpha = (cap.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = mode; ci.clipped = 1; ci.oldSwapchain = g->swap;
    VkSwapchainKHR sc;
    if (vkCreateSwapchainKHR(vk_dev, &ci, NULL, &sc) != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "window: no swap chain"); return 0; }
    if (g->swap) vkDestroySwapchainKHR(vk_dev, g->swap, NULL);
    g->swap = sc; g->fmt = pick.format; g->sw = w; g->sh = h; g->stale = 0;
    g->nimg = 8;
    vkGetSwapchainImagesKHR(vk_dev, sc, &g->nimg, g->imgs);
    if (!g->acquired[0]) {
        VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, NULL, 0};
        for (int k = 0; k < 8; k++) vkCreateSemaphore(vk_dev, &si, NULL, &g->acquired[k]);
        for (int k = 0; k < 8; k++) vkCreateSemaphore(vk_dev, &si, NULL, &g->done[k]);
    }
    return 1;
}

/* ---- what apsi_vk_draw calls when it presents (gfx_present_to set) */
static GWin *gfx_present_to;
static uint32_t gfx_present_idx;

static int gwin_acquire(GWin *g) {
    for (int attempt = 0; attempt < 3; attempt++) {
        if (!gwin_swapchain(g)) return 0;
        int64_t t = gfx_prof() ? gfx_ns() : 0;
        VkResult r = vkAcquireNextImageKHR(vk_dev, g->swap, ~0ULL, g->acquired[gfx_fr_next], 0, &gfx_present_idx);
        if (t) gfx_prof_acq += gfx_ns() - t;
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) return 1;
        if (r == VK_ERROR_OUT_OF_DATE_KHR) { g->stale = 1; continue; }
        snprintf(vk_err, sizeof vk_err, "window: acquiring an image failed (%d)", (int)r);
        return 0;
    }
    snprintf(vk_err, sizeof vk_err, "window: the swap chain keeps going out of date");
    return 0;
}

static void gwin_record_blit(GWin *g, VkImage src, uint32_t w, uint32_t h) {
    VkImage dst = g->imgs[gfx_present_idx];
    gfx_layout(dst, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
               VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit b;
    memset(&b, 0, sizeof b);
    b.srcSubresource.aspectMask = b.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.srcSubresource.layerCount = b.dstSubresource.layerCount = 1;
    b.srcOffsets[1].x = (int32_t)w; b.srcOffsets[1].y = (int32_t)h; b.srcOffsets[1].z = 1;
    b.dstOffsets[1].x = (int32_t)g->sw; b.dstOffsets[1].y = (int32_t)g->sh; b.dstOffsets[1].z = 1;
    /* the same size: copied as it is; drawn larger (supersampling): filtered down, each window pixel the mean of
       the pixels it covers (exact at 2x) */
    vkCmdBlitImage(gfx_cbuf, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b,
                   (w == g->sw && h == g->sh) ? VK_FILTER_NEAREST : 1 /* LINEAR */);
    gfx_layout(dst, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
}

static int gwin_present(GWin *g, int slot) {
    (void)slot;
    VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, NULL, 1, &g->done[gfx_present_idx], 1, &g->swap, &gfx_present_idx, NULL};
    VkResult r = vkQueuePresentKHR(vk_gqueue, &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) { g->stale = 1; return 1; }
    if (r == VK_SUBOPTIMAL_KHR) {
        /* suboptimal: rebuilt only if the surface's size really changed (some drivers say suboptimal on every frame
           of a window, which rebuilt the swap chain, waiting for the card, every frame) */
        VkSurfaceCapabilitiesKHR cap;
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk_phys, g->surface, &cap) == VK_SUCCESS && cap.currentExtent.width != 0xFFFFFFFFu &&
            (cap.currentExtent.width != g->sw || cap.currentExtent.height != g->sh)) g->stale = 1;
        return 1;
    }
    if (r != VK_SUCCESS) { snprintf(vk_err, sizeof vk_err, "window: present failed (%d)", (int)r); return 0; }
    return 1;
}

/* ---- the C API (apsi/gfx.py, apsi_gfxglue.c) */
static GWin *gwin_get(int id) { return id > 0 && id < 8 && gwins[id].used ? &gwins[id] : NULL; }

int apsi_win_open(const char *title, int w, int h, int vsync) {
    if (!gfx_init() || !wsi_load()) return -1;
    if (w < 1 || h < 1 || w > 16384 || h > 16384) { snprintf(vk_err, sizeof vk_err, "window: the size %dx%d is not 1..16384", w, h); return -1; }
    int id = 1;
    while (id < 8 && gwins[id].used) id++;
    if (id == 8) { snprintf(vk_err, sizeof vk_err, "window: more than 7 windows"); return -1; }
    GWin *g = &gwins[id];
    memset(g, 0, sizeof *g);
    g->vsync = vsync & 1;
    g->fullscreen = (vsync & 2) != 0;                  /* (bit 1: the whole screen, borderless, at its own pixels) */
    g->borderless = (vsync & 4) != 0;                  /* (bit 2: a window with no frame) */
    const char *mode = getenv("APSI_WINDOW");          /* apsi play --window / --borderless / --fullscreen */
    if (mode && !strcmp(mode, "fullscreen")) { g->fullscreen = 1; g->borderless = 0; }
    else if (mode && !strcmp(mode, "borderless")) { g->fullscreen = 0; g->borderless = 1; }
    else if (mode && !strcmp(mode, "window")) { g->fullscreen = 0; g->borderless = 0; }
    if (!gwin_create(g, title, w, h)) { gwin_destroy(g); return -1; }
    VkBool32 ok = 0;
    vkGetPhysicalDeviceSurfaceSupportKHR(vk_phys, (uint32_t)vk_gfam, g->surface, &ok);
    if (!ok) { gwin_destroy(g); snprintf(vk_err, sizeof vk_err, "window: %.120s cannot present to this window", vk_props.deviceName); return -1; }
    g->used = 1;
    return id;
}

/* events since the last call; 1 while the window is open. The pressed / released keys and buttons are those of
   this frame. */
int apsi_win_poll(int id) {
    GWin *g = gwin_get(id);
    if (!g) return 0;
    memset(g->pressed, 0, sizeof g->pressed); memset(g->released, 0, sizeof g->released);
    g->buttons_pressed = 0; g->wheel = 0;
    gwin_poll(g);
    return !g->closed;
}

/* mode 0: held down, 1: pressed this frame, 2: released this frame; -1: no key of that name */
int apsi_win_key(int id, const char *name, int mode) {
    GWin *g = gwin_get(id);
    for (int i = 0; gkeys[i].name; i++)
        if (!strcmp(gkeys[i].name, name)) return !g ? 0 : mode == 1 ? g->pressed[i] : mode == 2 ? g->released[i] : g->down[i];
    return -1;
}

void apsi_win_mouse(int id, double *x, double *y, int *buttons, int *pressed, double *wheel) {
    GWin *g = gwin_get(id);
    *x = g ? g->mx : 0; *y = g ? g->my : 0; *buttons = g ? g->buttons : 0; *pressed = g ? g->buttons_pressed : 0;
    *wheel = g ? g->wheel : 0;
}

void apsi_win_size(int id, int *w, int *h) { GWin *g = gwin_get(id); *w = g ? g->w : 0; *h = g ? g->h : 0; }

/* the refresh rate (Hz) of the screen the window is on, 0 when the system does not say (then 60 is assumed) */
int apsi_win_refresh(int id) {
    GWin *g = gwin_get(id);
    if (!g) return 0;
#if defined(_WIN32)
    /* asked every frame (win.size() carries it): the screen's rate looked up at most twice a second (GetDC and
       GetDeviceCaps cost far more than a frame should spend on them) */
    static LARGE_INTEGER f; LARGE_INTEGER c; if (!f.QuadPart) QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    if (!g->hz || c.QuadPart - g->hz_at > f.QuadPart / 2) { g->hz = gwin_refresh(g); g->hz_at = c.QuadPart; }
    return g->hz;
#else
    return 0;
#endif
}

void apsi_win_title(int id, const char *t) { GWin *g = gwin_get(id); if (g) gwin_title(g, t); }

void apsi_win_close(int id) {
    GWin *g = gwin_get(id);
    if (!g) return;
    vkDeviceWaitIdle(vk_dev);
    if (g->swap) vkDestroySwapchainKHR(vk_dev, g->swap, NULL);
    gfx_drain();
    for (int k = 0; k < 8; k++) if (g->acquired[k]) vkDestroySemaphore(vk_dev, g->acquired[k], NULL);
    for (int k = 0; k < 8; k++) if (g->done[k]) vkDestroySemaphore(vk_dev, g->done[k], NULL);
    if (g->surface) vkDestroySurfaceKHR(vk_inst, g->surface, NULL);
    gwin_destroy(g);
    memset(g, 0, sizeof *g);
}
