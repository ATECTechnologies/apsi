# Real time: 1000–2000 Hz loops and video (`use rt`)

`use rt` runs work **on time**: control loops at 1–2 kHz with microsecond accuracy, many periodic tasks on one
scheduler, and video pipelines from 640×480 to 3840×2160 with the lowest possible latency. It works on the CPU alone
and moves frame work to an NVIDIA GPU when you ask for it.

## Loops

```apsi
use rt

fn control(tick, t):                          # t = seconds since the start
    let u = pid.update(sensor.read())
    motor.set(u)

let s = rt.loop(1000, control, seconds=5)    # 1000 times per second
print(s)                                       # achieved rate, lateness p50/p99, missed ticks, CPU busy
```

* Waiting is a coarse sleep followed by a short spin on the high-resolution clock, so each tick starts within
  microseconds of its deadline while the CPU stays mostly idle. The spin margin **adapts to the machine**: it is
  twice the worst recent lateness of a sleep (0.1–3 ms), so a quiet desktop spins very little (less CPU and heat) and
  a busy VM spins a little longer (no missed deadlines).
* A tick that cannot start on time is **counted and skipped** (`catch_up=true` runs it late instead) — the rhythm never
  drifts, one slow tick never causes a burst of late ones.
* `on_error="skip"` keeps the loop alive when one tick raises; the error is counted and the first one printed.
* During the loop the garbage collector is paused and, on Windows, the 1 ms timer resolution and a high thread
  priority are requested; everything is restored afterwards.
* `for tick in rt.ticks(2000, seconds=1):` gives the same timing as a `for` loop.

Many tasks at different rates share one loop:

```apsi
let s = rt.scheduler()
s.every(1ms, read_sensor)        # 1000 Hz
s.every(10ms, update_model)      # 100 Hz
s.every(100ms, redraw)           # 10 Hz
print(s.run(seconds=10))         # per task: runs, worst lateness, errors
```

Measured at 2000 Hz on an AMD EPYC 7763 GitHub runner (no real-time kernel, three 3-second runs): **6,000 of 6,000
ticks, 0 missed, lateness p50 0.2 µs, p99 0.3–0.4 µs, worst single tick 26–48 µs**. On a busy shared 2-core VM
0.1–0.3 % of ticks were skipped when the hypervisor took the CPU away for 1–5 ms. Reproduce with
`benchmarks/rt/loop.apsi`.

On Linux the loop asks for 1 ns timer slack while it runs, so sleeps end on time. It deliberately does not switch to
`SCHED_FIFO`: a spinning real-time thread is throttled by the kernel and then stalls for about 50 ms.

## Games: frame times as players feel them (`use frametime`)

```apsi
use frametime
let stats = frametime.Stats(hitch_ms=50)
while win.open():
    stats.add(win.dt())
    ...
print(stats.report())     # average fps, 1% low, 0.1% low, p50 / p99 / p99.9 / max ms, hitches, a histogram
```

The 1% low is the average fps of the slowest 1% of frames, as capture tools count it: a game at 97 fps average
with four 80 ms frames in a thousand shows a 1% low of 25.9 fps. A hitch is a frame longer than `hitch_ms` or than
`spike` (2.5) times the median. `summary()` gives the numbers as a dict, `histogram()` as [bound ms, frames].

## Video

One call runs the whole pipeline: a capture thread, a newest-frame-only hand-off (frames never queue up, so latency
cannot grow), your function, timing, adaptive resolution under sustained overload and error isolation.

```apsi
use rt

let cam = rt.camera(0, "fhd", fps=60)               # or rt.synthetic("1600x900", fps=240) for testing
fn process(frame, info):
    let g = rt.gray(frame)
    if info.prev_gray is not none:
        let box = rt.motion(info.prev_gray, g)       # where something moved, or none
        pass
let report = rt.video(cam, process, fps=90, seconds=30, adapt=true)
print(report)    # fps, work p50/p99, latency p50/p99, jitter, dropped, errors, scales used
```

Inside `process`, `rt.gray(frame)` returns the gray image the pipeline already made (also `info.gray`): asking for it
costs nothing.

## Detection and tracking

Frame differencing (`rt.motion`) says *that* something moved. For real scenes — a camera with noise, lights that
change, several things moving — use a background model, blobs and a tracker:

```apsi
use rt

let bg = rt.background()          # learns the empty scene as it watches
let tr = rt.tracker()             # keeps an identity on each moving thing

fn process(frame, info):
    let r = bg.update(frame)       # r.moving, r.fraction, r.mask, r.objects, r.light
    for t in tr.update(r.objects): # t.id, t.cx, t.cy, t.vx, t.vy (pixels per frame), t.box, t.age, t.missed
        print(t.id, t.box, round(t.speed, 1))

rt.video(rt.camera(0, "fhd", fps=60), process, fps=60, seconds=30)
```

* **`rt.background(alpha=0.03, k=3.0, min_diff=12, warmup=10, absorb=60, tile=32, shadows=true, clean=true,
  relearn=0.6, ghost=8, aspect=none, device="auto")`** keeps the mean and the spread of every pixel. A pixel is foreground only when
  it differs by more than `k` times *its own* usual noise (and at least `min_diff`), so a flickering screen or leaves
  in the wind do not count as motion while a still wall reacts to small changes. Light is taken out before that test:
  the change of the whole frame (`r.light`), the change of each `tile` (pixels that were scene in the last frame
  only, so a person does not count as light), the tile next to it (a light edge inside a tile) and a gain for light
  that scales every pixel (exposure, a dimmer) — a pixel is foreground only when none of them explains it. So a lamp
  on one side, a cloud over half the scene or the camera's auto-exposure does not light up the mask. **Shadows**: a
  pixel darker by a steady factor whose texture is still there is a shadow, not an object. **clean**: a 3×3 majority
  vote takes out single noisy pixels and closes pinholes. **relearn**: when more than this share of the frame changes
  at once (the camera moved, the lights went off in a way no light model explains), the scene is learned again
  (`r.relearned`) instead of one giant object. Moving things are never learned into the scene, so they do not leave
  a smear in it; something that stands still for `absorb` frames becomes scene at once (`absorb=none`: never), and
  what stood in the scene while the model was learning (a **ghost**) goes after `ghost` frames. `aspect` is passed
  to `rt.blobs`. Above 640×480 it works on every second pixel (the gray of only those pixels is made): the same
  objects, 4× less work. **On the card**: `device="gpu"` (or `"auto"` with a card and a million pixels or more after
  that) keeps the model in GPU memory and runs both passes and the 3×3 vote there; only 1/16 of the pixels come
  back for the light estimate, and the mask for `rt.blobs`. The masks and objects are the processor's (tested on the
  emulated card, frame by frame); `apsi run` stays on numpy.
* **`rt.blobs(mask, min_area=0.0005, split=true, join=1, aspect=none)`** splits a mask into separate objects,
  largest first: `box` (tight, in pixels, from the object's own pixels), `cx`, `cy` (true centre), `area`,
  `fraction`. Parts of one body up to `join` cells apart one above the other (a head and a body the mask lost the
  neck of) stay one object. Things side by side that touch (two people walking together) are **split** at the
  narrow place between them; with `aspect` (the width / height of one thing, about 0.4 for people standing) a group
  much wider than that is cut into as many things as fit even when no narrow place shows. The cost stays a few
  milliseconds even at 4K.
* **`rt.tracker(max_distance=none, max_missed=10, min_hits=2, noise=1.5, agility=0.3)`** runs a constant-velocity
  Kalman filter per axis for every track: position and velocity with their uncertainty, so noisy detections give a
  smooth, unbiased position and an accurate velocity (`t.error` is the position's standard deviation in pixels).
  `noise` is how far a detection may be off and `agility` how quickly things change speed (pixels per frame²).
  Objects are matched to the closest predicted positions, a hidden object is kept for `max_missed` frames where it
  should be, and a track is reported only after `min_hits` frames (no flicker from a single noisy frame). A track
  that disappears inside another object's box (one person walking behind another) is **occluded** (`t.occluded`),
  not lost: it is kept three times longer and comes back with its own id. A detection far outside a track's expected
  spread (a sudden turn, a burst of speed) makes that track more agile for a few frames. `tr.update(objects, dt=2)`
  takes the time since the last frame in frames, for dropped frames. It measures each object at the centre of its
  box, which holes in the mask do not move. It also takes plain `[x, y]` points, for example from your own detector
  or a model.

On a harder synthetic scene (tests/native_aot/rt_scene.apsi: two people crossing, one behind the other, a shadow,
a lamp on one half, two people walking shoulder to shoulder, sensor noise), the two crossing people keep their ids
through the crossing, the lamp gives no false object, frames with a false extra object up top went from 23 to 6 of
46, and the shoulder-to-shoulder pair is reported as two people in 13 of 20 frames (0 before; `aspect=0.4`).

On the synthetic square (7 pixels per frame, 1280×720), the tracker reports 7.00 ± 0.05 pixels per frame and a box
exact to the pixel (± 1 pixel from the 2× grid above 640×480); the ghost of where the square stood while the model
learned is gone 60 frames after it left.

The same code runs in native programs (`apsi build --native`) with the same answers.

## 3-D

Camera geometry for depth cameras, stereo pairs, robots and AR, with the camera axes x right, y down, z forward:

```apsi
let K = rt.intrinsics("fhd", fov=70)                 # or rt.intrinsics(1920, 1080, fx=..., fy=..., cx=..., cy=...)
let p = rt.locate(t.cx, t.cy, depth_at_centre, K)     # a tracked object's [X, Y, Z]
let cloud = rt.backproject(depth_image, K, step=2)    # depth image -> N x 3 point cloud (0 / NaN = no reading)
let uv = rt.project(points, K, R=rt.rotation(yaw=15), t=[0, 0, 0.5])   # 3-D -> pixels (behind the camera: NaN)
let z = rt.stereo_depth(disparity, focal_px=700, baseline=0.12)        # stereo: Z = f B / d
let world = rt.transform(cloud, R, t)                 # move points into another frame
```

### Frame sizes

Any width × height from 16 to 16384 works. Sizes can be given as numbers, `"WIDTHxHEIGHT"`, or a name:

| name | size | name | size |
|---|---|---|---|
| `qvga` | 320×240 | `hd+` / `900p` | 1600×900 |
| `vga` | 640×480 | `fhd` / `1080p` | 1920×1080 |
| `svga` | 800×600 | `qhd` / `1440p` | 2560×1440 |
| `wvga` | 854×480 | `4k` / `uhd` / `2160p` | 3840×2160 |
| `xga` | 1024×768 | | |
| `hd` / `720p` | 1280×720 | | |
| `wxga` | 1366×768 | | |

`rt.size("fhd")` → `(1920, 1080)`; `rt.sizes` lists them all.

### Measured

Pipeline: gray conversion + motion detection of every frame, CPU only, AMD EPYC 7763 GitHub Actions runner (4 vCPU), synthetic source in the same
process (a real camera captures in hardware, so a real machine does better). "Capped" runs at the target frame rate
and reports the end-to-end latency (frame captured → your function done) and jitter of the output rhythm. Best of 2 runs.

| size | pixels | uncapped fps | work p50 | work p99 | capped fps (target) | latency p50 | jitter |
|---|---|---|---|---|---|---|---|
| vga | 640×480 | 708 | 1.36 ms | 1.67 ms | 240.0 (240) | 1.82 ms | 0.24 ms |
| svga | 800×600 | 506 | 1.92 ms | 2.31 ms | 240.0 (240) | 1.80 ms | 0.29 ms |
| hd | 1280×720 | 290 | 3.28 ms | 3.70 ms | 120.0 (120) | 3.45 ms | 0.35 ms |
| wxga | 1366×768 | 251 | 3.82 ms | 4.15 ms | 120.0 (120) | 3.86 ms | 0.35 ms |
| hd+ | 1600×900 | 169 | 5.62 ms | 6.17 ms | 90.0 (90) | 5.21 ms | 0.86 ms |
| fhd | 1920×1080 | 106 | 8.84 ms | 9.77 ms | 90.0 (90) | 7.61 ms | 0.53 ms |
| qhd | 2560×1440 | 50 | 19.28 ms | 21.68 ms | 40.0 (60) | 19.77 ms | 2.86 ms |
| 4k | 3840×2160 | 20 | 46.61 ms | 51.37 ms | 20.0 (30) | 38.50 ms | 4.55 ms |

Every size up to 1920×1080 holds its target; 2560×1440 reaches 57 of 60 fps and 3840×2160 20 of 30 fps here, because
the frame work alone takes longer than the frame time on this processor (a faster CPU or `@native` work functions
reach the higher targets). Reproduce with `benchmarks/rt/sizes.apsi`.

### Measured in 2.6.6

Same pipeline and source, a 2-vCPU cloud VM, before → after the 2.6.6 changes:

| size | `apsi run` uncapped fps | `apsi run` latency p50 | native uncapped fps | native capped fps (target) |
|---|---|---|---|---|
| vga | 970 → 1800 | 0.86 → 0.50 ms | 68 → 748 | 67.8 → 239.9 (240) |
| hd | 595 → 1241 | 1.12 → 0.94 ms | 22 → 460 | 22.2 → 120.0 (120) |
| fhd | 338 → 681 | 2.21 → 1.78 ms | 10 → 174 | 8.9 → 89.9 (90) |
| qhd | 154 → 311 | 4.01 → 3.62 ms | 5 → 103 | 4.8 → 60.0 (60) |
| 4k | 62 → 161 | 10.0 → 7.8 ms | 0 → 42 | 0 → 29.9 (30) |

Every size now holds its target in both `apsi run` and native programs; 4K jitter fell from 18.5 ms to 3.3 ms. With
the background model and tracker on every frame: 409 fps at 640×480, 235 fps at 1920×1080 and 61 fps at 3840×2160
(`apsi run`); 424, 114 and 33 fps natively.

### Staying smooth under load

* **Newest frame only.** If your function takes longer than a frame, the frames that arrived meanwhile are dropped and
  counted; the next call gets the newest one. Latency stays one frame, never a growing queue.
* **`adapt=true`.** When the work no longer fits the frame budget (p95 of the last 30 frames), the working resolution
  steps down (1, 0.75, 0.5 …, never below `min_scale`) and climbs back when there is room. A single slow frame never
  triggers it; a sustained overload does.
* **Errors are isolated.** `on_error="skip"` (the default) counts an exception in your function and keeps going;
  `"raise"` stops the pipeline.
* **No allocation per frame.** Sources fill a small ring of reused buffers and repaint only what changed; the frame
  helpers write into reused arrays and split large frames over the processor's cores.
* **No wasted work.** An uncapped source (`fps=0`, or a list of frames) makes the next frame only when the pipeline
  took the last one, so nothing is made just to be dropped, and every frame of a list is processed. A paced source
  never runs more than two frames ahead, so the frame you are working on is never painted over.

### Cameras, video files and network streams

`rt.camera(index, size, fps=…)` opens a camera. Under `apsi run` with OpenCV installed it uses OpenCV (needs
`--allow-python`) with a one-frame driver buffer and MJPG at 1280×720 and above (USB cameras reach 60–120 fps there
only in MJPG). Everywhere else — native programs, and `apsi run` without OpenCV — it reads the camera through
**ffmpeg**: DirectShow on Windows, V4L2 on Linux, AVFoundation on macOS. A reader thread keeps only the newest frame,
so latency never builds up.

```apsi
let cam = rt.camera(0, "fhd", fps=60)                       # or "/dev/video2", or a DirectShow name on Windows
let ip = rt.stream("rtsp://user:pass@10.0.0.5/stream1")     # IP cameras: RTSP over TCP, low-delay flags
let web = rt.stream("https://example.com/live.m3u8", "hd")  # HTTP / HLS, scaled to 1280×720
let file = rt.stream("clip.mp4")                            # plays at its own speed
let all = rt.stream("clip.mp4", realtime=false)             # every frame, as fast as it decodes
let test = rt.camera("lavfi:testsrc=size=1280x720:rate=60") # a test pattern paced like a camera
```

The ffmpeg sources need `--allow-ffi` (they run a program) and ffmpeg on the PATH (Windows: `winget install ffmpeg`,
Linux: `apt install ffmpeg`, macOS: `brew install ffmpeg`); `APSI_FFMPEG` / `APSI_FFPROBE` point to another copy.

### CPU or GPU

```apsi
rt.backend("cpu")    # default: OpenCV (SIMD, multithreaded) when installed, otherwise NumPy
rt.backend("gpu")    # frame helpers on CUDA through PyTorch or CuPy; without a usable card it stays on the CPU
rt.backend("auto")   # GPU only for frames large enough to beat the copy to the card (≥ 1600×900)
```

Frame helpers: `gray`, `resize`, `downsample`, `diff`, `motion`, `ema`, `box_blur`, `threshold`, `edges`,
`fps_meter`; detection: `background`, `blobs`, `tracker`; 3-D: `intrinsics`, `rotation`, `transform`, `project`,
`locate`, `backproject`, `stereo_depth`.

### Your own per-pixel kernels

Anything the helpers do not cover, write as a `@gpu` function: one GPU thread per pixel, and on a machine without
an NVIDIA GPU the same function runs as native code on all CPU cores. Keep output buffers in GPU memory with
`to_gpu` so frames do not travel back and forth (`examples/43_gpu_video.apsi`):

```apsi
@gpu
fn brightness_mask(frame, out, level: Float):
    parallel for y in 0..frame.shape[0]:            # rows x columns: one thread per pixel
        for x in 0..frame.shape[1]:
            let v = 0.299 * frame[y, x, 0] + 0.587 * frame[y, x, 1] + 0.114 * frame[y, x, 2]
            out[y, x] = 1.0 if v > level else 0.0

let out = to_gpu(zeros(1080, 1920, dtype=f32))
rt.video(rt.camera(0, "fhd"), fn(frame, info) => brightness_mask(frame, out, 128.0), fps=60)
```

## Worked example: a temperature controller at 500 Hz

A complete control loop with a simulated heater, so it runs anywhere. In a real system `temp` comes from a sensor
and `power` goes to an output; the loop and the controller stay the same.

```apsi
# a temperature controller at 500 Hz: a simulated heater, a PI controller, and the loop's timing report
use rt

var temp = 20.0                         # °C, the simulated plant
var integral = 0.0
let target = 60.0
let dt = 1.0 / 500

fn control(tick, t):
    let err = target - temp
    integral = integral + err * dt
    let power = min(max(2.0 * err + 0.5 * integral, 0.0), 100.0)     # PI, limited to 0..100 %
    temp = temp + dt * (0.5 * power - 0.2 * (temp - 20.0))           # heating minus loss to the room

let s = rt.loop(500, control, seconds=3)
print(s)
print(f"temperature after 3 s: {temp:.1f} °C (target {target})")
```

```text
1499 ticks at 499.7 Hz (target 500 Hz), lateness p50 0.3 µs / p99 65.8 µs / max 2236.7 µs, missed 1, work 0.2 % of the time
temperature after 3 s: 59.1 °C (target 60.0)
```

This was measured on a shared 2-core cloud VM. How to read the report:

* **missed 1**: once the VM took the processor away for about 2 ms (the `max` lateness). The tick was skipped,
  not run late, so the controller's time step `dt` stays true for every tick that does run.
* **lateness p99 65.8 µs**: 99 % of ticks started within 66 µs of their deadline. On a desktop or a dedicated
  machine expect the numbers in the table at the top of this page.
* **work 0.2 %**: the controller itself is tiny; most of the time the loop waits. If `work` approaches 100 %, the
  rate is too high for what each tick does: lower the rate, or move the math into an `@native` function.
* After 3 s the temperature is close to 60 °C; raise the proportional gain (2.0) to get there faster,
  and lower it if it starts to oscillate.
