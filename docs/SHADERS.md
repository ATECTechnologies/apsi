# GPU kernels and shaders in Apsi (Vulkan, OpenGL)

GPU code is ordinary Apsi with a decorator. Apsi compiles it itself, with no SDK, no GLSL / HLSL compiler and no
LLVM: to **SPIR-V** for Vulkan (every vendor: AMD, NVIDIA, Intel, Apple through MoltenVK, phones, and Mesa's
lavapipe on the processor) and to **GLSL 4.50** for OpenGL.

## Kernels (compute)

```
@kernel                       # one GPU thread per index: i = 0 .. n-1 (64 threads per group)
fn saxpy(i: Int, a: Float, x: Buffer[Float], y: Buffer[Float]):
    y[i] = a * x[i] + y[i]

@kernel((8, 8))               # 2-D: the first two Int parameters are the indices, 8 x 8 threads per group
fn shade(x: Int, y: Int, w: Int, out: Buffer[Float]):
    out[y * w + x] = Float(x * y)

saxpy(n, 2.0, xs, ys)         # the grid size first, then the other arguments
shade((width, height), width, pixels)
```

- Lists and tensors passed for `Buffer[Float]` / `Buffer[Int]` go to the card as 32-bit numbers; the ones the
  kernel writes come back into the same list or tensor.
- With no Vulkan device (or `APSI_VK=0`) the body runs on the processor for every index, with the same results
  (in 64-bit numbers). `apsi run --python` runs it on the processor too.
- The device: the fastest one (discrete > integrated > others); `APSI_VK_DEVICE=k` picks the k-th. A compute-only
  queue family is used when the device has one (AMD's asynchronous compute queues). Pipelines are cached by their
  SPIR-V and buffers are reused, so a kernel called in a loop allocates nothing after its first call.

## Shaders (graphics)

```
struct Scene:
    view_proj: Mat4
    light_view_proj: Mat4
    light_dir: Vec3
    light_color: Vec3
    camera: Vec3
    albedo: Vec3
    metallic: Float
    roughness: Float
    exposure_ev: Float

@vertex                       # parameters: the vertex's attributes (locations 0, 1, ...), uniforms, textures
fn vs(pos: Vec3, normal: Vec3, scene: Uniform[Scene]):
    let world = vec4(pos, 1.0)
    let lp = scene.light_view_proj * world
    return (scene.view_proj * world, normal, pos, lp.xyz / lp.w)   # the clip position, then what fs gets

@fragment
fn fs(normal: Vec3, world: Vec3, light_pos: Vec3, scene: Uniform[Scene], shadow_map: Texture) -> Vec4:
    let v = scene.camera - world
    let coord = vec3(light_pos.xy * 0.5 + vec2(0.5), light_pos.z)
    let lit = shadow_pcss(shadow_map, coord, 0.002, 1.0 / 2048.0, 4.0)
    var c = pbr(normal, v, -scene.light_dir, scene.light_color, scene.albedo, scene.metallic, scene.roughness) * lit
    c += ambient_ibl(normal, v, scene.albedo, scene.metallic, scene.roughness, vec3(0.03), 1.0)
    return vec4(linear_to_srgb(aces(exposure(c, scene.exposure_ev))), 1.0)
```

In a compiled program a `@vertex` / `@fragment` function's value is its SPIR-V (`Bytes`), for a pipeline.

## HLSL, Metal and WebGPU too

`apsi.shader.compile_text(src, name, lang)` writes the same stage as **HLSL** (`lang="hlsl"`: Direct3D 12 through
dxc to DXIL, or Vulkan through `dxc -spirv`; `[[vk::binding]]` keeps Vulkan's numbers), **MSL** (`"msl"`: Metal) or
**WGSL** (`"wgsl"`: WebGPU in the browser). The resource numbering is the SPIR-V writer's (buffers, then uniforms,
then textures); matrices stay column-major in every language. WGSL and Metal have no 64-bit floats. These three are
written by Apsi but not yet run through dxc, Metal or a browser here.

## Checking and profiling: `apsi shader`

```
apsi shader scene.apsi                  # each @kernel / @vertex / @fragment: instruction counts by kind
apsi shader scene.apsi --check          # SPIR-V through spirv-val, GLSL through glslangValidator (when installed)
apsi shader scene.apsi --stage shade --lang hlsl     # the text (glsl, hlsl, msl, wgsl, spirv-asm)
apsi shader scene.apsi --json
```

The counts are a static profile of the SPIR-V, the same on every card: arithmetic, transcendental (sin, exp, pow,
sqrt ... on the slower units), texture samples, memory and branches. They show what a change costs before it runs;
the time it takes is the card's. Checked here: every stage of tests/gfx/effects.apsi passes spirv-val and
glslangValidator.

## The language

- Types: `Float` (32-bit on the GPU), `Float64`, `Int` (32-bit), `UInt`, `Bool`, `Vec2`-`Vec4`, `IVec2`-`IVec4`,
  `Mat2`-`Mat4`, `Buffer[T]`, `Uniform[Struct]`, `Texture`, and `struct`s.
- Statements: `let`, `var`, `=`, `+=` …, `if` / `elif` / `else`, `for i in a..b` (and `range(...)`), `while`,
  `break`, `continue`, `return`; `let (a, b) = ...` unpacks.
- Arithmetic as in Apsi: `/` divides into a Float also for Ints, `//` and `%` round toward minus infinity (Python's
  rules, also for negative numbers), `**` is a power. `v.xyz`, `v.x = ...`, `m * v`, `a @ b`.
- Functions: `vec2`-`vec4`, `ivec2`-`ivec4`, `mat2`-`mat4`, `Float()`, `Int()`, `abs`, `min`, `max`, `clamp`,
  `mix`, `step`, `smoothstep`, `floor`, `ceil`, `fract`, `round`, `trunc`, `sqrt`, `rsqrt`, `pow`, `exp`, `log`,
  `exp2`, `log2`, trigonometry, `atan2`, `dot`, `cross`, `length`, `distance`, `normalize`, `reflect`,
  `refract`, `fma`, `transpose`, `all`, `any`, `radians`, `degrees`, `sample(tex, uv)`, `sample_lod`, `sample_grad(tex, uv, dx, dy)`, `barrier()`,
  `len(buffer)`.
- Your own helper functions (no decorator) are inlined where they are called.
- Errors say what and where (`line 3: unknown GPU function frobnicate`) when the program is built.

## The library (written in the shader language: `apsi/shader/lib/lighting.apsi`)

| Area | Functions |
|---|---|
| Simple lighting | `lambert`, `blinn_phong`, `attenuation`, `spot`, `rim`, `fog`, `height_fog` (thinner up high, integrated exactly along the ray) |
| PBR (Cook-Torrance) | `pbr`, `distribution_ggx`, `geometry_smith`, `fresnel_schlick`, `fresnel_schlick_roughness`, `ambient_ibl` |
| Shadows | `shadow_hard`, `shadow_pcf` (5 x 5 filtered, soft edges), `shadow_pcss` (penumbra by blocker distance) |
| HDR and color | `exposure`, `reinhard`, `aces`, `filmic` (Hable), `linear_to_srgb`, `srgb_to_linear`, `luminance` |
| Surfaces | `normal_from_map`, `surface_normal` (normal map + tangent), `to_tangent`, `parallax` (occlusion mapping), `triplanar` |
| Environment | `equirect_uv`, `environment` (image-based light from a panorama: blurry reflections by roughness) |
| Post passes | `fxaa`, `bright_pass`, `blur9` (separable Gaussian), `bloom`, `vignette`, `chromatic`, `god_rays` (light shafts towards the sun on screen), `motion_blur` (8 samples along the pixel's velocity), `taa` (temporal anti-aliasing: the history clamped to this frame's 3 x 3 neighbourhood, no ghosts) |
| Particles | `particle_fade(age, life)`; the particles themselves: `geometry.Particles` (emit, step, camera-facing quads of 10 floats: position, uv, color, age / life) |

A function of the same name in your program replaces the library's.

## Checked

SPIR-V from Apsi passes Khronos' validator (`spirv-val --target-env vulkan1.1`), the GLSL passes
`glslangValidator` for Vulkan and OpenGL, and kernels run through Vulkan (lavapipe in the tests) with results
equal to the processor's (`tests/test_shader.py`, `tests/native_aot/gpu_kernel.apsi`). Not yet run on a physical
AMD / NVIDIA / Intel card.

## Drawing: `use gfx`

```
use gfx

let verts = [[-0.8, -0.8, 1.0, 0.0, 0.0], [0.8, -0.8, 0.0, 1.0, 0.0], [0.0, 0.8, 0.0, 0.0, 1.0]]
let img = gfx.draw(vs, fs, verts, {"tint": {"color": [1.0, 1.0, 1.0], "gain": 2.0}}, 640, 480)
let shadow = gfx.draw_depth(shadow_vs, verts, {"scene": scene}, 2048, 2048)       # a shadow map
let lit = gfx.draw(vs, fs, verts, {"scene": scene, "shadow_map": shadow}, 1280, 720)
```

- `gfx.draw(vs, fs, vertices, resources, width, height, clear=[r, g, b, a], cull=false)` gives the picture as a
  tensor (height, width, 4) of floats: HDR values above 1 are kept (tone-map in the shader or afterwards).
  `gfx.draw_depth(vs, vertices, resources, width, height)` gives the depth (height, width), 0 near .. 1 far.
- `vertices`: one row per vertex, the vertex stage's inputs side by side (`pos: Vec2, rgb: Vec3` is 5 numbers);
  every 3 rows are a triangle; counter-clockwise triangles face the camera (`cull=true` drops the others).
- `resources`: by parameter name. A `Uniform[S]` is a struct value or a dict of its fields (packed with std140,
  matrices column by column); a `Texture` is an image tensor (height, width, 1..4 channels) or a depth result.
- The two stages share one numbering of their resources (the same name is the same resource), and what the vertex
  stage returns after the position must be what the fragment stage takes; a mismatch is reported with both types.
- Conventions: clip-space y points up, depth runs 0..1 (Vulkan's), row 0 of a result is the top of the picture,
  texture v points up (v = 0 is an image's bottom row), so a shadow map from `draw_depth` is read with
  `light_pos.xy * 0.5 + 0.5`. `gfx.perspective(fov_y, aspect, near, far)`, `gfx.ortho(l, r, b, t, near, far)` and
  `gfx.look_at(eye, target, up)` make matrices for these conventions.
- `gfx.texture(image, repeat=false, mipmaps=true, bits=32)` keeps an image on the card: `repeat` wraps uv round
  (tiled floors), `mipmaps` (on unless `mipmaps=false`) makes the chain of smaller copies (sampled trilinearly, and
  anisotropically up to 16x when the card can), so textures far away or at a slant do not shimmer when the camera
  moves; up close the image is the same. `bits=8` stores 8 bits a channel (a quarter of the memory).
  `gfx.surface(image)` is all three. `gfx.save(image, path)` writes a PNG.
- `use geometry`: `plane`, `cube`, `sphere`, `cylinder`, `torus`, `obj(path)` (Wavefront models) give vertices of
  position, normal, uv and tangent (12 floats); `tag(vertices, [values])` adds a material to every vertex;
  `tangents`, `normal_map(height)`, `bricks`, `noise`, `checker`, `sky` (a panorama) make what textured lighting
  needs. `examples/gfx_materials.apsi` uses all of it.
- `draw(..., keep=true)` / `draw_depth(..., keep=true)` keep the
  result there as a texture for the next pass (a shadow map never comes back to the processor).
- Through Vulkan on any vendor's card, or Mesa's lavapipe on the processor; `gfx.device()` names the device.
  The same in `apsi run`, `apsi build` and `apsi build --native` (the C runtime reads what each binding is from a
  note Apsi writes into the SPIR-V); `tests/test_gfx.py` draws a lit scene with a shadow map on lavapipe and
  compares the three. In compiled programs all drawing stages share one resource numbering.

### Windows

```
let win = gfx.window("My game", 1280, 720, vsync=true)     # aa=4: smooth edges (4 samples a pixel) unless aa=1
while win.open():
    if win.pressed("escape"):
        break
    let (mx, my) = win.mouse()
    win.present(vs, fs, vertices, {"scene": scene}, clear=[0.0, 0.0, 0.0, 1.0])
win.close()
```

- `win.open()` handles the window's events and is false once it is closed; `win.key(name)` (held),
  `win.pressed(name)` / `win.released(name)` (this frame), `win.mouse()`, `win.button(n)`, `win.clicked(n)`,
  `win.wheel()`, `win.size()`, `win.title(text)`. Keys: letters, digits, space, enter, escape, tab, backspace,
  arrows (left, right, up, down), shift, ctrl, alt, f1..f12, delete, home, end, pageup, pagedown.
- `win.present(...)` takes what `gfx.draw` takes and draws at the window's size into a Vulkan swap chain (made
  again when the window is resized). The picture is drawn in float (HDR) and copied to an sRGB window image, which
  converts linear colours to sRGB: tone-map HDR in the shader first. `vsync=false` asks for the lowest latency the
  driver offers (mailbox, else immediate).
- X11 on Linux (libX11 is opened only when a window is), Win32 on Windows. Measured here under Xvfb with lavapipe
  (Vulkan on the processor): a 320 x 240 triangle at 1.4 ms a frame, both engines (tests/test_gfx_window.py checks a
  screenshot; keys and mouse clicks are sent through XTest and read back, both engines). Two frames in flight: a
  frame is shown without waiting for it to finish. The Windows window code compiles with MinGW but has not run on
  Windows yet; macOS has no window yet.

### Steady 3D

- `reverse_z=true` with `gfx.perspective_reverse_z(fov_y, aspect, near)`: depth 1 at near and 0 at infinity (no far
  plane). Float depth then keeps its precision far away: two walls 0.5 apart at 50 km are drawn right
  (tests/gfx/zfight.apsi: all 4096 pixels wrong with the usual projection, none with reverse-Z).
- Big worlds without shaking: keep positions in Float (64-bit) on the processor and give the card positions
  relative to the camera: `gfx.relative(vertices, eye)` with `gfx.look_at_relative(eye, target, up)`.
- `gfx.translate`, `gfx.scale`, `gfx.rotate(axis, degrees)`, quaternions (`gfx.quat`, `quat_mul`, `quat_rotate`,
  `quat_matrix`, `slerp`, `quat_normalize`): rotations without gimbal lock and smooth interpolation.

### 2D

`use canvas` draws in pixels with no shader of your own: boxes (round corners), circles and ellipses, lines with
round ends, polylines, triangles, any simple polygon (ear clipping), images (a part of one, tinted, turned), text,
and a transform stack (`save`, `restore`, `translate`, `rotate`, `scale`). Edges are smooth (a distance to the edge
per pixel, so a circle stays round at any size). Everything drawn until `render()` / `texture()` / `present(window)`
is one draw call; more than three images in a frame are drawn in passes by the canvas itself.

```apsi
use canvas
var c = canvas.Canvas(800, 600, background=[0.08, 0.08, 0.1, 1.0])
c.rect(40, 40, 200, 120, [0.9, 0.3, 0.2], radius=12)
c.circle(400, 300, 80, [0.2, 0.7, 1.0], line=4)
c.line(0, 590, 800, 590, [1.0, 1.0, 1.0], width=2)
c.text("SCORE 120", 20, 20, 21, [1.0, 1.0, 1.0])
let picture = c.render()                 # or c.present(window) every frame
```

Lower level, with your own stages:

- `gfx.ortho2d(width, height)`: pixel coordinates, (0, 0) top-left, y down. `gfx.sprite(x, y, w, h, u0, v0, u1, v1,
  extra...)`: the 6 vertices of a rectangle (texture part from a sprite sheet, v = 0 the image's top row); add the
  sprites of a frame together and draw them in one call. `blend="alpha"` (or `"add"` for lights), `depth=false`
  draws in order.
- Lights and soft shadows in 2D (shader library): `light_2d`, `normal_light_2d` (normal-mapped sprites),
  `shadow_2d(sdf, size, p, light, softness)` sphere-traces a distance field of the occluders; `gfx.sdf(mask)` makes
  it exactly (Euclidean, in pixels) from any mask or sprite alpha; `sdf_circle`, `sdf_box` for shapes.

## Not yet

Windows on macOS, several frames in flight (each present now waits for its frame), buffers of vectors / structs from Apsi, shared (workgroup) memory and
atomics.
