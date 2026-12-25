# Hit boxes: `use collide`

Hit boxes that fit each object's own shape, for 2D and 3D games. Plain Apsi: the same module in `apsi run` and in
native programs (`apsi/aot/lib/collide.apsi`).

```apsi
use collide
use geometry

var world = collide.World()
let floor = world.add(collide.box([50.0, 0.5, 50.0]), [0.0, -0.5, 0.0], static=true)
let hero = world.add(collide.capsule([0.0, -0.6, 0.0], [0.0, 0.6, 0.0], 0.3), [0.0, 2.0, 0.0])
let crate = world.add(collide.fit(geometry.cube(1.0)), [3.0, 0.5, 0.0])        # fitted to the model

for c in world.contacts():                 # who touches whom, how deep, which way out
    print(c.a, c.b, c.depth, c.normal)
let hit = world.raycast([0.0, 10.0, 0.0], [0.0, -1.0, 0.0])                     # Hit(body, t, point, normal)
let pos = world.slide(hero, [0.5, -0.1, 0.0])  # walk: stops at walls and slides along them
```

## Shapes

| Shape | Made by |
|---|---|
| sphere | `collide.sphere(center, radius)` |
| box (oriented) | `collide.box(half_sizes, center, rotation)` (rotation: a quaternion `[x, y, z, w]`, as `gfx.quat`) |
| capsule | `collide.capsule(a, b, radius)` (characters, limbs) |
| convex hull | `collide.hull(points)`: any convex shape, exactly |
| triangle mesh | `collide.mesh(vertices)`: any triangles, concave too (levels, terrain), with its own tree of triangles |
| compound | `collide.compound([(shape, offset, rotation), ...])`: several shapes as one hit box |

## Fitting to a model

`collide.fit(vertices, kind)` makes the tightest hit box of a kind for a model's vertices (rows with x, y, z first,
as `use geometry` and `use assets` give them):

- `"box"`: oriented along the model's own main axes (from the spread of its points), or axis-aligned when that is
  smaller.
- `"sphere"`: holds every vertex.
- `"capsule"`: along the main axis, the shortest that holds every vertex.
- `"hull"`: the model's convex shape (up to 64 points kept: the extreme points in 38 directions for larger models).
- `"mesh"`: the triangles themselves.
- `"auto"` (the default): the box, sphere or capsule with the least volume.

`collide.fit_scene(models, kind)` and `world.add_scene(models)` take a whole scene at once and make **one hit box
per object**, never one box round all of it.

## The world

- `world.add(shape, position, rotation, layer=1, mask=-1, static=false, data=none)` gives an id. `layer` is the
  bits a body is on, `mask` the layers it touches. Two static bodies are never tested against each other.
- `world.move(id, position, rotation)`, `world.remove(id)`, `world.body(id)`.
- `world.pairs()`: the pairs whose boxes meet (sweep and prune along x, with the order kept from the last call, so
  bodies that moved a little cost little).
- `world.contacts()`: `Contact(a, b, normal, depth)` for every pair that really touches: exact tests for
  sphere, box and capsule pairs (separating axes for two boxes), GJK and EPA for the rest. Move body `a` by
  `normal * depth` to part the two.
- `world.raycast(origin, direction, max_distance, mask, ignore)`: the nearest `Hit(body, t, point, normal)`, through
  a tree of the bodies' boxes.
- `world.sweep(id, delta)`: the first `Hit` when a body moves by `delta` (`t` is 0..1 of the move): a fast bullet
  does not pass through a thin wall.
- `world.slide(id, delta)`: move, stop at what is hit and slide along it (a character controller);
  `world.push_out(id)` moves a body out of what it overlaps.
- `world.overlap(shape, position, rotation)`: the ids a shape there would touch.

## Checked

`tests/test_collide.py`: a scene with every shape, the same output in `apsi run` and a native build; 300 random
bodies (all kinds, a third of them turned) whose pairs match testing every pair, whose 51 contacts each part
their bodies, and 200 rays that match testing every body.

## Speed

Measured once in a native build on the 2-core test machine (`/tmp` benchmark, not in the repository): 2,000
moving spheres and boxes on a static floor, about 5,700 contacts a frame: moving all of them 2.5 ms, finding the
pairs 4.3 ms, pairs and exact contacts 13.5 ms a frame. 1,000 rays: 0.12 ms each.

## Not yet

Rigid-body dynamics (forces, stacking, friction), joints, and 2D-only shapes (use the 3D shapes with z = 0).
