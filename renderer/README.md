# step21-render

An OpenGL renderer for STEP models, built on the
[`step21`](../README.md) reader. It tessellates the shape geometry of a
Part 21 file (exact B-rep, swept and CSG solids, or AP242 tessellated) into triangle meshes and draws
them with OpenGL 3.3 (moderngl), either in an interactive window or offscreen
to a PNG, with the file's graphical PMI (dimensions, tolerances, datums,
notes), its saved views, and the faces and edges each piece of PMI applies
to. A menu bar opens pages in a panel on the right of the window: what the
model contains (faces by surface type, edges, vertices, PMI by kind), its PMI,
how watertight its mesh is, and the tessellation settings, kept per user.

It lives beside `step21` as a separate uv workspace package so that `steplib`
keeps `dependencies = []`; this one needs numpy, mapbox-earcut, moderngl,
glfw and manifold3d (boolean operations).

## Command line

```
uv run step21-render part.stp                       # interactive window + info panel
uv run step21-render part.stp -o part.png           # offscreen PNG
uv run step21-render part.stp -o top.png --view top --ortho --size 1200x900
uv run step21-render part.stp --stats               # tessellate only, print statistics
uv run step21-render part.stp --saved-view MBD_A -o a.png   # a saved view and its PMI
uv run step21-render part.stp --classify 10,0,5 --classify 0,0,0   # inside the material?
```

| Option | |
|---|---|
| `-o, --output FILE` | write a PNG instead of opening a window; refused (exit 2) when FILE has a STEP extension (`.stp`, `.step`, `.p21`, `.stpz`, `.stpx`), is the input file, or is an existing STEP file |
| `--size WxH` | image/window size (default 1600x1200) |
| `--view` | `iso` (default), `front`, `back`, `left`, `right`, `top`, `bottom` |
| `--azimuth`, `--elevation` | camera angles in degrees (Z up; an elevation past ±90 looks from over the pole, upside down) |
| `--ortho` | orthographic projection |
| `--no-edges` | do not draw the B-rep edges |
| `--origin` | draw the file's origin in the PNG: arrows along +X, +Y, +Z (red, green, blue), labelled, over the model (the window always starts with them; `A` hides them) |
| `--background`, `--color` | `#RRGGBB` background / colour for unstyled geometry |
| `--quality` | `draft`, `normal`, `fine` tessellation, for this run (default: the settings file's, see below) |
| `--show-hidden` | also draw invisible and supplemental (construction) geometry and PMI |
| `--no-pmi` | do not draw graphical PMI |
| `--no-gui` | start with the panel closed (`Tab` or a menu opens it) |
| `--schema FILE` | the AP242 MIM long form for the Validity page (default: the repository's `docs/mim_lf.exp`) |
| `--saved-view NAME` | start in a saved view of the file: its camera and the PMI it lists (names: `--stats`) |
| `--no-section` | do not cut the geometry in a saved view that is a section |
| `--flip-section` | keep the other side of a section (some files write its planes reversed) |
| `--short-names FILE` | ISO's `short-names.txt`, for files that abbreviate entity names (default: the repository's `docs/short-names.txt`, if present) |
| `--stats` | print bodies, faces, topology (faces, edges, vertices), faces per surface type, triangles and mesh vertices, units, PMI (and how much links to geometry), saved views, boolean operands sewn by position, timing; no OpenGL needed |
| `--classify X,Y,Z` | say whether a point (model units; repeatable) is `inside` the material of the B-rep solids, `outside`, on a `boundary` or `unknown`, naming the solids holding it, then exit; no OpenGL needed (see [Inside or outside](#inside-or-outside-the-material)) |

Window controls: left-drag orbits about the point of the model under the
cursor where the drag starts (that point stays put on screen; off the model,
about the view's centre), with no limit: dragging on carries the view over
the top and upside down; right/middle-drag pans, wheel zooms;
hovering over a piece of PMI turns it and the geometry it applies to orange
(its datum features green), names it in the title bar and prints its
semantics and links to the console; clicking it selects it (clicking empty
space clears the selection);
`1`-`7` named views, `F` fit, `E` edges, `O` orthographic, `P` PMI on/off,
`A` the file's origin on/off (arrows along +X, +Y, +Z in red, green, blue,
drawn over the model; also on the Display page),
while a Coordinate Systems step waits for a face, a click picks it and `Esc`
cancels;
`V`/`Shift+V` next/previous saved view (after the last, back to the default
PMI), `X` section on/off and `Shift+X` flipped, `S` screenshot (of the 3D view), `Tab` show/hide the panel, `Esc` close an open menu, `Q`/`Esc`
quit. The saved view's PMI and section stay while you
orbit; `F` fits the model in the view's direction.

A menu bar runs across the top of the window and the page chosen from it
opens in the panel on the right (its `x` closes it). Both are drawn with
OpenGL in the same window and thread as the model (a small immediate-mode GUI,
the `gui` package, with an embedded 5x7 bitmap font), so they need no GUI
toolkit and work wherever the viewer does, macOS included. Text scales with
the monitor's content scale.

The window opens at once and the file is read and tessellated in a
background thread; a status bar along the bottom shows each task that runs
in the background (loading the file, tessellating it again with new
settings, the AP242 validation, writing surface points): its name, what it is
doing (e.g. *tessellating 318/635* faces, *joining faces*, *PMI*), the seconds
it has taken and a bar (a sweeping block when it cannot say how far it is).
When nothing runs it shows the last task's time, or why it failed (a file
that cannot be read, a saved view the file does not have). The model and the
panel stay usable while a task runs; a new tessellation replaces the shown
one when it is done.

A solid with 1,000 faces or more is meshed by several copies of the program
at once (one per 300 faces, at most one per processor and six), each given
runs of neighbouring faces from a shared queue; the joining of the faces
afterwards runs in the main program. The meshes are bit for bit those of one
process. The copies read the model from a private temporary folder and write
their meshes there as plain arrays (no pickle, no sockets); the folder is
removed when they are done, and whatever a copy fails to do is done by the
main program instead. `STEP21_RENDER_WORKERS=n` sets their number (`0`: none).
On `DWG0302716` (3,601 faces, 8 cores) opening takes about 21 s with them and
29 s without.

**STEP Info**

* **Model**: file and length unit, size; bodies, faces (surfaces), edges and
  vertices (B-rep topology, each item counted once however often an assembly
  places it); faces per surface type (plane, cylinder, cone, sphere, torus,
  B-spline surface, ...); edges per curve type; triangles, mesh vertices and
  timing of the tessellation; annotations per kind (geometric tolerance,
  size/location dimension, datum feature, datum target, note) with the
  tolerance types, how many are hidden and linked, and the saved views.
* **PMI**: every annotation with its kind (`*` marks one not linked to
  geometry), filterable by kind (the `Kind` button cycles). Clicking one
  selects it: it and its geometry are highlighted in the 3D view, even when it
  is hidden or PMI is off, and its details are listed above (e.g. *applies
  to: 2 faces (cylinder 2)*, visibility, the saved views that show it, and
  its UUIDs if it has any: on the annotation occurrence, on a callout holding
  it or on the semantic PMI it presents, from a `UUID_ATTRIBUTE`
  (`V4_`/`V5_`/`HASH_BASED_V5_`..., AP242 edition 3) or a UUID-named entry of
  the Part 21 ANCHOR section, each with its version and what it is on);
  clicking it again or `Clear` deselects it. The annotation under the mouse in
  the 3D view is marked in the list; clicking PMI in the 3D view selects it
  and scrolls the list to it.
* **Mesh / watertight**: triangles and mesh vertices; how many solids and
  shells are watertight, with the open edges (used by one triangle: a gap),
  non-manifold edges (by more than two), misoriented edges (two triangles
  facing the same way) and triangles collapsed by welding; the boolean
  operands that had to be sewn by position (and the widest gap) or could not
  be; and each item with its result (Euler characteristic when watertight).
  Solids are checked as the watertight algorithm builds them, B-reps stitched
  by identity (the drawn mesh keeps each face's own vertices for highlighting,
  so neighbouring faces meet at T-junctions); shells, surfaces and
  triangulated items as drawn, welded within the watertight tolerance.
* **Saved views (n)**: the default PMI and every saved view of the file
  (with `section`/`clipped` tags and how many annotations it shows); a click
  shows one (its camera and PMI), a second click goes back to the default.
  For the view shown: its STEP id, projection, window, PMI count and
  clipping, and, when it cuts, the `Section` and `Flip section` switches.
* **Section views (n)**: only the saved views that cut the geometry (a
  section of `CAMERA_MODEL_D3_MULTI_CLIPPING` planes, or the camera's front,
  back and side clipping planes), with the planes of the one shown and the
  same switches (`X`/`Shift+X`).
* **Validity (Part 21, AP242)**: how well the file conforms to the two
  standards, each with its findings (instance id, code, message; at most 200
  listed).
  *ISO 10303-21:2016*: the file parsed with the edition-3 grammar; the header
  section (clause 8): one `FILE_DESCRIPTION`, `FILE_NAME`, `FILE_SCHEMA` each,
  in that order and first; their attribute counts and types (`STRING (256)`,
  non-empty lists, no `$`); the implementation level (`4;1`-`4;3`, or `3;1`/
  `2;1` and their restrictions: no anchor, reference or signature section,
  EXPRESS constants, `SCHEMA_POPULATION`, and for `2;1` one data section
  without parameters and no `FILE_POPULATION`/`SECTION_*`); the ISO 8601 time
  stamp; capital, distinct schema names; entity ids defined more than once
  (clause 11: `duplicate-id`); and the data's integrity (undefined
  references, malformed binaries, enumerations, reals).
  A file that repeats an entity id still opens when every repeat is
  identical to the first definition: it is read as one instance (so no
  reference is ambiguous) and the id is listed here. If a repeat differs,
  the file does not open: which of the two a reference means cannot be told.
  *AP242*: whether `FILE_SCHEMA` names the AP242 MIM long form, and the data
  validated against it (`step21.validate` with ISO's `mim_lf.exp`, AP242
  edition 4): entity names, attribute counts and types, aggregates, `INVERSE`
  and `UNIQUE` rules, complex-instance structure; counts by code and a filter.
  This structure check starts in the background when the page is first shown
  (about a second for the NIST files); `Add rules (slow)` also evaluates every
  WHERE, domain and global rule (10-30 s). Only definite violations are
  reported, and files written for earlier AP242 editions may differ from
  edition 4 in places. The schema is ISO's and not part of the package: it is
  `docs/mim_lf.exp` in the repository, `--schema FILE` names another.
  Of the NIST corpus, only STC-10 breaks Part 21 (`$` for
  `FILE_NAME.authorization`); against AP242 every file has findings (see the
  steplib README's validation section).

**Operation**

* **Point groups**: the faces the points go on. Each group has a name, its
  own **Point spacing** and **Edge offset** (a slider, log scale from 0.02 %
  to 5 % of the model's size for the spacing, 0 to 5 % for the offset, and
  a typed value in the model's unit that may go beyond either range; the
  page warns above about a million points), its **Minimum points per face**
  (a slider from off to 50, or a typed whole number up to 10,000), and its
  faces, picked in the
  view: **Pick faces**, then each click on a face adds it or, clicked again,
  removes it, until **Done picking** (Esc cancels). The faces of one placed
  part lying on the same cylinder (same axis line and radius) or the same
  cone (same apex, axis and angle) and joined by shared edges are one
  feature: clicking either half of a split cylinder picks both, while two
  bands of one diameter apart (journals either side of a collar) stay two
  features. The spacing, and an offset other than 0, must be at least a
  millionth of the model's size. A face belongs to one group: picking one
  another group holds moves it when the group is saved. **Up**/**Down**
  order the groups; that is the order in the file. The faces of the group
  being edited are tinted, other groups' faces in a dimmer tint. Groups are
  stored per STEP file (by its content) in the settings folder, beside the
  alignments; a picked face missing from the model is listed and skipped.
* **Surface points**: points with unit normals on the grouped faces of the
  drawn B-rep items (faces in no group get none), written to a `.xyz` file
  (`x y z i j k` per line, space separated, in the model's length unit),
  group after group with nothing between them; within a group, features in
  the order picked. While a group is open in the editor there is no Save
  (save or cancel it first). **Save .xyz file** writes `<file>-points.xyz` (numbered
  if it exists) next to the STEP file, in the background, and reports
  points per group, faces that got none and what could not be sampled.
  A cylinder or cone feature is sampled in **full rings**: rows along its
  axis a spacing apart (along the slant on a cone), in the direction of the
  first-picked face's axis, and on each row one ring of points at an even
  pitch all the way round (counter-clockwise about that axis), whichever
  face each point falls on, so the points line up across the seam and from
  row to row. A ring starts at the beginning of the arc the faces cover, or
  for a closed ring at the start of the first-picked face (a single full
  face: at its seam), half a pitch in. The edge offset
  is kept from the feature's outer edges only - its ends and, on a part
  ring, the edges where the circle is missing - not from the seams between
  its faces (or a face's own seam).
  On every face the edge offset is kept from **harsh edges** only: where
  the two faces meeting at the edge are not smooth and continuous - an edge
  break, a chamfer, perpendicular faces, any angle between their tangent
  planes above 1 degree at some point of the edge - or where the edge bounds
  no other face (a surface model's border). Across a smooth edge (a fillet
  meeting the face tangentially, a face split on one surface) the points run
  on to the edge. An edge whose faces' normals cannot be found everywhere
  along it (a pole, an apex) counts as harsh.
  A face that the spacing and offset leave with fewer than the group's
  **minimum points** (a small face, or one narrower than twice the offset)
  is sampled again: finer (the spacing divided by the square root of 2 each
  round, down to a millionth of the model's size) while the face has fewer
  points than the minimum even without the offset, then with the offset
  halved (in the end 0) while the offset is what removes them. The points
  stay an even grid at the final spacing, so a face may get somewhat more
  than the minimum. A cylinder or cone feature is made finer as a whole,
  until each of its faces has the minimum, so its rings stay even. A face's
  grid is not taken past two million points; the page reports the faces
  sampled finer and any still under the minimum.
  The points come from the B-rep, not the mesh: each is the face's own
  surface evaluated at a parameter pair (closed forms for planes, cylinders,
  cones, spheres and tori; B-spline evaluation; extrusions and revolutions
  of their curves), so it lies on the surface to rounding, and its normal is
  the surface's `S_u x S_v` with the face's sense (turned with the item's
  placement). On solids the normals are then checked against the material
  with the inside/outside classifier (see *Inside or outside the
  material*): at each face's point farthest from its edges, a point a short
  step ahead along the normal must be outside the solid and one behind it
  inside. A face the file orients wrongly has its normals reversed, so they
  point out of the material even then (the page says how many faces were
  reversed, and how many could not be checked: material thinner than the
  classifier resolves, or next to a face it cannot read; those keep the
  file's orientation). Shells and surface models hold no material and keep
  the file's normals. The check costs time on large free-form parts (CTC-02:
  about 2 s without it, 35 s with), which the status bar shows face by
  face. Per face other than a cylinder or cone, in its parameter space: rows a
  spacing apart along the surface, and points a spacing apart along each
  row (even on planes and cylinders, close to it elsewhere; fewer towards a
  sphere's poles); a point is kept when the face's bounds enclose it - the
  same parameter-space rings the tessellator builds, from edges sampled at a
  millionth of the model's size - and it is at least the offset (in 3-D)
  from every harsh edge of its face. A face is picked on one placement of its
  item. Swept and CSG solids, booleans and triangulated items are not
  B-reps and cannot be picked.
  **Coordinates** chooses the coordinate system written: `STEP` (the file's
  origin, the default) or a saved alignment (see *Coordinate Systems*),
  in which each point and normal is written as `R (p - T)` and `R n`; the
  file is then `<file>-points-<alignment>.xyz` (the name kept to letters,
  digits, `-` and `_`) and the page names the coordinate system of the last
  file.

**Coordinate Systems**

Alignments for a CMM program, built the way CMM software builds them, on
the exact surfaces in the file (never the mesh). The STEP file and its
origin are never changed: an alignment is a rotation `R` and an origin `T`
kept beside the file.

* **Alignments**: the file's alignments (`Add`, `Edit`, `Remove`, which
  asks first). Building one takes three steps:
  1. *Level*: choose an axis (`+X` ... `-Z`) and turn it onto a direction:
     a picked face's **Vector** (its outward normal at the point clicked) or
     **Axis** (of a cylinder, cone, torus, surface of revolution or
     extrusion), or typed `i j k`. `Reverse` flips a picked direction.
  2. *Rotate*: choose one of the four axes perpendicular to the first and
     turn it about the levelling direction onto a picked face's vector or
     axis, or typed `i j k` (projected onto the plane perpendicular to the
     levelling direction), or by a typed **Angle** in degrees. 0 is the
     same-named STEP axis (e.g. STEP +X for X') projected onto the levelled
     plane, positive counter-clockwise about the levelling direction; the
     page names it, and warns when the levelling direction is nearly along
     that STEP axis, where 0 is poorly defined (then the next STEP axis,
     X → Y → Z, is used if they are exactly parallel).
  3. *Translate*: for each of X', Y' and Z' separately, the origin's
     coordinate along it is the mean of the centres of the faces picked
     for it (e.g. X' and Y' from two bores, Z' from the top face), a typed
     value, or the STEP origin's. Centres: a plane's area centroid, the
     point of a cylinder's or cone's axis midway along the face, a sphere's
     or torus's centre. Picking a face again takes it back; `Done picking`
     ends.

  `Pick face` waits for a click on the model (the panel says so; `Esc`
  cancels; dragging still orbits); picked faces are tinted and the
  alignment's axes are drawn at its origin in lighter colours, labelled
  X', Y', Z'. The picked values fill the number fields; typing over one
  makes that input typed. Rotations are Rodrigues' formula. A step that
  cannot be solved (an axis asked of a plane, a rotate direction parallel
  to the levelling one, no centre picked) says why and `Save` waits.
  Alignments are kept per STEP file, by its content, in the settings
  folder (`alignments/<SHA-256 of the file>.json`); one whose faces no
  longer give its stored result is marked *needs review* and keeps its
  numbers.
* **Matrix**: one alignment's transform, in column-vector notation:
  `p' = R (p - T)` and `n' = R n` take STEP coordinates into the
  alignment, so the rows of `R` are its axes in STEP coordinates; the
  switch shows `Rt` instead (`p = Rt p' + T`: its columns are the axes,
  the alignment's pose). `T` is given separately, in the model's unit (a
  3x3 matrix holds no translation), with the whole rotation as an axis
  and angle. `Copy R`, `Copy T` and `Copy all` put plain rows of numbers
  on the clipboard (`Copy all` starts with a `#` line naming the
  equation).

**Settings**

* **Tessellation and watertight**: `Draft`/`Normal`/`Fine` presets, then
  `-`/`+` for the chordal deviation (a fraction of the model's size), the
  angle per segment, the most segments per curve span, and the watertight
  tolerance: the widest gap (a fraction of a solid's size) sewn by position
  when a boolean operand's faces do not share their edges (`off`: none), also
  the weld distance of the Mesh page. `Apply and re-tessellate` saves them and
  tessellates the model again (the camera stays); `Revert` and `Defaults`.
  **Keep meshes on disk** (`No` by default): with `Yes`, a file's finished
  meshes are kept, and opening the same file again with the same settings
  reads them instead of tessellating (`DWG0302716`, 3,601 faces: 4 s instead
  of 21 s). It counts from the next time a file is opened. Any change to the
  file, the tessellation settings or the program version makes new meshes.
  They are copies of your model's shape, kept in
  `%LOCALAPPDATA%\step21-render\meshes`, `~/Library/Caches/step21-render/meshes`
  or `$XDG_CACHE_HOME/step21-render/meshes` (default `~/.cache`; or the folder
  `STEP21_RENDER_CACHE` names), up to 2 GB, the ones used longest ago
  removed first. `No` stops using them; `Delete kept meshes` removes them.
* **Display**: edges, PMI and orthographic switches, the named views and
  fit, a screenshot button and help.

The settings are kept in a JSON file per user: `%APPDATA%\step21-render\config.json`
on Windows, `~/Library/Application Support/step21-render/config.json` on
macOS, `$XDG_CONFIG_HOME/step21-render/config.json` (default `~/.config`)
elsewhere, or the file named by the `STEP21_RENDER_CONFIG` environment
variable. It is read at start (also for `-o` and `--stats`) and created with
the defaults when missing:

```json
{"sag": 0.001, "angle": 15.0, "max_segments": 512, "weld": 1e-05, "cache_meshes": false}
```

A value of the wrong type falls back to its default and one out of range is
clamped, with a message on stderr and on the Settings page; a file that cannot
be parsed is left alone and the defaults are used.

Exit status: 0 on success, 1 when there is nothing to draw or no OpenGL 3.3
context, 2 when the file cannot be read or parsed.

Offscreen contexts use moderngl's platform default (on Linux an X display);
`STEP21_RENDER_GL_BACKEND=egl` makes them headless instead, which needs no
display (Mesa's llvmpipe renders without a GPU).

## Windows app (no uv or Python needed)

```
powershell -ExecutionPolicy Bypass -File packaging\windows\build.ps1
```

builds `dist\step21-viewer` with PyInstaller (a dev dependency): a folder of
about 55 MB to copy to any 64-bit Windows PC, with a `VERSION.txt`, and the
same folder as `dist\step21-viewer-<version>.zip`. It runs in its own Python
environment, `%LOCALAPPDATA%\step21-render-build\venv` (or
`UV_PROJECT_ENVIRONMENT`), so building from a WSL checkout leaves that
checkout's Linux `.venv` alone. There,
`install.cmd` copies it to `%LOCALAPPDATA%\Programs\step21-viewer` and
associates `.stp` and `.step` with it, for the current user and without
administrator rights; installing over an earlier version replaces it. A file
type that belongs to another program stays with it: use *Open with* > *STEP
viewer* > *Always*.

ISO's files are not included (ISO licence): `short-names.txt` (for files that
use short entity names) and `mim_lf.exp`, the AP242 MIM long form (for the
Validity page's AP242 check). If you have them, put them beside `install.cmd`,
or run `install.cmd -IsoFiles <folder>`: the installer copies them to
`%LOCALAPPDATA%\step21-render`, where the app looks for them, and says which
are missing; a later install without them keeps the copies there.

`install.cmd -Uninstall` removes the app and the associations and keeps your
settings (`%APPDATA%\step21-render\config.json`) and the copies of ISO's
files, and any kept meshes; `install.cmd -Uninstall -RemoveUserData` removes
those too.

The app has no console: errors are shown in a message box (`launcher.py`), and
screenshots of a double-clicked file go to your Pictures folder. Surface points
files go beside the STEP file, or to Documents when its folder is read-only.
Neither ever replaces a file: a screenshot takes the next free number
(`<file>-<n>.png`), and a points file's numbered name is reserved when you
press Save.
Both packages come from this repository's source.

## Python API

```python
from step21_render import load_scene, OffscreenRenderer, write_png

scene = load_scene("part.stp", quality="normal")   # or a parsed step21.StepModel
load_scene("part.stp", progress=lambda fraction, stage: print(fraction, stage))
                        # fraction 0..1 or None, stage e.g. "tessellating 3/40"
scene.bodies            # [Body(name, step_id, kind, closed, mesh, edges,
                        #       face_ranges, edge_ranges), ...]
scene.stats             # faces, fallback/failed faces, residual, hidden items, ...
scene.length_unit       # millimetres per model unit (25.4 for inch files)
scene.annotations       # [Annotation(name, step_id, color, lines, triangles, hidden,
                        #             applies_to, datums, semantics), ...]
scene.views             # [SavedView(name, step_id, target, forward, up, half_width,
                        #            half_height, orthographic, annotations, section,
                        #            limits), ...]
scene.geometry          # GeometrySummary(faces, edges, vertices, surfaces, curves,
                        #                 face_types): B-rep topology of the drawn items
scene.geometry.surfaces # Counter({'cylinder': 57, 'plane': 56, 'cone': 4})
mesh = scene.mesh()     # TriangleMesh: positions, normals, colors, triangles
mesh.volume(), mesh.area()

renderer = OffscreenRenderer()                     # GLUnavailableError without a GPU
image = renderer.render(scene, width=1280, height=960, view="iso")
image = renderer.render(scene, saved_view=scene.view("MBD_A"))  # its camera and PMI
# ... section=False does not cut a section view, flip_section=True keeps its other side
note = scene.annotations[0]
note.applies_to.items   # ids of the faces/edges it applies to (Highlight)
note.semantics          # ('GEOMETRIC_TOLERANCE+...+POSITION_TOLERANCE',)
image = renderer.render(scene, highlight=note)   # those faces orange, datums green
write_png("part.png", image)                       # (h, w, 3) uint8
```

`load_scene(..., pmi=False)` skips the PMI. `load_scene(...,
settings=Settings(sag=5e-4, weld=1e-6))` sets the accuracy relative to the
model's size and the watertight tolerance (`settings.load_settings()` reads
the per-user file, `save_settings` writes it). Each solid's `Body.solid_check`
and `watertight.check_scene(scene, weld)` give the Mesh page's checks
(`watertight.check_mesh(positions, triangles, tol)` checks any mesh);
`solids.sew(mesh, weld)` makes a manifold, sewing gaps up to `weld`. `SavedView.apply(camera, aspect,
bounds)` points an `OrbitCamera` the way the view does (`OrbitCamera.roll`
and `set_pose` carry its up direction).

`Annotation.uuids` lists an annotation's UUIDs (`Uuid(value, source, role,
item, step_id)`; `uuids.uuid_targets(model)` gives every UUID in a file by the
instance it identifies), `Annotation.definitions` the semantic PMI instances
it presents, `scene.stats.uuid_annotations` how many annotations have one.

`summary.report(scene)` gives the Model page as titled sections of
`(label, value)` rows; `summary.pmi_kind(annotation)` classifies an annotation
(`("geometric tolerance", "position")`) and `summary.annotation_details(scene,
annotation)` describes it. `viewer.run_viewer(scene, gui=False)` starts with
the panel closed; `run_viewer(..., settings=, settings_path=, rebuild=)` saves
applied settings there and calls `rebuild(settings)` for the new scene.
`gui.panel.InfoPanel(scene).build_menu(ui, bar_rect)` lays the menu bar out
and `.build(ui, rect, view_state)` the page shown, for one frame (`gui.Ui`),
returning the actions taken; `gui.gl.UiRenderer(ctx).draw(ui.vertices(),
width, height, ui.font)` draws them, so both can be embedded in another
moderngl application. Build the menu bar first and draw it last (its lists
take the click and lie on top).

The `gui` package is layered so each part can be replaced on its own:
`gui.core` (`Ui`: metrics, text, drawing, input, row layout; numpy only),
`gui.widgets` (label, heading, pair, button(s), checkbox, selectable,
stepper, `ScrollArea`, as plain functions of a `Ui`), `gui.menu` (`MenuBar`
with drop-down `Menu`s), `gui.theme` (`Theme`, the
colours), `gui.fonts` (the `Font` protocol: an atlas plus per-glyph placement
and advance, so proportional fonts lay out correctly; `default_font()` is the
5x7 `BitmapFont`), `gui.gl` (`UiRenderer`) and `gui.panel` (`InfoPanel` over
`Page`s: `ModelPage`, `PmiPage`, `MeshPage`, `SettingsPage`, `DisplayPage`;
`InfoPanel(scene, pages=[...])` takes any object with `menu`, `name`,
`label()` and `build(ui, body, state, frame)`, listed under its `menu`).

`picking.AnnotationPicker(annotations).pick(camera, width, height, x, y)`
finds the annotation under a pixel (screen-space, in numpy).

`GpuScene` (the uploaded scene) and `OrbitCamera` are public too, for embedding
the drawing in another moderngl context.

## What is drawn

* B-rep: `MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, `FACETED_BREP`,
  `SHELL_BASED_SURFACE_MODEL`, `FACE_BASED_SURFACE_MODEL` and bare shells.
  Faces: `ADVANCED_FACE`, `FACE_SURFACE`, `FACE` (+ `ORIENTED_FACE`/shell).
* Surfaces: plane, cylinder, cone, sphere, torus (incl. degenerate),
  (rational) B-spline (clamped or periodic, explicit or implicit knots),
  linear extrusion, revolution; a face bounded only by a `VERTEX_LOOP` is the
  whole closed surface. Curves: line, circle, ellipse, parabola, hyperbola,
  (rational) B-spline, polyline,
  and the surface/seam/intersection/trimmed curve wrappers.
* AP242 tessellated geometry: `TESSELLATED_SOLID`/`SHELL`,
  `(COMPLEX_)TRIANGULATED_FACE`, `(COMPLEX_)TRIANGULATED_SURFACE_SET`.
* What the file gives is checked before it is used: a B-spline's knot
  multiplicities must add up to control points + degree + 1 (ISO 10303-42),
  each at least 1, with finite, increasing knots, and every index of a
  triangulated item must name one of its points. Anything else is counted in
  `scene.stats.unsupported` (unchecked, one multiplicity of 2e9 asked for
  16 GB, and an index of 0 reached the GPU as 4294967295). One bad value
  costs only what it is in: a face that cannot be meshed (an infinite
  coordinate such as `1.E999`, a list of the wrong length, a reference to
  the wrong kind of entity) is a failed face and the rest of its body is
  drawn; a body, annotation or saved view that cannot be read is counted in
  `scene.stats.unsupported`, and so is a placement that moves a copy beyond
  floating point (`placements out of range`).
* Swept solids: `EXTRUDED_`/`REVOLVED_` `FACE_SOLID` and `AREA_SOLID`
  (planar profiles, with holes), `SWEPT_DISK_SOLID` (corners are mitred).
* CSG: the primitives `BLOCK`, `RIGHT_ANGULAR_WEDGE`, `RECTANGULAR_PYRAMID`,
  `RIGHT_CIRCULAR_CYLINDER`, `RIGHT_CIRCULAR_CONE`, `ECCENTRIC_CONE`, `SPHERE`,
  `ELLIPSOID`, `TORUS`, `TETRAHEDRON`, `CONVEX_HEXAHEDRON`; `SOLID_REPLICA`;
  `CSG_SOLID` and `BOOLEAN_RESULT` of these, swept and B-rep solids and planar
  (boxed) half spaces. A B-rep operand has to be watertight, as all 32 of
  the corpus are (see below); one that is not, a result that is unbounded, and other kinds (`SURFACE_CURVE_SWEPT_*`,
  `THICKENED_FACE_SOLID`, cyclides, curved half spaces) are counted in
  `scene.stats.unsupported`. These solids have one colour each, and do not
  count in `scene.geometry` (they have no faces of their own). The corpus has
  none, so they are tested on synthetic files only.
* Only items of *shape* representations: draughting models (PMI, saved
  views) and presentation representations are skipped, items of
  constructive-geometry representations and items made invisible
  (`INVISIBILITY` of the item, its `STYLED_ITEM`, its layer or its
  representation) are hidden. `CONTEXT_DEPENDENT_INVISIBILITY` only removes
  annotations from the saved view it names.
* Assemblies via `REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION` +
  `ITEM_DEFINED_TRANSFORMATION` (nested) and `MAPPED_ITEM`, also with a
  `CARTESIAN_TRANSFORMATION_OPERATOR_3D` (scaled, mirrored); components in
  another length unit are scaled to their assembly's.
* Colours from `STYLED_ITEM`/`OVER_RIDING_STYLED_ITEM` surface styles
  (`COLOUR_RGB`, pre-defined draughting colours); a face colour wins over its
  body's.

Anything else degrades instead of failing: an unknown surface gives a planar
triangulation of the face boundary, an unknown edge curve a straight edge,
and both are counted in `scene.stats.unsupported`.

## Conformance

`tests/test_conformance.py` checks the reading against ISO 10303-21:2016 and
the integrated resources of ISO 10303-242:2025 (both in `docs/`): complex
instances in the external mapping (12.2.5.3) read like simple ones; a
`REFERENCE` section's local names resolve through the `ANCHOR` section
(10.2.3), and what cannot be resolved is `$` (10.2), counted as `unresolved
reference`. Short entity names (12.2.11) are
expanded with ISO's table, which is not part of the package: the repository's
copy is `docs/short-names.txt` (AP242), and `--short-names` or
`load_scene(..., short_names=read_short_names(path))` gives another. Not read:
other files a reference names and ZIP archives (A.4).

## Graphical PMI and saved views

The PMI drawn is the presentation the file carries (the CAx-IF recommended
practices' "graphical PMI"); semantic PMI (`GEOMETRIC_TOLERANCE`,
`DATUM`, ...) is not typeset.

* Annotation occurrences (`ANNOTATION_OCCURRENCE`,
  `ANNOTATION_CURVE_OCCURRENCE`, `TESSELLATED_ANNOTATION_OCCURRENCE`, ...)
  found in draughting models, directly or through `DRAUGHTING_CALLOUT`
  contents and `ANNOTATION_PLANE` elements. Their geometry: polylines,
  circles, ellipses, B-splines, trimmed and composite curves in a
  `GEOMETRIC_(CURVE_)SET`; `TESSELLATED_CURVE_SET` line strips and
  triangulated sets (filled text and arrowheads) in a
  `TESSELLATED_GEOMETRIC_SET`, moved by `REPOSITIONED_TESSELLATED_ITEM`;
  `ANNOTATION_FILL_AREA` as its outline. Font text (`TEXT_LITERAL`) is
  counted as unsupported; placeholders (`ANNOTATION_PLACEHOLDER_OCCURRENCE*`)
  and annotation planes are not drawn.
* Annotations are placed like their draughting model's representation: its
  relationship to the part's shape and the assembly transforms above it.
* The colour is the curve (or fill) style's. Many files write white PMI for a
  dark CAD background, so a colour too close to the background is drawn in
  black or white instead.
* Annotations made invisible (often a whole layer or callout) are not shown by default,
  but are shown by the saved views that list them.
* A saved view is a draughting model with a `CAMERA_MODEL_D3`: its camera
  (looking along the view reference system's z axis, y up, zoomed to the view
  window) and exactly the annotations the model lists. Views that list none
  (plain "Top", "Front" orientations) show no PMI. Both camera conventions
  in the corpus are read: AP242 files put the window at
  `view_plane_distance` along +z from the frame origin, AP203 files have a
  zero distance and the eye on +z. Some exporters' windows are smaller than
  the part (the NIST CTC-05 AP242 views): they are honoured as written; `F`
  in the window refits in the view's direction.
* A section view (`CAMERA_MODEL_D3_MULTI_CLIPPING`: planes and nested unions
  and intersections of them) cuts the geometry, as do the front, back and side
  clipping of a `VIEW_VOLUME`; annotations are not cut. Solids are closed by
  hatched faces where they are cut. The side a plane's normal points to is
  kept (ISO 10303-46, CAx-IF recommended practices). Some files have it the
  other way round: the corpus's only section, FTC-11's `MBD_B`, keeps the half
  nearer the viewer, hiding the cut that the NIST drawing shows. Flip it with
  `--flip-section` or `Shift+X`.

On the NIST corpus every annotation occurrence of every file is drawn (counts
pinned in `test_corpus.py`) and every view lists only drawn annotations; the
default PMI and the saved views of CTC-01, CTC-05, FTC-06, FTC-10 and the
STC assemblies were compared with the NIST drawings by eye.

## What PMI applies to

Each annotation's `applies_to` and `datums` are `Highlight`s: the ids of the
scene's faces and edges (`Body.face_ranges`/`edge_ranges` say where their
triangles and segments are, so a highlight is a redraw of those ranges, once
per placement in an assembly), plus geometry carried as such: other curves
(axes, trimmed curves) as segments, points (datum targets, placements) as
small crosses, and faces or edges the scene does not draw (of shells that are
not part of any body) tessellated. `GpuScene.draw(..., highlight=a)` and
`OffscreenRenderer.render(..., highlight=a)` tint the faces (`HIGHLIGHT_COLOR`
orange, datum features `DATUM_COLOR` green) and draw curves and points over
the part, since axes lie inside it.

The links follow the CAx-IF recommended practices:

* a `DRAUGHTING_MODEL_ITEM_ASSOCIATION` names the annotation occurrence
  (AP203) or the `DRAUGHTING_CALLOUT` holding it (AP242), and its definition;
* the definition is a shape aspect, or the semantic PMI it presents, which
  leads to shape aspects through its attributes: a size's `applies_to`, a
  location's two ends, a tolerance's `toleranced_shape_aspect`; its datum
  system (compartments, references) leads to `DATUM`s, and a datum to its
  datum features (`SHAPE_ASPECT_RELATIONSHIP`) — the `datums` highlight; a
  datum symbol (a `DATUM` presented by itself) applies to its features;
* a composite aspect's members are the related sides of its
  `SHAPE_ASPECT_RELATIONSHIP`s;
* `GEOMETRIC_ITEM_SPECIFIC_USAGE` and `ITEM_IDENTIFIED_REPRESENTATION_USAGE`
  (items possibly in a typed `SET_REPRESENTATION_ITEM`) bind aspects to
  faces, edges (also as `ORIENTED_EDGE`), solids and shells (their faces),
  tessellated faces, and other geometry.

`semantics` names what the annotation presents. Notes on the whole product
(`PRODUCT_DEFINITION_SHAPE`) and broken references link to nothing.

On the NIST corpus 911 of 941 annotations link to geometry (per-file
counts pinned in `test_corpus.py`; the rest are general notes, labels and a
few occurrences no association names). CTC-01 to CTC-05 exist in both
encodings: everything the AP242 PMI highlights is highlighted by the AP203
PMI too (checked by area, since the exporters split faces differently).

## Inside or outside the material

`MaterialClassifier` decides, for any point of space, whether it is in the
material of the model's B-rep solids. It works on the exact geometry the
B-rep describes, not on the tessellated mesh:

```python
from step21_render import MaterialClassifier, load_scene

scene = load_scene("part.stp")
material = MaterialClassifier(scene)       # reads every face once
result = material.classify((10.0, 0.0, 5.0))   # model units, like scene.bounds()
result.state          # "inside", "outside", "boundary" or "unknown"
result.bodies         # indices in scene.bodies of the solids holding the point
material.states(points)        # one state per row of an (n, 3) array
material.failed, material.skipped   # faces not read; items that are not B-rep solids
```

It is ray parity: a ray from a point crosses a closed solid's boundary an odd
number of times exactly when the point is inside.

1. Every face of each `MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS` and
   `FACETED_BREP` is read as its surface plus its bounds in the surface's
   `(u, v)` space (the same arrangement the tessellator uses; edges sampled
   to a millionth of the model's size).
2. Where the ray meets a surface is computed exactly: in closed form for
   planes, cylinders, cones, spheres and tori (a quartic), by Newton's method
   from a grid of starts for B-splines, extrusions and revolutions. A meeting
   point is a crossing when it lies ahead of the point and inside the face's
   bounds.
3. A ray is trusted only when nothing about it is doubtful. It is cast again
   in another direction when it meets a face near its edges, grazes a
   surface, hits a pole or an apex, or passes a face that could not be read.
   The directions are random but reproducible, seeded by the point. Three
   clean rays decide, or the majority of seven if they disagree.
4. A point within `tolerance` (default 1e-7 of the model's size) of a face
   or an edge is on the `boundary`.

Voids hold no material, and since parity ignores orientation, misoriented
faces do not matter either. Placed items are classified in their own
coordinates; a point is inside when any solid holds it. Swept, CSG, boolean
and tessellated solids are not B-reps and are not classified: a point within
their bounds that no B-rep solid holds is `unknown`, not `outside`. Shells
and surface models hold no material and are ignored. A point is also
`unknown` when every ray from it passes a face that could not be read.

On the NIST corpus every B-rep face is read, and 4,800 random points agree
with the winding number of the drawn meshes wherever a point is clearly off
the surface. Near curved surfaces it stays exact where the mesh cannot
(1e-5 from a cylinder of radius 1).

## How faces are tessellated

1. Edges are sampled once (chord/angle tolerance relative to the model size)
   and shared by both faces that use them. An edge of a sharply curved
   surface (a small fillet) is sampled finer, so that its chords sag no more
   across that surface than the tolerance allows. The wireframe is drawn
   afterwards, through the vertices the finished faces have along each edge,
   so its lines are the mesh's own sides.
2. A face's loops are mapped to the surface's `(u, v)` space (closed form for
   analytic surfaces, Newton iteration for B-splines (exact derivatives,
   each point until it stops moving) and swept surfaces).
3. On periodic surfaces the loops are unwrapped: seam edges used twice end up
   a period apart, poles/apexes (where `u` is undefined) become segments, and
   loops winding once around the surface are joined into a band or closed at
   a pole. The side of a loop the face lies on follows ISO 10303-42 (left of
   the bound, seen from the face normal).
4. The polygon with holes is triangulated (by manifold3d, which unlike earcut
   keeps collinear vertices), then every triangle is cut along a `u`/`v` grid chosen from the surface curvature.
5. Interior vertices are mapped back with `S(u, v)`. A thin triangle on a
   curved surface can fold over and face into the solid; inside the face such
   triangles get their interior sides flipped or split (never a side on the
   face's boundary).
6. Each face's boundary is divided wherever a neighbouring face divides the
   same edge, so neighbours have the same vertices along it (no
   T-junctions), and every boundary vertex is put on the edge curve itself
   (not on a chord between samples), the same point in both faces. Every
   vertex then lies on its face's exact surface: interior ones to rounding,
   boundary ones as closely as the file's edges lie on its surfaces (exactly,
   in most files). Every vertex normal is its own surface's normal there (a
   pole or apex, which has none, takes its neighbours'). Planar faces are
   triangulated again from their final boundary.
7. Where a solid has to be one closed mesh (boolean operands), `stitch` joins
   its faces by the STEP vertices and edges they share, with no tolerance: an
   edge is divided wherever either face divides it.
   Faces that do not share their edges in the file are sewn by position, the
   tolerance growing tenfold from 1e-9 of the solid's size up to the
   watertight tolerance (`Settings.weld`, default 1e-5).

On the NIST corpus every solid stitches into a watertight mesh, and
the AP203, AP242 (e1-e3), inch/mm and tessellated encodings of each part
agree on volume to 0.2%.

## Development

From this directory:

```
uv run pytest -q                          # all tests (GL tests run headless on EGL; skip without one)
uv run pytest -q --cov                    # with the 90% coverage gate
uv run mypy                               # --strict over src/ and tests/
uv run ruff check src tests && uv run ruff format src tests
uv run bandit -c pyproject.toml -r src
```

Tests: `test_tessellate.py` (synthetic box, cylinder, sphere, hemisphere,
cone, torus, B-spline, voids, faceted and tessellated solids against
closed-form volume/area), `test_scene.py` (assemblies, mapped items, hidden
and supplemental geometry, colours, units), `test_corpus.py` (every NIST
file: no fallbacks, watertight solids, edge/surface agreement, volumes across
encodings, PMI, saved-view and link counts, AP203 and AP242 PMI highlighting
the same surfaces), `test_pmi.py` (annotation geometry of every kind,
placement, visibility, both camera conventions, camera poses as a Hypothesis
property, drawing and view filtering), `test_section.py`
(section views: region algebra, cross-sections, reading, drawing),
`test_solids.py` (swept solids, primitives and booleans against closed-form
volumes and, for trees of blocks, voxels; unsupported solids; short names),
`test_stitch.py` (every corpus B-rep solid is watertight by identity alone),
`test_links.py` (every link rule,
geometry carried or tessellated, face/edge ranges, highlighted drawing, picking),
`test_summary.py` (topology and surface/curve type counts, PMI kinds, the
report), `test_uuids.py` (annotation UUIDs from every `UUID_ATTRIBUTE` form and
from anchors, also through a REFERENCE section), `test_points.py` (surface
points against closed forms on boxes, cylinders, spheres, tori, cones,
B-splines and faceted solids, outward normals, placements, the offset grid
against brute force, the file, the job and the page with dragged sliders),
`test_progress.py` (tasks reported from threads, throttling, failures,
background jobs, `build_scene`'s face-by-face progress, the validator and
surface points reporting, the status bar's widgets, the page kept open when
the loaded scene replaces the empty one), `test_material.py` (inside/outside against closed forms on every elementary
surface and a B-spline, closer to curved surfaces than the mesh resolves,
boundaries, points near edges, voids, placements, overlapping solids,
misoriented faces, unreadable faces, non-B-rep solids, faceted B-reps, the
corpus against the meshes' winding numbers, the CLI), `test_mesh_normals.py`
(the drawn mesh's vertex normals and triangle winding judged by the
classifier: a step along them leaves the material; the folded triangles of
thin curved faces that are left are pinned per file, and FTC-11's fillets
fold without the fix and not with it), `test_mesh_surface.py` (every vertex
of every B-rep face, corpus and small solids, lies on the face's exact
surface read again from the file, boundary vertices within the file's own
edge-to-surface distance; every vertex normal is that surface's
normal with the face's sense; the classifier confirms the sense on every
face of every solid; every wireframe line is a boundary side of the mesh; a
moved vertex, a tilted normal or a line off the mesh is caught),
`test_validity.py` (every
Part 21 header rule both ways, the corpus's findings, the background AP242
check and the Validity page on a small schema), `test_cache.py` (kept meshes: off by default, the same scene back, damaged or
forged entries refused, old ones removed), `test_settings.py` (settings, presets, validation, the per-user file and
its folder per platform), `test_watertight.py` (mesh checks: defects, welding,
corpus solids), `test_ui.py` (the font atlas, the `Font` protocol with a proportional
font, themes, text layout, widgets, clipping and scrolling), `test_panel.py` (the menu bar, every page and custom pages driven with synthetic clicks
and wheel steps, and drawn offscreen), `test_render.py` /
`test_cli.py` (offscreen OpenGL, PNG output),
`test_launcher.py` (the packaged app's entry point),
`test_geometry.py` (B-splines, curves, surfaces, camera, PNG, meshes).
`tests/render_support.py` builds small B-rep documents.
