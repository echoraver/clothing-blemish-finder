# clothing-blemish-finder

A simple tool, for people or AI helpers, that finds what a player would **see** wrong on a skinned, layered outfit: pieces poking through each other, linings or
inside-out faces showing, spikes from bad skin weights, loose straps and buckles coming away, z-fighting and smeared
textures. It poses the whole outfit, looks at it from 14 directions and casts one ray per pixel in background Blender.
Plain geometry only: no render engine, no machine learning.

![example contact sheet](example/out/contact.png)

## What it reports

| kind | tint | meaning |
|---|---|---|
| poke | orange | a surface that is covered at rest shows through another piece in some pose |
| back | magenta | the back of a face that looks toward the body at rest shows (a lining coming out, a flipped face). The inside of single-layer cloth seen through a hem, collar or armhole is not flagged |
| stretch | cyan | a triangle stretched far more than the cloth around it: a spike or a torn weight |
| float | yellow | a small loose part comes away from the mesh it sits on |
| flicker | green | two surfaces facing the same way less than 0.15 mm apart (z-fighting) |
| texture | blue | a visible triangle with far less texture per mm than the rest of its piece |

Each spot is tied back to the rest-pose point it sits on, merged across poses and views, named by the nearest bone,
and scored by its size times how much the player's camera sees that view. Low scores are counted as minor and kept
in the json, but left off the list. Each run compares itself with the last report in the same folder and marks
**NEW** spots and the ones that are **gone**.

## Requirements
Blender 4.2 or newer (uses only `bpy`, `mathutils` and the numpy that ships with Blender).

## Try the example
```sh
blender -b --factory-startup --python example/make_demo.py
blender -b --factory-startup --python clothing_blemish_finder.py -- --out example/out \
        --settings example/settings_demo.json example/body.glb example/shirt.glb example/vest.glb
```
`make_demo.py` builds a capsule figure with a shirt, a vest and a buckle, with four blemishes planted on purpose,
plus a short "bend" animation. The check finds all four (shirt through vest, a spike, the buckle coming away, a
smeared patch) in about 20 seconds. The result is in [example/out](example/out).

## Use it on your own outfit
```sh
blender -b --factory-startup --python clothing_blemish_finder.py -- --out <folder> --settings <your settings.json> \
        <every glb of the outfit, body included>  [--deep] [--top N] [--allow <json>] [--no-cover <mesh>]
```
All glbs must share one armature. Outputs in `--out`:
- `blemish_report.txt`: PASSED or FAILED, how many poses were checked, and the ranked list;
- `contact.png`: the top spots, each with a context view and a close-up, circled and numbered;
- `blemish_report.json`: every spot, for scripts (for example an install step that refuses a failed report).

The run stops with `BLEMISH FAILED` if it finds fewer than 2 poses, unless you pass `--rest-only`.

### Settings
A json file. Anything left out takes the defaults at the top of `clothing_blemish_finder.py`, which use UE-style bone names
(`pelvis`, `spine_05`, `upperarm_l` and so on). The main keys:

| key | meaning |
|---|---|
| `poses` / `deep_poses` | pose files for a normal run and for `--deep` |
| `sample_actions` | frames to sample from each animation inside the glbs (0 = none) |
| `bones` | which bones mean up, left, toe, torso centre and upper arm |
| `regions` | words for body areas, per bone-name fragment: `{"thigh": ["thigh front", "back of thigh"]}` |
| `no_cover` | meshes never counted as covering anything (a held prop) |
| `view_weight` | how much each view counts: below, level, above, front, side, back |
| `soft` | per-kind, per-area multipliers, for example `{"stretch": {"armpit": 0.1}}` |
| `minor_score`, `list_n`, `top` | what is listed, and how many go on the contact sheet |
| `cover_mm`, `erode_mm`, `surround`, `open_mm`, `inside_mm`, `stretch`, `float_mm`, `flicker_mm`, `texture_x` | detection thresholds |

A settings file sitting next to the script and named `settings_local.json` is used when `--settings` is not given.

### Pose files
Either animations inside the glbs (`sample_actions`), or a json pose file:
```json
{"bones": [{"name": "pelvis", "rest_g": [12 numbers]}, ...],
 "poses": {"crouch": {"delta": [[12 numbers], ...one per bone, in the order of "bones"]}}}
```
Each 12-number transform is the basis columns x, y, z and then the origin. `rest_g` is the bone's rest in skeleton
space, and `delta` is its global pose times its inverse global rest (in Godot: `get_bone_global_pose(i) *
get_bone_global_rest(i).affine_inverse()`). The poses are carried onto the Blender armature by a best fit on the rest
joints, so the file can come from an engine with another axis convention or unit.

### Marking intended contacts as fine
`<out>/blemish_allow.json` or `--allow <json>`:
```json
[{"kind": "poke", "a": "Shirt", "b": "Vest*", "at": [0.0, -0.15, 1.21], "r": 0.04, "why": "collar tucked under on purpose"}]
```
Copy `a`, `b` and `at` from the report. `kind` may be left out, `a`/`b` take `*` patterns, `r` is at most 0.10 m,
and `why` must be filled in.

### One picture of any spot
`--shot <pose>,<azimuth deg>,<elevation deg>,<bone>,<box size m>` writes a flagged picture of that view, for example
`--shot bend@25,30,10,chest,0.5`.

## Limits
- "Covered at rest" means another piece lies within `cover_mm` outward of the surface. A cape hanging far off the
  body does not count as covering.
- A piece peeking out at another piece's open edge (a shirt at a vest's armhole) can still be flagged; allow-list it.
- Sizes are tuned for an adult human scale in metres.

## License
MIT, see [LICENSE](LICENSE).
