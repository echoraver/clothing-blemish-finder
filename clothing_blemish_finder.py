"""clothing-blemish-finder: what a player can SEE wrong on a skinned outfit.

The outfit (every glb worn, body pieces too) is posed in each pose of the settings and looked at from 14 directions,
whole body and a torso close view, by casting one ray per pixel in background Blender (plain geometry: no render
engine, no AI). Every pixel knows the piece, triangle and side it shows, so it can tell:
  POKE     a surface covered at rest (suit under a jacket, jacket under a vest) shows in a pose, surrounded by other
           pieces in the picture: something bleeding through.
  BACK     the back side of a face that looks toward the body at rest shows: a lining coming out through the outside,
           or a face turned inside out. (The inside of single-layer cloth seen through a hem, collar or armhole is fine.)
  STRETCH  a visible triangle stretched far more than the cloth around it: a spike or a torn skin weight.
  FLOAT    a small loose part (strap, buckle, webbing strip, pouch) comes away from what it sits on.
  FLICKER  two visible surfaces within FLICKER_MM of each other, facing the same way (z-fighting in game).
  TEXTURE  a visible triangle whose texture is smeared: far less texture per mm than the rest of its piece.
Spots are tied to the rest-pose point they sit on, merged over poses and views, and scored by size times how much the
player's camera sees that view (seen only from below counts little; settings "view_weight"). Small scores are "minor":
counted, kept in the json, not listed. A run compares itself with the previous report in the same folder and marks
NEW spots and the ones that are gone.

Settings: a json file (--settings) holding pose files, bone names, body-area words and every threshold; anything left
out takes the DEFAULTS below (bone names of a UE-style skeleton). Pose files (Godot skeleton deltas, see
load_pose_file) and the glbs' own animations (settings "sample_actions": frames per action) can both give poses.

Run (background only):
  blender -b --factory-startup --python clothing_blemish_finder.py -- --out <folder> [--settings <json>] [--deep]
      [--poses <file>] [--rest-only] [--allow <json>] [--no-cover <mesh>] [--top N] [--shot <pose>,<az>,<el>,<bone>,<box m>] <glb> [<glb> ...]
Writes blemish_report.txt (ranked list), blemish_report.json ("passed" = nothing but minor or allowed spots) and
contact.png (each listed spot: context + close-up, circled and numbered).
Allow list (<out>/blemish_allow.json or --allow): [{"kind": "poke", "a": "Jacket", "b": "Vest*", "at": [x, y, z],
"r": 0.03, "why": "..."}]; kind may be left out, a/b take * patterns, r at most 0.10, why must be filled in."""
import fnmatch, json, math, os, shutil, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

DEFAULTS = {
    "poses": [],                # pose files used by a normal run
    "deep_poses": [],           # used instead with --deep (e.g. several frames of every clip)
    "rest_pose": True,
    "sample_actions": 0,        # frames sampled from every animation the glbs bring along (0 = none)
    "bones": {"up": ["pelvis", "head"], "left": ["upperarm_r", "upperarm_l"], "toe": ["foot_l", "ball_l"], "torso": "spine_05",
              "center": "spine_04", "upper_spine": ["spine_04", "spine_05"], "upper_arm": "upperarm"},
    "regions": {"head": ["head", "back of head"], "neck_01": ["throat", "back of neck"],
                "neck_02": ["throat", "back of neck"], "clavicle": ["shoulder top", "shoulder top"],
                "spine_05": ["upper chest", "upper back"], "spine_04": ["chest", "back"], "spine_03": ["chest", "back"],
                "spine_02": ["belly", "lower back"], "spine_01": ["waist front", "back of waist"],
                "pelvis": ["hips front", "seat"], "upperarm": ["upper arm", "upper arm"],
                "lowerarm": ["forearm", "forearm"], "hand": ["hand", "hand"], "thigh": ["thigh front", "back of thigh"],
                "calf": ["shin", "calf"], "foot": ["foot", "foot"], "ball": ["toes", "toes"]},
    "finger_words": ["thumb", "index", "middle", "ring", "pinky"],
    "no_cover": [],
    "views": [[a, 8] for a in range(0, 360, 45)] + [[a, 40] for a in (0, 90, 180, 270)] + [[45, -30], [225, -30]],
    "view_weight": {"below": 0.15, "level": 1.0, "above": 0.7, "front": 0.8, "side": 0.9, "back": 1.0},
    "soft": {"stretch": {"armpit": 0.1}}, "armpit_m": 0.15,     # score multipliers by kind and body area
    "px_full": 0.004, "px_torso": 0.002, "torso_box": 0.8, "px_context": 0.003, "px_close": 0.001,
    "cover_mm": 25.0, "erode_mm": 8.0, "erode_frac": 0.8, "surround": 0.5,
    "open_mm": 20.0, "inside_mm": 40.0,
    "stretch": 4.0, "stretch_rest_mm": 1.5, "local_mm": 30.0, "local_x": 2.0,
    "float_size": 0.25, "float_mm": 6.0, "float_samples": 40,
    "flicker_mm": 0.15, "texture_x": 0.25, "texture_min_mm2": 4.0,
    "min_mm2": 30.0, "merge_mm": 70.0, "new_mm": 50.0, "minor_score": 1000.0, "list_n": 30, "top": 15,
}
KINDS = ("poke", "back", "stretch", "float", "flicker", "texture")
TINT = {"poke": (1.0, 0.55, 0.0), "stretch": (0.0, 0.9, 1.0), "float": (1.0, 1.0, 0.0), "flicker": (0.2, 1.0, 0.2),
        "texture": (0.25, 0.35, 1.0), "back": (1.0, 0.0, 1.0)}
PALETTE = [(0.85, 0.55, 0.35), (0.35, 0.6, 0.9), (0.55, 0.8, 0.4), (0.9, 0.8, 0.35), (0.65, 0.45, 0.85),
           (0.4, 0.8, 0.8), (0.9, 0.45, 0.55), (0.6, 0.6, 0.6), (0.75, 0.65, 0.5), (0.45, 0.5, 0.75),
           (0.8, 0.5, 0.8), (0.5, 0.7, 0.55), (0.95, 0.65, 0.65), (0.55, 0.55, 0.35)]
FONT = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
        "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
        "8": "111101111101111", "9": "111101111001111"}
TILE = 200
S = dict(DEFAULTS)


def load_settings(path):
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_local.json")
    path = path or (local if os.path.exists(local) else None)       # a project's own settings beside the script
    if path:
        print("BLEMISH settings:", path)
        user = json.load(open(path))
        base = os.path.dirname(os.path.abspath(path))
        for k, v in user.items():
            S[k] = dict(S[k], **v) if isinstance(S.get(k), dict) and isinstance(v, dict) else v
        for k in ("poses", "deep_poses"):
            S[k] = [p if os.path.isabs(p) else os.path.join(base, p) for p in S[k]]


# ---------------------------------------------------------------- import and poses
def import_glbs(paths):
    """glbs as worn: one armature (the first one found), every skinned mesh bound to it."""
    arm, meshes = None, []
    for p in paths:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=p)
        new = [o for o in bpy.data.objects if o not in before]
        for o in new:
            if o.type == 'ARMATURE' and arm is None:
                arm = o
        for o in new:
            if o.type == 'MESH' and o.parent is not None and o.parent.type == 'ARMATURE':
                for m in o.modifiers:
                    if m.type == 'ARMATURE':
                        m.object = arm
                if o.parent is not arm:
                    mw = o.matrix_world.copy()
                    o.parent = arm
                    o.matrix_world = mw
                meshes.append(o)
        for o in new:
            if o is not arm and o not in meshes:
                bpy.data.objects.remove(o, do_unlink=True)
    if arm is None:
        raise SystemExit("no armature in the glbs")
    return arm, meshes


def rest(arm):
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def load_pose_file(arm, path):
    """Pose file: {"bones": [{"name", "rest_g": 12 floats}], "poses": {name: {"delta": [12 floats per bone]}}}, where
    rest_g is the bone's rest in skeleton space and delta = global_pose * global_rest^-1 (basis columns x, y, z, then
    origin), as Godot's Skeleton3D gives them. They are carried into this armature by a fit on the rest joints."""
    D = json.load(open(path))
    names = [b["name"] for b in D["bones"]]
    restg = {b["name"]: b["rest_g"] for b in D["bones"]}
    both = [n for n in names if n in arm.data.bones]
    Gp = np.array([restg[n][9:12] for n in both])
    Bp = np.array([tuple(arm.matrix_world @ arm.data.bones[n].head_local) for n in both])
    gc, bc = Gp.mean(0), Bp.mean(0)
    U_, sv, Vt = np.linalg.svd((Bp - bc).T @ (Gp - gc))
    Rn = U_ @ np.diag([1, 1, np.sign(np.linalg.det(U_ @ Vt))]) @ Vt
    unit = float(np.linalg.norm(Bp - bc) / np.linalg.norm(Gp - gc))
    C = Matrix(Rn.tolist())
    Ci = C.inverted()
    Mw, Mwi = arm.matrix_world.copy(), arm.matrix_world.inverted()

    def m4(t):
        B = Matrix(((t[0], t[3], t[6]), (t[1], t[4], t[7]), (t[2], t[5], t[8])))
        M = (C @ B @ Ci).to_4x4()
        M.translation = C @ Vector(t[9:12]) * unit
        return M

    def make(dl):
        def apply(arm):
            rest(arm)
            for pb in sorted(arm.pose.bones, key=lambda pb: len(pb.parent_recursive)):
                if pb.name in names:
                    pb.matrix = Mwi @ m4(dl[names.index(pb.name)]) @ Mw @ pb.bone.matrix_local
                    bpy.context.view_layer.update()
        return apply
    return [(k.split(" (")[0], make(v["delta"])) for k, v in D["poses"].items()]


def action_poses(arm, n):
    out = []
    for act in bpy.data.actions:
        f0, f1 = act.frame_range
        for k in range(n):
            f = f0 + (f1 - f0) * (k + 0.5) / n

            def apply(arm, act=act, f=f):
                rest(arm)
                ad = arm.animation_data or arm.animation_data_create()
                ad.action = act
                if hasattr(ad, "action_slot") and ad.action_slot is None and len(getattr(act, "slots", [])):
                    ad.action_slot = act.slots[0]
                bpy.context.scene.frame_set(int(round(f)))
                bpy.context.view_layer.update()
            out.append(("%s@%d" % (act.name, int(round(f))), apply))
    return out


def pose_list(arm, deep):
    pl = [("rest", rest)] if S["rest_pose"] else []
    for p in (S["deep_poses"] if deep and S["deep_poses"] else S["poses"]):
        pl += load_pose_file(arm, p)
    if S["sample_actions"]:
        pl += action_poses(arm, int(S["sample_actions"]))
    return pl


def clip_of(pose):
    return pose.split("@")[0]


def bone_at(arm, name, posed=True):
    if posed:
        return np.array(arm.matrix_world @ arm.pose.bones[name].head)
    return np.array(arm.matrix_world @ arm.data.bones[name].head_local)


# ---------------------------------------------------------------- the outfit
class Outfit:
    def __init__(self, objs, arm, nocover):
        self.objs, self.arm = objs, arm
        rest(arm)
        dg = bpy.context.evaluated_depsgraph_get()
        parts, tris, tpart, vobj, norms, cos, uvs = [], [], [], [], [], [], []
        n0 = 0
        for k, o in enumerate(objs):
            oe = o.evaluated_get(dg)
            me = oe.to_mesh()
            me.calc_loop_triangles()
            nv, nt = len(me.vertices), len(me.loop_triangles)
            co = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", co)
            nr = np.empty(nv * 3, np.float32)
            try:
                me.vertex_normals.foreach_get("vector", nr)
            except AttributeError:
                me.vertices.foreach_get("normal", nr)
            tv = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("vertices", tv)
            mi = np.empty(nt, np.int32); me.loop_triangles.foreach_get("material_index", mi)
            if me.uv_layers.active is not None:
                lp = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("loops", lp)
                uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
                uvs.append(uv.reshape(-1, 2)[lp].reshape(-1, 3, 2))
            else:
                uvs.append(np.full((nt, 3, 2), np.nan, np.float32))
            M = np.array(o.matrix_world)
            cos.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
            n = nr.reshape(-1, 3) @ M[:3, :3].T
            norms.append(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
            mats = [m.name if m else "" for m in o.data.materials] or [""]
            ids = []
            for m in mats:
                ids.append(len(parts)); parts.append(o.name if len(mats) == 1 else o.name + "/" + m)
            tris.append(tv.reshape(-1, 3) + n0)
            tpart.append(np.array(ids)[np.clip(mi, 0, len(ids) - 1)])
            vobj.append(np.full(nv, k))
            n0 += nv
            oe.to_mesh_clear()
        self.parts = parts
        self.rest = np.concatenate(cos); self.vn = np.concatenate(norms)
        self.tris = np.concatenate(tris); self.tpart = np.concatenate(tpart)
        self.vobj = np.concatenate(vobj); self.tobj = self.vobj[self.tris[:, 0]]
        self.uv = np.concatenate(uvs)
        self.vpart = np.full(len(self.rest), -1)
        self.vpart[self.tris.ravel()] = np.repeat(self.tpart, 3)
        self.nocover = {i for i, p in enumerate(parts) if any(fnmatch.fnmatch(p.split("/")[0], g) for g in nocover)}
        self.e_rest = self._edges(self.rest)
        bn = S["bones"]
        up = bone_at(arm, bn["up"][1], False) - bone_at(arm, bn["up"][0], False); up /= np.linalg.norm(up)
        left = bone_at(arm, bn["left"][1], False) - bone_at(arm, bn["left"][0], False)
        left -= up * (left @ up); left /= np.linalg.norm(left)
        fwd = np.cross(up, left)
        if len(bn["toe"]) == 2 and all(b in arm.data.bones for b in bn["toe"]) and \
                (bone_at(arm, bn["toe"][1], False) - bone_at(arm, bn["toe"][0], False)) @ fwd < 0:
            fwd = -fwd
        self.up, self.left, self.fwd = up, left, fwd
        self.deform = [b.name for b in arm.data.bones if b.use_deform and b.length > 0.01]
        self.segs = self._segs(False)
        _, self.outdir = self._bones(self.rest, self.segs)
        t = self.rest[self.tris]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        _, tout = self._bones(t.mean(1), self.segs)
        self.tri_inward = (fn * tout).sum(1) < -0.2     # faces that look toward the body at rest (linings, flipped faces)
        self._topology()
        self._cover()
        self._texture()
        self._floats_rest()

    # --- geometry helpers
    def _edges(self, co):
        t = co[self.tris]
        return np.stack([np.linalg.norm(t[:, 1] - t[:, 0], axis=1), np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
                         np.linalg.norm(t[:, 0] - t[:, 2], axis=1)], 1)

    def _segs(self, posed):
        if posed:
            return [(n, np.array(self.arm.matrix_world @ self.arm.pose.bones[n].head),
                     np.array(self.arm.matrix_world @ self.arm.pose.bones[n].tail)) for n in self.deform]
        return [(n, np.array(self.arm.matrix_world @ self.arm.data.bones[n].head_local),
                 np.array(self.arm.matrix_world @ self.arm.data.bones[n].tail_local)) for n in self.deform]

    @staticmethod
    def _bones(P, segs):
        best = np.full(len(P), 1e9); bi = np.zeros(len(P), int); q = np.zeros_like(P)
        for k, (nm, a, b) in enumerate(segs):
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
            c = a + t[:, None] * ab
            d = np.linalg.norm(P - c, axis=1)
            m = d < best
            best[m], bi[m], q[m] = d[m], k, c[m]
        o = P - q
        return bi, o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)

    def posed(self):
        dg = bpy.context.evaluated_depsgraph_get()
        out = []
        for o in self.objs:
            oe = o.evaluated_get(dg); me = oe.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
            M = np.array(o.matrix_world)
            out.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
            oe.to_mesh_clear()
        return np.concatenate(out)

    def _topology(self):
        """Join the points the glb split at UV seams; mesh borders (openings) and loose islands."""
        key = np.concatenate([self.vobj[:, None], np.round(self.rest / 1e-4).astype(np.int64)], 1)
        _, wid = np.unique(key, axis=0, return_inverse=True)
        wid = wid.ravel()
        e = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        e = np.sort(wid[e], axis=1)
        u, cnt = np.unique(e, axis=0, return_counts=True)
        bw = np.zeros(wid.max() + 1, bool); bw[u[cnt == 1].ravel()] = True
        border = bw[wid]
        self.near_open = np.zeros(len(self.rest), bool)
        for k in range(len(self.objs)):
            idx = np.nonzero((self.vobj == k) & border)[0]
            if not len(idx):
                continue
            kd = KDTree(len(idx))
            for j, v in enumerate(idx):
                kd.insert(self.rest[v], j)
            kd.balance()
            for v in np.nonzero(self.vobj == k)[0]:
                if kd.find(self.rest[v])[2] < S["open_mm"] / 1000:
                    self.near_open[v] = True
        self.tri_open = self.near_open[self.tris].any(1)
        par = np.arange(wid.max() + 1)

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for a, b in u.tolist():
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
        lab = np.array([find(x) for x in range(len(par))])
        self.tisland = lab[wid[self.tris[:, 0]]]

    def _cover(self):
        """Which piece covers each point at rest: a ray out along the surface (away from the bones) meets it."""
        B = BVHTree.FromPolygons(self.rest.tolist(), self.tris.tolist(), all_triangles=True)
        cover = np.full(len(self.rest), -1)
        for v in np.nonzero((self.vn * self.outdir).sum(1) > 0.2)[0]:
            n = Vector(self.vn[v]); o = Vector(self.rest[v]) + n * 0.0003; left = S["cover_mm"] / 1000
            for _ in range(4):
                h = B.ray_cast(o, n, left)
                if h[0] is None:
                    break
                p = self.tpart[h[2]]
                if p != self.vpart[v]:
                    if p not in self.nocover:
                        cover[v] = p
                    break
                left -= h[3] + 0.0003; o = h[0] + n * 0.0003
                if left <= 0:
                    break
        kd = KDTree(len(self.rest))
        for i, p in enumerate(self.rest):
            kd.insert(p, i)
        kd.balance()
        deep = np.zeros(len(self.rest), bool)
        for v in np.nonzero(cover >= 0)[0]:
            nb = [i for _, i, _ in kd.find_range(self.rest[v], S["erode_mm"] / 1000) if self.vpart[i] == self.vpart[v]]
            deep[v] = np.mean(cover[nb] >= 0) >= S["erode_frac"]
        self.cover = cover
        self.tri_deep = deep[self.tris].all(1)
        self.tri_cover = cover[self.tris[:, 0]]

    def _texture(self):
        """Smeared texture: far less texture per mm than the piece's own median."""
        t = self.rest[self.tris]
        a3 = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        uv = self.uv
        auv = 0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1]) -
                           (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
        dens = np.sqrt(auv / np.maximum(a3, 1e-12))
        self.tri_tex = np.zeros(len(t), bool)
        big = a3 > S["texture_min_mm2"] * 1e-6
        for p in range(len(self.parts)):
            m = (self.tpart == p) & np.isfinite(dens)
            if m.sum() < 20:
                continue
            med = np.median(dens[m & big]) if (m & big).any() else 0
            self.tri_tex |= m & big & (dens < S["texture_x"] * med)

    def _floats_rest(self):
        """Small loose islands (not the main one of their mesh) and their gap to the rest of the outfit at rest."""
        self.bits = []
        isbit = np.zeros(len(self.tris), bool)
        for k in range(len(self.objs)):
            m = self.tobj == k
            isl, cnt = np.unique(self.tisland[m], return_counts=True)
            if len(isl) < 2:
                continue
            main = isl[cnt.argmax()]
            for i, c in zip(isl, cnt):
                if i == main or c > 0.4 * m.sum():
                    continue
                tt = np.nonzero(m & (self.tisland == i))[0]
                vv = np.unique(self.tris[tt].ravel())
                if np.linalg.norm(np.ptp(self.rest[vv], axis=0)) < S["float_size"]:
                    pick = vv[np.linspace(0, len(vv) - 1, min(len(vv), S["float_samples"])).astype(int)]
                    self.bits.append((tt, pick)); isbit[tt] = True
        self.isbit = isbit
        self.bit_gap0 = self._gaps(self.rest) if self.bits else []

    def _gaps(self, co):
        """Gap from each bit to the main body of its own mesh (what it is sewn or clipped onto)."""
        Bs = {}
        out = []
        for tt, pick in self.bits:
            k = int(self.tobj[tt[0]])
            if k not in Bs:
                host = np.nonzero((self.tobj == k) & ~self.isbit)[0]
                Bs[k] = BVHTree.FromPolygons(co.tolist(), self.tris[host].tolist(), all_triangles=True)
            out.append(min(Bs[k].find_nearest(co[v])[3] for v in pick))
        return out

    # --- per pose
    def spikes(self, co):
        r = np.where(self.e_rest > S["stretch_rest_mm"] / 1000, self._edges(co) / np.maximum(self.e_rest, 1e-9), 1.0).max(1)
        cand = np.nonzero(r > S["stretch"])[0]
        out = np.zeros(len(r), bool)
        if len(cand):
            if not hasattr(self, "_tkd"):
                cen = self.rest[self.tris].mean(1)
                self._cen = cen
                self._tkd = KDTree(len(cen))
                for i, c in enumerate(cen):
                    self._tkd.insert(c, i)
                self._tkd.balance()
            for t in cand:
                vt = set(self.tris[t].tolist())
                nb = [i for _, i, _ in self._tkd.find_range(self._cen[t], S["local_mm"] / 1000)
                      if self.tpart[i] == self.tpart[t] and not vt & set(self.tris[i].tolist())]   # the cloth around it
                out[t] = r[t] > S["local_x"] * np.median(r[nb] if nb else r[self.tpart == self.tpart[t]])
        return out, r

    def floats(self, co):
        out = np.zeros(len(self.tris), bool)
        if self.bits:
            for (tt, _), g0, g in zip(self.bits, self.bit_gap0, self._gaps(co)):
                if g - g0 > S["float_mm"] / 1000:
                    out[tt] = True
        return out

    def where(self, p):
        """Plain words for a rest-pose point."""
        bi, _ = self._bones(p[None], self.segs)
        nm = self.segs[bi[0]][0]
        side = "left " if nm.endswith("_l") else "right " if nm.endswith("_r") else ""
        base = (nm[:-2] if side else nm).split("_twist")[0]
        bn = S["bones"]
        c = bone_at(self.arm, bn["center"], False) if bn["center"] in self.arm.data.bones else self.rest.mean(0)
        front = (p - c) @ self.fwd > 0
        lat = (p - c) @ self.left
        if not side and abs(lat) > 0.07:
            side = "left " if lat > 0 else "right "
        if base == bn["upper_arm"]:
            jn = bn["upper_arm"] + nm[-2:]
            j = bone_at(self.arm, jn, False) if side and jn in self.arm.data.bones else None
            if j is not None and np.linalg.norm(p - j) < S["armpit_m"] and (p - j) @ self.up < 0:
                return side + "armpit"
        w = S["regions"].get(base)
        if w is None:
            return side + ("hand" if any(f in base for f in S["finger_words"]) else base)
        return side + (w[0] if front else w[1])


# ---------------------------------------------------------------- pictures
def camera(of, az, el):
    a, e = math.radians(az), math.radians(el)
    c = math.cos(e) * (math.sin(a) * of.left + math.cos(a) * of.fwd) + math.sin(e) * of.up
    d = -c / np.linalg.norm(c)
    r = np.cross(d, of.up); r /= np.linalg.norm(r)
    return d, r, np.cross(r, d)


def view_weight(az, el):
    w = S["view_weight"]
    ew = w["below"] if el < 0 else w["above"] if el >= 30 else w["level"]
    a = az % 360
    aw = w["back"] if abs(a - 180) <= 45 else w["front"] if (a <= 45 or a >= 315) else w["side"]
    return ew * aw


def cast(B, center, d, r, u, px, W, H, flicker=False, of=None):
    """One ray per pixel (row 0 = top): triangle (-1 = nothing), back side flag, hit point, face normal, and (flicker)
    whether another surface facing the same way lies within flicker_mm behind the hit."""
    ii, jj = np.meshgrid(np.arange(W) + 0.5 - W / 2, H / 2 - np.arange(H) - 0.5)
    org = center - d * 3.0 + (ii.ravel()[:, None] * r + jj.ravel()[:, None] * u) * px
    n = W * H
    tri = np.full(n, -1, np.int64); back = np.zeros(n, bool); flk = np.zeros(n, bool)
    loc = np.zeros((n, 3)); nrm = np.zeros((n, 3))
    dv = Vector(d); rc = B.ray_cast; fd = S["flicker_mm"] / 1000
    for k, o in enumerate(org.tolist()):
        h = rc(o, dv, 6.0)
        if h[2] is None:
            continue
        tri[k] = h[2]; loc[k] = h[0]; nrm[k] = h[1]
        nd = h[1].dot(dv)
        back[k] = nd > 0
        if flicker and nd < 0:
            h2 = rc(h[0] + dv * 0.00005, dv, fd)
            if h2[2] is not None and h2[1].dot(dv) < 0 and abs(h2[1].dot(h[1])) > 0.9 and \
                    (of.tpart[h2[2]] != of.tpart[h[2]] or of.tisland[h2[2]] != of.tisland[h[2]]):
                flk[k] = True
    return (tri.reshape(H, W), back.reshape(H, W), loc.reshape(H, W, 3), nrm.reshape(H, W, 3), flk.reshape(H, W))


def components(mask, key):
    """8-connected spots of mask whose pixels share the same key."""
    H, W = mask.shape
    seen = np.zeros_like(mask)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        k = key[y0, x0]; st = [(y0, x0)]; seen[y0, x0] = True; px = []
        while st:
            y, x = st.pop(); px.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx] and key[yy, xx] == k:
                        seen[yy, xx] = True; st.append((yy, xx))
        out.append(np.array(px))
    return out


def rest_points(of, co, tri, loc):
    """Barycentric carry of posed hit points back to the rest pose."""
    t = of.tris[tri]
    a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]
    v0, v1, v2 = b - a, c - a, loc - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
    w1 = (d11 * d20 - d01 * d21) / den; w2 = (d00 * d21 - d01 * d20) / den; w0 = 1 - w1 - w2
    R = of.rest
    return w0[:, None] * R[t[:, 0]] + w1[:, None] * R[t[:, 1]] + w2[:, None] * R[t[:, 2]]


def masks(of, tri, back, flk, st):
    hit = tri >= 0
    t = np.where(hit, tri, 0)
    return {"poke": hit & ~back & of.tri_deep[t], "back": hit & back & ~of.tri_open[t] & of.tri_inward[t], "stretch": hit & st["stretch"][t],
            "float": hit & st["float"][t], "flicker": flk, "texture": hit & ~back & of.tri_tex[t]}


def inside_view(of, B, segs, part, pts):
    """True when back-side points lie inside their own piece (seen through an opening): a ray out from the bones
    meets the same piece within inside_mm."""
    _, out = of._bones(pts, segs)
    hits = 0
    for p, o in zip(pts, out):
        h = B.ray_cast(Vector(p + o * 0.0005), Vector(o), S["inside_mm"] / 1000)
        hits += h[2] is not None and of.tpart[h[2]] == part
    return hits > len(pts) / 2


def look(of, co, B, segs, pose, vi, center, px, W, H, st, flicker):
    az, el = S["views"][vi]
    d, r, u = camera(of, az, el)
    tri, back, loc, _, flk = cast(B, center, d, r, u, px, W, H, flicker, of)
    part = np.where(tri >= 0, of.tpart[np.where(tri >= 0, tri, 0)], -1)
    cov = np.where(tri >= 0, of.tri_cover[np.where(tri >= 0, tri, 0)], -1)
    wv = view_weight(az, el)
    spots = []
    for kind, mask in masks(of, tri, back, flk, st).items():
        if not mask.any():
            continue
        for px_ in components(mask, part * 1000 + (cov if kind == "poke" else 0)):
            area = len(px_) * (px * 1000) ** 2
            if area < S["min_mm2"]:
                continue
            ys, xs = px_[:, 0], px_[:, 1]
            a = int(part[ys[0], xs[0]])
            b = -1
            if kind == "poke":
                inside = set(map(tuple, px_.tolist()))
                bord = [(y + dy, x + dx) for y, x in px_.tolist() for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if (y + dy, x + dx) not in inside and 0 <= y + dy < H and 0 <= x + dx < W]
                bp = np.array([part[y, x] for y, x in bord]) if bord else np.array([a])
                if np.mean((bp != a) & (bp >= 0)) < S["surround"]:
                    continue
                cv = cov[ys, xs]
                b = int(np.bincount(cv[cv >= 0]).argmax()) if (cv >= 0).any() else -1
            if kind == "back":
                pick = np.linspace(0, len(px_) - 1, min(len(px_), 15)).astype(int)
                if inside_view(of, B, segs, a, loc[ys[pick], xs[pick]]):
                    continue
            rp = rest_points(of, co, tri[ys, xs], loc[ys, xs])
            spots.append({"kind": kind, "a": a, "b": b, "area": area, "w": wv, "pose": pose, "view": vi,
                          "rest": rp.mean(0), "world": loc[ys, xs].mean(0),
                          "extent": float(np.ptp(loc[ys, xs], axis=0).max()) if len(px_) > 1 else px,
                          "ratio": float(st["ratio"][tri[ys, xs]].max()) if kind == "stretch" else 0.0})
    return spots


# ---------------------------------------------------------------- results
def merge(of, spots):
    found = []
    for s in spots:
        for f in found:
            if f["kind"] == s["kind"] and f["a"] == s["a"] and f["b"] == s["b"] and \
                    np.linalg.norm(f["rest"] - s["rest"]) < S["merge_mm"] / 1000:
                f["spots"].append(s)
                break
        else:
            found.append({"kind": s["kind"], "a": s["a"], "b": s["b"], "rest": s["rest"], "spots": [s]})
    for f in found:
        per, perc = {}, {}
        for s in f["spots"]:
            per[s["pose"]] = max(per.get(s["pose"], 0), s["area"])
            c = clip_of(s["pose"])
            perc[c] = max(perc.get(c, 0), s["area"] * s["w"])
        f["rest"] = np.mean([s["rest"] for s in f["spots"]], axis=0)
        f["where"] = of.where(f["rest"])
        soft = S["soft"].get(f["kind"], {})
        f["score"] = sum(perc.values()) * min([v for k, v in soft.items() if k in f["where"]] or [1.0])
        f["poses"] = sorted(per, key=lambda k: -per[k])
        f["best"] = max(f["spots"], key=lambda s: s["area"] * s["w"])
        f["views"] = len({(s["pose"], s["view"]) for s in f["spots"]})
        f["ratio"] = max(s["ratio"] for s in f["spots"])
        f["minor"] = f["score"] < S["minor_score"]
    return sorted(found, key=lambda f: -f["score"])


def load_allow(path):
    if not path or not os.path.exists(path):
        return []
    al = json.load(open(path))
    for e in al:
        if not e.get("why") or float(e.get("r", 0)) > 0.10:
            raise SystemExit("allow entry needs a why and r <= 0.10: %r" % e)
    return al


def allowed(al, of, f):
    for e in al:
        if e.get("kind") not in (None, f["kind"]):
            continue
        if not fnmatch.fnmatch(of.parts[f["a"]], e.get("a", "*")):
            continue
        if f["b"] >= 0 and not fnmatch.fnmatch(of.parts[f["b"]], e.get("b", "*")):
            continue
        if np.linalg.norm(np.array(e["at"]) - f["rest"]) <= float(e["r"]):
            return e["why"]
    return None


def say_kind(of, f):
    a = of.parts[f["a"]]
    return {"poke": lambda: "%s shows through %s" % (a, of.parts[f["b"]] if f["b"] >= 0 else "?"),
            "back": lambda: "back side of %s showing (hole or inside-out face)" % a,
            "stretch": lambda: "%s stretched %.1fx (spike or torn weights)" % (a, f["ratio"]),
            "float": lambda: "loose bit of %s comes away from what it sits on" % a,
            "flicker": lambda: "%s flickers against a surface right under it" % a,
            "texture": lambda: "texture smeared on %s" % a}[f["kind"]]()


def as_json(of, f, rank):
    return {"rank": rank, "kind": f["kind"], "a": of.parts[f["a"]], "b": of.parts[f["b"]] if f["b"] >= 0 else None,
            "where": f["where"], "at": [round(float(x), 4) for x in f["rest"]], "score": round(f["score"]),
            "area_mm2": round(f["best"]["area"]), "poses": f["poses"], "views": f["views"], "ratio": round(f["ratio"], 2),
            "minor": f["minor"], "new": f.get("new"), "allowed": f.get("why")}


def compare(prev, found, of):
    """NEW = not in the previous report (same kind and pieces within new_mm); gone = listed before, not found now."""
    if not prev:
        return []
    old = [p for p in prev.get("spots", []) if not p.get("minor") and not p.get("allowed")]
    used = set()
    for f in found:
        f["new"] = True
        for i, p in sorted(enumerate(old), key=lambda ip: np.linalg.norm(np.array(ip[1]["at"]) - f["rest"])):
            if i not in used and p["kind"] == f["kind"] and p["a"] == of.parts[f["a"]] and \
                    p["b"] == (of.parts[f["b"]] if f["b"] >= 0 else None) and \
                    np.linalg.norm(np.array(p["at"]) - f["rest"]) < S["new_mm"] / 1000:
                f["new"] = False; used.add(i)
                break
    return [p for i, p in enumerate(old) if i not in used]


# ---------------------------------------------------------------- pictures out
def shade(of, tri, back, nrm, d, mk):
    H, W = tri.shape
    img = np.full((H, W, 3), 0.16)
    hit = tri >= 0
    t = np.where(hit, tri, 0)
    col = np.array(PALETTE)[of.tpart[t] % len(PALETTE)]
    L = -d + of.up * 0.6 + of.left * 0.3; L /= np.linalg.norm(L)
    n = np.where(back[..., None], -nrm, nrm)
    img[hit] = (col * (0.35 + 0.65 * np.clip(n @ L, 0, 1))[..., None])[hit]
    for kind in ("texture", "flicker", "float", "poke", "stretch"):
        m = mk[kind]
        img[m] = img[m] * 0.4 + np.array(TINT[kind]) * 0.6
    img[mk["back"]] = TINT["back"]
    return img


def circle(img, cx, cy, rad, col=(1, 0, 0), w=2.5):
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    img[np.abs(np.hypot(xx - cx, yy - cy) - rad) < w] = col


def number(img, n, x0=6, y0=6, s=4):
    for i, ch in enumerate(str(n)):
        img[y0 - 2:y0 + 5 * s + 2, x0 + i * 4 * s - 2:x0 + i * 4 * s + 3 * s + 2] = (0, 0, 0)
        for k, bit in enumerate(FONT[ch]):
            if bit == "1":
                y, x = y0 + (k // 3) * s, x0 + i * 4 * s + (k % 3) * s
                img[y:y + s, x:x + s] = (1, 1, 1)


def save_png(img, path):
    H, W, _ = img.shape
    im = bpy.data.images.new("blemish", W, H, alpha=False)
    rgba = np.ones((H, W, 4), np.float32); rgba[..., :3] = np.clip(img[::-1], 0, 1)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = path; im.file_format = "PNG"; im.save()
    bpy.data.images.remove(im)


def pose_state(of, items):
    items(of.arm)
    co = of.posed()
    B = BVHTree.FromPolygons(co.tolist(), of.tris.tolist(), all_triangles=True)
    stretch, ratio = of.spikes(co)
    return co, B, {"stretch": stretch, "ratio": ratio, "float": of.floats(co)}


def picture(of, B, st, center, d, r, u, px, n):
    tri, back, loc, nrm, flk = cast(B, center, d, r, u, px, n, n, True, of)
    return shade(of, tri, back, nrm, d, masks(of, tri, back, flk, st))


def contact(of, pl, top, path):
    tiles, byp = {}, {}
    for i, f in enumerate(top):
        byp.setdefault(f["best"]["pose"], []).append(i)
    items = dict(pl)
    for pose, idx in byp.items():
        co, B, st = pose_state(of, items[pose])
        for i in idx:
            s = top[i]["best"]
            d, r, u = camera(of, *S["views"][s["view"]])
            pair = []
            for px in (S["px_context"], S["px_close"]):
                img = picture(of, B, st, s["world"], d, r, u, px, TILE)
                circle(img, TILE / 2, TILE / 2, max(10, 0.5 * s["extent"] / px + 8))
                pair.append(img)
            number(pair[0], i + 1)
            tiles[i] = np.concatenate([pair[0], np.full((TILE, 4, 3), 0.05), pair[1]], 1)
    rest(of.arm)
    cols, tw = 3, 2 * TILE + 4
    rows = (len(top) + cols - 1) // cols
    sheet = np.full((rows * (TILE + 8), cols * (tw + 8), 3), 0.05)
    for i, t in tiles.items():
        y, x = (i // cols) * (TILE + 8), (i % cols) * (tw + 8)
        sheet[y:y + TILE, x:x + tw] = t
    save_png(sheet, path)


def shots(of, pl, specs, out):
    """--shot <pose>,<azimuth>,<elevation>,<bone>,<box m>: one flagged picture of any spot."""
    items = dict(pl)
    for k, sp in enumerate(specs):
        pose, az, el, bone, box = sp.split(",")
        if pose not in items:
            pose = next(p for p in items if p.startswith(pose))
        co, B, st = pose_state(of, items[pose])
        d, r, u = camera(of, float(az), float(el))
        save_png(picture(of, B, st, bone_at(of.arm, bone), d, r, u, float(box) / 400, 400),
                 os.path.join(out, "shot_%d.png" % (k + 1)))
    rest(of.arm)


# ---------------------------------------------------------------- run
def main(argv):
    out, allow, settings, glbs, nocover, ntop, shot, deep, rest_only = None, None, None, [], [], None, [], False, False
    extra_poses = []
    it = iter(argv)
    for a in it:
        if a == "--out": out = next(it)
        elif a == "--settings": settings = next(it)
        elif a == "--allow": allow = next(it)
        elif a == "--deep": deep = True
        elif a == "--rest-only": rest_only = True
        elif a == "--no-cover": nocover.append(next(it))
        elif a == "--top": ntop = int(next(it))
        elif a == "--shot": shot.append(next(it))
        elif a == "--body": glbs.append(next(it))
        elif a == "--poses": extra_poses.append(next(it))               # a pose file instead of the settings' ones
        else: glbs.append(a)
    if not out or not glbs:
        raise SystemExit(__doc__)
    load_settings(settings)
    if extra_poses:
        S["poses"] = [os.path.abspath(p) for p in extra_poses]
    ntop = ntop or S["top"]
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm, objs = import_glbs(glbs)
    of = Outfit(objs, arm, nocover + S["no_cover"])
    pl = pose_list(arm, deep)
    if len(pl) < 2 and not rest_only:
        raise SystemExit("BLEMISH FAILED: only %d pose(s) found; give pose files in --settings (or --rest-only)" % len(pl))
    print("BLEMISH %d parts, %d poses, %d loose bits, %d smeared texture tris (%.1fs)" % (
        len(of.parts), len(pl), len(of.bits), of.tri_tex.sum(), time.time() - t0))
    if shot:
        return shots(of, pl, shot, out)
    spots = []
    for pname, items in pl:
        co, B, st = pose_state(of, items)
        segs = of._segs(True)
        torso = bone_at(arm, S["bones"]["torso"])
        for vi in range(len(S["views"])):
            d, r, u = camera(of, *S["views"][vi])
            pr, pu = co @ r, co @ u
            c = co.mean(0); c = c + r * ((pr.max() + pr.min()) / 2 - c @ r) + u * ((pu.max() + pu.min()) / 2 - c @ u)
            W, H = int(np.ptp(pr) / S["px_full"]) + 4, int(np.ptp(pu) / S["px_full"]) + 4
            spots += look(of, co, B, segs, pname, vi, c, S["px_full"], W, H, st, True)
            n = int(S["torso_box"] / S["px_torso"])
            spots += look(of, co, B, segs, pname, vi, torso, S["px_torso"], n, n, st, False)
        print("BLEMISH pose %s done (%.0fs)" % (pname, time.time() - t0))
    rest(arm)
    found = merge(of, spots)
    al = load_allow(allow or os.path.join(out, "blemish_allow.json"))
    for f in found:
        f["why"] = allowed(al, of, f)
    listed = [f for f in found if not f["minor"] and not f["why"]]
    minor = [f for f in found if f["minor"] and not f["why"]]
    ok = [f for f in found if f["why"]]
    rp = os.path.join(out, "blemish_report.json")
    prev = json.load(open(rp)) if os.path.exists(rp) else None
    if prev:
        shutil.copyfile(rp, os.path.join(out, "blemish_report_prev.json"))
    gone = compare(prev, listed, of)
    top = listed[:ntop]
    cnt = lambda k: sum(f["kind"] == k for f in listed)
    lines = ["BLEMISH CHECK %s  (%d poses x %d views, %.0f s)" % (time.strftime("%Y-%m-%d %I:%M %p"), len(pl),
                                                                  len(S["views"]), time.time() - t0),
             "%s: %d spots to look at (%s), %d minor, %d allowed%s." % (
                 "PASSED" if not listed else "FAILED", len(listed),
                 ", ".join("%d %s" % (cnt(k), k) for k in KINDS if cnt(k)) or "none", len(minor), len(ok),
                 (", %d new since the last run, %d gone" % (sum(bool(f.get("new")) for f in listed), len(gone))) if prev else ""),
             "Poses checked (%d): %s" % (len(pl), ", ".join(p for p, _ in pl)),
             "Top %d in contact.png." % len(top) if top else "", ""]
    for i, f in enumerate(listed[:S["list_n"]]):
        lines.append("%2d. %s%s | %s | score %d | poses: %s | %d views | at [%.3f, %.3f, %.3f]" % (
            i + 1, "NEW " if f.get("new") else "", say_kind(of, f), f["where"], f["score"],
            ", ".join(f["poses"][:3]) + (" +%d" % (len(f["poses"]) - 3) if len(f["poses"]) > 3 else ""),
            f["views"], *f["rest"]))
    if len(listed) > S["list_n"]:
        lines.append("... %d more in blemish_report.json" % (len(listed) - S["list_n"]))
    if gone:
        lines += ["", "Gone since the last run:"] + ["  - %s %s (%s) %s" % (g["kind"], g["a"], g["b"] or "", g["where"]) for g in gone]
    txt = "\n".join(lines)
    open(os.path.join(out, "blemish_report.txt"), "w").write(txt + "\n")
    json.dump({"passed": not listed, "time": time.strftime("%Y-%m-%d %H:%M"), "glbs": [os.path.basename(g) for g in glbs],
               "poses": [p for p, _ in pl], "parts": of.parts,
               "spots": [as_json(of, f, i + 1) for i, f in enumerate(listed + minor + ok)],
               "gone": gone}, open(rp, "w"), indent=1)
    if top:
        contact(of, pl, top, os.path.join(out, "contact.png"))
    elif os.path.exists(os.path.join(out, "contact.png")):
        os.replace(os.path.join(out, "contact.png"), os.path.join(out, "contact_prev.png"))
    print(txt)
    print("BLEMISH done in %.0f s -> %s" % (time.time() - t0, out))


if __name__ == "__main__" and "--" in sys.argv:
    main(sys.argv[sys.argv.index("--") + 1:])
