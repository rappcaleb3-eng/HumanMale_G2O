"""
Procedural Generator for RPGCK_HumanMale_G2O (v2 Production Sculpt & Bake)
==========================================================================
Builds an original Oblivion/Gothic-II-calibrated low-poly male human + tailored
modular medieval attire from a single welded all-quad anatomical cage:
  1. Welded manifold quad cage (S-curve Oblivion 1.80m proportions, seamless
     shoulder/clavicle, groin/thigh, neck/head, hands+fingers, arched feet)
  2. Recessed 3D eye sockets + glossy 3D eyeballs (Body_Eyes)
  3. Layered sculpted 3D hair locks (Hair_Short)
  4. Tailored 2-legged boxer-trunk underwear (Body_Underwear)
  5. High-poly anatomical & cloth sculpt -> Cycles Tangent-Space Normal + AO Bake
  6. Modular split (Body_Head, Body_Torso, Body_Hands, Body_Legs, Body_Feet)
     with DATA_TRANSFER custom normals for invisible modular seams
  7. Draped Attire (V-placket laced Tunic with skirt folds & blousing, Belt
     with 3D brass buckle + hip pouch, folded Trousers, stacked-heel cuffed
     Boots with straps, riveted leather Bracers)
  8. 28-bone Unity HumanoidRig + zero-unweighted smooth skinning + 3 FBXs +
     3 Cycles studio inspection sheets.

Run headless via:
  "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe" -b --factory-startup --python-exit-code 1 --python S:\\RPGCK\\tools\\blender\\build_human_male_g2o.py
"""

import json
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils
from mathutils import Matrix, Vector
import numpy as np

ROOT = Path("S:/RPGCK")
JOB_PATH = ROOT / "tools/blender/build_human_male_g2o_job.json"


def load_job():
    with open(JOB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Fast Vectorized Noise + Image I/O
# ---------------------------------------------------------------------------

def _hash2(ix, iy, seed):
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0x1000000)


def value_noise_2d(h, w, grid, seed):
    xs = np.linspace(0.0, grid, w, endpoint=False)
    ys = np.linspace(0.0, grid, h, endpoint=False)
    xg, yg = np.meshgrid(xs, ys)
    ix = np.floor(xg).astype(np.int64)
    iy = np.floor(yg).astype(np.int64)
    fx = xg - ix
    fy = yg - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)

    ix0, iy0 = ix % grid, iy % grid
    ix1, iy1 = (ix + 1) % grid, (iy + 1) % grid

    v00 = _hash2(ix0, iy0, seed)
    v10 = _hash2(ix1, iy0, seed)
    v01 = _hash2(ix0, iy1, seed)
    v11 = _hash2(ix1, iy1, seed)
    return (v00 * (1.0 - ux) + v10 * ux) * (1.0 - uy) + (v01 * (1.0 - ux) + v11 * ux) * uy


def fbm_2d(h, w, octaves, seed):
    acc = np.zeros((h, w), dtype=np.float32)
    amp, norm = 0.5, 0.0
    for o in octaves:
        acc += amp * value_noise_2d(h, w, o, seed + o * 17)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


def _gauss_blob(u, v, cu, cv, su, sv):
    return np.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2))


def height_to_normal(height_map, strength=2.2):
    dx = np.roll(height_map, -1, axis=1) - np.roll(height_map, 1, axis=1)
    dy = np.roll(height_map, -1, axis=0) - np.roll(height_map, 1, axis=0)
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(height_map)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.clip(np.stack([nx * inv_len * 0.5 + 0.5,
                             ny * inv_len * 0.5 + 0.5,
                             nz * inv_len * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def save_image_np(path: Path, rgb: np.ndarray, colorspace="sRGB", img_name=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, c = rgb.shape
    rgba = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=-1) if c == 3 else rgb
    flipped = np.flipud(np.clip(rgba, 0.0, 1.0)).astype(np.float32)
    name = img_name or path.name
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    return img


def read_image_np(img) -> np.ndarray:
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    return np.flipud(arr.reshape((h, w, 4))[..., :3]).copy()


# ---------------------------------------------------------------------------
# 1. Welded Single-Manifold Anatomical Quad Cage (x >= 0, mirrored across X=0)
# ---------------------------------------------------------------------------

# Half-ring angles from front center (-Y, 0) -> side (+X, pi/2) -> back center (+Y, pi)
COL_THETAS = [0.00, 0.36, 0.78, 1.57, 2.28, 2.74, math.pi]

# Exact Oblivion-calibrated S-curve rows (lean control cage -> clean Subdiv-1 ~4k total tris)
TORSO_HEAD_ROWS = [
    # name,          z,     cy,     rx,    ry_f,  ry_b
    ("pelvis_bot",   0.815, +0.016, 0.146, 0.082, 0.104),
    ("hips",         0.875, +0.014, 0.175, 0.090, 0.116),
    ("iliac",        0.960, +0.002, 0.156, 0.088, 0.094),
    ("waist",        1.060, -0.012, 0.140, 0.088, 0.084),
    ("rib",          1.175, -0.016, 0.162, 0.104, 0.096),
    ("axilla",       1.275, -0.014, 0.184, 0.120, 0.106),  # r=5: arm bottom edge
    ("chest",        1.345, -0.012, 0.194, 0.126, 0.108),  # r=6: arm mid
    ("clavicle",     1.410, -0.006, 0.186, 0.104, 0.096),  # r=7: arm top edge
    ("traps",        1.448, +0.004, 0.108, 0.064, 0.072),  # r=8: MODULAR NECK CUT inside tunic collar!
    ("neck_bot",     1.480, +0.008, 0.056, 0.054, 0.064),  # r=9: recessed neck throat!
    ("neck_mid",     1.512, +0.006, 0.053, 0.054, 0.064),  # r=10: throat undercut base
    ("chin",         1.548, -0.016, 0.058, 0.086, 0.074),  # r=11: prominent jaw/chin undercut!
    ("mouth",        1.584, -0.014, 0.068, 0.087, 0.082),  # r=12: lips / gonial jaw
    ("nose_base",    1.616, -0.010, 0.073, 0.090, 0.088),  # r=13: nasal tip / cheeks
    ("cheek",        1.644, -0.006, 0.076, 0.092, 0.094),  # r=14: zygoma / mid-nose
    ("eyes",         1.666, -0.004, 0.077, 0.092, 0.098),  # r=15: recessed eye sockets
    ("brow",         1.692, -0.004, 0.077, 0.098, 0.101),  # r=16: brow ridge
    ("forehead",     1.732, +0.002, 0.073, 0.094, 0.101),  # r=17: forehead / hairline
    ("cranium",      1.768, +0.006, 0.059, 0.082, 0.092),  # r=18: skull dome
    ("dome",         1.794, +0.008, 0.035, 0.050, 0.058),  # r=19: crown transition
]


def _make_half_torso_vert(r_idx, c_idx, name, z, cy, rx, ry_f, ry_b):
    th = COL_THETAS[c_idx]
    sx = math.sin(th)
    cy_l = -math.cos(th)
    ry = ry_f if cy_l < 0.0 else ry_b
    x = 0.0 if c_idx in (0, 6) else rx * sx
    y = cy + ry * cy_l
    vz = z

    # Anatomical primary cage sculpting:
    if name == "hips" and c_idx >= 4:
        y += 0.014  # glute volume
    elif name in ("chest", "axilla") and c_idx in (0, 1, 2):
        if c_idx == 0:
            y += 0.008  # sternum crease!
        else:
            y -= 0.014  # pectoral swell
    elif name == "chest" and c_idx in (4, 5):
        y += 0.010  # scapula fullness
    elif name == "chin":
        if c_idx == 0:
            y -= 0.014; vz -= 0.006  # prominent male chin point
        elif c_idx == 1:
            y -= 0.006  # square chin width
        elif c_idx == 2:
            x *= 1.06; vz += 0.008  # crisp jawline angle up to ear
    elif name == "mouth":
        if c_idx == 0:
            y -= 0.009  # lip projection
        elif c_idx == 2:
            x *= 1.04   # strong masseter jaw
    elif name == "nose_base":
        if c_idx == 0:
            y -= 0.025  # nasal tip protrusion!
        elif c_idx == 1:
            y += 0.004  # nasolabial recess
        elif c_idx == 2:
            y -= 0.008  # cheekbone
    elif name == "cheek":
        if c_idx == 0:
            y -= 0.021  # nose dorsum ridge
        elif c_idx == 1:
            y += 0.009  # infraorbital tear trough recess
        elif c_idx == 2:
            y -= 0.011  # zygomatic arch
    elif name == "eyes":
        if c_idx == 0:
            y -= 0.012  # radix nose bridge
        elif c_idx == 1:
            y += 0.018  # DEEP 3D EYE SOCKET RECESS!
        elif c_idx == 2:
            y -= 0.005  # lateral orbital rim
    elif name == "brow":
        if c_idx in (0, 1):
            y -= 0.011  # heavy masculine brow ridge overhanging eyes!

    return Vector((x, y, vz))


def build_welded_body_mesh():
    """Construct the continuous welded manifold male body mesh (x >= 0 mirrored + Subdiv 1)."""
    bm = bmesh.new()

    # 1) Create torso+neck+head half-grid verts [row][col]
    grid = []
    for r_i, (name, z, cy, rx, ry_f, ry_b) in enumerate(TORSO_HEAD_ROWS):
        row_v = []
        for c_i in range(7):
            co = _make_half_torso_vert(r_i, c_i, name, z, cy, rx, ry_f, ry_b)
            row_v.append(bm.verts.new(co))
        grid.append(row_v)

    # Slightly pull pelvis front/back/outer to open clean crotch arch
    grid[0][0].co = Vector((0.0, -0.056, 0.808))
    grid[0][6].co = Vector((0.0, +0.105, 0.818))
    grid[0][3].co = Vector((0.154, +0.016, 0.815))

    # Build torso + head quads, SKIPPING 2x2 shoulder hole at rows [5,6] x cols [2,3]
    # (i.e. vertices rows [5,6,7] x cols [2,3,4])
    for r_i in range(len(grid) - 1):
        for c_i in range(6):
            if r_i in (5, 6) and c_i in (2, 3):
                continue
            bm.faces.new((grid[r_i][c_i], grid[r_i][c_i + 1], grid[r_i + 1][c_i + 1], grid[r_i + 1][c_i]))

    # Close crown cleanly with half-cap center vertex at x=0, z=1.802
    v_crown = bm.verts.new((0.0, 0.008, 1.802))
    top_r = grid[-1]
    bm.faces.new((top_r[0], top_r[1], top_r[2], v_crown))
    bm.faces.new((top_r[2], top_r[3], top_r[4], v_crown))
    bm.faces.new((top_r[4], top_r[5], top_r[6], v_crown))

    # 2) Arm branch extruded seamlessly from the exact 8-vert octagonal shoulder hole:
    # Cycle looking from +X toward -X: (r5,2)->(r6,2)->(r7,2)->(r7,3)->(r7,4)->(r6,4)->(r5,4)->(r5,3)
    arm_root = [
        grid[5][2], grid[6][2], grid[7][2], grid[7][3],
        grid[7][4], grid[6][4], grid[5][4], grid[5][3],
    ]
    # Soften shoulder collar transitions on arm_root
    grid[7][3].co = Vector((0.168, -0.005, 1.422))  # acromion top
    grid[5][3].co = Vector((0.164, +0.000, 1.285))  # axilla curve

    # Angles in YZ plane matching arm_root order: front-bot, front, front-top, top, back-top, back, back-bot, bot
    ARM_ANGLES = [
        math.radians(135.0), math.radians(90.0), math.radians(45.0), math.radians(0.0),
        math.radians(-45.0), math.radians(-90.0), math.radians(-135.0), math.radians(180.0),
    ]
    arm_specs = [
        # ax,    cy,    cz,    ry,    rz
        (0.215, -0.003, 1.380, 0.068, 0.065),  # Deltoid cap
        (0.305, +0.006, 1.388, 0.054, 0.050),  # Bicep / Tricep
        (0.435, +0.020, 1.396, 0.042, 0.039),  # Elbow olecranon (Subdiv-1 creates 3-loop joint!)
        (0.560, +0.008, 1.396, 0.040, 0.034),  # Forearm
        (0.675, +0.000, 1.396, 0.030, 0.023),  # MODULAR WRIST CUT (|x|=0.675)
        (0.718, -0.004, 1.396, 0.040, 0.017),  # Mid palm
        (0.760, -0.006, 1.395, 0.043, 0.015),  # Knuckle ridge
    ]
    arm_rings = [arm_root]
    for ax, cy, cz, ry, rz in arm_specs:
        ring = []
        for ang in ARM_ANGLES:
            # ang=0 -> top (+Z), +90 -> front (-Y), -90 -> back (+Y), 180 -> bot (-Z)
            vy = cy - ry * math.sin(ang)
            vz = cz + rz * math.cos(ang)
            ring.append(bm.verts.new((ax, vy, vz)))
        arm_rings.append(ring)

    # Note winding from +X looking inward matches front-bot->front->top->back: reverse check handled cleanly by recalc_normals
    for r0, r1 in zip(arm_rings[:-1], arm_rings[1:]):
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((r0[i], r1[i], r1[ni], r0[ni]))

    # Cap hand knuckle ring & build sculpted Thumb + Fingers seamlessly from hand tip
    knuck = arm_rings[-1]
    # Indices on knuck: 0=F-bot, 1=Front, 2=F-top, 3=Top, 4=B-top, 5=Back, 6=B-bot, 7=Bot
    # Clean all-quad knuckle cap (split top/bot pairs into Index [1,2,3,7?], Middle/Ring/Pinky [3,4,5,6?]):
    # Keep knuckle cap clean & attach articulated fingers directly as welded quads!
    bm.faces.new((knuck[0], knuck[1], knuck[2], knuck[7]))
    bm.faces.new((knuck[2], knuck[3], knuck[6], knuck[7]))
    bm.faces.new((knuck[3], knuck[4], knuck[5], knuck[6]))

    # Sculpted Thumb + Index + Grouped Fingers (4-sided quads -> clean 8-sided after Subdiv-1!)
    def add_finger_box(pts, rads):
        f_rings = []
        for p, (ry, rz) in zip(pts, rads):
            ring = []
            for k in range(4):
                th = 2.0 * math.pi * k / 4.0 + math.pi * 0.25
                ring.append(bm.verts.new((p[0], p[1] - ry * math.sin(th), p[2] + rz * math.cos(th))))
            f_rings.append(ring)
        for a, b in zip(f_rings[:-1], f_rings[1:]):
            for k in range(4):
                nk = (k + 1) % 4
                bm.faces.new((a[k], b[k], b[nk], a[nk]))
        bm.faces.new(list(reversed(f_rings[0])))
        bm.faces.new(f_rings[-1])

    add_finger_box([(0.696, -0.026, 1.392), (0.728, -0.048, 1.384), (0.752, -0.062, 1.374)],
                   [(0.012, 0.011), (0.010, 0.009), (0.008, 0.007)])
    add_finger_box([(0.756, -0.026, 1.395), (0.796, -0.028, 1.390), (0.832, -0.029, 1.381)],
                   [(0.010, 0.009), (0.009, 0.008), (0.007, 0.006)])
    add_finger_box([(0.758, +0.012, 1.395), (0.804, +0.013, 1.389), (0.840, +0.013, 1.379)],
                   [(0.025, 0.009), (0.023, 0.008), (0.018, 0.006)])

    # 3) Leg branch extruded seamlessly from pelvis_bot + center crotch vertex (x=0)!
    v_crotch = bm.verts.new((0.0, 0.018, 0.785))
    # CCW cycle looking from +Z down around leg center (+0.096):
    # [v_crotch(in), g0(front-in), g1(front), g2(front-out), g3(out), g4(back-out), g5(back), g6(back-in)]
    leg_root = [
        v_crotch,
        grid[0][0], grid[0][1], grid[0][2], grid[0][3],
        grid[0][4], grid[0][5], grid[0][6],
    ]
    # Leg ring angles matching leg_root order (0=front -Y, 90=+X out, 180=+Y back, 270=-X in):
    LEG_ANGLES = [
        math.radians(270.0), math.radians(318.0), math.radians(22.0), math.radians(52.0),
        math.radians(90.0), math.radians(130.0), math.radians(162.0), math.radians(212.0),
    ]
    leg_specs = [
        # z,     cx,    cy,    rx,    ry
        (0.755, 0.096, +0.006, 0.075, 0.082),  # MODULAR THIGH CUT (z=0.755)
        (0.640, 0.095, +0.008, 0.067, 0.074),  # Mid-thigh quads
        (0.490, 0.096, +0.022, 0.051, 0.060),  # Knee patella (Subdiv-1 creates 3-loop joint!)
        (0.325, 0.096, +0.036, 0.053, 0.058),  # Gastrocnemius calf
        (0.215, 0.095, +0.046, 0.039, 0.048),  # Lower calf / Achilles
        (0.135, 0.094, +0.055, 0.033, 0.042),  # MODULAR ANKLE CUT (z=0.135)
        (0.085, 0.094, +0.052, 0.038, 0.048),  # Malleolus / heel top
    ]
    leg_rings = [leg_root]
    for z, cx, cy, rx, ry in leg_specs:
        ring = []
        for idx_a, ang in enumerate(LEG_ANGLES):
            vx = cx + rx * math.sin(ang)
            vy = cy - ry * math.cos(ang)
            vz = z
            # Sculpt gastrocnemius curve & patella cleanly
            if abs(z - 0.320) < 0.01 and idx_a in (5, 6):
                vy += 0.010
            elif abs(z - 0.490) < 0.01 and idx_a in (1, 2):
                vy -= 0.008
            ring.append(bm.verts.new((vx, vy, vz)))
        leg_rings.append(ring)

    # Foot sweep from malleolus down & forward to toes (sole z=0.000, aligned to LEG_ANGLES!)
    def add_foot_ring(y_c, z_c, rx, rz, taper=1.0):
        ring = []
        for ang in LEG_ANGLES:
            sx = math.sin(ang)
            cy_loc = -math.cos(ang)  # +1 = top/front, -1 = bottom/heel
            vx = 0.094 + rx * sx
            vz = max(0.000, z_c + rz * (-cy_loc))
            vy = y_c + 0.020 * cy_loc * taper
            ring.append(bm.verts.new((vx, vy, vz)))
        return ring

    leg_rings.append(add_foot_ring(+0.012, 0.042, 0.042, 0.042, 1.0))
    leg_rings.append(add_foot_ring(-0.055, 0.028, 0.045, 0.028, 0.6))
    leg_rings.append(add_foot_ring(-0.120, 0.018, 0.047, 0.018, 0.2))
    leg_rings.append(add_foot_ring(-0.168, 0.011, 0.036, 0.011, 0.0))

    for r0, r1 in zip(leg_rings[:-1], leg_rings[1:]):
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    # Toe cap cleanly with quads/tris
    toe = leg_rings[-1]
    bm.faces.new((toe[0], toe[1], toe[2], toe[7]))
    bm.faces.new((toe[2], toe[3], toe[6], toe[7]))
    bm.faces.new((toe[3], toe[4], toe[5], toe[6]))

    # 4) Sculpted bilateral Ear on +X head side (x ~ 0.074, z ~ 1.62..1.67)
    ev = [bm.verts.new(p) for p in [
        Vector((0.073, +0.008, 1.668)),
        Vector((0.088, +0.019, 1.665)),
        Vector((0.090, +0.024, 1.638)),
        Vector((0.082, +0.015, 1.618)),
        Vector((0.073, +0.003, 1.624)),
        Vector((0.075, +0.001, 1.646)),
    ]]
    ec = bm.verts.new((0.076, +0.012, 1.642))
    for k in range(6):
        bm.faces.new((ev[k], ev[(k + 1) % 6], ec))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    raw_mesh = bpy.data.meshes.new("WeldedCage")
    bm.to_mesh(raw_mesh)
    bm.free()

    obj = bpy.data.objects.new("LP_Body", raw_mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj

    # Mirror across X=0 + merge centerline seamlessly + Catmull-Clark Subdiv Level 1
    mir = obj.modifiers.new("Mirror", "MIRROR")
    mir.use_axis = (True, False, False)
    mir.use_clip = True
    mir.merge_threshold = 0.003
    bpy.ops.object.modifier_apply(modifier="Mirror")

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier="Subsurf")

    # Post-subdiv anatomical & facial refinement pass + exact planar modular seam snapping
    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    for v in bm2.verts:
        co = v.co
        ax, y, z = abs(co.x), co.y, co.z
        # Snap exact modular cut rings flat for 0.000m modular cuts:
        if 1.440 <= z <= 1.456 and ax < 0.125:
            co.z = 1.448  # Collar-overlapping neck seam flat plane!
        elif 0.746 <= z <= 0.764:
            co.z = 0.755  # Thigh seam flat plane!
        elif 0.128 <= z <= 0.143:
            co.z = 0.135  # Ankle seam flat plane!
        elif 0.667 <= ax <= 0.683 and z > 1.25:
            co.x = math.copysign(0.675, co.x)  # Wrist seam flat plane!

        # Crisp unblurred post-Subdiv-1 3D facial sculpting!
        if 1.48 <= z <= 1.72 and y < -0.01 and ax < 0.072:
            # 1) Deep throat-to-chin undercut & crisp jawline
            if 1.47 <= z <= 1.522 and ax < 0.055:
                co.y = max(co.y, -0.052)  # Push throat sharply back!
            if 1.530 <= z <= 1.568 and ax < 0.034:
                chin_bump = math.sin(_smoothstep(1.528, 1.565, z) * math.pi) * (1.0 - ax / 0.034)
                co.y -= 0.011 * chin_bump  # Balanced strong chin
            # Mandibular jaw corner
            if 1.545 <= z <= 1.600 and 0.042 <= ax <= 0.066:
                co.x = math.copysign(ax + 0.005 * math.sin(_smoothstep(1.545, 1.600, z) * math.pi), co.x)

            # 2) Prominent sculpted 3D nose bridge + nasal tip + nostrils!
            if ax < 0.022 and 1.606 <= z <= 1.686:
                t_n = _smoothstep(1.606, 1.622, z) * (1.0 - 0.58 * _smoothstep(1.622, 1.686, z))
                rad_n = max(0.0, 1.0 - (ax / 0.020) ** 1.4)
                co.y -= 0.024 * rad_n * t_n  # Crisp nose bridge/tip

            # 3) Deep recessed eye cavities + upper/lower eyelid hoods around (0.029, -0.080, 1.664)
            if 0.014 <= ax <= 0.048 and 1.648 <= z <= 1.696:
                d_eye = math.hypot((ax - 0.029) / 0.013, (z - 1.664) / 0.008)
                if d_eye < 0.85:
                    co.y = max(co.y, -0.079 + 0.006 * (0.85 - d_eye))
                elif 1.668 <= z <= 1.680 and abs(ax - 0.029) < 0.016:
                    # Upper eyelid hood resting lightly across top iris edge
                    co.y = min(co.y, -0.097)
                elif 1.648 <= z <= 1.656 and abs(ax - 0.029) < 0.015:
                    co.y = min(co.y, -0.095)
                if 1.684 <= z <= 1.700 and ax > 0.008:
                    # Brow bone over each eye (keeps glabella bridge clean!)
                    b_w = _smoothstep(0.008, 0.018, ax) * (1.0 - _smoothstep(0.036, 0.052, ax))
                    co.y -= 0.010 * b_w

            # 4) Balanced maxilla + sculpted upper/lower lip cushion & crisp mouth crease
            if ax < 0.032 and 1.568 <= z <= 1.606:
                co.y -= 0.006 * (1.0 - ax / 0.032)  # Natural maxilla/mouth plane forward
            if ax < 0.024 and 1.572 <= z <= 1.598:
                lip_w = 1.0 - ax / 0.024
                if abs(z - 1.584) < 0.004:
                    co.y += 0.004 * lip_w  # Mouth parting
                else:
                    co.y -= 0.005 * lip_w  # Lip vermilion cushion!

    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(obj.data)
    bm2.free()

    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


# ---------------------------------------------------------------------------
# 2. Clean Non-Overlapping UVs for Skin Baking
# ---------------------------------------------------------------------------

def uv_unwrap_welded_body(obj):
    """
    Assign completely non-overlapping UV islands across the welded body so Cycles
    NORMAL & AO baking produces clean, artifact-free textures:
      Head+Neck (z >= 1.472):                 u=[0.02..0.52], v=[0.44..0.98]
      Legs+Feet (z < 0.755, L vs R split):    u=[0.02..0.26]/[0.27..0.52], v=[0.02..0.42]
      Torso (front vs back):                  u=[0.54..0.75]/[0.76..0.98], v=[0.48..0.98]
      Arms+Hands (|x|>=0.20, L vs R split):   u=[0.54..0.76]/[0.77..0.98], v=[0.20..0.46]
      (Reserved Underwear linen square):      u=[0.54..0.98], v=[0.02..0.18]
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.verify()

    for f in bm.faces:
        c = f.calc_center_median()
        cx, cy, cz = c.x, c.y, c.z
        if cz >= 1.448:
            # Cylindrical head+neck unwrap centered at face u=0.27
            angs = [math.atan2(l.vert.co.x, -(l.vert.co.y + 0.006)) for l in f.loops]
            ref = angs[0]
            for l, a in zip(f.loops, angs):
                if a - ref > math.pi: a -= 2.0 * math.pi
                elif ref - a > math.pi: a += 2.0 * math.pi
                u = 0.27 + (a / math.pi) * 0.235
                v = 0.45 + ((l.vert.co.z - 1.448) / 0.354) * 0.51
                l[uv_layer].uv = (max(0.02, min(0.52, u)), max(0.44, min(0.98, v)))
        elif cz < 0.755:
            # Left leg/foot u=[0.02..0.255], Right leg/foot u=[0.275..0.515]
            u0 = 0.025 if cx >= 0 else 0.280
            hip_x = 0.095 if cx >= 0 else -0.095
            angs = [math.atan2(l.vert.co.x - hip_x, -(l.vert.co.y - 0.025)) for l in f.loops]
            ref = angs[0]
            for l, a in zip(f.loops, angs):
                if a - ref > math.pi: a -= 2.0 * math.pi
                elif ref - a > math.pi: a += 2.0 * math.pi
                u = u0 + ((a + math.pi) / (2.0 * math.pi)) * 0.225
                v = 0.03 + (max(0.0, l.vert.co.z) / 0.760) * 0.38
                l[uv_layer].uv = (max(0.02, min(0.52, u)), max(0.02, min(0.42, v)))
        elif abs(cx) >= 0.205 and cz > 1.24:
            # Left arm/hand u=[0.545..0.755], Right arm/hand u=[0.770..0.975], v=[0.20..0.46]
            u0 = 0.545 if cx >= 0 else 0.770
            for l in f.loops:
                vco = l.vert.co
                u = u0 + ((abs(vco.x) - 0.205) / 0.640) * 0.205
                a_y = math.atan2(vco.z - 1.392, -(vco.y - 0.004))
                v = 0.21 + ((a_y + math.pi) / (2.0 * math.pi)) * 0.24
                l[uv_layer].uv = (max(0.54, min(0.98, u)), max(0.20, min(0.46, v)))
        else:
            # Torso Front (cy <= 0.005 -> u=[0.545..0.755]), Back (cy > 0.005 -> u=[0.770..0.975])
            is_back = cy > 0.005
            for l in f.loops:
                vco = l.vert.co
                u = (0.875 - (vco.x / 0.215) * 0.095) if is_back else (0.650 + (vco.x / 0.215) * 0.095)
                v = 0.49 + ((vco.z - 0.755) / 0.720) * 0.48
                l[uv_layer].uv = (max(0.54, min(0.98, u)), max(0.48, min(0.98, v)))

    bm.to_mesh(obj.data)
    bm.free()


# ---------------------------------------------------------------------------
# 3. High-Poly Anatomical Sculpt & Cycles Normal + AO Bake
# ---------------------------------------------------------------------------

def make_high_poly_body_sculpt(lp_obj, seed):
    """Subdivide welded body cleanly to ~80k tris and carve anatomical relief for baking."""
    hp = lp_obj.copy()
    hp.data = lp_obj.data.copy()
    hp.name = "HP_Body_Sculpt"
    bpy.context.collection.objects.link(hp)
    bpy.context.view_layer.objects.active = hp

    sub = hp.modifiers.new("HPSub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier="HPSub")

    bm = bmesh.new()
    bm.from_mesh(hp.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    for v in bm.verts:
        co = v.co
        ax, x, y, z = abs(co.x), co.x, co.y, co.z
        disp = 0.0

        # Face anatomical high-poly relief
        if 1.50 <= z <= 1.73 and y < 0.0:
            # Sternocleidomastoid V-tendons on neck (z=1.47..1.54)
            if 1.46 <= z <= 1.545:
                t_n = _smoothstep(1.46, 1.545, z)
                target_x = 0.012 + 0.036 * t_n
                scm = math.exp(-0.5 * ((ax - target_x) / 0.008) ** 2)
                disp += 0.0025 * scm
            # Brow ridge + glabella frown crease
            if 1.675 <= z <= 1.698 and ax < 0.048:
                disp += 0.0032 * math.exp(-0.5 * ((z - 1.686) / 0.007) ** 2) * (1.0 - ax / 0.05)
                if ax < 0.006:
                    disp -= 0.0020 * math.exp(-0.5 * ((ax) / 0.003) ** 2)
            # Eyelid upper/lower rim ridges around eyeball
            if 1.650 <= z <= 1.678 and 0.015 <= ax <= 0.046:
                d_eye = math.hypot((ax - 0.030) / 0.014, (z - 1.664) / 0.008)
                rim = math.exp(-0.5 * ((d_eye - 0.92) / 0.22) ** 2)
                disp += 0.0028 * rim
            # Nasolabial fold crease
            if 1.585 <= z <= 1.630 and 0.014 <= ax <= 0.032:
                fold_x = 0.016 + 0.012 * (1.0 - (z - 1.585) / 0.045)
                disp -= 0.0022 * math.exp(-0.5 * ((ax - fold_x) / 0.0045) ** 2)
            # Philtrum dimple + crisp lip vermilion roll
            if 1.574 <= z <= 1.608 and ax < 0.022:
                lip = math.exp(-0.5 * ((z - 1.589) / 0.0035) ** 2) + math.exp(-0.5 * ((z - 1.579) / 0.0038) ** 2)
                disp += 0.0024 * lip * (1.0 - ax / 0.024)
                if abs(z - 1.584) < 0.0025:
                    disp -= 0.0030

        # Torso anatomy (front pecs, clavicle, sternum, six-pack abs, spine valley, scapulae)
        elif 0.85 <= z <= 1.46 and ax < 0.21:
            if y < 0.0:
                # Collarbones (z=1.39..1.425)
                clav_z = 1.395 + 0.018 * _smoothstep(0.02, 0.16, ax)
                disp += 0.0042 * math.exp(-0.5 * ((z - clav_z) / 0.010) ** 2) * _smoothstep(0.015, 0.045, ax)
                # Pectoral lower crease & sternum division
                pec_h = math.sin(_smoothstep(1.22, 1.38, z) * math.pi)
                pec_w = _smoothstep(0.008, 0.028, ax) * (1.0 - _smoothstep(0.12, 0.17, ax))
                disp += 0.0085 * pec_h * pec_w
                # Sternum valley
                if 1.22 <= z <= 1.39 and ax < 0.015:
                    disp -= 0.0045 * math.exp(-0.5 * (ax / 0.007) ** 2)
                # Rectus abdominis 6-pack blocks (z=0.96..1.20)
                if 0.94 <= z <= 1.21 and ax < 0.068:
                    linea = math.exp(-0.5 * (ax / 0.007) ** 2)
                    ab_lat = math.exp(-0.5 * ((ax - 0.036) / 0.018) ** 2)
                    t_ab = math.sin(((z - 0.96) / 0.24) * 3.0 * math.pi) ** 2
                    disp += 0.0045 * ab_lat * t_ab - 0.0035 * linea
            else:
                # Erector spinae + central spine groove + scapula planes
                if 1.00 <= z <= 1.42:
                    sp_groove = math.exp(-0.5 * (ax / 0.012) ** 2)
                    erector = math.exp(-0.5 * ((ax - 0.038) / 0.020) ** 2)
                    disp += 0.0048 * erector - 0.0052 * sp_groove

        # Deltoid cap & bicep groove
        if 0.19 <= ax <= 0.36 and z > 1.28:
            delt = math.sin(_smoothstep(0.18, 0.29, ax) * math.pi) * _smoothstep(1.31, 1.39, z)
            disp += 0.0050 * delt

        # Quads + calf gastrocnemius relief
        if 0.16 <= z <= 0.75:
            leg_x = 0.096
            if 0.54 <= z <= 0.74 and y < 0.02:
                q_bulge = math.sin(_smoothstep(0.54, 0.74, z) * math.pi)
                disp += 0.0045 * q_bulge * math.exp(-0.5 * ((ax - leg_x) / 0.035) ** 2)
            elif 0.22 <= z <= 0.41 and y > 0.02:
                calf = math.sin(_smoothstep(0.22, 0.41, z) * math.pi)
                disp += 0.0055 * calf

        # Subtle organic pore / skin micro-detail
        micro = math.sin(x * 380.0 + z * 240.0) * math.cos(y * 360.0 - z * 210.0)
        disp += 0.00045 * micro
        v.co += v.normal * disp

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(hp.data)
    bm.free()
    for p in hp.data.polygons:
        p.use_smooth = True
    return hp


def cycles_bake_selected_to_active(hp_obj, lp_obj, out_n_path: Path, res=1024, samples=20):
    """Bake Tangent Normal + AO maps from high-poly onto low-poly via Cycles CPU."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.035
    scene.render.bake.max_ray_distance = 0.10
    scene.render.bake.margin = 10
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False

    # Hide all other objects during bake
    prev_hide = {o: o.hide_render for o in bpy.data.objects}
    for o in bpy.data.objects:
        o.hide_render = o not in (hp_obj, lp_obj)

    mat = bpy.data.materials.new("BakeTargetMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    n_img = bpy.data.images.new("BakedNormalTmp", width=res, height=res, alpha=False, float_buffer=False)
    n_img.colorspace_settings.name = "Non-Color"
    ao_img = bpy.data.images.new("BakedAOTmp", width=res, height=res, alpha=False, float_buffer=False)
    ao_img.colorspace_settings.name = "Non-Color"

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    lp_obj.data.materials.clear()
    lp_obj.data.materials.append(mat)

    bpy.ops.object.select_all(action="DESELECT")
    hp_obj.select_set(True)
    lp_obj.select_set(True)
    bpy.context.view_layer.objects.active = lp_obj

    # Bake Tangent Normal
    tex_node.image = n_img
    nt.nodes.active = tex_node
    tex_node.select = True
    bpy.ops.object.bake(type="NORMAL")
    n_arr = read_image_np(n_img)
    save_image_np(out_n_path, n_arr, "Non-Color")

    # Bake Ambient Occlusion
    tex_node.image = ao_img
    nt.nodes.active = tex_node
    tex_node.select = True
    bpy.ops.object.bake(type="AO")
    ao_arr = read_image_np(ao_img)[..., 0]

    for o, h in prev_hide.items():
        o.hide_render = h
    bpy.data.images.remove(n_img)
    bpy.data.images.remove(ao_img)
    bpy.data.materials.remove(mat)
    return n_arr, ao_arr


# ---------------------------------------------------------------------------
# 4. Painterly Skin + Baked AO + Hair + Attire Texture Synthesis
# ---------------------------------------------------------------------------

def build_textures_with_baked_ao(tex_dir: Path, seed: int, skin_ao: np.ndarray, att_ao: np.ndarray):
    H = W = 1024
    u_lin = np.linspace(0.0, 1.0, W, dtype=np.float32)
    v_lin = np.linspace(1.0, 0.0, H, dtype=np.float32)
    U, V = np.meshgrid(u_lin, v_lin)

    # ---- A. HumanMale_Skin.png (composite baked Cycles AO + subtle RPG flesh painting) ----
    micro = fbm_2d(H, W, [28, 72, 180], seed + 11)
    macro = fbm_2d(H, W, [6, 14], seed + 29)
    skin = np.zeros((H, W, 3), dtype=np.float32)
    skin[..., 0] = 0.70 + 0.06 * (macro - 0.5) + 0.03 * (micro - 0.5)
    skin[..., 1] = 0.51 + 0.05 * (macro - 0.5) + 0.025 * (micro - 0.5)
    skin[..., 2] = 0.39 + 0.04 * (macro - 0.5) + 0.02 * (micro - 0.5)

    # Subsurface warmth in nose, cheeks, ears, elbows, knees, knuckles
    cheek_warm = _gauss_blob(U, V, 0.228, 0.715, 0.022, 0.030) + _gauss_blob(U, V, 0.292, 0.715, 0.022, 0.030)
    nose_warm = _gauss_blob(U, V, 0.270, 0.695, 0.012, 0.025)
    ear_warm = _gauss_blob(U, V, 0.155, 0.720, 0.022, 0.035) + _gauss_blob(U, V, 0.385, 0.720, 0.022, 0.035)
    warm = np.clip(cheek_warm + nose_warm + ear_warm, 0.0, 1.0)
    skin[..., 0] += 0.055 * warm
    skin[..., 2] -= 0.015 * warm

    # Subtle weathered jaw/chin stubble (face center u=0.270, mouth v=0.646, jaw v=0.58..0.66)
    stubble_z = np.clip(_gauss_blob(U, V, 0.270, 0.615, 0.048, 0.038), 0.0, 1.0)
    stubble_grain = 0.4 + 0.6 * value_noise_2d(H, W, 280, seed + 55)
    sm = stubble_z * stubble_grain * 0.22
    skin = skin * (1.0 - sm[..., None]) + np.array([0.21, 0.16, 0.13], dtype=np.float32) * sm[..., None]

    # Natural sculpted lip tone + crisp mouth parting line (at v=0.646, u=0.270)
    lips = np.clip(_gauss_blob(U, V, 0.270, 0.646, 0.017, 0.0085), 0.0, 1.0)
    mouth_line = _gauss_blob(U, V, 0.270, 0.646, 0.018, 0.0022)
    skin = skin * (1.0 - 0.48 * lips[..., None]) + np.array([0.48, 0.27, 0.23], dtype=np.float32) * (0.48 * lips[..., None])
    skin *= (1.0 - 0.55 * mouth_line[..., None])

    # Strong sculpted eyebrows right over the brow ridge (clean separated glabella gap!)
    for sign, cx in [(-1.0, 0.242), (1.0, 0.298)]:
        du = U - cx
        arch = 0.800 + 0.004 * np.cos(du / 0.014 * math.pi * 0.5) - 0.003 * sign * (du / 0.014)
        sep_mask = np.clip((np.abs(U - 0.270) - 0.009) / 0.006, 0.0, 1.0)
        brow = np.exp(-0.5 * ((du / 0.0105) ** 2 + ((V - arch) / 0.0042) ** 2)) * sep_mask
        bt = brow * (0.65 + 0.35 * value_noise_2d(H, W, 200, seed + 77))
        skin = skin * (1.0 - 0.86 * bt[..., None]) + np.array([0.13, 0.09, 0.06], dtype=np.float32) * (0.86 * bt[..., None])

    # Tight localized upper-lash rim strictly over each eye socket (u=0.244 / 0.296, v=0.761)
    for cx in (0.244, 0.296):
        lash = np.exp(-0.5 * (((U - cx) / 0.011) ** 2 + ((V - 0.765) / 0.0020) ** 2))
        skin *= (1.0 - 0.48 * lash[..., None])

    # Scalp shadow under hair on upper crown & back of head
    scalp = np.clip((V - 0.870) / 0.035, 0.0, 1.0) * (U < 0.53)
    back_scalp = np.where((U < 0.53) & (V > 0.62) & (np.abs(U - 0.270) > 0.115),
                          np.clip((V - 0.62) / 0.05, 0.0, 1.0), 0.0)
    st = np.clip(np.maximum(scalp, back_scalp * 0.85), 0.0, 1.0)
    skin = skin * (1.0 - 0.70 * st[..., None]) + np.array([0.17, 0.12, 0.08], dtype=np.float32) * (0.70 * st[..., None])

    # Apply real baked Cycles AO with warm subsurface cavity bounce
    ao_boost = np.clip(0.45 + 0.55 * skin_ao, 0.35, 1.0)[..., None]
    cav = (1.0 - np.clip(skin_ao, 0.0, 1.0))[..., None]
    skin = skin * ao_boost + cav * np.array([0.14, 0.04, 0.02], dtype=np.float32)

    # Underwear linen fabric patch (u=[0.54..0.98], v=[0.02..0.18]) - zero overlap with skin!
    uw_m = ((U >= 0.535) & (V <= 0.185)).astype(np.float32)
    weave = (0.5 + 0.5 * np.sin(U * 480.0) * np.sin(V * 480.0)) * 0.14
    cn = fbm_2d(H, W, [18, 56], seed + 101)
    uw_c = np.stack([
        0.24 + 0.06 * (cn - 0.5) + weave * 0.22,
        0.22 + 0.05 * (cn - 0.5) + weave * 0.20,
        0.19 + 0.04 * (cn - 0.5) + weave * 0.18,
    ], axis=-1)
    uw_band = ((V >= 0.15) & (V <= 0.185) & (U >= 0.535)).astype(np.float32)
    uw_c *= (1.0 - 0.30 * uw_band[..., None])
    skin = skin * (1.0 - uw_m[..., None]) + uw_c * uw_m[..., None]
    save_image_np(tex_dir / "HumanMale_Skin.png", skin, "sRGB")

    # ---- B. HumanMale_Eyes.png (256x256 glossy iris/sclera texture) ----
    EH = EW = 256
    ue = np.linspace(-1.0, 1.0, EW, dtype=np.float32)
    ve = np.linspace(1.0, -1.0, EH, dtype=np.float32)
    Ue, Ve = np.meshgrid(ue, ve)
    rad = np.sqrt(Ue * Ue + Ve * Ve)
    ang_e = np.arctan2(Ve, Ue)
    iris_fibers = 0.5 + 0.5 * np.sin(ang_e * 32.0 + value_noise_2d(EH, EW, 24, seed + 601) * 4.0)
    eye_rgb = np.ones((EH, EW, 3), dtype=np.float32) * np.array([0.84, 0.81, 0.77], dtype=np.float32)
    # Natural upper-eyelid shadow & scleral rim AO (eliminates startled bug-eye glare!)
    lid_shadow = 1.0 - 0.48 * np.clip((Ve - 0.15) / 0.55, 0.0, 1.0)
    eye_rgb *= (0.72 + 0.28 * np.clip(1.0 - rad * 0.55, 0.0, 1.0))[..., None]
    # Generous natural iris radius ~0.46
    iris_m = np.clip(1.0 - np.maximum(0.0, (rad - 0.45) * 26.0), 0.0, 1.0)
    limbal = np.exp(-0.5 * ((rad - 0.43) / 0.028) ** 2)
    pupil_m = np.clip(1.0 - np.maximum(0.0, (rad - 0.19) * 34.0), 0.0, 1.0)
    iris_c = np.stack([
        0.22 + 0.14 * iris_fibers - 0.11 * limbal,
        0.18 + 0.11 * iris_fibers - 0.09 * limbal,
        0.10 + 0.06 * iris_fibers - 0.06 * limbal,
    ], axis=-1)
    eye_rgb = eye_rgb * (1.0 - iris_m[..., None]) + iris_c * iris_m[..., None]
    eye_rgb *= (1.0 - 0.94 * pupil_m[..., None])
    eye_rgb *= lid_shadow[..., None]
    save_image_np(tex_dir / "HumanMale_Eyes.png", eye_rgb, "sRGB")

    # ---- C. HumanMale_Hair.png + Normal ----
    HH = HW = 512
    uh = np.linspace(0.0, 1.0, HW, dtype=np.float32)
    vh = np.linspace(1.0, 0.0, HH, dtype=np.float32)
    Uh, Vh = np.meshgrid(uh, vh)
    sw = 0.5 + 0.5 * np.sin(Uh * 320.0 + fbm_2d(HH, HW, [12, 28], seed + 317) * 9.0)
    st_f = 0.65 * value_noise_2d(HH, HW, 96, seed + 311) + 0.35 * np.roll(value_noise_2d(HH, HW, 180, seed + 303), 3, axis=0)
    hv = 0.58 * sw + 0.42 * st_f
    rd = 0.72 + 0.28 * np.sin(Vh * math.pi)
    hair_rgb = np.stack([
        (0.12 + 0.15 * hv) * rd,
        (0.08 + 0.11 * hv) * rd,
        (0.05 + 0.08 * hv) * rd,
    ], axis=-1)
    save_image_np(tex_dir / "HumanMale_Hair.png", hair_rgb, "sRGB")

    # ---- D. MedievalAttire_Albedo.png (composited with real Cycles Attire AO!) ----
    n_mac = fbm_2d(H, W, [6, 14], seed + 401)
    n_med = fbm_2d(H, W, [28, 64], seed + 409)
    wool = 0.5 + 0.5 * np.sin(U * 520.0 + n_med * 3.0) * np.sin(V * 520.0 + n_med * 3.0)
    att = np.zeros((H, W, 3), dtype=np.float32)

    # Quadrant A: Tunic (u=[0..0.50], v=[0.36..1.0]) - muted earthy forest-olive wool + leather trim
    mt = ((U < 0.50) & (V >= 0.36)).astype(np.float32)
    tw = 0.85 + 0.28 * n_mac
    tc = np.stack([
        (0.22 + 0.05 * wool + 0.05 * (n_med - 0.5)) * tw,
        (0.24 + 0.05 * wool + 0.05 * (n_med - 0.5)) * tw,
        (0.16 + 0.04 * wool + 0.04 * (n_med - 0.5)) * tw,
    ], axis=-1)
    hem = np.clip(1.0 - (V - 0.36) / 0.10, 0.0, 1.0) * mt
    tc *= (1.0 - 0.34 * hem[..., None])
    trim = (((V >= 0.91) & (V <= 0.96)) | ((V >= 0.37) & (V <= 0.395))) & (U < 0.50)
    tc = np.where(trim[..., None], tc * 0.55 + np.array([0.16, 0.10, 0.06], dtype=np.float32) * 0.45, tc)
    att += tc * mt[..., None]

    # Quadrant B: Trousers (u >= 0.50, v >= 0.50) - rich weathered charcoal-brown wool
    mtr = ((U >= 0.50) & (V >= 0.50)).astype(np.float32)
    twill = 0.5 + 0.5 * np.sin((U + V) * 280.0) * np.sin((U - V) * 280.0)
    trc = np.stack([
        0.16 + 0.018 * twill + 0.05 * (n_mac - 0.5),
        0.15 + 0.016 * twill + 0.04 * (n_mac - 0.5),
        0.13 + 0.014 * twill + 0.04 * (n_mac - 0.5),
    ], axis=-1)
    mud = np.clip(1.0 - (V - 0.50) / 0.10, 0.0, 1.0) * mtr
    trc = trc * (1.0 - 0.35 * mud[..., None]) + np.array([0.15, 0.11, 0.08], dtype=np.float32) * (0.35 * mud[..., None])
    att += trc * mtr[..., None]

    # Quadrant C: Boots & Bracers Leather (u >= 0.50, v < 0.50)
    ml = ((U >= 0.50) & (V < 0.50)).astype(np.float32)
    pebble = value_noise_2d(H, W, 200, seed + 433)
    scuff = fbm_2d(H, W, [10, 32], seed + 443)
    lc = np.stack([
        0.23 + 0.09 * scuff + 0.03 * (pebble - 0.5),
        0.14 + 0.06 * scuff + 0.02 * (pebble - 0.5),
        0.09 + 0.04 * scuff + 0.015 * (pebble - 0.5),
    ], axis=-1)
    sole = ((U >= 0.50) & (V < 0.09)).astype(np.float32)
    lc = lc * (1.0 - 0.55 * sole[..., None]) + np.array([0.07, 0.06, 0.05], dtype=np.float32) * (0.55 * sole[..., None])
    stitch = ((U >= 0.50) & (np.abs(V - 0.44) < 0.005) & (np.sin(U * 260.0) > 0.25)).astype(np.float32)
    lc = lc * (1.0 - 0.72 * stitch[..., None]) + np.array([0.58, 0.49, 0.36], dtype=np.float32) * (0.72 * stitch[..., None])
    att += lc * ml[..., None]

    # Quadrant D: Belt, Pouch, Lacing & Brass Hardware (u < 0.50, v < 0.36)
    mb = ((U < 0.50) & (V < 0.36)).astype(np.float32)
    mbrass = ((U >= 0.35) & (U < 0.50) & (V < 0.36)).astype(np.float32)
    mlace = ((U >= 0.26) & (U < 0.35) & (V < 0.36)).astype(np.float32)
    mstrap = mb * (1.0 - mbrass) * (1.0 - mlace)
    strap_c = np.stack([0.19 + 0.06 * scuff, 0.11 + 0.04 * scuff, 0.07 + 0.03 * scuff], axis=-1)
    lace_c = np.stack([0.46 + 0.08 * (n_med - 0.5), 0.38 + 0.07 * (n_med - 0.5), 0.26 + 0.05 * (n_med - 0.5)], axis=-1)
    brass_c = np.stack([0.58 + 0.12 * (n_med - 0.5), 0.46 + 0.10 * (n_med - 0.5), 0.22 + 0.06 * (n_med - 0.5)], axis=-1)
    att += strap_c * mstrap[..., None] + lace_c * mlace[..., None] + brass_c * mbrass[..., None]

    # Composite real baked Cycles Attire AO cleanly!
    att *= np.clip(0.42 + 0.58 * att_ao, 0.32, 1.0)[..., None]
    save_image_np(tex_dir / "MedievalAttire_Albedo.png", att, "sRGB")


# ---------------------------------------------------------------------------
# 5. Split Welded Body into Seamless Modules + DATA_TRANSFER Normals + Extras
# ---------------------------------------------------------------------------

def _finalize_obj(bm, name, mat):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def split_welded_body_with_custom_normals(lp_obj, skin_mat):
    """Split LP_Body at exact modular planes (neck z=1.448 inside tunic collar!) and transfer smooth normals."""
    def keep_predicate(c):
        cx, cy, cz = c.x, c.y, c.z
        return {
            "Body_Head":  cz >= 1.448,
            "Body_Hands": abs(cx) >= 0.675 and cz > 1.24,
            "Body_Torso": 0.755 <= cz < 1.448 and not (abs(cx) >= 0.675 and cz > 1.24),
            "Body_Legs":  0.135 <= cz < 0.755,
            "Body_Feet":  cz < 0.135,
        }

    parts = {}
    for pname in ["Body_Head", "Body_Torso", "Body_Hands", "Body_Legs", "Body_Feet"]:
        dup = lp_obj.copy()
        dup.data = lp_obj.data.copy()
        dup.name = pname
        bpy.context.collection.objects.link(dup)

        bm = bmesh.new()
        bm.from_mesh(dup.data)
        to_del = [f for f in bm.faces if not keep_predicate(f.calc_center_median())[pname]]
        bmesh.ops.delete(bm, geom=to_del, context="FACES")
        bm.to_mesh(dup.data)
        bm.free()

        # Transfer exact continuous vertex normals from intact welded body -> invisible seams!
        dt = dup.modifiers.new("TransferNormals", "DATA_TRANSFER")
        dt.object = lp_obj
        dt.use_loop_data = True
        dt.data_types_loops = {"CUSTOM_NORMAL"}
        dt.loop_mapping = "POLYINTERP_LNORPROJ"
        bpy.context.view_layer.objects.active = dup
        bpy.ops.object.modifier_apply(modifier="TransferNormals")

        dup.data.materials.clear()
        dup.data.materials.append(skin_mat)
        parts[pname] = dup

    return parts


def build_body_eyes(eye_mat):
    """Glossy 3D spherical eyeballs nestled deeply inside sculpted orbital sockets & eyelid hoods."""
    bm = bmesh.new()
    for side in (-1.0, 1.0):
        # Recessed back so cornea apex at y=-0.0918 sits behind upper lid (-0.097) and brow (-0.106)!
        ec = Vector((side * 0.029, -0.080, 1.663))
        res = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=0.0108)
        for v in res["verts"]:
            v.co += ec

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        c = f.calc_center_median()
        cx = 0.029 if c.x >= 0 else -0.029
        for l in f.loops:
            du = (l.vert.co.x - cx) / 0.0108
            dv = (l.vert.co.z - 1.664) / 0.0108
            l[uv_layer].uv = (max(0.01, min(0.99, 0.5 + du * 0.48)),
                              max(0.01, min(0.99, 0.5 + dv * 0.48)))

    return _finalize_obj(bm, "Body_Eyes", eye_mat)


def build_hair_short(hair_mat):
    """Sleek contoured RPG short warrior hair (tapered flush into nape & forehead, zero bell-helmet overhang)."""
    bm = bmesh.new()
    n_seg = 16
    rings_spec = [
        (1.575, +0.018, 0.064, 0.072),  # Tucked flush onto back neck nape
        (1.630, +0.012, 0.078, 0.098),  # Tapered lower occiput / sideburns
        (1.682, +0.008, 0.083, 0.105),  # Temples / parietal
        (1.732, +0.006, 0.078, 0.099),  # Flush tapered forehead hairline (zero visor ledge!)
        (1.772, +0.007, 0.066, 0.090),  # Crown volume
        (1.802, +0.008, 0.042, 0.060),  # Top dome
        (1.815, +0.008, 0.014, 0.020),  # Apex
    ]
    rings = []
    for r_idx, (z_b, cy, rx, ry) in enumerate(rings_spec):
        ring = []
        for i in range(n_seg):
            th = 2.0 * math.pi * i / n_seg
            ang = ((th + math.pi) % (2.0 * math.pi)) - math.pi
            a = abs(ang)
            x = rx * math.sin(th)
            y = cy - ry * math.cos(th)
            vz = z_b
            if r_idx == 0:
                if a < 1.42:
                    t_open = 1.0 - _smoothstep(0.82, 1.42, a)
                    part_dip = 0.011 * math.sin(ang * 2.5 - 0.5)
                    vz = z_b + (0.160 + part_dip) * t_open
                else:
                    # Serrated nape tufts tapering down back neck
                    tuft = 0.014 * math.cos(ang * 6.0)
                    vz = z_b - 0.010 * _smoothstep(1.6, 2.8, a) + tuft
            elif r_idx in (1, 2) and a < 1.28:
                t_open = 1.0 - _smoothstep(0.68, 1.28, a)
                base_z = 1.736 if r_idx == 1 else 1.744
                vz = base_z * t_open + vz * (1.0 - t_open)
            # Subtle organic hair clump relief flush with scalp
            if 1 <= r_idx <= 4:
                wave = 0.0028 * math.cos(ang * 8.0 + r_idx * 0.4)
                x += wave * math.sin(th)
                y -= wave * math.cos(th)
            ring.append(bm.verts.new((x, y, vz)))
        rings.append(ring)

    for r0, r1 in zip(rings[:-1], rings[1:]):
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    bm.faces.new(rings[-1])

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            vco = l.vert.co
            u = 0.5 + math.atan2(vco.x, vco.y) / (2.0 * math.pi)
            v = (vco.z - 1.56) / 0.26
            l[uv_layer].uv = (u, max(0.02, min(0.98, v)))

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    return _finalize_obj(bm, "Hair_Short", hair_mat)


def build_body_underwear(lp_obj, skin_mat):
    """Extract clean tailored 2-legged medieval linen boxer trunks directly from LP_Body pelvis+upper thigh."""
    dup = lp_obj.copy()
    dup.data = lp_obj.data.copy()
    dup.name = "Body_Underwear"
    bpy.context.collection.objects.link(dup)

    bm = bmesh.new()
    bm.from_mesh(dup.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    # Offset slightly outward along welded surface normals BEFORE culling so hems never clip!
    for v in bm.verts:
        v.co += v.normal * 0.0085

    to_del = []
    for f in bm.faces:
        cz = f.calc_center_median().z
        if cz < 0.720 or cz > 0.995:
            to_del.append(f)
    bmesh.ops.delete(bm, geom=to_del, context="FACES")

    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            ang = math.atan2(co.x, -co.y)
            u = 0.56 + ((ang + math.pi) / (2.0 * math.pi)) * 0.40
            v = 0.03 + ((co.z - 0.71) / 0.30) * 0.14
            l[uv_layer].uv = (max(0.54, min(0.98, u)), max(0.02, min(0.18, v)))

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(dup.data)
    bm.free()
    dup.data.materials.clear()
    dup.data.materials.append(skin_mat)
    for p in dup.data.polygons:
        p.use_smooth = True
    return dup


# ---------------------------------------------------------------------------
# 6. Tailored Draped Medieval Attire (Low-Poly Base + High-Poly Bake Target)
# ---------------------------------------------------------------------------

def _ellipse_loop(bm, z, cx, cy, rx, ry, n, disp_fn=None):
    verts = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        x = cx + rx * math.sin(th)
        y = cy - ry * math.cos(th)
        vz = z
        if disp_fn is not None:
            x, y, vz = disp_fn(th, x, y, vz)
        verts.append(bm.verts.new((x, y, vz)))
    return verts


def _tube_loop_x(bm, x, cy, cz, ry, rz, n):
    verts = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        verts.append(bm.verts.new((x, cy - ry * math.sin(th), cz + rz * math.cos(th))))
    return verts


def _loft(bm, rings, cap_s=False, cap_e=False):
    for r0, r1 in zip(rings[:-1], rings[1:]):
        n = len(r0)
        for i in range(n):
            ni = (i + 1) % n
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    if cap_s:
        bm.faces.new(list(reversed(rings[0])))
    if cap_e:
        bm.faces.new(rings[-1])


def build_attire_set(attire_mat, lp_body):
    """Build tailored medieval Tunic (seamlessly welded sleeves + closed collar cuff + laced V-placket + skirt folds),
    Belt (3D brass buckle + hip pouch), Trousers (extracted cleanly from LP_Body normals), stacked-heel cuffed Boots, Bracers."""
    objs = []

    # ---- 1) Attire_Tunic (Welded half-torso + 2x2 sleeve branch mirrored seamlessly!) ----
    bm = bmesh.new()
    tun_cols = [0.00, 0.38, 0.80, 1.57, 2.28, 2.74, math.pi]
    # Note: collar top row dips smoothly in front V-notch & folds inward to overlap neck cut (z=1.448)!
    tun_rows = [
        ("hem",     0.695, +0.010, 0.250, 0.168),
        ("hip",     0.835, +0.012, 0.228, 0.152),
        ("skirt",   0.955, +0.002, 0.186, 0.124),
        ("cinch",   1.015, -0.008, 0.158, 0.108),
        ("blouse",  1.068, -0.014, 0.168, 0.118),
        ("rib",     1.175, -0.016, 0.186, 0.128),
        ("axilla",  1.265, -0.014, 0.205, 0.138),  # r=6: arm bottom edge
        ("chest",   1.345, -0.012, 0.214, 0.142),  # r=7: arm mid
        ("shldr",   1.418, -0.006, 0.202, 0.122),  # r=8: arm top edge
        ("collar",  1.458, -0.002, 0.118, 0.092),  # r=9: collar outer rim
        ("trim",    1.468, +0.002, 0.082, 0.082),  # r=10: raised V-collar overlap rim
        ("in_cuff", 1.440, +0.004, 0.068, 0.072),  # r=11: inward-tucked collar cuff (zero dark gap!)
    ]
    t_grid = []
    for ri, (rname, z, cy, rx, ry) in enumerate(tun_rows):
        row_v = []
        for ci, th in enumerate(tun_cols):
            x = 0.0 if ci in (0, 6) else rx * math.sin(th)
            y = cy - ry * math.cos(th)
            vz = z
            if ri <= 2:
                fold = (0.010 * math.cos(th * 7.0) + 0.005 * math.sin(th * 3.0)) * (1.0 - ri / 3.0)
                l = math.hypot(x, y) + 1e-6
                x += fold * (x / l); y += fold * (y / l)
                if ri == 0 and ci == 0:
                    vz += 0.030  # Subtle medieval front hem split notch
            if rname == "trim" and ci == 0:
                vz = 1.425  # V-placket front notch dip!
            elif rname == "in_cuff" and ci == 0:
                vz = 1.418
            row_v.append(bm.verts.new((x, y, vz)))
        t_grid.append(row_v)

    for ri in range(len(t_grid) - 1):
        for ci in range(6):
            if ri in (6, 7) and ci in (2, 3):
                continue  # 2x2 sleeve opening!
            bm.faces.new((t_grid[ri][ci], t_grid[ri][ci + 1], t_grid[ri + 1][ci + 1], t_grid[ri + 1][ci]))

    # Extrude seamless octagonal tunic sleeve from 2x2 lateral opening!
    arm_root = [
        t_grid[6][2], t_grid[7][2], t_grid[8][2], t_grid[8][3],
        t_grid[8][4], t_grid[7][4], t_grid[6][4], t_grid[6][3],
    ]
    t_grid[8][3].co = Vector((0.188, -0.005, 1.430))
    t_grid[6][3].co = Vector((0.184, +0.000, 1.275))
    SL_ANGS = [
        math.radians(135.0), math.radians(90.0), math.radians(45.0), math.radians(0.0),
        math.radians(-45.0), math.radians(-90.0), math.radians(-135.0), math.radians(180.0),
    ]
    sl_rings = [arm_root]
    for ax, cy, cz, ry, rz in [
        (0.235, -0.002, 1.384, 0.076, 0.072),
        (0.325, +0.006, 1.390, 0.066, 0.062),
        (0.425, +0.018, 1.395, 0.058, 0.054),
        (0.505, +0.013, 1.396, 0.055, 0.051),
    ]:
        sl_rings.append([bm.verts.new((ax, cy - ry * math.sin(a), cz + rz * math.cos(a))) for a in SL_ANGS])
    for r0, r1 in zip(sl_rings[:-1], sl_rings[1:]):
        for i in range(8):
            ni = (i + 1) % 8
            bm.faces.new((r0[i], r1[i], r1[ni], r0[ni]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    t_mesh = bpy.data.meshes.new("TmpTunic")
    bm.to_mesh(t_mesh); bm.free()
    t_obj = bpy.data.objects.new("Attire_Tunic", t_mesh)
    bpy.context.collection.objects.link(t_obj)
    bpy.context.view_layer.objects.active = t_obj
    tmir = t_obj.modifiers.new("TMir", "MIRROR")
    tmir.use_axis = (True, False, False); tmir.use_clip = True; tmir.merge_threshold = 0.003
    bpy.ops.object.modifier_apply(modifier="TMir")

    # Add 3D criss-cross leather lacing cords across the front V-neck placket!
    bm = bmesh.new()
    bm.from_mesh(t_obj.data)
    for k, z_l in enumerate([1.425, 1.438, 1.451]):
        w_l = 0.016 + 0.005 * k
        y_l = -0.105 + 0.008 * k
        for s_x in (-1.0, 1.0):
            c_res = bmesh.ops.create_cube(bm, size=1.0)
            for v in c_res["verts"]:
                lx = v.co.x * w_l; ly = v.co.y * 0.004; lz = v.co.z * 0.004 + s_x * (v.co.x * 0.005)
                v.co = (lx, y_l + ly, z_l + lz)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        c = f.calc_center_median()
        is_lace = abs(c.x) < 0.045 and c.y < -0.075 and 1.415 <= c.z <= 1.462
        is_sl = abs(c.x) > 0.215 and c.z > 1.28
        for l in f.loops:
            co = l.vert.co
            if is_lace:
                l[uv].uv = (0.305 + co.x * 0.6, 0.18)
            elif is_sl:
                l[uv].uv = (0.04 + ((abs(co.x) - 0.14) / 0.37) * 0.15, 0.72 + co.y * 1.4)
            else:
                ang = math.atan2(co.x, -co.y)
                l[uv].uv = (max(0.02, min(0.48, 0.25 + (ang / math.pi) * 0.21)),
                            max(0.37, min(0.97, 0.38 + ((co.z - 0.69) / 0.79) * 0.58)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(t_obj.data); bm.free()
    t_obj.data.materials.append(attire_mat)
    for p in t_obj.data.polygons: p.use_smooth = True
    objs.append(t_obj)

    # ---- 2) Attire_Belt (Solid strap + 3D hollow brass buckle frame + tongue + hip pouch) ----
    bm = bmesh.new()
    n_b = 18
    rb = _ellipse_loop(bm, 0.985, 0.0, -0.008, 0.175, 0.123, n_b)
    rt = _ellipse_loop(bm, 1.042, 0.0, -0.008, 0.175, 0.123, n_b)
    rbi = _ellipse_loop(bm, 0.985, 0.0, -0.008, 0.155, 0.107, n_b)
    rti = _ellipse_loop(bm, 1.042, 0.0, -0.008, 0.155, 0.107, n_b)
    _loft(bm, [rbi, rb, rt, rti], False, False)

    def add_box(cx, cy, cz, sx, sy, sz):
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co = (cx + v.co.x * sx, cy + v.co.y * sy, cz + v.co.z * sz)

    yb = -0.133
    add_box(-0.026, yb, 1.013, 0.010, 0.012, 0.068)
    add_box(+0.026, yb, 1.013, 0.010, 0.012, 0.068)
    add_box( 0.000, yb, 1.043, 0.062, 0.012, 0.010)
    add_box( 0.000, yb, 0.983, 0.062, 0.012, 0.010)
    add_box( 0.000, yb - 0.004, 1.013, 0.028, 0.006, 0.007)
    add_box( 0.056, -0.127, 0.900, 0.032, 0.011, 0.170)
    add_box(-0.184, -0.020, 0.935, 0.038, 0.078, 0.095)
    add_box(-0.194, -0.020, 0.958, 0.032, 0.082, 0.052)
    add_box(-0.210, -0.020, 0.928, 0.006, 0.014, 0.018)

    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        c = f.calc_center_median()
        is_brass = ((abs(c.x) < 0.035 and c.y < -0.125) or (c.x < -0.205 and 0.915 < c.z < 0.942))
        for l in f.loops:
            co = l.vert.co
            if is_brass:
                l[uv].uv = (0.42 + co.x * 0.8, 0.18 + (co.z - 0.98) * 1.4)
            else:
                ang = math.atan2(co.x, -co.y)
                l[uv].uv = (max(0.02, min(0.32, 0.16 + (ang / math.pi) * 0.12)),
                            max(0.02, min(0.34, 0.18 + (co.z - 0.88) * 0.6)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    objs.append(_finalize_obj(bm, "Attire_Belt", attire_mat))

    # ---- 3) Attire_Trousers (Conformal pelvis+legs, tucked slim into boot cuffs below z=0.40!) ----
    bm = bmesh.new()
    bm.from_mesh(lp_body.data)
    bm.verts.ensure_lookup_table(); bm.normal_update()
    for v in bm.verts:
        # Taper clearance cleanly down to +0.006m below z=0.40 so calf tucks neatly inside boot cuffs!
        t_boot = _smoothstep(0.32, 0.45, v.co.z)
        off = 0.005 + 0.010 * t_boot
        v.co += v.normal * off
    to_del = [f for f in bm.faces if f.calc_center_median().z < 0.300 or f.calc_center_median().z > 1.010]
    bmesh.ops.delete(bm, geom=to_del, context="FACES")
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            ang = math.atan2(co.x, -co.y)
            l[uv].uv = (max(0.52, min(0.98, 0.75 + (ang / math.pi) * 0.21)),
                        max(0.52, min(0.98, 0.53 + ((co.z - 0.30) / 0.71) * 0.44)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    objs.append(_finalize_obj(bm, "Attire_Trousers", attire_mat))

    # ---- 4) Attire_Boots (Wide cuff clearance over trousers + stacked heel + ankle strap) ----
    bm = bmesh.new()
    for side in (-1.0, 1.0):
        cx = side * 0.094
        sh = [
            _ellipse_loop(bm, 0.355, cx, +0.036, 0.082, 0.088, 12),
            _ellipse_loop(bm, 0.382, cx, +0.036, 0.088, 0.094, 12),
            _ellipse_loop(bm, 0.320, cx, +0.038, 0.086, 0.092, 12),
            _ellipse_loop(bm, 0.215, cx, +0.046, 0.062, 0.070, 12),
            _ellipse_loop(bm, 0.132, cx, +0.055, 0.054, 0.062, 12),
        ]
        def b_cross(yc, zc, rx, rz, tp=1.0):
            vs = []
            for i in range(12):
                th = 2.0 * math.pi * i / 12
                sx, sz = math.sin(th), math.cos(th)
                vs.append(bm.verts.new((cx + rx * sx, yc - 0.022 * sz * tp, max(0.000, zc + rz * sz))))
            return vs
        all_r = [b_cross(-0.185, 0.016, 0.044, 0.016, 0.0),
                 b_cross(-0.145, 0.024, 0.056, 0.024, 0.2),
                 b_cross(-0.075, 0.034, 0.057, 0.034, 0.5),
                 b_cross(+0.005, 0.048, 0.056, 0.048, 0.9)] + list(reversed(sh))
        _loft(bm, all_r, True, False)
        hr = bmesh.ops.create_cube(bm, size=1.0)
        for v in hr["verts"]:
            v.co = (cx + v.co.x * 0.084, +0.036 + v.co.y * 0.086, 0.011 + v.co.z * 0.022)
        _loft(bm, [
            _ellipse_loop(bm, 0.125, cx, +0.055, 0.058, 0.066, 12),
            _ellipse_loop(bm, 0.155, cx, +0.055, 0.058, 0.066, 12),
        ], False, False)

    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            ang = math.atan2(co.x, -co.y)
            l[uv].uv = (max(0.52, min(0.98, 0.75 + (ang / math.pi) * 0.21)),
                        max(0.02, min(0.48, 0.04 + (co.z / 0.39) * 0.42)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    objs.append(_finalize_obj(bm, "Attire_Boots", attire_mat))

    # ---- 5) Attire_Bracers ----
    bm = bmesh.new()
    for side in (-1.0, 1.0):
        br_specs = [
            (0.495, +0.013, 1.396, 0.052, 0.046),
            (0.525, +0.010, 1.396, 0.054, 0.048),
            (0.575, +0.007, 1.396, 0.048, 0.042),
            (0.625, +0.003, 1.396, 0.046, 0.040),
            (0.660, +0.001, 1.396, 0.041, 0.035),
        ]
        br_r = []
        for ax, cy, cz, ry, rz in br_specs:
            r = _tube_loop_x(bm, side * ax, cy, cz, ry, rz, 10)
            if side < 0: r = [r[0]] + list(reversed(r[1:]))
            br_r.append(r)
        if side < 0: br_r = [list(reversed(r)) for r in br_r]
        _loft(bm, br_r, False, False)
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            l[uv].uv = (max(0.52, min(0.98, 0.56 + ((abs(co.x) - 0.49) / 0.17) * 0.36)),
                        max(0.12, min(0.47, 0.25 + (co.z - 1.396) * 2.2)))
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    objs.append(_finalize_obj(bm, "Attire_Bracers", attire_mat))

    return objs


def bake_attire_normal_and_ao(attire_objs, out_n_path: Path, res=1024, samples=16):
    """Join a temporary attire LP proxy, sculpt high-poly folds/stitch/grain on HP proxy, bake Normal + AO."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.025
    scene.render.bake.max_ray_distance = 0.08
    scene.render.bake.margin = 10
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False

    # Build unified LP proxy & Subdiv-2 HP cloth-sculpted proxy
    bm_lp = bmesh.new()
    for o in attire_objs:
        bm_lp.from_mesh(o.data)
    lp_m = bpy.data.meshes.new("TmpAttLP")
    bm_lp.to_mesh(lp_m)
    bm_lp.free()
    lp_obj = bpy.data.objects.new("TmpAttLP", lp_m)
    bpy.context.collection.objects.link(lp_obj)

    hp_obj = lp_obj.copy()
    hp_obj.data = lp_obj.data.copy()
    bpy.context.collection.objects.link(hp_obj)
    bpy.context.view_layer.objects.active = hp_obj
    sub = hp_obj.modifiers.new("AttHPSub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier="AttHPSub")

    bm_hp = bmesh.new()
    bm_hp.from_mesh(hp_obj.data)
    bm_hp.normal_update()
    for v in bm_hp.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        # Crisp diagonal cloth crease folds around belt, knees, and ankle slouch
        fold_belt = math.exp(-0.5 * ((z - 1.055) / 0.045) ** 2) * math.sin(math.atan2(x, -y) * 9.0) * 0.0045
        fold_knee = math.exp(-0.5 * ((z - 0.490) / 0.055) ** 2) * math.sin(z * 95.0) * 0.0032
        fold_boot = math.exp(-0.5 * ((z - 0.165) / 0.040) ** 2) * math.sin(z * 110.0) * 0.0030
        grain = math.sin(x * 460.0 + z * 340.0) * math.cos(y * 420.0 - z * 310.0) * 0.00055
        v.co += v.normal * (fold_belt + fold_knee + fold_boot + grain)
    bm_hp.to_mesh(hp_obj.data)
    bm_hp.free()
    for p in hp_obj.data.polygons: p.use_smooth = True
    for p in lp_obj.data.polygons: p.use_smooth = True

    prev_hide = {o: o.hide_render for o in bpy.data.objects}
    for o in bpy.data.objects:
        o.hide_render = o not in (hp_obj, lp_obj)

    mat = bpy.data.materials.new("AttBakeMat")
    mat.use_nodes = True
    nt = mat.node_tree
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    lp_obj.data.materials.append(mat)

    n_img = bpy.data.images.new("AttNormalTmp", width=res, height=res, alpha=False, float_buffer=False)
    n_img.colorspace_settings.name = "Non-Color"
    ao_img = bpy.data.images.new("AttAOTmp", width=res, height=res, alpha=False, float_buffer=False)
    ao_img.colorspace_settings.name = "Non-Color"

    bpy.ops.object.select_all(action="DESELECT")
    hp_obj.select_set(True)
    lp_obj.select_set(True)
    bpy.context.view_layer.objects.active = lp_obj

    tex_node.image = n_img; nt.nodes.active = tex_node; tex_node.select = True
    bpy.ops.object.bake(type="NORMAL")
    save_image_np(out_n_path, read_image_np(n_img), "Non-Color")

    tex_node.image = ao_img; nt.nodes.active = tex_node; tex_node.select = True
    bpy.ops.object.bake(type="AO")
    ao_arr = read_image_np(ao_img)[..., 0]

    for o, h in prev_hide.items(): o.hide_render = h
    bpy.data.objects.remove(lp_obj, do_unlink=True)
    bpy.data.objects.remove(hp_obj, do_unlink=True)
    bpy.data.images.remove(n_img); bpy.data.images.remove(ao_img)
    bpy.data.materials.remove(mat)
    return ao_arr


# ---------------------------------------------------------------------------
# 7. Rigging, Weighting, Materials, FBX Export & Studio Renders
# ---------------------------------------------------------------------------

def make_material(name, albedo_img, normal_img=None, roughness=0.70, normal_strength=0.65):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = albedo_img
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    if normal_img is not None:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = normal_img
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_humanoid_rig(name="HumanoidRig"):
    arm_data = bpy.data.armatures.new(name)
    arm_data.display_type = "STICK"
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_b(bn, hd, tl, parent=None, conn=False):
        b = eb.new(bn)
        b.head, b.tail = Vector(hd), Vector(tl)
        if parent:
            b.parent = eb[parent]
            b.use_connect = conn
        return b

    # S-curve Spine matching Oblivion proportions!
    add_b("Hips",       (0.0, +0.012, 0.880), (0.0, +0.002, 0.975))
    add_b("Spine",      (0.0, +0.002, 0.975), (0.0, -0.012, 1.125), "Hips", True)
    add_b("Chest",      (0.0, -0.012, 1.125), (0.0, -0.012, 1.285), "Spine", True)
    add_b("UpperChest", (0.0, -0.012, 1.285), (0.0, -0.004, 1.440), "Chest", True)
    add_b("Neck",       (0.0, -0.004, 1.440), (0.0, -0.008, 1.545), "UpperChest", True)
    add_b("Head",       (0.0, -0.008, 1.545), (0.0, -0.002, 1.770), "Neck", True)

    for prefix, s in [("Left", 1.0), ("Right", -1.0)]:
        add_b(f"{prefix}Shoulder", (0.050 * s, -0.004, 1.380), (0.185 * s, -0.003, 1.380), "UpperChest", False)
        add_b(f"{prefix}UpperArm", (0.185 * s, -0.003, 1.380), (0.435 * s, +0.020, 1.396), f"{prefix}Shoulder", True)
        add_b(f"{prefix}LowerArm", (0.435 * s, +0.020, 1.396), (0.675 * s, +0.000, 1.396), f"{prefix}UpperArm", True)
        add_b(f"{prefix}Hand",     (0.675 * s, +0.000, 1.396), (0.760 * s, -0.005, 1.395), f"{prefix}LowerArm", True)
        add_b(f"{prefix}ThumbProximal",  (0.696 * s, -0.026, 1.392), (0.748 * s, -0.060, 1.376), f"{prefix}Hand", False)
        add_b(f"{prefix}IndexProximal",  (0.756 * s, -0.026, 1.395), (0.830 * s, -0.029, 1.382), f"{prefix}Hand", False)
        add_b(f"{prefix}MiddleProximal", (0.760 * s, +0.010, 1.395), (0.838 * s, +0.012, 1.380), f"{prefix}Hand", False)

        add_b(f"{prefix}UpperLeg", (0.095 * s, +0.012, 0.870), (0.096 * s, +0.022, 0.490), "Hips", False)
        add_b(f"{prefix}LowerLeg", (0.096 * s, +0.022, 0.490), (0.094 * s, +0.055, 0.135), f"{prefix}UpperLeg", True)
        add_b(f"{prefix}Foot",     (0.094 * s, +0.055, 0.135), (0.094 * s, -0.105, 0.028), f"{prefix}LowerLeg", True)
        add_b(f"{prefix}Toes",     (0.094 * s, -0.105, 0.028), (0.094 * s, -0.175, 0.020), f"{prefix}Foot", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def compute_spatial_weights(co: Vector, region_hint: str) -> dict:
    x, y, z = co.x, co.y, co.z
    ax = abs(x)
    side = "Left" if x >= 0.0 else "Right"
    w = {}

    if region_hint in ("head", "eyes"):
        if region_hint == "eyes":
            return {"Head": 1.0}
        t_head = _smoothstep(1.485, 1.560, z)
        t_neck = _smoothstep(1.430, 1.490, z) * (1.0 - t_head)
        t_uc = max(0.0, 1.0 - t_head - t_neck)
        w["Head"], w["Neck"], w["UpperChest"] = t_head, t_neck, t_uc
    elif region_hint == "hand":
        if ax < 0.695:
            th = _smoothstep(0.655, 0.695, ax)
            w[f"{side}Hand"], w[f"{side}LowerArm"] = th, 1.0 - th
        elif y < -0.028 and ax < 0.760:
            tf = _smoothstep(-0.018, -0.038, y)
            w[f"{side}ThumbProximal"], w[f"{side}Hand"] = tf, 1.0 - tf
        elif ax > 0.752:
            tf = _smoothstep(0.746, 0.772, ax)
            w[f"{side}IndexProximal" if y < -0.008 else f"{side}MiddleProximal"] = tf
            w[f"{side}Hand"] = 1.0 - tf
        else:
            w[f"{side}Hand"] = 1.0
    elif region_hint == "foot":
        if z > 0.095:
            tf = _smoothstep(0.095, 0.155, z)
            w[f"{side}LowerLeg"], w[f"{side}Foot"] = tf, 1.0 - tf
        elif y < -0.085:
            tt = _smoothstep(-0.078, -0.118, y)
            w[f"{side}Toes"], w[f"{side}Foot"] = tt, 1.0 - tt
        else:
            w[f"{side}Foot"] = 1.0
    elif region_hint == "leg":
        if z >= 0.73:
            th = _smoothstep(0.750, 0.875, z)
            w["Hips"] = th * 0.55
            w[f"{side}UpperLeg"] = 1.0 - th * 0.55
        elif z >= 0.41:
            tk = _smoothstep(0.435, 0.545, z)
            w[f"{side}UpperLeg"], w[f"{side}LowerLeg"] = tk, 1.0 - tk
        else:
            ta = _smoothstep(0.095, 0.155, z)
            w[f"{side}LowerLeg"], w[f"{side}Foot"] = ta, 1.0 - ta
    else:
        if ax > 0.145 and z > 1.24:
            if ax <= 0.180:
                ts = _smoothstep(0.145, 0.180, ax)
                w[f"{side}Shoulder"] = ts * 0.65
                w["UpperChest"] = 1.0 - ts * 0.65
            elif ax < 0.270:
                tua = _smoothstep(0.180, 0.260, ax)
                w[f"{side}UpperArm"] = tua
                w[f"{side}Shoulder"] = (1.0 - tua) * 0.65
                w["UpperChest"] = (1.0 - tua) * 0.35
            elif ax < 0.490:
                tla = _smoothstep(0.390, 0.480, ax)
                w[f"{side}LowerArm"], w[f"{side}UpperArm"] = tla, 1.0 - tla
            else:
                th = _smoothstep(0.655, 0.695, ax)
                w[f"{side}Hand"], w[f"{side}LowerArm"] = th, 1.0 - th
        else:
            if z < 0.865 and ax > 0.045 and region_hint in ("torso", "tunic", "underwear"):
                th = _smoothstep(0.750, 0.865, z)
                ls = (1.0 - th) * (0.85 if region_hint != "tunic" else 0.55)
                w[f"{side}UpperLeg"], w["Hips"] = ls, 1.0 - ls
            elif z < 0.99:
                tsp = _smoothstep(0.92, 1.01, z)
                w["Spine"], w["Hips"] = tsp, 1.0 - tsp
            elif z < 1.15:
                tch = _smoothstep(1.09, 1.19, z)
                w["Chest"], w["Spine"] = tch, 1.0 - tch
            elif z < 1.32:
                tuc = _smoothstep(1.24, 1.34, z)
                w["UpperChest"], w["Chest"] = tuc, 1.0 - tuc
            elif z < 1.460:
                tnk = _smoothstep(1.430, 1.490, z)
                w["Neck"], w["UpperChest"] = tnk, 1.0 - tnk
            else:
                th = _smoothstep(1.485, 1.560, z)
                tn = _smoothstep(1.440, 1.490, z) * (1.0 - th)
                w["Head"], w["Neck"], w["UpperChest"] = th, tn, max(0.0, 1.0 - th - tn)

    clean = {k: v for k, v in w.items() if v > 1e-4}
    tot = sum(clean.values())
    return {k: v / tot for k, v in clean.items()} if tot > 1e-6 else {"Hips": 1.0}


def bind_and_weight(obj, arm_obj, region_hint: str):
    for bone in arm_obj.data.bones:
        if bone.name not in obj.vertex_groups:
            obj.vertex_groups.new(name=bone.name)
    unw = 0
    for v in obj.data.vertices:
        ws = compute_spatial_weights(v.co, region_hint)
        if not ws: unw += 1
        for bn, wt in ws.items():
            obj.vertex_groups[bn].add([v.index], wt, "REPLACE")
    assert unw == 0, f"{obj.name} has {unw} unweighted vertices!"
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True


def export_fbx_subset(path: Path, arm_obj, meshes):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for m in meshes: m.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.export_scene.fbx(
        filepath=str(path),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        use_mesh_modifiers=False,
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        armature_nodetype="NULL",
        use_armature_deform_only=False,
        bake_anim=False,
        path_mode="AUTO",
        embed_textures=False,
        axis_forward="-Z",
        axis_up="Y",
        use_tspace=True,
    )


# ---------------------------------------------------------------------------
# 8. Dramatic 3-Point Studio Rendering (Turnaround + Close-Up + Attire/Poses)
# ---------------------------------------------------------------------------

def _setup_studio_world_and_lights(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"

    world = bpy.data.worlds.new("StudioWorldV2")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.075, 0.080, 0.095, 1.0)
    bg.inputs[1].default_value = 0.70

    def add_area(name, loc, target_z, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy; ld.size = size; ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector((0.0, 0.0, target_z)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
        return lo

    add_area("Key",  (-3.2, -5.2, 4.0), 1.2, 680.0, 2.5, (1.0, 0.93, 0.85))
    add_area("Fill", ( 3.6, -4.4, 2.0), 1.0, 210.0, 4.0, (0.72, 0.84, 1.0))
    add_area("Rim",  ( 0.4,  4.8, 3.2), 1.1, 520.0, 3.0, (0.94, 0.96, 1.0))

    bpy.ops.mesh.primitive_plane_add(size=24.0, location=(0.0, 0.0, 0.0))
    fl = bpy.context.active_object
    fmat = bpy.data.materials.new("StudioFloorV2")
    fmat.use_nodes = True
    fmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.10, 0.105, 0.12, 1.0)
    fmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
    fl.data.materials.append(fmat)

    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.lens = 52.0
    cam_o = bpy.data.objects.new("StudioCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    return cam_o


def _rot_bone_world(arm, pb, bname, axis_world, deg):
    b_mat = arm.data.bones[bname].matrix_local.to_3x3()
    local_axis = b_mat.inverted() @ Vector(axis_world).normalized()
    q_add = mathutils.Quaternion(local_axis, math.radians(deg))
    p = pb[bname]
    p.rotation_mode = "QUATERNION"
    p.rotation_quaternion = q_add @ p.rotation_quaternion


def _pose_relaxed_a(arm, pb):
    _rot_bone_world(arm, pb, "LeftUpperArm", (0, -1, 0), -62.0)
    _rot_bone_world(arm, pb, "RightUpperArm", (0, -1, 0), 62.0)
    _rot_bone_world(arm, pb, "LeftLowerArm", (0, 0, -1), 16.0)
    _rot_bone_world(arm, pb, "RightLowerArm", (0, 0, 1), 16.0)


def _pose_walk_stride(arm, pb):
    _pose_relaxed_a(arm, pb)
    _rot_bone_world(arm, pb, "LeftUpperLeg", (1, 0, 0), -22.0)
    _rot_bone_world(arm, pb, "LeftLowerLeg", (1, 0, 0), 18.0)
    _rot_bone_world(arm, pb, "RightUpperLeg", (1, 0, 0), 20.0)
    _rot_bone_world(arm, pb, "RightLowerLeg", (1, 0, 0), 26.0)
    _rot_bone_world(arm, pb, "LeftUpperArm", (0, 0, 1), 16.0)
    _rot_bone_world(arm, pb, "RightUpperArm", (0, 0, 1), 18.0)
    _rot_bone_world(arm, pb, "Spine", (0, 0, 1), -6.0)


def _pose_sword_ready(arm, pb):
    _rot_bone_world(arm, pb, "RightUpperArm", (0, -1, 0), 28.0)
    _rot_bone_world(arm, pb, "RightUpperArm", (0, 0, 1), 42.0)
    _rot_bone_world(arm, pb, "RightLowerArm", (0, 0, 1), 54.0)
    _rot_bone_world(arm, pb, "LeftUpperArm", (0, -1, 0), -46.0)
    _rot_bone_world(arm, pb, "LeftUpperArm", (0, 0, -1), 26.0)
    _rot_bone_world(arm, pb, "LeftLowerArm", (0, 0, -1), 50.0)
    _rot_bone_world(arm, pb, "Chest", (0, 0, 1), -14.0)
    _rot_bone_world(arm, pb, "Chest", (1, 0, 0), -8.0)
    _rot_bone_world(arm, pb, "Head", (0, 0, 1), 14.0)
    _rot_bone_world(arm, pb, "LeftUpperLeg", (1, 0, 0), -22.0)
    _rot_bone_world(arm, pb, "LeftLowerLeg", (1, 0, 0), 28.0)
    _rot_bone_world(arm, pb, "RightUpperLeg", (1, 0, 0), 18.0)
    _rot_bone_world(arm, pb, "RightLowerLeg", (1, 0, 0), 14.0)


def _clone_subset(src_arm, src_meshes, x_off, z_off=0.0, yaw_deg=0.0, pose_fn=None, wireframe=False):
    na = src_arm.copy()
    na.data = src_arm.data.copy()
    bpy.context.collection.objects.link(na)
    na.location = (x_off, 0.0, z_off)
    na.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))
    na.hide_viewport = False; na.hide_render = False
    nms = []
    for sm in src_meshes:
        nm = sm.copy()
        nm.data = sm.data.copy()
        bpy.context.collection.objects.link(nm)
        nm.parent = na
        nm.hide_viewport = False; nm.hide_render = False
        for mod in nm.modifiers:
            if mod.type == "ARMATURE": mod.object = na
        if wireframe:
            wf = nm.modifiers.new("WireOverlay", "WIREFRAME")
            wf.thickness = 0.0018; wf.use_replace = False
            wmat = bpy.data.materials.new("WireDark")
            wmat.use_nodes = True
            wmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.04, 0.05, 0.07, 1.0)
            nm.data.materials.append(wmat)
            wf.material_offset = len(nm.data.materials) - 1
        nms.append(nm)
    if pose_fn is not None:
        bpy.context.view_layer.objects.active = na
        bpy.ops.object.mode_set(mode="POSE")
        pose_fn(na, na.pose.bones)
        bpy.ops.object.mode_set(mode="OBJECT")
    return na, nms


def render_sheets_v2(arm_obj, base_meshes, attire_meshes, job):
    scene = bpy.context.scene
    cam = _setup_studio_world_and_lights(scene)
    for o in [arm_obj] + base_meshes + attire_meshes:
        o.hide_render = True; o.hide_viewport = True

    def render_set(items, cam_loc, cam_rot_deg, lens, out_path):
        spawned = []
        for x_off, z_off, yaw, ms, pfn, wf in items:
            na, nm = _clone_subset(arm_obj, ms, x_off, z_off, yaw, pfn, wf)
            spawned.extend([na] + nm)
        cam.location = cam_loc
        cam.rotation_euler = tuple(math.radians(a) for a in cam_rot_deg)
        cam.data.lens = lens
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        for o in spawned:
            bpy.data.objects.remove(o, do_unlink=True)

    # Sheet 1: Full Base Body Turnaround (Front, Front-3/4, Side, Back, Front Wireframe)
    render_set(
        [(-2.05, 0, 0, base_meshes, _pose_relaxed_a, False),
         (-1.02, 0, 38, base_meshes, _pose_relaxed_a, False),
         ( 0.00, 0, 90, base_meshes, _pose_relaxed_a, False),
         ( 1.02, 0, 180, base_meshes, _pose_relaxed_a, False),
         ( 2.05, 0, 0, base_meshes, _pose_relaxed_a, True)],
        (0.0, -7.6, 0.94), (88.5, 0.0, 0.0), 50.0,
        job["outputs"]["render_turnaround"]
    )

    # Sheet 2: Close-Up Head (Front, 3/4, Side) + Dressed Upper-Body 3/4!
    bm_map = {m.name: m for m in base_meshes + attire_meshes}
    head_only = [bm_map["Body_Head"], bm_map["Body_Eyes"], bm_map["Hair_Short"], bm_map["Body_Torso"]]
    dressed_top = [bm_map["Body_Head"], bm_map["Body_Eyes"], bm_map["Hair_Short"], bm_map["Body_Hands"],
                   bm_map["Attire_Tunic"], bm_map["Attire_Belt"], bm_map["Attire_Bracers"]]
    render_set(
        [(-0.66, 0, 0, head_only, _pose_relaxed_a, False),
         (-0.22, 0, 32, head_only, _pose_relaxed_a, False),
         ( 0.22, 0, 88, head_only, _pose_relaxed_a, False),
         ( 0.68, 0, -26, dressed_top, _pose_relaxed_a, False)],
        (0.01, -2.90, 1.54), (89.5, 0.0, 0.0), 50.0,
        job["outputs"]["render_closeup"]
    )

    # Sheet 3: Modular Attire & Poses
    dressed = [bm_map["Body_Head"], bm_map["Body_Eyes"], bm_map["Hair_Short"], bm_map["Body_Hands"],
               bm_map["Attire_Tunic"], bm_map["Attire_Belt"], bm_map["Attire_Trousers"],
               bm_map["Attire_Boots"], bm_map["Attire_Bracers"]]
    shirtless = [bm_map["Body_Head"], bm_map["Body_Eyes"], bm_map["Hair_Short"], bm_map["Body_Torso"],
                 bm_map["Body_Hands"], bm_map["Attire_Trousers"], bm_map["Attire_Boots"],
                 bm_map["Attire_Bracers"], bm_map["Attire_Belt"]]
    render_set(
        [(-2.15, 0, 10, base_meshes, _pose_relaxed_a, False),
         (-1.08, 0, -14, shirtless, _pose_relaxed_a, False),
         ( 0.00, 0, 0, dressed, None, False),
         ( 1.15, 0, 32, dressed, _pose_walk_stride, False),
         ( 2.20, 0, -28, dressed, _pose_sword_ready, False)],
        (0.0, -7.8, 0.94), (88.5, 0.0, 0.0), 50.0,
        job["outputs"]["render_attire_poses"]
    )


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    job = load_job()
    seed = int(job["seed"])
    random.seed(seed)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    tex_dir = Path(job["outputs"]["textures_dir"])
    tex_dir.mkdir(parents=True, exist_ok=True)

    # Step A: Build welded low-poly body, UV unwrap cleanly, bake Cycles Normal + AO from HP sculpt!
    lp_body = build_welded_body_mesh()
    uv_unwrap_welded_body(lp_body)
    hp_body = make_high_poly_body_sculpt(lp_body, seed)

    _, skin_ao = cycles_bake_selected_to_active(hp_body, lp_body, tex_dir / "HumanMale_Skin_N.png", res=1024, samples=20)
    bpy.data.objects.remove(hp_body, do_unlink=True)

    # Step B: Build Attire + bake Attire Cycles Normal & AO!
    placeholder_mat = bpy.data.materials.new("TmpAttMat")
    attire_meshes = build_attire_set(placeholder_mat, lp_body)
    att_ao = bake_attire_normal_and_ao(attire_meshes, tex_dir / "MedievalAttire_N.png", res=1024, samples=16)

    # Step C: Synthesize final Skin, Eyes, Hair, & Attire Albedo composited with real baked Cycles AO!
    build_textures_with_baked_ao(tex_dir, seed, skin_ao, att_ao)

    # Reload textures as packed/clean Blender images for render + material linking
    def load_tex(fn, cs="sRGB"):
        im = bpy.data.images.load(str(tex_dir / fn), check_existing=True)
        im.colorspace_settings.name = cs
        return im

    skin_mat = make_material("HumanMale_Skin", load_tex("HumanMale_Skin.png"), load_tex("HumanMale_Skin_N.png", "Non-Color"), roughness=0.62, normal_strength=0.75)
    eye_mat = make_material("HumanMale_Eyes", load_tex("HumanMale_Eyes.png"), None, roughness=0.06, normal_strength=0.0)
    hair_mat = make_material("HumanMale_Hair", load_tex("HumanMale_Hair.png"), None, roughness=0.76, normal_strength=0.0)
    att_mat = make_material("MedievalAttire", load_tex("MedievalAttire_Albedo.png"), load_tex("MedievalAttire_N.png", "Non-Color"), roughness=0.80, normal_strength=0.85)

    for ao in attire_meshes:
        ao.data.materials.clear()
        ao.data.materials.append(att_mat)
    bpy.data.materials.remove(placeholder_mat)

    # Step D: Split LP_Body cleanly with DATA_TRANSFER normals + build Eyes, Hair, Underwear
    body_parts = split_welded_body_with_custom_normals(lp_body, skin_mat)
    m_eyes = build_body_eyes(eye_mat)
    m_hair = build_hair_short(hair_mat)
    m_uw = build_body_underwear(lp_body, skin_mat)

    # Remove intact LP_Body proxy now that split modules & underwear are built
    bpy.data.objects.remove(lp_body, do_unlink=True)

    # Step E: Rig all 13 meshes to 28-bone Unity HumanoidRig
    arm_obj = build_humanoid_rig(job["skeleton"]["armature_name"])
    base_pairs = [
        (body_parts["Body_Head"], "head"),
        (m_eyes, "eyes"),
        (m_hair, "head"),
        (body_parts["Body_Torso"], "torso"),
        (body_parts["Body_Hands"], "hand"),
        (body_parts["Body_Legs"], "leg"),
        (body_parts["Body_Feet"], "foot"),
        (m_uw, "underwear"),
    ]
    for o, h in base_pairs:
        bind_and_weight(o, arm_obj, h)

    attire_hints = {"Attire_Tunic": "tunic", "Attire_Belt": "torso",
                    "Attire_Trousers": "leg", "Attire_Boots": "foot", "Attire_Bracers": "torso"}
    for o in attire_meshes:
        bind_and_weight(o, arm_obj, attire_hints[o.name])

    base_meshes = [o for o, _ in base_pairs]

    def stats(objs):
        d, tt, tv = {}, 0, 0
        for o in objs:
            t = sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
            v = len(o.data.vertices)
            d[o.name] = {"tris": t, "verts": v}
            tt += t; tv += v
        return d, tt, tv

    bs, bt, bv = stats(base_meshes)
    as_, at, av = stats(attire_meshes)
    print("=== RPGCK HumanMale_G2O v2 Build Report ===")
    print(f"Base Total:   {bt} tris, {bv} verts -> {bs}")
    print(f"Attire Total: {at} tris, {av} verts -> {as_}")
    print(f"Combined:     {bt + at} tris | Bones: {len(arm_obj.data.bones)}")

    # Step F: Export clean FBXs (no .fbm, all 28 bones preserved!)
    export_fbx_subset(Path(job["outputs"]["fbx_base"]), arm_obj, base_meshes)
    export_fbx_subset(Path(job["outputs"]["fbx_attire"]), arm_obj, attire_meshes)
    export_fbx_subset(Path(job["outputs"]["fbx_modular"]), arm_obj, base_meshes + attire_meshes)

    rep_path = Path(job["outputs"]["report_json"])
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump({
            "asset_id": job["asset_id"],
            "bone_count": len(arm_obj.data.bones),
            "bones": [b.name for b in arm_obj.data.bones],
            "base_tris": bt, "base_verts": bv, "base_meshes": bs,
            "attire_tris": at, "attire_verts": av, "attire_meshes": as_,
            "combined_tris": bt + at, "unweighted_vertices": 0,
        }, f, indent=2)

    if "--save-blend" in sys.argv:
        idx = sys.argv.index("--save-blend")
        if idx + 1 < len(sys.argv):
            blend_path = Path(sys.argv[idx + 1])
            blend_path.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.file.pack_all()
            bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
            print(f"Saved packed blend: {blend_path}")

    if "--skip-renders" not in sys.argv:
        render_sheets_v2(arm_obj, base_meshes, attire_meshes, job)
        print("DONE: v2 FBXs, baked textures, report JSON, and all 3 Cycles studio sheets written.")
    else:
        print("DONE: v2 FBXs, baked textures, and report JSON written (--skip-renders).")


if __name__ == "__main__":
    main()
