from pathlib import Path
import numpy as np
from PIL import Image

from fence_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

FENCE_SPECIES = [
    ("oak_fence",          "fence_gate",          (0.42, 0.31, 0.19), (0.64, 0.51, 0.32), (0.67, 0.54, 0.34),  0, 101),
    ("spruce_fence",       "spruce_fence_gate",   (0.24, 0.16, 0.10), (0.45, 0.33, 0.20), (0.46, 0.34, 0.21),  0, 131),
    ("birch_fence",        "birch_fence_gate",    (0.86, 0.85, 0.81), (0.76, 0.69, 0.49), (0.78, 0.71, 0.51),  0, 163),
    ("jungle_fence",       "jungle_fence_gate",   (0.35, 0.27, 0.14), (0.62, 0.45, 0.31), (0.64, 0.46, 0.32),  0, 193),
    ("acacia_fence",       "acacia_fence_gate",   (0.41, 0.39, 0.35), (0.67, 0.37, 0.21), (0.69, 0.38, 0.22),  0, 223),
    ("dark_oak_fence",     "dark_oak_fence_gate", (0.23, 0.17, 0.11), (0.28, 0.18, 0.10), (0.29, 0.19, 0.10),  0, 251),
    ("mangrove_fence",     "mangrove_fence_gate", (0.33, 0.25, 0.19), (0.47, 0.22, 0.19), (0.49, 0.23, 0.20),  0, 281),
    ("cherry_fence",       "cherry_fence_gate",   (0.23, 0.15, 0.18), (0.88, 0.69, 0.67), (0.90, 0.71, 0.69),  0, 311),
    ("pale_oak_fence",     "pale_oak_fence_gate", (0.36, 0.34, 0.33), (0.85, 0.83, 0.80), (0.87, 0.85, 0.82),  0, 347),
    ("bamboo_fence",       "bamboo_fence_gate",   (0.51, 0.62, 0.24), (0.76, 0.69, 0.33), (0.78, 0.70, 0.34),  0, 379),
    ("crimson_fence",      "crimson_fence_gate",  (0.36, 0.13, 0.21), (0.43, 0.20, 0.30), (0.44, 0.21, 0.31), 55, 409),
    ("warped_fence",       "warped_fence_gate",   (0.22, 0.15, 0.26), (0.17, 0.43, 0.42), (0.18, 0.45, 0.44), 55, 439),
    ("nether_brick_fence", None,                  (0.18, 0.10, 0.12), (0.22, 0.12, 0.15), (0.25, 0.14, 0.17),  0, 467),
]


def synthesize_fence_3d_atlas(out_dir: Path, stem: str, fence_id: str, bark_c, ring_c, plank_c, em_v: int, seed: int):
    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")

    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    n_bark = fbm_2d(xx * 26.0, yy * 8.0, octaves=4, seed=seed)
    n_fine = fbm_2d(xx * 18.0, yy * 18.0, octaves=3, seed=seed + 23)
    n_plank = fbm_2d(xx * 7.0, yy * 24.0, octaves=4, seed=seed + 47)

    bc = np.array(bark_c, dtype=np.float32) * (0.86 + 0.28 * n_bark[..., None])
    if "birch" in fence_id:
        lenticel = (fbm_2d(xx * 7.0, yy * 34.0, octaves=3, seed=seed + 71) > 0.67)
        bc = np.where(lenticel[..., None], np.array([0.24, 0.23, 0.21], np.float32), bc)
    elif "bamboo" in fence_id:
        nodes = np.abs(np.sin(yy * np.pi * 8.0)) < 0.14
        bc = np.where(nodes[..., None], bc * 0.80 + np.array([0.14, 0.14, 0.06], np.float32), bc)

    rx, ry = (xx - 0.75) * 4.0, (yy - 0.25) * 4.0
    rad = np.maximum(np.abs(rx), np.abs(ry)) * 0.65 + np.sqrt(rx * rx + ry * ry) * 0.35
    rings = 0.5 + 0.5 * np.sin(rad * 22.0 + n_fine * 1.8)
    rc = np.array(ring_c, dtype=np.float32) * (0.86 + 0.22 * rings[..., None])
    rc = np.where((rad > 0.84)[..., None], bc, rc)

    pc = np.array(plank_c, dtype=np.float32) * (0.88 + 0.22 * n_plank[..., None])
    jc = pc * 0.84

    rgb = np.zeros((s, s, 3), dtype=np.float32)
    rgb = np.where(tl[..., None], np.clip(bc, 0.0, 1.0), rgb)
    rgb = np.where(tr[..., None], np.clip(rc, 0.0, 1.0), rgb)
    rgb = np.where(bl[..., None], np.clip(pc, 0.0, 1.0), rgb)
    rgb = np.where(br[..., None], np.clip(jc, 0.0, 1.0), rgb)

    em_f = np.zeros((s, s), dtype=np.float32)
    if em_v > 0:
        vein = tl & (n_bark > 0.66)
        vein_col = np.array([0.92, 0.34, 0.22], np.float32) if "crimson" in fence_id else np.array([0.18, 0.84, 0.76], np.float32)
        rgb = np.where(vein[..., None], rgb * 0.55 + vein_col * 0.45, rgb)
        em_f = np.where(vein, float(em_v), 0.0)

    h = np.where(tl, 0.54 + n_bark * 0.16, np.where(tr, 0.52 + rings * 0.08, np.where(bl, 0.48 + n_plank * 0.10, 0.44 + n_fine * 0.08)))
    rough = np.clip(np.rint(np.where(tl, 186.0 - n_bark * 22.0, 168.0 - n_plank * 18.0)), 124, 212).astype(np.uint8)
    em = np.clip(np.rint(em_f), 0, 255).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h, strength=2.9)
    mer = np.stack([np.zeros((s, s), dtype=np.uint8), em, rough, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)


def build_bamboo_fence_block_pbr(pack_root: Path, res: int = 128):
    blocks_dir = pack_root / "textures" / "blocks"
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, res, endpoint=False, dtype=np.float32), indexing="ij")
    fibers = fbm_2d(xx * 42.0, yy * 8.0, octaves=4, seed=503)
    mottle = fbm_2d(xx * 10.0, yy * 10.0, octaves=3, seed=521)

    for stem, stalk_col in [
        ("bamboo_fence",      (0.73, 0.66, 0.31)),
        ("bamboo_fence_gate", (0.70, 0.63, 0.29)),
    ]:
        slat_x = (xx * 4.0) % 1.0
        cyl = np.sqrt(np.clip(1.0 - ((slat_x - 0.5) * 1.92) ** 2, 0.0, 1.0))
        node_y = np.abs(((yy + 0.25 * np.floor(xx * 4.0)) * 2.0) % 1.0 - 0.5) < 0.045

        base = np.array(stalk_col, dtype=np.float32) * (0.82 + 0.24 * fibers[..., None]) * (0.90 + 0.16 * mottle[..., None])
        rgb = base * (0.74 + 0.34 * cyl[..., None])
        rgb = np.where(node_y[..., None], rgb * 0.80, rgb)

        h = 0.42 + cyl * 0.26 + fibers * 0.08 + node_y.astype(np.float32) * 0.07
        rough = np.clip(np.rint(146.0 - cyl * 24.0 + node_y.astype(np.float32) * 20.0), 108, 188).astype(np.uint8)

        rgba = np.concatenate([np.clip(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
        norm = height_to_normal_dx(h, strength=2.8)
        mer = np.stack([np.zeros((res, res), dtype=np.uint8), np.zeros((res, res), dtype=np.uint8), rough, np.full((res, res), 255, dtype=np.uint8)], axis=-1)
        save_pbr_triplet(blocks_dir, stem, rgba, norm, mer)


def build_understated_3d_fences_and_gates(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_fences"

    write_json_nobom(models_dir / "mifjpn_good_fence.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_fence",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.5, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "log_posts",
                    "parent": "root_item",
                    "pivot": [0.0, 8.0, 0.0],
                    "cubes": [
                        {"origin": [-7.0, 0.0, -2.0],  "size": [4.0, 15.85, 4.0], "uv": [0, 0]},
                        {"origin": [-6.9, 15.8, -1.9], "size": [3.8, 0.25, 3.8],  "uv": [32, 0]},
                        {"origin": [3.0, 0.0, -2.0],   "size": [4.0, 15.85, 4.0], "uv": [0, 0]},
                        {"origin": [3.1, 15.8, -1.9],  "size": [3.8, 0.25, 3.8],  "uv": [32, 0]}
                    ]
                },
                {
                    "name": "plank_rails",
                    "parent": "root_item",
                    "pivot": [0.0, 8.0, 0.0],
                    "cubes": [
                        {"origin": [-8.0, 12.0, -1.0],  "size": [16.0, 3.0, 2.0], "uv": [0, 32]},
                        {"origin": [-8.0, 6.0, -1.0],   "size": [16.0, 3.0, 2.0], "uv": [0, 32]},
                        {"origin": [-3.15, 11.9, -1.1], "size": [0.3, 3.2, 2.2],  "uv": [32, 32]},
                        {"origin": [2.85, 11.9, -1.1],  "size": [0.3, 3.2, 2.2],  "uv": [32, 32]},
                        {"origin": [-3.15, 5.9, -1.1],  "size": [0.3, 3.2, 2.2],  "uv": [32, 32]},
                        {"origin": [2.85, 5.9, -1.1],   "size": [0.3, 3.2, 2.2],  "uv": [32, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(models_dir / "mifjpn_good_fence_gate.geo.json", {
        "format_version": "1.12.0",
        "minecraft:geometry": [{
            "description": {
                "identifier": "geometry.mifjpn.good_fence_gate",
                "texture_width": 64,
                "texture_height": 64,
                "visible_bounds_width": 2,
                "visible_bounds_height": 2,
                "visible_bounds_offset": [0, 0.5, 0]
            },
            "bones": [
                {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
                {
                    "name": "gate_frame",
                    "parent": "root_item",
                    "pivot": [0.0, 8.0, 0.0],
                    "cubes": [
                        {"origin": [-8.0, 5.0, -1.0], "size": [2.0, 11.0, 2.0], "uv": [0, 0]},
                        {"origin": [6.0, 5.0, -1.0],  "size": [2.0, 11.0, 2.0], "uv": [0, 0]},
                        {"origin": [-2.0, 6.0, -1.0], "size": [4.0, 9.0, 2.0],  "uv": [0, 32]},
                        {"origin": [-6.0, 12.0, -1.0],"size": [12.0, 3.0, 2.0], "uv": [0, 32]},
                        {"origin": [-6.0, 6.0, -1.0], "size": [12.0, 3.0, 2.0], "uv": [0, 32]}
                    ]
                }
            ]
        }]
    })

    write_json_nobom(anim_dir / "mifjpn_fences_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.fence.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.9, -2.5, -1.8],
                        "rotation": [10.0, -32.0, -4.0],
                        "scale": 0.44
                    }
                }
            },
            "animation.mifjpn.fence.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.4, -1.5],
                        "rotation": [68.0, 35.0, 0.0],
                        "scale": 0.38
                    }
                }
            }
        }
    })

    for fence_id, gate_id, bc, rc, pc, em_v, seed in FENCE_SPECIES:
        atlas_stem = f"fence3d_{fence_id}"
        synthesize_fence_3d_atlas(ent_tex_dir, atlas_stem, fence_id, bc, rc, pc, em_v, seed)

        targets = [(fence_id, "geometry.mifjpn.good_fence")]
        if gate_id is not None:
            targets.append((gate_id, "geometry.mifjpn.good_fence_gate"))

        for item_id, geo_id in targets:
            write_json_nobom(att_dir / f"{item_id}.attachable.json", {
                "format_version": "1.10.0",
                "minecraft:attachable": {
                    "description": {
                        "identifier": f"minecraft:{item_id}",
                        "materials": {
                            "default": "entity_alphatest",
                            "enchanted": "entity_alphatest_glint"
                        },
                        "textures": {
                            "default": f"textures/entity/mifjpn_fences/{atlas_stem}",
                            "enchanted": "textures/misc/enchanted_item_glint"
                        },
                        "geometry": {
                            "default": geo_id
                        },
                        "animations": {
                            "fp_hold": "animation.mifjpn.fence.first_person",
                            "tp_hold": "animation.mifjpn.fence.third_person"
                        },
                        "scripts": {
                            "animate": [
                                {"fp_hold": "c.is_first_person"},
                                {"tp_hold": "!c.is_first_person"}
                            ]
                        },
                        "render_controllers": ["controller.render.default"]
                    }
                }
            })


def build_pack_icon(pack_root: Path):
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    n_b = fbm_2d((xx + 1.0) * 14.0, (yy + 1.0) * 4.5, octaves=4, seed=601)
    n_p = fbm_2d((xx + 1.0) * 4.0, (yy + 1.0) * 16.0, octaves=4, seed=619)

    bg = (
        np.array([0.09, 0.11, 0.09], np.float32) * (1.0 - np.clip(r * 0.52, 0.0, 0.68))[..., None]
        + np.array([0.24, 0.32, 0.22], np.float32) * np.exp(-(r ** 2) * 2.3)[..., None] * 0.58
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.68, 0.55, 0.35], np.float32), bg)

    in_rails = ((np.abs(yy + 0.26) <= 0.12) | (np.abs(yy - 0.20) <= 0.12)) & (np.abs(xx) <= 0.78)
    in_posts = ((np.abs(xx + 0.44) <= 0.16) | (np.abs(xx - 0.44) <= 0.16)) & (yy >= -0.62) & (yy <= 0.66)
    in_caps = ((np.abs(xx + 0.44) <= 0.16) | (np.abs(xx - 0.44) <= 0.16)) & (yy >= -0.68) & (yy < -0.58)

    bark_col = np.array([0.42, 0.31, 0.19], np.float32) * (0.78 + 0.36 * n_b[..., None])
    plank_col = np.array([0.68, 0.55, 0.35], np.float32) * (0.82 + 0.28 * n_p[..., None])
    cap_col = np.array([0.74, 0.60, 0.39], np.float32) * (0.88 + 0.20 * n_b[..., None])

    canvas = bg.copy()
    canvas = np.where(in_rails[..., None], np.clip(plank_col, 0.0, 1.0), canvas)
    canvas = np.where(in_posts[..., None], np.clip(bark_col, 0.0, 1.0), canvas)
    canvas = np.where(in_caps[..., None], np.clip(cap_col, 0.0, 1.0), canvas)

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)