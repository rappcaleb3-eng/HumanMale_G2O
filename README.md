# HumanMale_G2O (Low-Poly Modular Male + Medieval Attire)

Original low-poly anatomical male base body and toggleable medieval attire procedurally generated in **Blender 5.2** and rigged to a **28-bone Unity Humanoid** skeleton (zero generative AI, zero copied external meshes or textures).

## Previews

![Base Body Turnaround](Renders/01_base_body_turnaround.png)
![Head & Upper Torso Close-Up](Renders/02_head_and_torso_closeup.png)
![Modular Attire & Poses](Renders/03_modular_attire_and_poses.png)

## Contents

- `FBX/`
  - `RPGCK_HumanMale_Base.fbx` — `5,570` tris (`Body_Head`, `Body_Eyes`, `Hair_Short`, `Body_Torso`, `Body_Hands`, `Body_Legs`, `Body_Feet`, `Body_Underwear`)
  - `RPGCK_HumanMale_MedievalAttire.fbx` — `2,116` tris (`Attire_Tunic`, `Attire_Belt`, `Attire_Trousers`, `Attire_Boots`, `Attire_Bracers`)
  - `RPGCK_HumanMale_Modular.fbx` — `7,686` tris combined (`13` `SkinnedMeshRenderer`s sharing the same `HumanoidRig` skeleton)
- `Textures/` — `1024×1024` skin/attire albedo + Cycles-baked tangent-space normal maps (with baked AO composited into albedo), `512×512` anisotropic hair texture, `256×256` iris/sclera eye texture
- `Blender/RPGCK_HumanMale_G2O.blend` — Self-contained Blender `5.2` scene with all 6 textures packed
- `Renders/` — `1920×1080` Cycles turnaround, head/upper-body close-up, and posed modular renders
- `Scripts/` — Reproducible procedural generator (`build_human_male_g2o.py`), job config (`build_human_male_g2o_job.json`), and build report (`human_male_g2o_report.json`)

## Unity Import Notes

- Rig: `Humanoid` (`Create From This Model` on `Base` / `Modular`; `Copy From Other` pointing to `RPGCK_HumanMale_BaseAvatar` on `MedievalAttire`)
- Mapped Bones: `28` (`Hips` → `Head`, `Shoulder` → `Hand` + 3 finger proxies per side, `UpperLeg` → `Toes`), `0` unweighted vertices
- Modular cuts (`Neck`, `Wrists`, `Upper-Thighs`, `Ankles`) share custom split normals (`DATA_TRANSFER`) and identical seam weights so covered body parts can be toggled off cleanly when clothed
- Mark `HumanMale_Skin_N.png` and `MedievalAttire_N.png` as **Normal map** in Unity; bind to URP Lit (or Standard) materials (`HumanMale_Eyes` uses high smoothness `~0.90` for specular eye catchlights)

## Regenerate in Blender 5.2

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup --python-exit-code 1 --python Scripts/build_human_male_g2o.py -- --save-blend Blender/RPGCK_HumanMale_G2O.blend
```
