"""
Layer 2a: Face Analysis (DeepFace)
Reads person crops from Layer 1b.
"""
import json
import math
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from core.utils import discover_images, get_output_path, save_result, is_cached, log

LAYER = "layer_2a_face_analysis"
DEPENDS_ON = "layer_1b_person_detection"


def _compute_ita(img: Image.Image) -> float:
    arr = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    ch, cw = h // 4, w // 4
    center = arr[ch:3*ch, cw:3*cw]
    if center.size == 0:
        center = arr
    r, g, b = center[:,:,0].mean(), center[:,:,1].mean(), center[:,:,2].mean()
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    rl, gl, bl = lin(r), lin(g), lin(b)
    y = 0.2126 * rl + 0.7152 * gl + 0.0722 * bl
    L = 116 * (y ** (1/3)) - 16 if y > 0.008856 else 903.3 * y
    z = 0.0193 * rl + 0.1192 * gl + 0.9505 * bl
    fY = y ** (1/3) if y > 0.008856 else (7.787 * y + 16/116)
    fZ = z ** (1/3) if z > 0.008856 else (7.787 * z + 16/116)
    b_star = 200 * (fY - fZ)
    return round(float(math.degrees(math.atan2(L - 50, b_star))), 1)


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = [img for img in images
               if not is_cached(config["output_dir"], LAYER, img["record_id"])
               and is_cached(config["output_dir"], DEPENDS_ON, img["record_id"])]
    log.info(f"[{LAYER}] {len(pending)} to process")
    if not pending:
        return

    from deepface import DeepFace
    face_cfg = config.get("face_analysis", {})
    backend = face_cfg.get("backends", ["retinaface"])[0]
    actions = face_cfg.get("actions", ["age", "gender", "race"])

    for img_info in tqdm(pending, desc=LAYER):
        try:
            l1b_path = get_output_path(config["output_dir"], DEPENDS_ON, img_info["record_id"])
            with open(l1b_path) as f:
                l1b = json.load(f)

            crops_dir = l1b_path.parent / f"{l1b_path.stem}_crops"
            faces = []
            for person in l1b.get("persons", []):
                crop_path = crops_dir / f"{person['crop_id']}.png"
                if not crop_path.exists():
                    continue
                try:
                    # Read via PIL (unicode-safe), pass numpy array to DeepFace
                    crop_img = Image.open(crop_path).convert("RGB")
                    crop_array = np.array(crop_img)

                    analysis = DeepFace.analyze(
                        img_path=crop_array, actions=actions,
                        detector_backend=backend, enforce_detection=False, silent=True,
                    )
                    if isinstance(analysis, list):
                        analysis = analysis[0] if analysis else None
                    if analysis is None:
                        continue
                    ita = _compute_ita(crop_img)

                    # Cast all values to native Python types
                    gender_scores = analysis.get("gender", {})
                    faces.append({
                        "crop_id": int(person["crop_id"]),
                        "age": int(analysis["age"]) if analysis.get("age") is not None else None,
                        "gender": str(analysis.get("dominant_gender", "")),
                        "gender_confidence": round(float(max(gender_scores.values())) / 100, 3) if gender_scores else 0.0,
                        "dominant_race": str(analysis.get("dominant_race", "")),
                        "race_scores": {str(k): round(float(v), 1) for k, v in analysis.get("race", {}).items()},
                        "skin_tone_ita": float(ita),
                    })
                except Exception:
                    continue

            gc = {"Man": 0, "Woman": 0}
            ages_all, ages_women = [], []
            for face in faces:
                g = face.get("gender", "")
                if g in gc:
                    gc[g] += 1
                if face.get("age") is not None:
                    ages_all.append(face["age"])
                    if g == "Woman":
                        ages_women.append(face["age"])

            save_result(config["output_dir"], LAYER, img_info["record_id"], {
                "faces": faces, "face_count": len(faces), "gender_counts": gc,
                "mean_age": round(float(np.mean(ages_all)), 1) if ages_all else None,
                "mean_age_women": round(float(np.mean(ages_women)), 1) if ages_women else None,
            })
        except Exception as e:
            log.error(f"[{LAYER}] Failed {img_info['record_id']}: {e}")


if __name__ == "__main__":
    from core import load_config
    run(load_config())
