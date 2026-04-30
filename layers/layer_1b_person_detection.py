"""
Layer 1b: Person Detection (YOLOv11)
Saves person crops for Layer 2a.
"""
import numpy as np
from ultralytics import YOLO
from PIL import Image
from tqdm import tqdm
from core.utils import discover_images, iter_pending, save_result, get_output_path, log

LAYER = "layer_1b_person_detection"
PERSON_CLASS_ID = 0


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = iter_pending(images, config["output_dir"], LAYER)
    log.info(f"[{LAYER}] {len(pending)} to process ({len(images) - len(pending)} cached)")
    if not pending:
        return

    pcfg = config.get("person_detection", {})
    model = YOLO(pcfg.get("model", "yolo11n.pt"))
    conf_threshold = pcfg.get("confidence", 0.35)
    device = config.get("device", "cpu")

    for img_info in tqdm(pending, desc=LAYER):
        try:
            # PIL handles unicode paths; pass numpy array to YOLO
            img = Image.open(img_info["image_path"]).convert("RGB")
            img_array = np.array(img)

            results = model.predict(
                img_array, conf=conf_threshold,
                classes=[PERSON_CLASS_ID], device=device, verbose=False,
            )
            det = results[0]

            json_path = get_output_path(config["output_dir"], LAYER, img_info["record_id"])
            crops_dir = json_path.parent / f"{json_path.stem}_crops"
            persons = []

            if det.boxes is not None and len(det.boxes):
                crops_dir.mkdir(exist_ok=True)
                for i, box in enumerate(det.boxes):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = round(float(box.conf[0]), 3)
                    crop = img.crop((x1, y1, x2, y2))
                    crop.save(crops_dir / f"{i}.png")
                    persons.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf, "crop_id": i,
                    })

            save_result(config["output_dir"], LAYER, img_info["record_id"], {
                "persons": persons, "person_count": len(persons),
            })
        except Exception as e:
            log.error(f"[{LAYER}] Failed {img_info['record_id']}: {e}")


if __name__ == "__main__":
    from core import load_config
    run(load_config())
