"""
Layer 1a: OCR Text Extraction (EasyOCR)
Output: full_text, bounding-box blocks, image dimensions.
GPU-bound — runs sequentially on the GPU.
"""
import numpy as np
import easyocr
from PIL import Image
from tqdm import tqdm
from core.utils import discover_images, iter_pending, save_result, log

LAYER = "layer_1a_ocr"


def init_reader(config: dict) -> easyocr.Reader:
    ocr_cfg = config.get("ocr", {})
    return easyocr.Reader(
        ocr_cfg.get("languages", ["es", "en"]),
        gpu=ocr_cfg.get("gpu", True),
    )


def process_image(reader, image_path, confidence_threshold=0.3) -> dict:
    # Read via PIL (handles unicode paths on Windows) then pass numpy array
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    img_array = np.array(img)

    results = reader.readtext(img_array, paragraph=False)
    blocks, text_parts = [], []
    for bbox, text, conf in results:
        if conf < confidence_threshold:
            continue
        # Convert numpy values to native Python types for JSON serialization
        flat_bbox = [int(coord) for point in bbox for coord in point]
        blocks.append({"text": text, "confidence": round(float(conf), 3), "bbox": flat_bbox})
        text_parts.append(text)
    return {"full_text": " ".join(text_parts), "blocks": blocks,
            "image_height": h, "image_width": w}


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = iter_pending(images, config["output_dir"], LAYER)
    log.info(f"[{LAYER}] {len(pending)} to process ({len(images) - len(pending)} cached)")
    if not pending:
        return
    reader = init_reader(config)
    threshold = config.get("ocr", {}).get("confidence_threshold", 0.3)
    for img in tqdm(pending, desc=LAYER):
        try:
            result = process_image(reader, img["image_path"], threshold)
            save_result(config["output_dir"], LAYER, img["record_id"], result)
        except Exception as e:
            log.error(f"[{LAYER}] Failed {img['record_id']}: {e}")


if __name__ == "__main__":
    from core import load_config
    run(load_config())
