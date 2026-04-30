"""
Layer 2b: Person Context Classification
CPU-bound — uses parallel processing.
Requires Layers 1a + 1b.
"""
import json
from functools import partial
from core.utils import (
    discover_images, get_output_path, save_result, is_cached,
    run_parallel, log
)

LAYER = "layer_2b_person_context"

AUTHORITY_KEYWORDS = {
    "rector", "rectora", "director", "directora", "decano", "decana",
    "presidente", "presidenta", "fundador", "fundadora", "docente",
    "profesor", "profesora", "investigador", "investigadora",
    "coordinador", "coordinadora", "secretario", "secretaria",
    "jefe", "jefa", "líder", "doctor", "doctora", "maestro", "maestra",
    "dr.", "dra.", "mtro.", "mtra.", "ing.",
}
STUDENT_KEYWORDS = {
    "alumno", "alumna", "alumnos", "alumnas", "estudiante", "estudiantes",
    "egresado", "egresada", "generación", "historia de éxito",
    "testimonio", "beca", "becario", "becaria",
}


def _find_nearby_text(person_bbox, ocr_blocks, margin=100) -> str:
    px1, py1, px2, py2 = person_bbox
    nearby = []
    for block in ocr_blocks:
        bx = block["bbox"]
        bx1, by1 = min(bx[0::2]), min(bx[1::2])
        bx2, by2 = max(bx[0::2]), max(bx[1::2])
        if (bx1 <= px2 + margin and bx2 >= px1 - margin and
            by1 <= py2 + margin and by2 >= py1 - margin):
            nearby.append(block["text"])
    return " ".join(nearby).lower()


def _classify_role(nearby_text: str, prominence: float) -> str:
    has_auth = any(kw in nearby_text for kw in AUTHORITY_KEYWORDS)
    has_stu = any(kw in nearby_text for kw in STUDENT_KEYWORDS)
    if has_auth and not has_stu:
        return "authority"
    if has_stu and not has_auth:
        return "student"
    if prominence > 0.7:
        return "authority"
    if prominence < 0.3:
        return "student"
    return "unknown"


def process_image(img_info: dict, output_dir: str = "") -> dict:
    ocr_path = get_output_path(output_dir, "layer_1a_ocr", img_info["record_id"])
    det_path = get_output_path(output_dir, "layer_1b_person_detection", img_info["record_id"])
    with open(ocr_path) as f:
        ocr_data = json.load(f)
    with open(det_path) as f:
        det_data = json.load(f)

    page_h = ocr_data.get("image_height", 1)
    page_area = ocr_data.get("image_width", 1) * page_h
    persons_context = []
    for person in det_data.get("persons", []):
        bbox = person["bbox"]
        x1, y1, x2, y2 = bbox
        crop_area = (x2 - x1) * (y2 - y1)
        vertical_pos = 1.0 - (y1 / page_h)
        size_ratio = min(crop_area / page_area * 50, 1.0)
        prominence = 0.5 * vertical_pos + 0.5 * size_ratio
        nearby_text = _find_nearby_text(bbox, ocr_data.get("blocks", []))
        role = _classify_role(nearby_text, prominence)
        persons_context.append({
            "crop_id": person["crop_id"],
            "prominence_score": round(prominence, 3),
            "nearby_text": nearby_text[:200],
            "role_estimate": role,
        })
    return {"persons_context": persons_context}


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = [img for img in images
               if not is_cached(config["output_dir"], LAYER, img["record_id"])
               and is_cached(config["output_dir"], "layer_1a_ocr", img["record_id"])
               and is_cached(config["output_dir"], "layer_1b_person_detection", img["record_id"])]
    log.info(f"[{LAYER}] {len(pending)} to process")

    # Wrap process_fn to inject output_dir
    fn = partial(process_image, output_dir=config["output_dir"])
    run_parallel(fn, pending, config["output_dir"], LAYER,
                 num_workers=config.get("num_workers", 4), desc=LAYER)


if __name__ == "__main__":
    from core import load_config
    run(load_config())
