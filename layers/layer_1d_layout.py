"""
Layer 1d: Layout & Structural Analysis
CPU-bound — uses parallel processing.
"""
import numpy as np
from PIL import Image, ImageFilter
from scipy.stats import entropy as sp_entropy
from core.utils import discover_images, iter_pending, run_parallel, log

LAYER = "layer_1d_layout"


def _edge_density(gray: np.ndarray) -> float:
    edges = np.array(Image.fromarray(gray).filter(ImageFilter.FIND_EDGES))
    return float((edges > 30).mean())


def _pixel_entropy(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    return float(sp_entropy(hist, base=2))


def _count_horizontal_sections(gray: np.ndarray, min_gap: int = 40) -> int:
    row_std = np.std(gray, axis=1)
    is_divider = row_std < 15
    transitions, in_div, gap = 0, False, 0
    for val in is_divider:
        if val:
            if not in_div:
                gap = 0
            in_div = True
            gap += 1
        else:
            if in_div and gap >= min_gap:
                transitions += 1
            in_div = False
    return max(transitions, 1)


def _has_video_indicator(gray: np.ndarray) -> bool:
    h, w = gray.shape
    block_size = 80
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y+block_size, x:x+block_size]
            center = block[20:60, 30:60]
            if block.mean() < 80 and center.mean() > 150:
                return True
    return False


def _social_media_footer(gray: np.ndarray) -> bool:
    h, w = gray.shape
    footer = gray[int(h * 0.85):, :]
    if footer.size == 0:
        return False
    edges = np.array(Image.fromarray(footer).filter(ImageFilter.FIND_EDGES))
    cols_active = (edges > 50).any(axis=0)
    clusters, in_cluster = 0, False
    for val in cols_active:
        if val and not in_cluster:
            clusters += 1
            in_cluster = True
        elif not val:
            in_cluster = False
    return clusters >= 3


def process_image(img_info: dict) -> dict:
    img = Image.open(img_info["image_path"]).convert("RGB")
    w, h = img.size
    scale = min(1.0, 1200 / max(w, h))
    img_small = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS) if scale < 1.0 else img
    gray = np.array(img_small.convert("L"))
    thumb = img.resize((200, int(200 * h / w)), Image.LANCZOS)
    colors = len(set(thumb.getdata()))

    return {
        "page_height_px": h, "page_width_px": w,
        "aspect_ratio": round(h / w, 2),
        "visual_complexity": {
            "edge_density": round(_edge_density(gray), 4),
            "entropy": round(_pixel_entropy(gray), 3),
            "unique_colors_sample": colors,
        },
        "section_count_estimate": _count_horizontal_sections(gray),
        "has_video_indicator": _has_video_indicator(gray),
        "social_media_icon_region": _social_media_footer(gray),
    }


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = iter_pending(images, config["output_dir"], LAYER)
    log.info(f"[{LAYER}] {len(pending)} to process ({len(images) - len(pending)} cached)")
    run_parallel(
        process_fn=process_image,
        pending=pending,
        output_dir=config["output_dir"],
        layer=LAYER,
        num_workers=config.get("num_workers", 4),
        desc=LAYER,
    )


if __name__ == "__main__":
    from core import load_config
    run(load_config())
