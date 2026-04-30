import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator, Callable

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pipeline")

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def discover_images(data_dir: str) -> list[dict]:
    """Walk the screenshot directory tree and return image records.

    Expected structure:
        data_dir/
        ├── university1/
        │   ├── 2000/
        │   │   ├── main/
        │   │   │   └── level0/
        │   │   │       └── screenshot.png
        │   │   ├── program1/
        │   │   │   └── level0/
        │   │   │       └── screenshot.png
        │   │   └── program2/
        │   │       └── level0/
        │   │           └── screenshot.png
        │   └── 2001/
        │       └── ...
        └── university2/
            └── ...

    Each record: {
        "university": str,
        "year": str,
        "program": str,      # e.g. "main", "program1"
        "level": str,         # e.g. "level0"
        "image_path": Path,
        "record_id": str,     # unique key: "university/year/program/level"
    }
    """
    results = []
    root = Path(data_dir)
    for uni_dir in sorted(root.iterdir()):
        if not uni_dir.is_dir():
            continue
        for year_dir in sorted(uni_dir.iterdir()):
            if not year_dir.is_dir():
                continue
            for program_dir in sorted(year_dir.iterdir()):
                if not program_dir.is_dir():
                    continue
                for level_dir in sorted(program_dir.iterdir()):
                    if not level_dir.is_dir():
                        continue
                    for img_file in sorted(level_dir.iterdir()):
                        if img_file.suffix.lower() in IMG_EXTENSIONS:
                            record_id = f"{uni_dir.name}/{year_dir.name}/{program_dir.name}/{level_dir.name}"
                            results.append({
                                "university": uni_dir.name,
                                "year": year_dir.name,
                                "program": program_dir.name,
                                "level": level_dir.name,
                                "image_path": img_file,
                                "record_id": record_id,
                            })
    n_unis = len(set(r["university"] for r in results))
    log.info(f"Discovered {len(results)} images across {n_unis} universities")
    return results


def get_output_path(output_dir: str, layer: str, record_id: str) -> Path:
    """Consistent output path: output_dir/layer/university/year/program/level.json"""
    p = Path(output_dir) / layer / record_id
    p.parent.mkdir(parents=True, exist_ok=True)
    return Path(str(p) + ".json")


def is_cached(output_dir: str, layer: str, record_id: str) -> bool:
    return get_output_path(output_dir, layer, record_id).exists()


def save_result(output_dir: str, layer: str, record_id: str, data: dict):
    path = get_output_path(output_dir, layer, record_id)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_result(output_dir: str, layer: str, record_id: str) -> dict | None:
    path = get_output_path(output_dir, layer, record_id)
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def iter_pending(images: list[dict], output_dir: str, layer: str) -> list[dict]:
    """Return only images not yet processed for this layer."""
    return [img for img in images if not is_cached(output_dir, layer, img["record_id"])]


# ── Parallel execution ────────────────────────────────────────────────

def run_parallel(
    process_fn: Callable[[dict], dict | None],
    pending: list[dict],
    output_dir: str,
    layer: str,
    num_workers: int = 4,
    desc: str = "",
):
    """Run process_fn on each image dict in parallel using ProcessPoolExecutor.

    process_fn(img_info) should return the result dict (or None to skip).
    Results are saved automatically.

    Use for CPU-bound layers (layout, NLP, measures).
    GPU-bound layers use sequential processing within the main process
    since GPU models can't be shared across processes.
    """
    from tqdm import tqdm

    if not pending:
        return

    completed = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_fn, img): img for img in pending
        }
        with tqdm(total=len(pending), desc=desc or layer) as pbar:
            for future in as_completed(futures):
                img = futures[future]
                try:
                    result = future.result()
                    if result is not None:
                        save_result(output_dir, layer, img["record_id"], result)
                        completed += 1
                except Exception as e:
                    log.error(f"[{layer}] Failed {img['record_id']}: {e}")
                    failed += 1
                pbar.update(1)

    log.info(f"[{layer}] Done: {completed} completed, {failed} failed")
