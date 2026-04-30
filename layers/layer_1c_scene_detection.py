"""
Layer 1c: Scene & Object Detection
YOLOv11 (all COCO classes) + Places365 ResNet50.
"""
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO
from tqdm import tqdm
from pathlib import Path
from core.utils import discover_images, iter_pending, save_result, log

LAYER = "layer_1c_scene_detection"
PLACES_LABELS_URL = "https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt"
PLACES_LABELS_CACHE = Path.home() / ".cache" / "places365_labels.txt"


def _load_places_labels() -> list[str]:
    if not PLACES_LABELS_CACHE.exists():
        import urllib.request
        PLACES_LABELS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PLACES_LABELS_URL, PLACES_LABELS_CACHE)
    labels = []
    with open(PLACES_LABELS_CACHE) as f:
        for line in f:
            labels.append(line.strip().split(" ")[0].split("/")[-1])
    return labels


def _load_places_model(device: str):
    from torchvision.models import resnet50
    model = resnet50(num_classes=365)
    weights_path = Path.home() / ".cache" / "resnet50_places365.pth.tar"
    if not weights_path.exists():
        import urllib.request
        url = "http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar"
        log.info("Downloading Places365 weights (~100MB)...")
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, weights_path)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = {k.replace("module.", ""): v for k, v in checkpoint["state_dict"].items()}
    model.load_state_dict(state_dict)
    model.eval().to(device)
    return model


def run(config: dict):
    images = discover_images(config["data_dir"])
    pending = iter_pending(images, config["output_dir"], LAYER)
    log.info(f"[{LAYER}] {len(pending)} to process ({len(images) - len(pending)} cached)")
    if not pending:
        return

    device = config.get("device", "cpu")
    pcfg = config.get("person_detection", {})
    yolo = YOLO(pcfg.get("model", "yolo11n.pt"))
    places_model = _load_places_model(device)
    places_labels = _load_places_labels()
    scene_transform = T.Compose([
        T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for img_info in tqdm(pending, desc=LAYER):
        try:
            # PIL handles unicode paths; pass numpy array to YOLO
            img = Image.open(img_info["image_path"]).convert("RGB")
            img_array = np.array(img)

            det_results = yolo.predict(img_array, conf=0.3, device=device, verbose=False)
            det = det_results[0]
            objects, obj_counts = [], {}
            if det.boxes is not None and len(det.boxes):
                for box in det.boxes:
                    label = det.names[int(box.cls[0])]
                    conf = round(float(box.conf[0]), 3)
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    objects.append({"label": label, "confidence": conf,
                                    "bbox": [x1, y1, x2, y2]})
                    obj_counts[label] = obj_counts.get(label, 0) + 1

            # Scene classification on top portion (above the fold)
            w, h = img.size
            fold_height = min(h, int(w * 1.2))
            img_top = img.crop((0, 0, w, fold_height))
            inp = scene_transform(img_top).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.nn.functional.softmax(places_model(inp), dim=1)[0]
                top5 = probs.topk(5)
            scene_labels = [{"label": places_labels[int(idx)], "confidence": round(float(prob), 3)}
                            for prob, idx in zip(top5.values, top5.indices)]

            save_result(config["output_dir"], LAYER, img_info["record_id"], {
                "objects": objects, "object_counts": obj_counts, "scene_labels": scene_labels,
            })
        except Exception as e:
            log.error(f"[{LAYER}] Failed {img_info['record_id']}: {e}")


if __name__ == "__main__":
    from core import load_config
    run(load_config())
