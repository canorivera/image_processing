"""
Main entry point. Run individual layers or the full pipeline.

Usage:
    python run_pipeline.py                  # run all layers in order
    python run_pipeline.py layer_1a_ocr     # run only OCR
    python run_pipeline.py layer_1a_ocr layer_1b_person_detection  # run specific layers
"""
import sys
from core import load_config

LAYER_MODULES = {
    "layer_1a_ocr": "layers.layer_1a_ocr",
    "layer_1b_person_detection": "layers.layer_1b_person_detection",
    "layer_1c_scene_detection": "layers.layer_1c_scene_detection",
    "layer_1d_layout": "layers.layer_1d_layout",
    "layer_2a_face_analysis": "layers.layer_2a_face_analysis",
    "layer_2b_person_context": "layers.layer_2b_person_context",
    "layer_2c_nlp": "layers.layer_2c_nlp",
    "layer_3_measures": "layers.layer_3_measures",
}

LAYER_ORDER = list(LAYER_MODULES.keys())


def main():
    config = load_config()
    requested = sys.argv[1:] if len(sys.argv) > 1 else LAYER_ORDER

    for layer_name in requested:
        if layer_name not in LAYER_MODULES:
            print(f"Unknown layer: {layer_name}. Available: {', '.join(LAYER_ORDER)}")
            sys.exit(1)

        module_path = LAYER_MODULES[layer_name]
        module = __import__(module_path, fromlist=["run"])
        print(f"\n{'='*60}\nRunning {layer_name}\n{'='*60}")
        module.run(config)


if __name__ == "__main__":
    main()
