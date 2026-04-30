# University Signals Pipeline

## Quick Setup

```bash
# 1. Create environment
python3.12 -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate          # Windows

# 2. Install PyTorch with CUDA
#    First check your CUDA version:  nvidia-smi  (look for "CUDA Version" top-right)
#    CUDA 12.x → cu121 | CUDA 11.8 → cu118 | No GPU → cpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Download spaCy Spanish model (needed for later layers)
python -m spacy download es_core_news_md
```

## Configure

Edit `config.yaml` — set the three paths at the top:
- `data_dir`: path to your `screenshots_2000_2026` folder
- `metadata_file`: path to your metadata JSON
- `output_dir`: where pipeline outputs will be saved (will be created automatically)

## Run

```bash
# Run layers individually (recommended — run in this order)
python run_pipeline.py layer_1a_ocr                # OCR text extraction
python run_pipeline.py layer_1b_person_detection    # YOLO person detection + crops
python run_pipeline.py layer_1c_scene_detection     # Objects + Places365 scenes
python run_pipeline.py layer_1d_layout              # Visual complexity, page structure
python run_pipeline.py layer_2a_face_analysis       # DeepFace on person crops (needs 1b)
python run_pipeline.py layer_2b_person_context      # Authority role classification (needs 1a + 1b)
python run_pipeline.py layer_2c_nlp                 # Topic + gendered language (needs 1a)
python run_pipeline.py layer_3_measures             # Final CSV assembly (needs all above)

# Or run everything in order
python run_pipeline.py
```

### Dependency graph
```
Layer 1a (OCR)  ──────────────┬──→ Layer 2b (person context)
                              ├──→ Layer 2c (NLP)
Layer 1b (person detection) ──┼──→ Layer 2a (face analysis)
                              └──→ Layer 2b (person context)
Layer 1c (scene detection)  ──┐
Layer 1d (layout)           ──┤
                              └──→ Layer 3 (measure assembly → CSV + parquet)
```

Layers 1a-1d are independent and can run in parallel if desired.

## Output Structure

```
pipeline_outputs/
├── layer_1a_ocr/
│   ├── university1/
│   │   ├── 2000/
│   │   │   ├── main/
│   │   │   │   └── level0.json
│   │   │   ├── program1/
│   │   │   │   └── level0.json
│   │   │   └── ...
│   │   └── 2001/
│   │       └── ...
│   └── university2/
│       └── ...
├── layer_1b_person_detection/
│   └── ...  (same structure, plus *_crops/ dirs with person PNGs)
├── ...
├── university_signals.csv        ← final output (one row per record)
└── university_signals.parquet
```

Each JSON contains that layer's extracted data for one screenshot.
All layers skip already-processed images automatically (caching by file existence).

## Parallelism

CPU-bound layers (1d layout, 2b person context, 2c NLP) use `ProcessPoolExecutor`.
Control parallelism via `num_workers` in `config.yaml` (default: 4).
GPU-bound layers (1a OCR, 1b/1c YOLO, 2a DeepFace) run sequentially on the GPU.
Layers 1a–1d are independent and can be launched in separate terminals simultaneously.

## Expected Processing Times (RTX 3060, ~100K images)

| Layer | Mode | Time estimate |
|-------|------|--------------|
| 1a OCR | GPU sequential | ~40-60 hours |
| 1b Person detection (YOLOv11) | GPU sequential | ~6-10 hours |
| 1c Scene detection (YOLOv11 + Places365) | GPU sequential | ~6-10 hours |
| 1d Layout analysis | CPU parallel | ~2-3 hours |
| 2a Face analysis (DeepFace) | GPU sequential | ~2-4 hours |
| 2b Person context | CPU parallel | ~30 min |
| 2c NLP | CPU parallel | ~30 min |
| 3 Measures | CPU | ~minutes |

Running Layer 1a first is recommended — it feeds ~35 of the 50 measures.
