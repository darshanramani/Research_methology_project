# Low-Light Object Detection: Baseline vs Enhanced (YOLOv8)

## Quick Start
1) Put your dataset under `datasets/exdark/` with this structure:
```
datasets/exdark/
├── images/
│   ├── train/  (images)
│   └── val/    (images)
└── labels/
    ├── train/  (YOLO .txt labels)
    └── val/    (YOLO .txt labels)
```
2) Update `data/exdark.yaml` if your paths/classes differ.
3) Install dependencies:
```bash
pip install -r requirements.txt
```
4) Run the pipeline (example):
```bash
python tools/run_eval_pipeline.py --data data/exdark.yaml --model yolov8n.pt --enhance gamma --gamma 1.8 --imgsz 640
```

## What it does
- Evaluates YOLOv8 on original images (baseline).
- Enhances images using Gamma or CLAHE (you choose).
- Re-evaluates YOLOv8 on enhanced images.
- Writes comparison to `runs/eval/metrics.csv` and `runs/eval/report.md`.
- Saves a few before/after samples to `runs/samples/`.

## Notes
- Labels are *not* modified. Only image paths are re-pointed to the enhanced copies.
- If you want CLAHE instead:
```bash
python tools/run_eval_pipeline.py --data data/exdark.yaml --model yolov8n.pt --enhance clahe --cliplimit 2.5 --tilegrid 8 8 --imgsz 640
```


---

## 📸 DEMO Mode (No Labels Needed)

If you **don't have .txt labels**, you can still demonstrate improvements visually and with detection counts.

Run:
```bash
python tools/run_eval_pipeline.py --data data/exdark.yaml --model yolov8n.pt --enhance gamma --gamma 1.8 --imgsz 640 --mode demo
```

What it does:
- Enhances your images (Gamma or CLAHE).
- Runs YOLOv8 **without labels** on original vs enhanced images.
- Saves **per-image detection counts** and **per-class totals**.
- Exports:
  - `runs/vis_baseline/` and `runs/vis_enhanced/` with prediction images.
  - `runs/eval/train_baseline_counts.csv`, `runs/eval/train_enhanced_counts.csv` (same for `val/`).
  - `runs/eval/train_class_comparison.csv` and `runs/eval/train_demo_report.md` (same for `val/`).

⚠️ Note: This demo does **not** compute precision/recall/mAP because there is no ground truth. Use `--mode metrics` when you have labels.
