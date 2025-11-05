import argparse
from pathlib import Path
import shutil
import time
import yaml
import pandas as pd
import numpy as np
from ultralytics import YOLO

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from enhance import batch_enhance
from viz import draw_boxes, side_by_side

def load_yaml(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def yolo_eval(model_path: str, data_yaml: Path, imgsz: int = 640):
    # Kept for compatibility if user has labels and wants metrics
    model = YOLO(model_path)
    results = model.val(data=str(data_yaml), imgsz=imgsz, save_json=False, verbose=False)
    metrics = {}
    try:
        m = results.box
        metrics["precision"] = float(m.mp)
        metrics["recall"]    = float(m.mr)
        metrics["map50"]     = float(m.map50)
        metrics["map"]       = float(m.map)
    except Exception:
        try:
            m = results.results_dict
            metrics["precision"] = float(m.get("metrics/precision(B)", np.nan))
            metrics["recall"]    = float(m.get("metrics/recall(B)", np.nan))
            metrics["map50"]     = float(m.get("metrics/mAP50(B)", np.nan))
            metrics["map"]       = float(m.get("metrics/mAP50-95(B)", np.nan))
        except Exception:
            metrics["precision"] = float(getattr(results, "precision", np.nan))
            metrics["recall"]    = float(getattr(results, "recall", np.nan))
            metrics["map50"]     = float(getattr(results, "map50", np.nan))
            metrics["map"]       = float(getattr(results, "map", np.nan))
    return metrics

def detect_dir(model, img_dir: Path, out_vis_dir: Path, imgsz: int = 640, max_vis: int = 24, conf: float = 0.25):
    out_vis_dir.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    rows = []
    vis_saved = 0

    # Collect image paths (sorted for determinism)
    image_paths = [p for p in img_dir.rglob("*") if p.suffix.lower() in exts]
    image_paths.sort()

    for p in image_paths:
        r = model.predict(source=str(p), imgsz=imgsz, conf=conf,device="cpu", verbose=False)[0]
        names = model.model.names if hasattr(model, "model") else {}
        nmap = names if isinstance(names, dict) else {i: n for i, n in enumerate(names)}

        count_total = 0
        per_class = {}

        boxes = []
        classes = []
        scores = []

        if hasattr(r, "boxes") and r.boxes is not None:
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy() if hasattr(b, "xyxy") else np.empty((0,4))
            cls  = b.cls.cpu().numpy().astype(int) if hasattr(b, "cls") else np.array([], dtype=int)
            confs= b.conf.cpu().numpy() if hasattr(b, "conf") else np.array([])
            for i in range(len(xyxy)):
                c = int(cls[i])
                per_class[c] = per_class.get(c, 0) + 1
                count_total += 1
            boxes = xyxy
            classes = cls
            scores = confs

        # Save one visualization per image if under limit
        if vis_saved < max_vis and len(boxes) > 0:
            img = r.orig_img[:, :, ::-1]  # BGR
            vis = draw_boxes(img, boxes, classes, nmap, scores)
            out_path = out_vis_dir / f"{p.stem}_pred.jpg"
            import cv2
            cv2.imwrite(str(out_path), vis)
            vis_saved += 1

        # Record row
        row = {"image": str(p)}
        row["total_detections"] = count_total
        # Expand class counts into columns
        for cid, cnt in per_class.items():
            cname = nmap.get(cid, str(cid))
            row[f"cls_{cid}_{cname}"] = cnt
        rows.append(row)

    df = pd.DataFrame(rows)
    return df

def write_demo_report(out_dir: Path, base_df: pd.DataFrame, enh_df: pd.DataFrame, split_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Aggregate totals
    def summarize(df):
        total = df["total_detections"].sum() if "total_detections" in df.columns else 0
        per_col = {c: df[c].sum() for c in df.columns if c.startswith("cls_")}
        return total, per_col

    b_total, b_per = summarize(base_df)
    e_total, e_per = summarize(enh_df)

    # CSVs
    base_df.to_csv(out_dir / f"{split_name}_baseline_counts.csv", index=False)
    enh_df.to_csv(out_dir / f"{split_name}_enhanced_counts.csv", index=False)

    # Comparison table
    keys = sorted(set(b_per.keys()) | set(e_per.keys()))
    rows = []
    for k in keys:
        b = b_per.get(k, 0)
        e = e_per.get(k, 0)
        rows.append({"class": k, "baseline": b, "enhanced": e, "delta": e - b})
    comp = pd.DataFrame(rows)
    comp.to_csv(out_dir / f"{split_name}_class_comparison.csv", index=False)

    # Markdown summary
    md = []
    md.append(f"# Demo Report — {split_name}")
    md.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    md.append("")
    md.append("## Totals (no ground truth)")
    md.append(f"- Baseline total detections: **{b_total}**")
    md.append(f"- Enhanced total detections: **{e_total}**")
    md.append(f"- Delta: **{e_total - b_total:+d}**")
    md.append("")
    if not comp.empty:
        md.append("## Per-class delta (label-free)")
        md.append("| Class | Baseline | Enhanced | Δ |")
        md.append("|---|---:|---:|---:|")
        for _, r in comp.iterrows():
            md.append(f"| {r['class']} | {int(r['baseline'])} | {int(r['enhanced'])} | {int(r['delta'])} |")
    (out_dir / f"{split_name}_demo_report.md").write_text("\n".join(md), encoding="utf-8")

def build_enhanced_yaml(orig_yaml_path: Path, enhanced_root: Path, out_yaml_path: Path):
    # Kept to preserve original behavior; not used in demo mode for metrics
    data = load_yaml(orig_yaml_path)
    base_path = Path(data.get("path", ""))
    train_rel = Path(data.get("train", "images/train"))
    val_rel   = Path(data.get("val", "images/val"))
    test_rel  = Path(data.get("test", str(val_rel)))
    new = dict(data)
    new["path"]  = str(base_path)
    new["train"] = str((enhanced_root / train_rel).as_posix())
    new["val"]   = str((enhanced_root / val_rel).as_posix())
    new["test"]  = str((enhanced_root / test_rel).as_posix())
    with open(out_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(new, f, sort_keys=False)
    return out_yaml_path

def copy_label_tree(orig_root: Path, enhanced_root: Path, rel_splits):
    # Not needed in demo mode; kept for compatibility
    for split in rel_splits:
        src_labels = orig_root / "labels" / split
        dst_labels = enhanced_root / "labels" / split
        if src_labels.exists():
            dst_labels.mkdir(parents=True, exist_ok=True)
            for p in src_labels.rglob("*.txt"):
                out_p = dst_labels / p.relative_to(src_labels)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out_p)

def detect_single(model, img_bgr, imgsz: int = 640, conf: float = 0.25, device: str = "cpu"):
    
    r = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    annotated = r.plot()  # BGR

    names = getattr(r, "names", None) or getattr(model, "names", {})
    if not isinstance(names, dict):
        names = {i: n for i, n in enumerate(names)}

    from collections import Counter
    if hasattr(r, "boxes") and r.boxes is not None:
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        counts = Counter([names.get(int(c), str(int(c))) for c in cls_ids])
    else:
        counts = Counter()

    return annotated, counts


def main():
    ap = argparse.ArgumentParser(description="Low-light YOLOv11 pipeline (metrics or label-free demo)")
    ap.add_argument("--data", required=True, help="Path to data YAML (used for paths and optionally metrics)")
    ap.add_argument("--model", default="yolo11n.pt", help="YOLOv11 model weights")
    ap.add_argument("--imgsz", type=int, default=640, help="Image size")
    ap.add_argument("--enhance", choices=["gamma", "clahe"], default="gamma", help="Enhancement method")
    ap.add_argument("--gamma", type=float, default=1.8, help="Gamma factor for gamma correction")
    ap.add_argument("--cliplimit", type=float, default=2.0, help="CLAHE clip limit")
    ap.add_argument("--tilegrid", type=int, nargs=2, default=[8,8], help="CLAHE tile grid size")
    ap.add_argument("--samples", type=int, default=12, help="Before/after sample pairs to save")
    ap.add_argument("--mode", choices=["metrics", "demo"], default="demo", help="Use 'demo' for label-free counts")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for predictions")
    args = ap.parse_args()

    data_yaml = Path(args.data).resolve()
    project_root = Path(__file__).resolve().parents[1]
    runs_dir = project_root / "runs"
    enhanced_dir = runs_dir / "enhanced"
    eval_dir = runs_dir / "eval"
    samples_dir = runs_dir / "samples"
    vis_base = runs_dir / "vis_baseline"
    vis_enh = runs_dir / "vis_enhanced"
    enhanced_images_root = enhanced_dir / "images"
    for d in [eval_dir, samples_dir, vis_base, vis_enh]:
        d.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml(data_yaml)
    base_path = Path(cfg.get("path", "")).resolve()
    train_rel = Path(cfg.get("train", "images/train"))
    val_rel   = Path(cfg.get("val", "images/val"))
    test_rel  = Path(cfg.get("test", str(val_rel)))

    # Create model once
    model = YOLO(args.model)

    if args.mode == "metrics":
        # Full metrics mode (requires labels)
        print("[1/5] Baseline evaluation (metrics mode)...")
        baseline_metrics = yolo_eval(args.model, data_yaml, imgsz=args.imgsz)
        print("Baseline:", baseline_metrics)

    print("[2/5] Enhancing images...")
    total = 0
    for split_rel in [train_rel, val_rel, test_rel]:
        src_img_dir = (base_path / split_rel).resolve()
        dst_img_dir = (enhanced_images_root / split_rel).resolve()
        if args.enhance == "gamma":
            processed = batch_enhance(
                src_img_dir, dst_img_dir, method="gamma", gamma=args.gamma, 
                sample_save_dir=samples_dir, sample_count=args.samples
            )
        else:
            processed = batch_enhance(
                src_img_dir, dst_img_dir, method="clahe",
                clip_limit=args.cliplimit, tile_grid_size=tuple(args.tilegrid),
                sample_save_dir=samples_dir, sample_count=args.samples
            )
        total += processed
        print(f"Enhanced {processed} images under {split_rel}")

    if args.mode == "demo":
        print("[3/4] Running detections in DEMO mode (no labels)...")
        # Baseline detections on original images
        base_train = detect_dir(model, base_path / train_rel, vis_base / "train", imgsz=args.imgsz, conf=args.conf)
        base_val   = detect_dir(model, base_path / val_rel,   vis_base / "val",   imgsz=args.imgsz, conf=args.conf)
        # Enhanced detections on enhanced images
        enh_train  = detect_dir(model, enhanced_images_root / train_rel, vis_enh / "train", imgsz=args.imgsz, conf=args.conf)
        enh_val    = detect_dir(model, enhanced_images_root / val_rel,   vis_enh / "val",   imgsz=args.imgsz, conf=args.conf)

        print("[4/4] Writing demo reports...")
        write_demo_report(eval_dir, base_train, enh_train, "train")
        write_demo_report(eval_dir, base_val,   enh_val,   "val")

        print("\nDone (DEMO mode).")
        print("Enhanced images root:", enhanced_images_root)
        print("Baseline visualizations:", vis_base)
        print("Enhanced visualizations:", vis_enh)
        print("Counts & reports:", eval_dir)

    else:
        # metrics mode: copy labels, build enhanced yaml, eval enhanced, compare
        print("[3/5] Copying label files...")
        copy_label_tree(base_path, enhanced_dir, rel_splits=[str(train_rel), str(val_rel), str(test_rel)])
        print("[4/5] Building enhanced YAML...")
        enhanced_yaml = eval_dir / f"enhanced_{args.enhance}.yaml"
        build_enhanced_yaml(data_yaml, enhanced_dir, enhanced_yaml)
        print("[5/5] Enhanced evaluation (metrics mode)...")
        enhanced_metrics = yolo_eval(args.model, enhanced_yaml, imgsz=args.imgsz)
        print("Enhanced:", enhanced_metrics)

        # Write metrics report
        def write_report_csv_markdown(out_dir: Path, baseline: dict, enhanced: dict, meta: dict):
            out_dir.mkdir(parents=True, exist_ok=True)
            keys = ["precision", "recall", "map50", "map"]
            rows = []
            for k in keys:
                b = float(baseline.get(k, np.nan))
                e = float(enhanced.get(k, np.nan))
                diff = e - b
                pct  = (diff / b * 100.0) if (b not in [0.0, np.nan] and not np.isnan(b)) else np.nan
                rows.append({"metric": k, "baseline": b, "enhanced": e, "absolute_change": diff, "percent_change": pct})
            df = pd.DataFrame(rows)
            csv_path = out_dir / "metrics.csv"
            df.to_csv(csv_path, index=False)

            md = []
            md.append("# Low-Light YOLOv11 Evaluation Report")
            md.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            md.append("")
            md.append("## Configuration")
            md.append(f"- Model: `{meta.get('model')}`")
            md.append(f"- Data YAML: `{meta.get('data_yaml')}`")
            md.append(f"- Image size: `{meta.get('imgsz')}`")
            if meta.get("enhance_method"):
                if meta["enhance_method"] == "gamma":
                    md.append(f"- Enhancement: Gamma (gamma={meta.get('gamma')})")
                elif meta["enhance_method"] == "clahe":
                    md.append(f"- Enhancement: CLAHE (cliplimit={meta.get('cliplimit')}, tilegrid={meta.get('tilegrid')})")
            md.append("")
            md.append("## Metrics Comparison")
            md.append("| Metric | Baseline | Enhanced | Δ (abs) | Δ (%) |")
            md.append("|---|---:|---:|---:|---:|")
            for r in rows:
                pct = f"{r['percent_change']:.2f}%" if not np.isnan(r['percent_change']) else "n/a"
                md.append(f"| {r['metric']} | {r['baseline']:.4f} | {r['enhanced']:.4f} | {r['absolute_change']:.4f} | {pct} |")
            md.append("")
            md.append("## Notes")
            md.append("- `precision` and `recall` are averaged over classes.")
            md.append("- `map50` is mAP at IoU=0.50; `map` is mAP at IoU=0.50:0.95.")
            md.append("- Results depend on dataset split quality and label consistency.")
            md.append("")
            md_path = out_dir / "report.md"
            md_path.write_text("\n".join(md), encoding="utf-8")
            return csv_path, md_path

        meta = {
            "model": args.model,
            "data_yaml": str(data_yaml),
            "imgsz": args.imgsz,
            "enhance_method": args.enhance,
            "gamma": args.gamma,
            "cliplimit": args.cliplimit,
            "tilegrid": args.tilegrid,
        }
        _ = write_report_csv_markdown(eval_dir, baseline_metrics, enhanced_metrics, meta)

if __name__ == "__main__":
    main()


# python tools/run_eval_pipeline.py --data data/exdark.yaml --model yolo11n.pt --enhance gamma --gamma 1.8 --imgsz 640 --mode demo