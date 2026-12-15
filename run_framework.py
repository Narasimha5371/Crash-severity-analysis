import os
import argparse
import logging
import json
import yaml
import torch
import pandas as pd

from src.data.download_nhtsa import download_nhtsa_data
from src.data.preprocess import preprocess_nhtsa_data
from src.data.spatial_mapping import transform_tabular_to_spatial
from src.data.dataset import get_dataloaders
from src.data.media_ingestion import (
    ingest_media_item,
    ingest_from_manifest,
    ensure_dataset_structure,
)
from src.models.factory import build_model, list_available_models
from src.training.trainer import ModelTrainer
from src.carbon.tracker import CarbonEmissionTracker
from src.carbon.optimizer import CarbonAwareOptimizer
from src.evaluation.benchmark import run_comparative_benchmark
from src.evaluation.hybrid import run_hybrid_evaluation
from src.inference import predict_media, format_explanation_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MultimodalCrashSeverity")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def step_prepare_data(config: dict):
    logger.info("=" * 70)
    logger.info("STEP 1: DATASET PREPARATION & TABULAR PREPROCESSING (Direct Modalities)")
    logger.info("=" * 70)

    # 1. Download
    raw_dir = config["data"]["raw_dir"]
    years = config["data"].get("years", [config["data"].get("year", 2017)])
    download_nhtsa_data(raw_dir=raw_dir, repo_id=config["data"]["repo_id"], years=years)

    # 2. Preprocess & Map KABCO to 3 classes
    processed_dir = config["data"]["processed_dir"]
    X, y = preprocess_nhtsa_data(raw_dir=raw_dir, output_dir=processed_dir)

    # 3. Stratified Tabular Splitting (Direct Numerical Splits, DeepInsight removed)
    transform_tabular_to_spatial(X=X, y=y, processed_dir=processed_dir)
    logger.info("Step 1 Completed: Tabular dataset preprocessing and splitting successful.")

def step_ingest_media(config: dict, media_url: str = None, severity: str = "medium", manifest: str = None, case_id: str = None, num_frames: int = 5):
    logger.info("=" * 70)
    logger.info("STEP: MEDIA INGESTION FROM WEB/URLS (Images & Videos)")
    logger.info("=" * 70)
    base_dir = config["data"].get("external_image_dir") or "data/external_images"
    ensure_dataset_structure(base_dir)

    if manifest:
        ingest_from_manifest(manifest_path=manifest, base_dir=base_dir)
    elif media_url:
        saved = ingest_media_item(
            source=media_url,
            severity=severity,
            base_dir=base_dir,
            case_id=case_id,
            num_video_frames=num_frames
        )
        logger.info(f"Ingested {len(saved)} media frames into {base_dir} (severity: {severity}).")
    else:
        logger.info(f"Initialized external image directory at: {base_dir}")

def step_train(config: dict, target_model: str = "all", max_epochs: int = None, batch_size: int = None):
    logger.info("=" * 70)
    logger.info("STEP 2 & 3: VISION MODEL TRAINING & CARBON EMISSION TRACKING")
    logger.info("=" * 70)

    train_cfg = config["training"]
    epochs = max_epochs or train_cfg["max_epochs"]
    bs = batch_size or train_cfg["batch_size"]
    lr = float(train_cfg["learning_rate"])
    wd = float(train_cfg["weight_decay"])
    patience = train_cfg["patience"]
    num_classes = train_cfg["num_classes"]

    image_dir = config["data"]["image_dir"]
    train_loader, val_loader, _, class_weights = get_dataloaders(
        image_dir=image_dir,
        batch_size=bs,
        num_workers=train_cfg.get("num_workers", 0),
        external_image_dir=config["data"].get("external_image_dir")
    )

    models_to_train = list_available_models() if target_model == "all" else [target_model.lower()]

    for family in models_to_train:
        logger.info("-" * 50)
        logger.info(f"Training Architecture: {family.upper()}")
        logger.info("-" * 50)

        # Build Model
        model_cfg = config["models"].get(family, {})
        pretrained = model_cfg.get("pretrained", True)
        specific_name = model_cfg.get("name", None)

        model = build_model(
            model_family=family,
            num_classes=num_classes,
            pretrained=pretrained,
            model_name=specific_name,
            model_kwargs=model_cfg.get("kwargs")
        )

        # Initialize Carbon Tracker
        tracker = CarbonEmissionTracker(
            project_name=family,
            output_dir=config["carbon"]["output_dir"],
            country_iso_code=config["carbon"].get("country_iso_code", "USA")
        )
        tracker.start()

        # Standardized Trainer
        family_train_cfg = train_cfg.get("models", {}).get(family, {})
        trainer = ModelTrainer(
            model=model,
            model_name=family,
            num_classes=num_classes,
            learning_rate=float(family_train_cfg.get("learning_rate", lr)),
            weight_decay=float(family_train_cfg.get("weight_decay", wd)),
            class_weights=class_weights if family_train_cfg.get(
                "use_class_weights", train_cfg.get("use_class_weights", True)
            ) else None,
            max_epochs=epochs,
            patience=patience,
            label_smoothing=float(family_train_cfg.get(
                "label_smoothing", train_cfg.get("label_smoothing", 0.05)
            )),
            gradient_clip_norm=float(family_train_cfg.get(
                "gradient_clip_norm", train_cfg.get("gradient_clip_norm", 1.0)
            )),
            monitor=family_train_cfg.get("monitor", train_cfg.get("monitor", "loss"))
        )

        try:
            trainer.fit(train_loader, val_loader)
        finally:
            # Stop and log carbon emissions
            tracker.stop()

def step_evaluate(config: dict):
    logger.info("=" * 70)
    logger.info("STEP 4: EVALUATION & CROSS-ARCHITECTURE BENCHMARKING")
    logger.info("=" * 70)
    df_results = run_comparative_benchmark(
        checkpoint_dir="checkpoints",
        image_dir=config["data"].get("image_dir"),
        output_dir="reports"
    )
    return df_results

def step_carbon_analysis(config: dict, performance_df: pd.DataFrame = None):
    logger.info("=" * 70)
    logger.info("STEP 5: CARBON-AWARE COMPUTING OPTIMIZATION & SCHEDULING")
    logger.info("=" * 70)
    optimizer = CarbonAwareOptimizer()
    optimizer.generate_optimization_report(performance_df=performance_df)
    logger.info("Step 5 Completed: Carbon optimization report generated in reports/carbon_optimization_report.md")

def main():
    parser = argparse.ArgumentParser(description="Multimodal Framework for Crash Severity Analysis")
    parser.add_argument(
        "--step",
        choices=["all", "prepare_data", "ingest_media", "train", "evaluate", "hybrid", "carbon_analysis"],
        default="all",
        help="Pipeline step to execute"
    )
    parser.add_argument(
        "--model",
        choices=["all", "cnn", "vit", "swin", "maxvit"],
        default="all",
        help="Vision architecture to train"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override maximum epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--media", default=None, help="Image/video path for MaxViT severity prediction")
    parser.add_argument("--checkpoint", default="checkpoints/maxvit_best.pt")
    parser.add_argument("--media_url", default=None, help="Web URL or local path of image/video to ingest for training")
    parser.add_argument("--severity", choices=["low", "medium", "high"], default="medium", help="Severity label for ingested media")
    parser.add_argument("--manifest", default=None, help="Path to CSV/JSON manifest file containing media URLs and severities")
    parser.add_argument("--num_frames", type=int, default=5, help="Number of keyframes to extract if ingested media is a video")
    parser.add_argument("--case_id", default=None, help="Optional Case ID / identifier for the media")

    args = parser.parse_args()
    config = load_config(args.config)

    if args.step == "hybrid":
        results = run_hybrid_evaluation(config)
        print(json.dumps(results, indent=2))
        return

    if args.media:
        result = predict_media(args.media, args.checkpoint)
        print("\n" + format_explanation_report(result) + "\n")
        return

    if args.step == "ingest_media" or args.media_url or args.manifest:
        step_ingest_media(
            config,
            media_url=args.media_url,
            severity=args.severity,
            manifest=args.manifest,
            case_id=args.case_id,
            num_frames=args.num_frames
        )
        if args.step == "ingest_media":
            return

    if args.step in ["all", "prepare_data"]:
        step_prepare_data(config)

    if args.step in ["all", "train"]:
        step_train(config, target_model=args.model, max_epochs=args.epochs, batch_size=args.batch_size)

    perf_df = None
    if args.step in ["all", "evaluate"]:
        perf_df = step_evaluate(config)

    if args.step in ["all", "carbon_analysis"]:
        step_carbon_analysis(config, performance_df=perf_df)

    logger.info("=" * 70)
    logger.info("EXECUTION COMPLETE! Review reports/ for benchmark and carbon figures.")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()
