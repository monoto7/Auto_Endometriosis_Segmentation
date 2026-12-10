from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import compute_multiclass_metrics
from src.utils.visualization import save_overlay
from src.utils.nnunet_env import (
    setup_nnunet_environment,
    NNUNET_RAW,
    NNUNET_EXPORTS,
    NNUNET_RESULTS,
    NNUNET_EPOCH_STRING,
)

from src.utils.mask_utils import load_mask
from src.utils.mask_utils import save_mask
from src.utils.mask_utils import rescale_mask
from src.utils.misc_utils import make_subconfigs
from src.utils.misc_utils import edit_yaml



RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

DATASETS = [
    # {
    #     "dataset_name": "ENID",
    #     "dataset_folder": "Dataset501_ENID",
    #     "output_name": "ENID",
    # },
    # {
    #     "dataset_name": "GLENDA",
    #     "dataset_folder": "Dataset502_GLENDA",
    #     "output_name": "GLENDA",
    # },
    # {
    #     "dataset_name": "GLENDA_clean",
    #     "dataset_folder": "Dataset503_GLENDA_clean",
    #     "output_name": "GLENDA_clean",
    # },
    {
        "dataset_name": "GynSurg",
        "dataset_folder": "Dataset{dataset_id}_GynSurg_{class}_{fold}",
        "output_name":"GynSurg/{fold}/{class}/",
        "subconfigs": PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "nnunet.yaml",
        "selected_images": ['GANSEG_01_0_015300_08-30-00','GANSEG_01_0_019295_10-43-05','GANSEG_01_0_020303_11-16-23','GANSEG_01_0_020805_11-33-15','GANSEG_01_1_012257_06-48-17','GANSEG_02_0_011353_06-18-13','GANSEG_02_0_011889_06-36-09','GANSEG_02_0_015400_08-33-10','GANSEG_02_0_015781_08-46-01','GANSEG_02_0_018900_10-30-00','GANSEG_03_0_013388_07-26-08','GANSEG_03_0_014416_08-00-16','GANSEG_03_1_003500_01-56-20','GANSEG_03_1_003829_02-07-19','GANSEG_03_1_012443_06-54-23','GANSEG_04_0_017791_09-53-01','GANSEG_04_0_017956_09-58-16','GANSEG_04_0_019861_11-02-01','GANSEG_04_0_021447_11-54-27','GANSEG_04_1_002387_01-19-17','GANSEG_05_0_009000_05-00-00','GANSEG_05_0_010612_05-53-22','GANSEG_05_0_012052_06-41-22','GANSEG_05_1_007200_04-00-00','GANSEG_05_1_012007_06-40-07']
    },
]

#MODEL_NAME = "nnUNetV2_2D"
MODEL_NAME = f"nnUNetV2_2D{NNUNET_EPOCH_STRING}"
TRAINING_STATE = "trained"
PROMPT_MODE = "No_prompt"

def save_dataframe_csv_xlsx(
    df: pd.DataFrame,
    csv_path: Path,
    xlsx_path: Path,
    sheet_name: str,
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)

        worksheet = writer.sheets[sheet_name]
        worksheet.freeze_panes = "A2"

        for column_cells in worksheet.columns:
            max_length = 0
            column_letter = column_cells[0].column_letter

            for cell in column_cells:
                value_length = len(str(cell.value)) if cell.value is not None else 0
                max_length = max(max_length, value_length)

            worksheet.column_dimensions[column_letter].width = min(
                max(max_length + 2, 10),
                60,
            )


def load_conversion_report(raw_dataset_folder: Path, dataset_name: str) -> pd.DataFrame:
    report_path = raw_dataset_folder / f"{dataset_name}_nnunet_conversion_report.csv"

    if not report_path.exists():
        raise FileNotFoundError(f"Conversion report not found: {report_path}")

    return pd.read_csv(report_path)


def find_prediction_path(prediction_folder: Path, case_id: str) -> Path:
    candidates = [
        prediction_folder / f"{case_id}.png",
        prediction_folder / f"{case_id}.nii.gz",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    png_matches = list(prediction_folder.glob(f"{case_id}*.png"))

    if png_matches:
        return png_matches[0]

    nii_matches = list(prediction_folder.glob(f"{case_id}*.nii.gz"))

    if nii_matches:
        return nii_matches[0]

    raise FileNotFoundError(
        f"Prediction not found for case_id={case_id} in {prediction_folder}"
    )


def evaluate_split(
    dataset_name: str,
    conversion_df: pd.DataFrame,
    prediction_folder: Path,
    output_root: Path,
    split_name: str,
    classes: list = ["255"],
    preselected_images: list = []
):
    split_df = conversion_df[conversion_df["split"] == split_name].copy()

    out_dir = output_root / PROMPT_MODE / split_name
    merged_dir = out_dir / "merged_masks"
    overlay_dir = out_dir / "overlays"

    merged_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    inference_rows = []
    metric_rows = []

    no_preselection = len(preselected_images) > 0

    for _, row in tqdm(
        split_df.iterrows(),
        total=len(split_df),
        desc=f"{dataset_name} {split_name}",
    ):
        case_id = row["case_id"]
        source_image = Path(row["source_image"])
        source_mask = Path(row["source_mask"])
        gt_label_path = Path(row["nnunet_label"])

        prediction_path = find_prediction_path(
            prediction_folder=prediction_folder,
            case_id=case_id,
        )

        gt_mask = load_mask(gt_label_path)
        pred_mask = load_mask(prediction_path)

        if pred_mask.shape != gt_mask.shape:
            pred_image = Image.fromarray(pred_mask.astype(np.uint8))
            pred_image = pred_image.resize(
                (gt_mask.shape[1], gt_mask.shape[0]),
                resample=Image.NEAREST,
            )
            pred_mask = np.array(pred_image).astype(np.uint8)

        merged_mask_name = f"{case_id}.png"
        merged_mask_path = merged_dir / merged_mask_name

        pred_mask = rescale_mask(pred_mask,classes=classes)
        gt_mask = rescale_mask(gt_mask, classes=classes)
        preselected = source_image.stem in preselected_images
        if(no_preselection or preselected):
            save_mask(pred_mask, merged_mask_path)

            overlay_path = overlay_dir / f"{source_image.stem}_overlay.png"
            
            save_overlay(
                image_path=source_image,
                gt_mask=gt_mask,
                pred_mask=pred_mask,
                output_path=overlay_path,
            )
            if len(classes)>1 :
                for class_value in classes:
                    overlay_path = overlay_dir / f"{source_image.stem}_{class_value}_overlay.png"
                    save_overlay(
                        image_path=source_image,
                        gt_mask=gt_mask==int(class_value),
                        pred_mask=pred_mask==int(class_value),
                        output_path=overlay_path,
                    )

        for class_value in classes:
            metrics = compute_multiclass_metrics(
                pred_mask=pred_mask,
                gt_mask=gt_mask,
                class_g_value=int(class_value)
            )

            inference_rows.append(
                {
                    "dataset": dataset_name,
                    "split": split_name,
                    "model_name": MODEL_NAME,
                    "training_state": TRAINING_STATE,
                    "prompt_mode": PROMPT_MODE,
                    "image_name": source_image.name,
                    "mask_name": source_mask.name,
                    "case_id": case_id,
                    "class_id": class_value,
                    "prediction_name": prediction_path.name,
                    "merged_mask_name": merged_mask_name,
                    "inference_time_ms": None,
                }
            )

            metric_row = {
                "dataset": dataset_name,
                "split": split_name,
                "model_name": MODEL_NAME,
                "training_state": TRAINING_STATE,
                "prompt_mode": PROMPT_MODE,
                "image_name": source_image.name,
                "mask_name": source_mask.name,
                "case_id": case_id,
                "class_id": class_value,
                "num_prompt_instances": 0,
            }

            metric_row.update(metrics)
            metric_rows.append(metric_row)

    inference_df = pd.DataFrame(inference_rows)
    metrics_df = pd.DataFrame(metric_rows)

    save_dataframe_csv_xlsx(
        df=inference_df,
        csv_path=out_dir / "inference_results.csv",
        xlsx_path=out_dir / "inference_results.xlsx",
        sheet_name="inference_results",
    )

    save_dataframe_csv_xlsx(
        df=metrics_df,
        csv_path=out_dir / "metrics_image_level.csv",
        xlsx_path=out_dir / "metrics_image_level.xlsx",
        sheet_name="metrics_image_level",
    )

    numeric_cols = metrics_df.select_dtypes(include="number").columns

    summary_df = metrics_df[numeric_cols].agg(
        ["mean", "std", "median", "min", "max"]
    ).T.reset_index()

    summary_df = summary_df.rename(columns={"index": "metric"})

    save_dataframe_csv_xlsx(
        df=summary_df,
        csv_path=out_dir / "metrics_summary.csv",
        xlsx_path=out_dir / "metrics_summary.xlsx",
        sheet_name="metrics_summary",
    )

    print(f"Saved nnU-Net {split_name} outputs: {out_dir}")


def copy_checkpoint_summary(dataset_folder: str, output_root: Path):
    result_dataset_dir = NNUNET_RESULTS / dataset_folder

    rows = []

    for checkpoint_path in result_dataset_dir.rglob("checkpoint_best.pth"):
        rows.append(
            {
                "checkpoint_type": "best",
                "checkpoint_path": str(checkpoint_path),
            }
        )

    for checkpoint_path in result_dataset_dir.rglob("checkpoint_final.pth"):
        rows.append(
            {
                "checkpoint_type": "final",
                "checkpoint_path": str(checkpoint_path),
            }
        )

    if not rows:
        print(f"WARNING: No checkpoints found under {result_dataset_dir}")
        return

    df = pd.DataFrame(rows)

    save_dataframe_csv_xlsx(
        df=df,
        csv_path=output_root / "checkpoint_summary.csv",
        xlsx_path=output_root / "checkpoint_summary.xlsx",
        sheet_name="checkpoint_summary",
    )


def evaluate_dataset(dataset_cfg):
    dataset_name = dataset_cfg["dataset_name"]
    dataset_folder = dataset_cfg["dataset_folder"]
    output_name = dataset_cfg["output_name"]

    #Load dataset conf for proper multiclass output
    classes = dataset_cfg.get("classes", ["255"])
    raw_dataset_folder = NNUNET_RAW / dataset_folder

    conversion_df = load_conversion_report(
        raw_dataset_folder=raw_dataset_folder,
        dataset_name=dataset_name,
    )

    output_root = RESULTS_ROOT / output_name / MODEL_NAME / TRAINING_STATE
    output_root.mkdir(parents=True, exist_ok=True)

    all_images_tr_predictions = (
        NNUNET_EXPORTS
        / dataset_folder
        / f"all_imagesTr_predictions{NNUNET_EPOCH_STRING}"
    )

    test_predictions = (
        NNUNET_EXPORTS
        / dataset_folder
        / f"test_predictions{NNUNET_EPOCH_STRING}"
    )

    if not all_images_tr_predictions.exists():
        raise FileNotFoundError(f"Missing predictions: {all_images_tr_predictions}")

    if not test_predictions.exists():
        raise FileNotFoundError(f"Missing predictions: {test_predictions}")

    evaluate_split(
        dataset_name=dataset_name,
        conversion_df=conversion_df,
        prediction_folder=all_images_tr_predictions,
        output_root=output_root,
        split_name="val",
        classes=classes,
    )

    evaluate_split(
        dataset_name=dataset_name,
        conversion_df=conversion_df,
        prediction_folder=test_predictions,
        output_root=output_root,
        split_name="test",
        classes=classes,
    )

    copy_checkpoint_summary(
        dataset_folder=dataset_folder,
        output_root=output_root,
    )


def main():
    setup_nnunet_environment()

    for dataset_cfg in DATASETS:
        if "subconfigs" in dataset_cfg:
            subconfigs = make_subconfigs(dataset_cfg["subconfigs"])
        else:
            subconfigs = [{}]
        for subconfig in subconfigs:
            #Make a copy of the cfg so iterations can run properly
            cfg_copy = copy.deepcopy(dataset_cfg)
            edit_yaml(cfg_copy,subconfig)
            evaluate_dataset(cfg_copy)


if __name__ == "__main__":
    main()