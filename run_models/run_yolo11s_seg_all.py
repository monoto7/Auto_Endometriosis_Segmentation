from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.runners.run_yolo_seg import train_and_evaluate
from src.evaluation.visualize_metrics import visualize_dataset_model_split
from src.utils.misc_utils import load_yaml
from src.utils.misc_utils import make_subconfigs

RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

#NOTE To be able to do multiple folds/class breakdowns, use the structure [Experiment config path, Subconfig path]
CONFIGS_TO_RUN = [
    #PROJECT_ROOT / "configs" / "experiments" / "enid_yolo11s_seg_trained.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_yolo11s_seg_trained.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_clean_yolo11s_seg_trained.yaml",
    [PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_yolo11s_seg_trained.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "Trained.yaml"],
]

DATASETS_TO_VISUALIZE = [
    #"ENID",
    #"GLENDA",
    #"GLENDA_clean",
    ["GynSurg",PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_yolo11s_seg_trained.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "Trained.yaml"] 
]

SPLITS_TO_VISUALIZE = [
    "val",
    "test",
]


def main():
    print("=" * 100)
    print("Running YOLO11s-seg baseline experiments")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 100)

    for config in CONFIGS_TO_RUN:
        subconfig_path = None
        if isinstance(config,list):
            config_path = config[0]
            subconfig_path = config[1]
        else:
            config_path = config
        
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        print("\n" + "=" * 100)
        print(f"Running config: {config_path}")
        print("=" * 100)
        #if subconfigs exist, create an iterable structure from them
        if isinstance(subconfig_path, Path):
            subconfigs = make_subconfigs(subconfig_path)
            print("\n" + "=" * 100)
            print(f"subconfigs generated: {len(subconfigs)}")
            print("=" * 100)
            for id, subconfig in enumerate(subconfigs):
                print("\n" + "=" * 100)
                print(f"running subconfig: {id+1} out of {len(subconfigs)} for config: {config_path}")
                print("=" * 100)
                train_and_evaluate(str(config_path),subconfig)
        else:
            train_and_evaluate(str(config_path))

    print("\nAll selected YOLO11s-seg experiments finished.")

    print("\n" + "=" * 100)
    print("Visualizing YOLO11s-seg metrics")
    print("=" * 100)

    for dataset in DATASETS_TO_VISUALIZE:
        if isinstance(dataset,list):
            config_path = dataset[1]
            subconfig_path = dataset[2]

            subconfigs = make_subconfigs(subconfig_path)

            for id, subconfig in enumerate(subconfigs):
                exp_cfg = load_yaml(str(config_path), subconfig)
                for split in SPLITS_TO_VISUALIZE:
                    try:
                        visualize_dataset_model_split(
                            results_root=RESULTS_ROOT,
                            dataset_name=dataset[0],
                            model_name="YOLO11s_seg",
                            training_state="trained",
                            split=split,
                            preset_folder=exp_cfg["output_root"]
                        )
                    except Exception as error:
                        print(
                            f"WARNING: Visualization failed for "
                            f"{dataset[0]} | YOLO11s_seg | {split} | {exp_cfg["output_root"]} |: {error}"
                        )
        else:
            for split in SPLITS_TO_VISUALIZE:
                try:
                    visualize_dataset_model_split(
                        results_root=RESULTS_ROOT,
                        dataset_name=dataset,
                        model_name="YOLO11s_seg",
                        training_state="trained",
                        split=split,
                    )
                except Exception as error:
                    print(
                        f"WARNING: Visualization failed for "
                        f"{dataset} | YOLO11s_seg | {split}: {error}"
                    )
    print("\nAll selected YOLO11s-seg experiments and visualizations finished.")


if __name__ == "__main__":
    main()