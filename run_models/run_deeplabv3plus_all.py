from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.runners.run_deeplabv3plus import train_and_evaluate
from src.evaluation.visualize_metrics import visualize_dataset_model_split
from src.utils.misc_utils import load_yaml
from src.utils.misc_utils import make_subconfigs


# uses baseline venv

RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

#NOTE To be able to do multiple folds/class breakdowns, use the structure [Experiment config path, Subconfig path]
CONFIGS_TO_RUN = [
    #PROJECT_ROOT / "configs" / "experiments" / "enid_deeplabv3plus_trained.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_deeplabv3plus_trained.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_clean_deeplabv3plus_trained.yaml",
    [PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_deeplabv3plus_trained.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "Trained.yaml"]
]

# Debug: run only ENID
# CONFIGS_TO_RUN = [
#     PROJECT_ROOT / "configs" / "experiments" / "enid_deeplabv3plus_trained.yaml",
# ]

# Debug: run only original GLENDA
# CONFIGS_TO_RUN = [
#     PROJECT_ROOT / "configs" / "experiments" / "glenda_deeplabv3plus_trained.yaml",
# ]

# Debug: run only cleaned GLENDA
# CONFIGS_TO_RUN = [
#     PROJECT_ROOT / "configs" / "experiments" / "glenda_clean_deeplabv3plus_trained.yaml",
# ]

DATASETS_TO_VISUALIZE = [
    #"ENID",
    #"GLENDA",
    #"GLENDA_clean",
    ["GynSurg",PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_deeplabv3plus_trained.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "Trained.yaml"]
]

SPLITS_TO_VISUALIZE = [
    "val",
    "test",
]


def main():
    print("=" * 100)
    print("Running DeepLabV3Plus baseline experiments")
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
    

    print("\nAll selected DeepLabV3Plus experiments finished.")

    print("\n" + "=" * 100)
    print("Visualizing DeepLabV3Plus metrics")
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
                            model_name="DeepLabV3Plus",
                            training_state="trained",
                            split=split,
                            preset_folder=exp_cfg["output_root"]
                        )
                    except Exception as error:
                        print(
                            f"WARNING: Visualization failed for "
                            f"{dataset[0]} | DeepLabV3Plus | {split} | {exp_cfg["output_root"]} |: {error}"
                        )
        else:
            for split in SPLITS_TO_VISUALIZE:
                try:
                    visualize_dataset_model_split(
                        results_root=RESULTS_ROOT,
                        dataset_name=dataset,
                        model_name="DeepLabV3Plus",
                        training_state="trained",
                        split=split,
                    )
                except Exception as error:
                    print(
                        f"WARNING: Visualization failed for "
                        f"{dataset} | DeepLabV3Plus | {split}: {error}"
                    )

    print("\nAll selected DeepLabV3Plus experiments and visualizations finished.")


if __name__ == "__main__":
    main()