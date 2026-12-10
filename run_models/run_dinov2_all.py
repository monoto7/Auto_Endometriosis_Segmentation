from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.runners.run_dinov2 import train_and_evaluate
from src.evaluation.visualize_metrics import visualize_dataset_model_split


RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

#NOTE To be able to do multiple folds/class breakdowns, use the structure [Experiment config path, Subconfig path]
CONFIGS_TO_RUN = [
    [PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_dinov2_trained.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "Trained.yaml"],
]

#NOTE to be able to visualize mutliple fold/class breakdowns, use the structure [Dataset name, Experiment config path, Subconfig path]
DATASETS_TO_VISUALIZE = [
    "GynSurg",
]

SPLITS_TO_VISUALIZE = [
    "val",
    "test",
]


def main():
    print("=" * 100)
    print("Running DinoV2 baseline experiments")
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
                print(f"running subconfig: {id} out of {len(subconfigs)} for config: {config_path}")
                print("=" * 100)
                train_and_evaluate(str(config_path),subconfig)
        else:
            train_and_evaluate(str(config_path))

    print("\nAll selected DinoV2 experiments finished.")

    print("\n" + "=" * 100)
    print("Visualizing DinoV2 metrics")
    print("=" * 100)

    for dataset_name in DATASETS_TO_VISUALIZE:
        for split in SPLITS_TO_VISUALIZE:
            try:
                visualize_dataset_model_split(
                    results_root=RESULTS_ROOT,
                    dataset_name=dataset_name,
                    model_name="DinoV2",
                    training_state="trained",
                    split=split,
                )
            except Exception as error:
                print(
                    f"WARNING: Visualization failed for "
                    f"{dataset_name} | DinoV2 | {split}: {error}"
                )

    print("\nAll selected DinoV2 experiments and visualizations finished.")


if __name__ == "__main__":
    main()