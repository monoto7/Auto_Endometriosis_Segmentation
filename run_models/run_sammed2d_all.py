from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.runners.run_sammed2d_oracle import run_experiment
from src.evaluation.visualize_metrics import visualize_dataset_model_split
from src.utils.misc_utils import load_yaml
from src.utils.misc_utils import make_subconfigs

RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults")

#NOTE To be able to do multiple folds/class breakdowns, use the structure [Experiment config path, Subconfig path]
CONFIGS_TO_RUN = [
    #PROJECT_ROOT / "configs" / "experiments" / "enid_sammed2d_frozen_oracle.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_sammed2d_frozen_oracle.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_clean_sammed2d_frozen_oracle.yaml",
    [PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_sammed2D.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "SAM.yaml"],
    #PROJECT_ROOT / "configs" / "experiments" / "Fluoro_sammed2D.yaml",
]

DATASETS_TO_VISUALIZE = [
    #"ENID",
    #"GLENDA",
    #"GLENDA_clean",
    #"Fluoro",
    ["GynSurg",PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_sammed2D.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "SAM.yaml"],
    
]

SPLITS_TO_VISUALIZE = [
    #"val",
    #"test",
    "train",
]


def main():
    print("=" * 100)
    print("Running SAM-Med2D frozen oracle-prompt experiments")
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
        if isinstance(subconfig_path, Path):
            subconfigs = make_subconfigs(subconfig_path)
            print("\n" + "=" * 100)
            print(f"subconfigs generated: {len(subconfigs)}")
            print("=" * 100)
            for id, subconfig in enumerate(subconfigs):
                print("\n" + "=" * 100)
                print(f"running subconfig: {id} out of {len(subconfigs)} for config: {config_path}")
                print("=" * 100)
                run_experiment(str(config_path),subconfig)
        else:
            run_experiment(str(config_path))

    print("\nAll selected SAM-Med2D experiments finished.")

    print("\n" + "=" * 100)
    print("Visualizing SAM-Med2D metrics")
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
                            model_name="SamMed2D",
                            training_state="",
                            split=split,
                            preset_folder=exp_cfg["output_root"]
                        )
                    except Exception as error:
                        print(
                            f"WARNING: Visualization failed for "
                            f"{dataset[0]} | SamMed2D | {split} | {exp_cfg["output_root"]} |: {error}"
                        )
        else:
            for split in SPLITS_TO_VISUALIZE:
                try:
                    visualize_dataset_model_split(
                        results_root=RESULTS_ROOT,
                        dataset_name=dataset,
                        model_name="SamMed2D",
                        training_state="",
                        split=split,
                    )
                except Exception as error:
                    print(
                        f"WARNING: Visualization failed for "
                        f"{dataset} | SamMed2D | {split}: {error}"
                        )
    
    print("\nAll selected SAM-Med2D experiments and metric visualizations finished.")


if __name__ == "__main__":
    main()