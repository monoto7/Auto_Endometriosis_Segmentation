from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.runners.run_surgisam2_oracle import run_experiment
from src.evaluation.visualize_metrics import visualize_dataset_model_split
from src.utils.misc_utils import load_yaml
from src.utils.misc_utils import make_subconfigs

# ============================================================
# Run frozen SurgiSAM2 oracle-prompt experiments
# uses SAM2 Venv and checkpoints
# ============================================================

RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

#NOTE to be able to visualize mutliple fold/class breakdowns, use the structure [Dataset name, Experiment config path, Subconfig path]
CONFIGS_TO_RUN = [
    #PROJECT_ROOT / "configs" / "experiments" / "enid_surgisam2_frozen_oracle.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_surgisam2_frozen_oracle.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "glenda_clean_surgisam2_frozen_oracle.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "UDUreter" / "UDUreter_SurgiSam2.yaml",
    #PROJECT_ROOT / "configs" / "experiments" / "Fluoro_Surgisam2.yaml",
    [PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_SurgiSam2.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "SAM.yaml"],
    
]


DATASETS_TO_VISUALIZE = [
    #"ENID",
    #"GLENDA",
    #"GLENDA_clean",
    #"UDUreter",
    #"Fluoro",
    ["GynSurg",PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "GynSurg_SurgiSam2.yaml", PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "SAM.yaml"],
]

SPLITS_TO_VISUALIZE = [
    "val",
    #"test",
    #"train"
]


def main():
    print("=" * 100)
    print("Running SurgiSAM2 frozen oracle-prompt experiments")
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
                run_experiment(str(config_path),subconfig)
        else:
            run_experiment(str(config_path))
    

    print("\nAll selected SurgiSAM2 experiments finished.")

    print("\n" + "=" * 100)
    print("Visualizing SurgiSAM2 metrics")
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
                            model_name="SurgiSam",
                            training_state="",
                            split=split,
                            preset_folder=exp_cfg["output_root"]
                        )
                    except Exception as error:
                        print(
                            f"WARNING: Visualization failed for "
                            f"{dataset[0]} | SurgiSam | {split} | {exp_cfg["output_root"]} |: {error}"
                        )
        else:
            for split in SPLITS_TO_VISUALIZE:
                try:
                    visualize_dataset_model_split(
                        results_root=RESULTS_ROOT,
                        dataset_name=dataset,
                        model_name="SurgiSam",
                        training_state="",
                        split=split,
                    )
                except Exception as error:
                    print(
                        f"WARNING: Visualization failed for "
                        f"{dataset} | SurgiSam | {split}: {error}"
                        )

    print("\nAll selected SurgiSAM2 experiments and metric visualizations finished.")


if __name__ == "__main__":
    main()