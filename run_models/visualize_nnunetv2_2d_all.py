from pathlib import Path
import sys
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.visualize_metrics import visualize_dataset_model_split
from src.utils.misc_utils import make_subconfigs
from src.utils.misc_utils import edit_yaml
from src.utils.nnunet_env import (
    NNUNET_EPOCH_STRING
)

RESULTS_ROOT = Path(r"/data/m_meyer/AES/OrganSegmentationResults/")

DATASETS_TO_VISUALIZE = [
    #"ENID",
    #"GLENDA",
    #"GLENDA_clean",
    ["GynSurg","/GynSurg/{fold}/{class}/nnUNetV2_2D"+NNUNET_EPOCH_STRING+"/trained/",PROJECT_ROOT / "configs" / "experiments" / "GynSurg" / "SubConfigs" / "nnunet.yaml"]
]

SPLITS_TO_VISUALIZE = [
    "val",
    "test",
]


def main():
    for dataset_name in DATASETS_TO_VISUALIZE:
        #handling for dynamic string replacement, a little bit messy, could use some refining(Maybe just making edit_yaml support single strings)
        output_folder = None
        if isinstance(dataset_name,list):
            dataset_subconfigs=dataset_name[2]
            output_folder = str(RESULTS_ROOT) + dataset_name[1]
            dataset_name=dataset_name[0]
        if dataset_subconfigs is not None:
            subconfigs = make_subconfigs(dataset_subconfigs)
        else:
            subconfigs = [{}]
        for subconfig in subconfigs:
            #Make the root so further iterations run properly
            dataset_name_dict = {"dataset_name":copy.copy(dataset_name),"output_folder":copy.copy(output_folder)}
            edit_yaml(dataset_name_dict,subconfig)
            dataset_name_edited = dataset_name_dict["dataset_name"]
            output_folder_edited = dataset_name_dict["output_folder"]
            print(output_folder_edited)
            for split in SPLITS_TO_VISUALIZE:
                try:
                    visualize_dataset_model_split(
                        results_root=RESULTS_ROOT,
                        dataset_name=dataset_name_edited,
                        model_name=f"nnUNetV2_2D{NNUNET_EPOCH_STRING}",
                        training_state="trained",
                        split=split,
                        preset_folder=output_folder_edited
                    )
                except Exception as error:
                    print(
                        f"WARNING: Visualization failed for "
                        f"{dataset_name_edited} | nnUNetV2_2D | {split}: {error}"
                    )


if __name__ == "__main__":
    main()