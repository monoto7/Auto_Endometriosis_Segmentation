from transformers import Dinov2Config, Dinov2Model

def build_dinov2_model(
    pretrained_model_name: str = "facebook/dinov2-base",
    num_labels: int = 1,
):
    config = Dinov2Config()

    config.num_labels = num_labels
    config.id2label = {0: "lesion"}
    config.label2id = {"lesion": 0}
    model = Dinov2Model.from_pretrained(
        pretrained_model_name,
        config=config,
        ignore_mismatched_sizes=True,
    )

    return model