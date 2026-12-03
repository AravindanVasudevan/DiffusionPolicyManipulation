import torch
import torch.nn as nn

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


BASE = "lerobot/smolvla_base"
IMAGE_KEY, STATE_KEY = "observation.images.camera1", "observation.state"
INPUT_FEATURES = {
    IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
    STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(13,)),
}
OUTPUT_FEATURES = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}

class Policy(nn.Module):
    """stats given  -> start fine-tuning from smolvla_base with our features + our normalization stats.
       stats None   -> load one of our checkpoints (features, stats, tokenizer saved with it)."""

    def __init__(self, path: str = BASE, stats: dict | None = None, device: str = "cuda"):
        super().__init__()
        self.model = SmolVLAPolicy.from_pretrained(path)
        if stats is not None:
            self.model.config.input_features = INPUT_FEATURES
            self.model.config.output_features = OUTPUT_FEATURES
            self.model.config.device = device
            self.preprocess, self.postprocess = make_pre_post_processors(self.model.config, dataset_stats=stats)
        else:
            self.preprocess, self.postprocess = make_pre_post_processors(
                self.model.config, pretrained_path=path,
                preprocessor_overrides={"device_processor": {"device": device}})
        self.model.to(device)
        self.chunk_size = self.model.config.chunk_size

        # Unfreeze the SigLIP vision encoder; the rest of the VLM (connector, text model) stays frozen.
        # Done on every load: train_expert_only=True re-freezes the whole VLM when a checkpoint is built.
        self.model.config.freeze_vision_encoder = False
        self.model.model.vlm_with_expert.freeze_vision_encoder = False
        for p in self.vision_encoder.parameters():
            p.requires_grad = True

    @property
    def vision_encoder(self) -> nn.Module:
        return self.model.model.vlm_with_expert.get_vlm_model().vision_model

    def param_groups(self, lr: float, vision_lr_scale: float = 0.1) -> list[dict]:
        """Action expert + projections at lr, vision encoder at lr * vision_lr_scale."""

        vision_ids = {id(p) for p in self.vision_encoder.parameters()}
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        return [
            {"params": [p for p in trainable if id(p) not in vision_ids], "lr": lr},
            {"params": [p for p in trainable if id(p) in vision_ids], "lr": lr * vision_lr_scale},
        ]

    def forward(self, batch: dict) -> torch.Tensor:
        """Raw dataset batch -> flow-matching loss."""
        
        batch = self.preprocess(batch)
        batch["actions_id_pad"] = batch["action_is_pad"]
        loss, _ = self.model.forward(batch)
        return loss

    @torch.no_grad()
    def sample_actions(self, obs: dict, tasks: list[str]) -> torch.Tensor:
        """Env obs (N envs) + task strings -> un-normalized action chunk (N, 50, 8) on the env device."""
        
        frame = {
            STATE_KEY: torch.cat([obs["joint_pos"], obs["ee_pos"], obs["grasping"]], -1).float(),
            IMAGE_KEY: obs["image"][..., :3].permute(0, 3, 1, 2).float() / 255.0,
            "task": tasks,
        }
        chunk = self.model.predict_action_chunk(self.preprocess(frame))
        return self.postprocess(chunk).to(obs["joint_pos"].device)

    def save(self, path: str):
        
        self.model.save_pretrained(path)
        self.preprocess.save_pretrained(path)
        self.postprocess.save_pretrained(path)