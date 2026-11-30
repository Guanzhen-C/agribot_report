"""SmolVLA continuous flow with a learned chassis-RGB spatial residual."""

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from .continuous_chunk import HORIZON, SCHEMA
from .continuous_rgb_grounding import RGBGrounding, SCHEMA as RGB_SCHEMA
from .continuous_smolvla import BASE_REVISION, ContinuousSmolVLA


RESIDUAL_SCHEMA = "lite6-chassis-grounded-state-prefix-v1"


def condition_prefix(prefix, residual):
    if prefix.ndim != 3 or residual.shape != prefix[:, -1].shape:
        raise ValueError("The learned visual residual must match the final measured-state token")
    return torch.cat((prefix[:, :-1], (prefix[:, -1] + residual.to(prefix))[:, None]), dim=1)


class ChassisGroundedVLA(ContinuousSmolVLA):
    def __init__(self, device, horizon=HORIZON, *, encoder=None):
        super().__init__(device, horizon)
        model = self.policy.model
        if model.prefix_length != 0 or self.policy.config.empty_cameras != 0 or len(self.actor.cameras) != 2:
            raise ValueError("Expected one terminal measured-state token and two native RGB views")
        self.grounding = RGBGrounding().to(device).eval().requires_grad_(False)
        if encoder is not None:
            with safe_open(encoder, framework="pt") as raw:
                if (raw.metadata() or {}).get("schema") != RGB_SCHEMA:
                    raise ValueError("The spatial encoder schema does not match actual mobile RGB")
            self.grounding.load_state_dict(load_file(encoder, device=str(self.actor.device)))
        self.scene_projection = nn.Linear(5, model.state_proj.out_features, bias=False, device=device)
        nn.init.zeros_(self.scene_projection.weight)
        self.native_embed = model.embed_prefix
        model.embed_prefix = self.embed_prefix

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        prefix, mask, attention = self.native_embed(images, img_masks, lang_tokens, lang_masks, state=state)
        if len(images) != 2 or state.ndim != 2:
            raise ValueError("Grounding takes exactly the mounted RGB views and measured robot state")
        with torch.no_grad():
            camera = torch.ones(len(state), device=state.device, dtype=torch.long)
            visual = self.grounding.readout(self.grounding.map(images[1].float(), camera))
        cue = self.scene_projection(visual)
        cue = cue*img_masks[1][:, None].to(cue)
        return condition_prefix(prefix, cue), mask, attention

    def trainable(self):
        return [*self.actor.weights.values(), *self.scene_projection.parameters()]

    def all_weights(self):
        return dict(self.actor.weights) | {
            f"spatial_encoder.{name}": value for name, value in self.grounding.state_dict().items()
        } | {"spatial_projection.weight": self.scene_projection.weight}

    def restore_action_reference(self, checkpoint):
        super().restore(checkpoint)

    def checkpoint(self, output):
        weights = {name: value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                   for name, value in self.all_weights().items()}
        save_file(weights, output, metadata=dict(base_revision=BASE_REVISION, schema=SCHEMA,
                  horizon=str(self.horizon), view_order="wrist,overview", visual_residual=RESIDUAL_SCHEMA))

    def restore(self, path):
        with safe_open(path, framework="pt") as file:
            meta = file.metadata() or {}
        if (meta.get("schema"), meta.get("base_revision"), meta.get("horizon"), meta.get("view_order"),
                meta.get("visual_residual")) != (SCHEMA, BASE_REVISION, str(self.horizon),
                                               "wrist,overview", RESIDUAL_SCHEMA):
            raise ValueError("Incompatible grounded continuous action checkpoint")
        values = load_file(path, device=str(self.actor.device))
        targets = self.all_weights()
        if values.keys() != targets.keys():
            raise ValueError("The checkpoint does not match the native expert and RGB residual")
        with torch.no_grad():
            for name, value in targets.items():
                value.copy_(values[name])

    def disconnect(self):
        self.policy.model.embed_prefix = self.native_embed
