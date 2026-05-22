"""Export best_hero.pt to ONNX for use in the HF Space without PyTorch class definitions.

Run once from the multi-agent/ directory:
    python export_onnx.py

Produces: outputs/best_hero.onnx
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from networks.policy_value_network import PolicyNet

# ── Exact architecture from outputs/config_snapshot.yaml ──────────────────────
OBS_DIM    = 84   # base_obs_dim(54) + showdown_feature_dim(6 players) = 54 + 30
ACTION_DIM = 5
HIDDEN     = [128, 128]
LAYER_NORM = True

CHECKPOINT = Path(__file__).parent / "outputs" / "best_hero.pt"
OUTPUT     = Path(__file__).parent / "outputs" / "best_hero.onnx"

# ── Load weights ───────────────────────────────────────────────────────────────
ckpt = torch.load(CHECKPOINT, map_location="cpu")
state_dict = ckpt.get("policy_state_dict", ckpt)

policy = PolicyNet(
    input_dim=OBS_DIM,
    output_dim=ACTION_DIM,
    hidden_layers=HIDDEN,
    use_layer_norm=LAYER_NORM,
)
policy.load_state_dict(state_dict)
policy.eval()

# ── Export ─────────────────────────────────────────────────────────────────────
dummy = torch.zeros(1, OBS_DIM)
torch.onnx.export(
    policy,
    dummy,
    str(OUTPUT),
    input_names=["obs"],
    output_names=["logits"],
    dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    dynamo=False,   # use the stable legacy exporter
)
print(f"Exported → {OUTPUT}")
print(f"Input  : obs  shape (batch, {OBS_DIM})")
print(f"Output : logits shape (batch, {ACTION_DIM})")
