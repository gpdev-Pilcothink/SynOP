"""SynOP Zero-NumPy Python Example 06:
Offline Training & Cross-Engine Model Export for Unreal Engine 5 and Unity.

Trains real 2-layer MLP policies and a lightweight 4x4 RGB vision classifier using
pure `synop` (ZERO NumPy, ZERO PyTorch), then exports 4 ready-to-serve artifacts in
the unified `[Out, In]` schema shared by UE5 (`FSynopLinearPolicyModel`,
`FSynopTrainedArtifactStore`, `USynopCameraVisionComponent`) and Unity
(`SynopLinearPolicyModel`, `SynopTrainedArtifactStore`, `SynopTextureClassifier`):

  1. `npc_policy_v1.safetensors`       — base 2-layer steering MLP + `obs_mean` / `obs_inv_std`
  2. `npc_policy_v2_patch.safetensors` — fine-tuned v2 weights + output-layer LoRA (`lora_a`, `lora_b`, `lora_scale=0.5`)
  3. `npc_policy_v1.gguf`              — GGUF v3 dense F32 archive with SynOP metadata
  4. `vision_classifier_v1.safetensors`— 3-class 4x4 RGB NCHW classifier (`obs_dim=48`, `hidden_dim=16`, `action_dim=3`)
  5. `reference_eval.json`             — deterministic reference observations, logits, and argmax for cross-engine bit-parity

Run:
    CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py --out-dir target/game-engine-models
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import synop
from synop import io, nn, optim

OBS_DIM = 8
HIDDEN_DIM = 16
ACTION_DIM = 4
LORA_RANK = 4
LORA_SCALE = 0.5
ACTION_NAMES = ["forward", "left", "right", "brake"]

VISION_CHANNELS = 3
VISION_HEIGHT = 4
VISION_WIDTH = 4
VISION_OBS_DIM = VISION_CHANNELS * VISION_HEIGHT * VISION_WIDTH
VISION_HIDDEN_DIM = 16
VISION_NUM_CLASSES = 3
VISION_CLASS_NAMES = ["red", "green", "blue"]

# Fixed deterministic observations shared across Python, UE5 C++20, and Unity C# parity checks.
FIXED_TEST_CASES: list[tuple[str, list[float]]] = [
    ("cruise_flank_probe", [0.8, 0.1, -0.2, 0.0, 0.5, -0.1, 0.2, 0.9]),
    ("hazard_brake_probe", [-0.8, -0.2, -0.3, 0.85, 0.05, -0.55, 0.88, -0.45]),
]

# Base centroids for the 4 synthetic NPC steering classes:
# [front_clear, left_clear, right_clear, speed, goal_dx, goal_dy, hazard_prox, stamina]
STEERING_CENTROIDS_V1: list[list[float]] = [
    [0.82, 0.10, -0.15, 0.05, 0.42, -0.08, 0.18, 0.88],   # 0: forward
    [-0.20, 0.88, -0.75, 0.25, -0.82, 0.30, 0.20, 0.40],  # 1: left
    [-0.18, -0.75, 0.88, 0.25, 0.82, 0.32, 0.18, 0.45],   # 2: right
    [-0.85, -0.25, -0.32, 0.88, 0.02, -0.58, 0.90, -0.48],  # 3: brake
]


class SteeringPolicyMlp(nn.Module):
    """2-layer ReLU MLP steering policy matching UE5/Unity `[Out, In]` schema."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int,
        action_dim: int,
        *,
        seed_w1: int = 11,
        seed_w2: int = 17,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim, bias=True, seed=seed_w1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, action_dim, bias=True, seed=seed_w2)

    def forward(self, x: synop.Tensor) -> synop.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


class SteeringPolicyLoraPatch(nn.Module):
    """2-layer ReLU MLP + output-layer LoRA adapter (`lora_a`, `lora_b`, `lora_scale`)."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int,
        action_dim: int,
        lora_rank: int,
        lora_scale: float = LORA_SCALE,
        *,
        seed_w1: int = 23,
        seed_w2: int = 29,
        seed_lora_a: int = 41,
        seed_lora_b: int = 43,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim, bias=True, seed=seed_w1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, action_dim, bias=True, seed=seed_w2)
        self.lora_a = nn.Linear(hidden_dim, lora_rank, bias=False, seed=seed_lora_a)
        self.lora_b = nn.Linear(lora_rank, action_dim, bias=False, seed=seed_lora_b)
        self.lora_scale = float(lora_scale)

    def load_base_from(self, base_model: SteeringPolicyMlp) -> None:
        self.fc1.set_weight(_copy_tensor(base_model.fc1.weight))
        if base_model.fc1.bias is not None:
            self.fc1.set_bias(_copy_tensor(base_model.fc1.bias))
        self.fc2.set_weight(_copy_tensor(base_model.fc2.weight))
        if base_model.fc2.bias is not None:
            self.fc2.set_bias(_copy_tensor(base_model.fc2.bias))

    def forward(self, x: synop.Tensor) -> synop.Tensor:
        h = self.relu(self.fc1(x))
        base = self.fc2(h)
        delta = self.lora_b(self.lora_a(h))
        if self._should_track(x):
            tape = self.engine.ensure_tape(device=self.fc1.weight_param.device)
            if hasattr(tape, "scale"):
                scaled = tape.scale(delta, self.lora_scale)
            else:
                batch_size = int(delta.shape[0])
                out_dim = int(delta.shape[1])
                scale_tensor = synop.Tensor.from_list(
                    [self.lora_scale] * (batch_size * out_dim),
                    [batch_size, out_dim],
                )
                scaled = tape.mul(delta, tape.leaf(scale_tensor, requires_grad=False))
            return tape.add(base, scaled)
        batch_size = int(delta.shape[0])
        out_dim = int(delta.shape[1])
        scale_tensor = synop.Tensor.from_list(
            [self.lora_scale] * (batch_size * out_dim),
            [batch_size, out_dim],
        )
        return base.add(delta.mul(scale_tensor))


def make_steering_dataset(
    count: int,
    seed: int,
    *,
    v2_flank_patch: bool = False,
) -> tuple[list[list[float]], list[int]]:
    """Generate deterministic 8-D steering observations for 4 navigation actions."""
    rng = synop.PhiloxRng(seed, synop.RngDomain.DATA_SHUFFLE)
    samples: list[list[float]] = []
    labels: list[int] = []

    for i in range(count):
        cls = i % ACTION_DIM
        centroid = list(STEERING_CENTROIDS_V1[cls])

        # In v2 patch mode, high lateral goal offset during cruise shifts forward -> right flank.
        if v2_flank_patch and cls == 0:
            # Clear forward examples stay centered around small goal_dx.
            centroid[4] = 0.0
        elif v2_flank_patch and cls == 2 and (i // ACTION_DIM) % 2 == 1:
            # Teach v2 LoRA patch to steer right when cruise-like probe has strong +goal_dx.
            centroid = [0.78, 0.12, -0.18, 0.02, 0.52, -0.08, 0.20, 0.88]

        row: list[float] = []
        for d in range(OBS_DIM):
            noise = (rng.next_unit_f32() - 0.5) * 0.28
            row.append(centroid[d] + noise)
        samples.append(row)
        labels.append(cls)

    return samples, labels


def compute_obs_stats(samples: list[list[float]]) -> tuple[list[float], list[float]]:
    """Compute per-feature mean and inverse standard deviation using pure Python math."""
    n = len(samples)
    if n == 0:
        raise ValueError("samples must be non-empty")
    dim = len(samples[0])
    means = [0.0] * dim
    for row in samples:
        for d in range(dim):
            means[d] += row[d]
    means = [m / n for m in means]

    vars_ = [0.0] * dim
    for row in samples:
        for d in range(dim):
            diff = row[d] - means[d]
            vars_[d] += diff * diff

    inv_stds = [1.0 / max(math.sqrt(v / n), 1e-5) for v in vars_]
    return means, inv_stds


def standardize_rows(
    rows: list[list[float]],
    obs_mean: list[float],
    obs_inv_std: list[float],
) -> list[list[float]]:
    return [
        [(row[d] - obs_mean[d]) * obs_inv_std[d] for d in range(len(obs_mean))]
        for row in rows
    ]


def flatten_batch(rows: list[list[float]], feat_dim: int) -> synop.Tensor:
    flat: list[float] = []
    for row in rows:
        flat.extend(row)
    return synop.Tensor.from_list(flat, [len(rows), feat_dim])


def argmax_index(values: list[float]) -> int:
    best_idx = 0
    best_val = values[0]
    for i in range(1, len(values)):
        if values[i] > best_val:
            best_val = values[i]
            best_idx = i
    return best_idx


def evaluate_classifier(
    model: nn.Module,
    rows: list[list[float]],
    labels: list[int],
    feat_dim: int,
    num_classes: int,
    batch_size: int = 64,
) -> float:
    correct = 0
    model.eval()
    with synop.no_grad():
        for start in range(0, len(rows), batch_size):
            xb = flatten_batch(rows[start : start + batch_size], feat_dim)
            yb = labels[start : start + batch_size]
            logits = model(xb).tolist()
            for row_idx, target in enumerate(yb):
                row = logits[row_idx * num_classes : (row_idx + 1) * num_classes]
                if argmax_index(row) == target:
                    correct += 1
    model.train()
    return correct / max(1, len(rows))


def train_classifier(
    model: nn.Module,
    train_x: list[list[float]],
    train_y: list[int],
    eval_x: list[list[float]],
    eval_y: list[int],
    *,
    feat_dim: int,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed_base: int,
    label: str,
) -> float:
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    total_steps = epochs * steps_per_epoch
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.CosineWarmupScheduler(
        base_lr=lr,
        min_lr=lr * 0.1,
        warmup_steps=max(2, steps_per_epoch // 2),
        total_steps=total_steps,
    )

    global_step = 0
    final_acc = 0.0
    model.train()
    with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject") as eng:
        for epoch in range(1, epochs + 1):
            indices = io.build_sample_indices(len(train_x), shuffle=True, seed=seed_base + epoch)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, len(indices), batch_size):
                batch_ids = indices[start : start + batch_size]
                xb = flatten_batch([train_x[idx] for idx in batch_ids], feat_dim)
                yb = synop.Tensor.from_u32_list(
                    [train_y[idx] for idx in batch_ids],
                    [len(batch_ids)],
                )

                optimizer.set_lr(scheduler.lr_at(global_step))
                optimizer.zero_grad()
                logits = model(xb)
                loss = nn.functional.cross_entropy(logits, yb)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
                global_step += 1

            final_acc = evaluate_classifier(model, eval_x, eval_y, feat_dim, num_classes)
            if epoch == 1 or epoch == epochs:
                print(
                    f"[{label}] epoch {epoch}/{epochs} "
                    f"loss={epoch_loss / max(1, n_batches):.4f} "
                    f"eval_acc={final_acc * 100:.1f}% steps={eng.step_count}"
                )

        if eng.skipped_non_finite != 0:
            raise RuntimeError(f"{label} encountered non-finite gradients: {eng.skipped_non_finite}")

    return final_acc


def make_vision_dataset(count: int, seed: int) -> tuple[list[list[float]], list[int]]:
    """Generate deterministic 4x4 RGB NCHW [3, 4, 4] -> 48-D images for 3 color classes."""
    rng = synop.PhiloxRng(seed, synop.RngDomain.DATA_SHUFFLE)
    plane_len = VISION_HEIGHT * VISION_WIDTH
    images: list[list[float]] = []
    labels: list[int] = []

    for i in range(count):
        cls = i % VISION_NUM_CLASSES
        pixels = [0.0] * VISION_OBS_DIM
        for ch in range(VISION_CHANNELS):
            base = 0.85 if ch == cls else 0.12
            offset = ch * plane_len
            for p in range(plane_len):
                jitter = (rng.next_unit_f32() - 0.5) * 0.22
                pixels[offset + p] = max(0.0, min(1.0, base + jitter))
        images.append(pixels)
        labels.append(cls)

    return images, labels


def infer_single_policy(
    model: nn.Module,
    raw_obs: list[float],
    obs_mean: list[float],
    obs_inv_std: list[float],
) -> tuple[list[float], int]:
    norm_obs = [(raw_obs[d] - obs_mean[d]) * obs_inv_std[d] for d in range(len(obs_mean))]
    model.eval()
    with synop.no_grad():
        xb = synop.Tensor.from_list(norm_obs, [1, len(norm_obs)])
        logits = [float(v) for v in model(xb).tolist()]
    if not all(math.isfinite(v) for v in logits):
        raise RuntimeError("Non-finite logits detected during reference inference")
    return logits, argmax_index(logits)


def _copy_tensor(tensor: synop.Tensor) -> synop.Tensor:
    """Create an independent F32 copy so subsequent optimizer steps cannot alias exported weights."""
    return synop.Tensor.from_list([float(v) for v in tensor.tolist()], list(tensor.shape))


def _forward_exported_bundle(
    bundle: dict[str, synop.Tensor],
    raw_obs: list[float],
) -> list[float]:
    """Reference forward pass directly from reloaded Safetensors weights (matching UE5 & Unity)."""
    obs = list(raw_obs)
    if "obs_mean" in bundle and "obs_inv_std" in bundle:
        mean = [float(v) for v in bundle["obs_mean"].tolist()]
        inv_std = [float(v) for v in bundle["obs_inv_std"].tolist()]
        obs = [(obs[i] - mean[i]) * inv_std[i] for i in range(len(obs))]

    w1_shape = list(bundle["w1"].shape)
    w2_shape = list(bundle["w2"].shape)
    hidden_dim, obs_dim = int(w1_shape[0]), int(w1_shape[1])
    action_dim = int(w2_shape[0])
    w1 = [float(v) for v in bundle["w1"].tolist()]
    b1 = [float(v) for v in bundle["b1"].tolist()]
    w2 = [float(v) for v in bundle["w2"].tolist()]
    b2 = [float(v) for v in bundle["b2"].tolist()]

    h = [
        max(0.0, b1[r] + sum(obs[c] * w1[r * obs_dim + c] for c in range(obs_dim)))
        for r in range(hidden_dim)
    ]
    logits = [
        b2[r] + sum(h[c] * w2[r * hidden_dim + c] for c in range(hidden_dim))
        for r in range(action_dim)
    ]

    if "lora_a" in bundle and "lora_b" in bundle:
        lora_a = [float(v) for v in bundle["lora_a"].tolist()]
        lora_b = [float(v) for v in bundle["lora_b"].tolist()]
        lora_rank = int(bundle["lora_a"].shape[0])
        scale = float(bundle["lora_scale"].tolist()[0]) if "lora_scale" in bundle else 1.0
        low_rank = [
            sum(h[c] * lora_a[r * hidden_dim + c] for c in range(hidden_dim))
            for r in range(lora_rank)
        ]
        for a in range(action_dim):
            delta = sum(low_rank[r] * lora_b[a * lora_rank + r] for r in range(lora_rank))
            logits[a] += delta * scale
    return logits


def assert_all_finite_tensors(tensors: dict[str, synop.Tensor]) -> None:
    for name, tensor in tensors.items():
        vals = tensor.tolist()
        if not all(math.isfinite(float(v)) for v in vals):
            raise RuntimeError(f"Non-finite value detected in exported tensor '{name}'")


def export_all_artifacts(out_dir: Path) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== SynOP Cross-Engine Train & Export "
        f"(version={synop.__version__}, out_dir={out_dir}) ==="
    )

    # -------------------------------------------------------------------------
    # 1. Train NPC Steering Policy v1 (2-layer MLP + observation standardization)
    # -------------------------------------------------------------------------
    tr_v1_raw, tr_v1_y = make_steering_dataset(480, seed=101, v2_flank_patch=False)
    ev_v1_raw, ev_v1_y = make_steering_dataset(160, seed=202, v2_flank_patch=False)
    obs_mean, obs_inv_std = compute_obs_stats(tr_v1_raw)

    tr_v1_x = standardize_rows(tr_v1_raw, obs_mean, obs_inv_std)
    ev_v1_x = standardize_rows(ev_v1_raw, obs_mean, obs_inv_std)

    policy_v1 = SteeringPolicyMlp(OBS_DIM, HIDDEN_DIM, ACTION_DIM, seed_w1=11, seed_w2=17)
    v1_acc = train_classifier(
        policy_v1,
        tr_v1_x,
        tr_v1_y,
        ev_v1_x,
        ev_v1_y,
        feat_dim=OBS_DIM,
        num_classes=ACTION_DIM,
        epochs=18,
        batch_size=32,
        lr=0.02,
        seed_base=1000,
        label="npc_policy_v1",
    )
    if v1_acc < 0.90:
        raise RuntimeError(f"npc_policy_v1 accuracy below 90%: {v1_acc * 100:.1f}%")

    # Export 1: npc_policy_v1.safetensors ([Out, In] unified UE5/Unity schema)
    assert policy_v1.fc1.bias is not None and policy_v1.fc2.bias is not None
    t_obs_mean = synop.Tensor.from_list(obs_mean, [OBS_DIM])
    t_obs_inv_std = synop.Tensor.from_list(obs_inv_std, [OBS_DIM])
    v1_tensors = {
        "w1": _copy_tensor(policy_v1.fc1.weight),
        "b1": _copy_tensor(policy_v1.fc1.bias),
        "w2": _copy_tensor(policy_v1.fc2.weight),
        "b2": _copy_tensor(policy_v1.fc2.bias),
        "obs_mean": t_obs_mean,
        "obs_inv_std": t_obs_inv_std,
    }
    assert_all_finite_tensors(v1_tensors)
    v1_path = out_dir / "npc_policy_v1.safetensors"
    io.save_safetensors(
        str(v1_path),
        v1_tensors,
        {
            "exporter": "synop-python-zero-numpy",
            "model_kind": "npc_policy",
            "policy_version": "v1",
            "layout": "out_in",
        },
    )

    # -------------------------------------------------------------------------
    # 2. Train NPC Steering Policy v2 Patch (base + output-layer LoRA)
    # -------------------------------------------------------------------------
    tr_v2_raw, tr_v2_y = make_steering_dataset(480, seed=303, v2_flank_patch=True)
    ev_v2_raw, ev_v2_y = make_steering_dataset(160, seed=404, v2_flank_patch=True)
    tr_v2_x = standardize_rows(tr_v2_raw, obs_mean, obs_inv_std)
    ev_v2_x = standardize_rows(ev_v2_raw, obs_mean, obs_inv_std)

    policy_v2 = SteeringPolicyLoraPatch(
        OBS_DIM,
        HIDDEN_DIM,
        ACTION_DIM,
        LORA_RANK,
        lora_scale=LORA_SCALE,
        seed_w1=23,
        seed_w2=29,
        seed_lora_a=41,
        seed_lora_b=43,
    )
    policy_v2.load_base_from(policy_v1)
    v2_acc = train_classifier(
        policy_v2,
        tr_v2_x,
        tr_v2_y,
        ev_v2_x,
        ev_v2_y,
        feat_dim=OBS_DIM,
        num_classes=ACTION_DIM,
        epochs=18,
        batch_size=32,
        lr=0.015,
        seed_base=2000,
        label="npc_policy_v2_patch",
    )
    if v2_acc < 0.90:
        raise RuntimeError(f"npc_policy_v2_patch accuracy below 90%: {v2_acc * 100:.1f}%")

    # Export 2: npc_policy_v2_patch.safetensors (base + LoRA + obs stats)
    assert policy_v2.fc1.bias is not None and policy_v2.fc2.bias is not None
    v2_tensors = {
        "w1": _copy_tensor(policy_v2.fc1.weight),
        "b1": _copy_tensor(policy_v2.fc1.bias),
        "w2": _copy_tensor(policy_v2.fc2.weight),
        "b2": _copy_tensor(policy_v2.fc2.bias),
        "obs_mean": synop.Tensor.from_list(obs_mean, [OBS_DIM]),
        "obs_inv_std": synop.Tensor.from_list(obs_inv_std, [OBS_DIM]),
        "lora_a": _copy_tensor(policy_v2.lora_a.weight),
        "lora_b": _copy_tensor(policy_v2.lora_b.weight),
        "lora_scale": synop.Tensor.from_list([LORA_SCALE], [1]),
    }
    assert_all_finite_tensors(v2_tensors)
    v2_path = out_dir / "npc_policy_v2_patch.safetensors"
    io.save_safetensors(
        str(v2_path),
        v2_tensors,
        {
            "exporter": "synop-python-zero-numpy",
            "model_kind": "npc_policy",
            "policy_version": "v2-lora-patch",
            "layout": "out_in",
        },
    )

    # -------------------------------------------------------------------------
    # 3. Export GGUF v3 archive (`npc_policy_v1.gguf`)
    # -------------------------------------------------------------------------
    gguf_path = out_dir / "npc_policy_v1.gguf"
    writer = io.GgufWriter()
    writer.add_meta_str("synop.model_kind", "npc_policy")
    writer.add_meta_u32("synop.obs_dim", OBS_DIM)
    writer.add_meta_u32("synop.hidden_dim", HIDDEN_DIM)
    writer.add_meta_u32("synop.action_dim", ACTION_DIM)
    writer.add_dense_tensor("w1", v1_tensors["w1"])
    writer.add_dense_tensor("b1", v1_tensors["b1"])
    writer.add_dense_tensor("w2", v1_tensors["w2"])
    writer.add_dense_tensor("b2", v1_tensors["b2"])
    writer.save(str(gguf_path))

    # -------------------------------------------------------------------------
    # 4. Train & Export Lightweight 3-Class Vision Classifier (4x4 RGB NCHW)
    # -------------------------------------------------------------------------
    tr_vis_x, tr_vis_y = make_vision_dataset(360, seed=505)
    ev_vis_x, ev_vis_y = make_vision_dataset(120, seed=606)
    vision_model = SteeringPolicyMlp(
        VISION_OBS_DIM,
        VISION_HIDDEN_DIM,
        VISION_NUM_CLASSES,
        seed_w1=31,
        seed_w2=37,
    )
    vision_acc = train_classifier(
        vision_model,
        tr_vis_x,
        tr_vis_y,
        ev_vis_x,
        ev_vis_y,
        feat_dim=VISION_OBS_DIM,
        num_classes=VISION_NUM_CLASSES,
        epochs=14,
        batch_size=30,
        lr=0.02,
        seed_base=3000,
        label="vision_classifier_v1",
    )
    if vision_acc < 0.90:
        raise RuntimeError(f"vision_classifier_v1 accuracy below 90%: {vision_acc * 100:.1f}%")

    assert vision_model.fc1.bias is not None and vision_model.fc2.bias is not None
    vision_tensors = {
        "w1": _copy_tensor(vision_model.fc1.weight),
        "b1": _copy_tensor(vision_model.fc1.bias),
        "w2": _copy_tensor(vision_model.fc2.weight),
        "b2": _copy_tensor(vision_model.fc2.bias),
    }
    assert_all_finite_tensors(vision_tensors)
    vision_path = out_dir / "vision_classifier_v1.safetensors"
    io.save_safetensors(
        str(vision_path),
        vision_tensors,
        {
            "exporter": "synop-python-zero-numpy",
            "model_kind": "vision_classifier",
            "input_layout": "nchw_rgb_4x4",
            "layout": "out_in",
        },
    )

    # -------------------------------------------------------------------------
    # 5. Compute Python Reference Logits & Write `reference_eval.json`
    # -------------------------------------------------------------------------
    cases_payload: list[dict[str, object]] = []
    for case_name, raw_obs in FIXED_TEST_CASES:
        v1_logits, v1_action = infer_single_policy(policy_v1, raw_obs, obs_mean, obs_inv_std)
        v2_logits, v2_action = infer_single_policy(policy_v2, raw_obs, obs_mean, obs_inv_std)
        cases_payload.append(
            {
                "name": case_name,
                "obs": raw_obs,
                "v1_logits": v1_logits,
                "v1_action": v1_action,
                "v2_logits": v2_logits,
                "v2_action": v2_action,
            }
        )

    # Pure RGB 4x4 vision reference cases (R=1, G=1, B=1 planes) for UE5/Unity texture parity.
    vision_cases: list[dict[str, object]] = []
    plane_len = VISION_HEIGHT * VISION_WIDTH
    vision_model.eval()
    with synop.no_grad():
        for cls_idx, cls_name in enumerate(VISION_CLASS_NAMES):
            nchw = [0.0] * VISION_OBS_DIM
            for p in range(plane_len):
                nchw[cls_idx * plane_len + p] = 1.0
            logits = [float(v) for v in vision_model(synop.Tensor.from_list(nchw, [1, VISION_OBS_DIM])).tolist()]
            pred = argmax_index(logits)
            if pred != cls_idx:
                raise RuntimeError(
                    f"vision_classifier_v1 misclassified pure {cls_name} probe: pred={pred}"
                )
            vision_cases.append(
                {
                    "name": f"pure_{cls_name}_4x4",
                    "expected_class": cls_idx,
                    "logits": logits,
                }
            )

    ref_payload = {
        "obs_dim": OBS_DIM,
        "hidden_dim": HIDDEN_DIM,
        "action_dim": ACTION_DIM,
        "lora_rank": LORA_RANK,
        "lora_scale": LORA_SCALE,
        "action_names": ACTION_NAMES,
        "v1_eval_accuracy": round(v1_acc, 6),
        "v2_eval_accuracy": round(v2_acc, 6),
        "vision_obs_dim": VISION_OBS_DIM,
        "vision_hidden_dim": VISION_HIDDEN_DIM,
        "vision_num_classes": VISION_NUM_CLASSES,
        "vision_class_names": VISION_CLASS_NAMES,
        "vision_eval_accuracy": round(vision_acc, 6),
        "cases": cases_payload,
        "vision_cases": vision_cases,
    }
    ref_path = out_dir / "reference_eval.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # 6. Round-trip verification of all exported files before exiting
    # -------------------------------------------------------------------------
    loaded_v1 = io.load_safetensors(str(v1_path))
    assert loaded_v1["w1"].shape == [HIDDEN_DIM, OBS_DIM]
    assert loaded_v1["b1"].shape == [HIDDEN_DIM]
    assert loaded_v1["w2"].shape == [ACTION_DIM, HIDDEN_DIM]
    assert loaded_v1["b2"].shape == [ACTION_DIM]
    assert loaded_v1["obs_mean"].shape == [OBS_DIM]
    assert loaded_v1["obs_inv_std"].shape == [OBS_DIM]

    loaded_v2 = io.load_safetensors(str(v2_path))
    assert loaded_v2["lora_a"].shape == [LORA_RANK, HIDDEN_DIM]
    assert loaded_v2["lora_b"].shape == [ACTION_DIM, LORA_RANK]
    assert loaded_v2["lora_scale"].shape == [1]

    loaded_gguf = io.GgufFile.load(str(gguf_path))
    assert loaded_gguf.version == 3
    assert set(loaded_gguf.tensor_names()) == {"w1", "b1", "w2", "b2"}
    assert loaded_gguf.tensor_info("w1").dims == [HIDDEN_DIM, OBS_DIM]
    assert loaded_gguf.tensor_info("w2").dims == [ACTION_DIM, HIDDEN_DIM]

    loaded_vis = io.load_safetensors(str(vision_path))
    assert loaded_vis["w1"].shape == [VISION_HIDDEN_DIM, VISION_OBS_DIM]
    assert loaded_vis["w2"].shape == [VISION_NUM_CLASSES, VISION_HIDDEN_DIM]

    # Assert exact numerical agreement between reloaded disk files and reference_eval.json
    for case in cases_payload:
        raw_obs = [float(x) for x in case["obs"]]  # type: ignore[union-attr]
        reloaded_v1 = _forward_exported_bundle(loaded_v1, raw_obs)
        reloaded_v2 = _forward_exported_bundle(loaded_v2, raw_obs)
        ref_v1 = [float(x) for x in case["v1_logits"]]  # type: ignore[union-attr]
        ref_v2 = [float(x) for x in case["v2_logits"]]  # type: ignore[union-attr]
        for a in range(ACTION_DIM):
            assert abs(reloaded_v1[a] - ref_v1[a]) < 1e-4, f"v1 reload mismatch: {reloaded_v1} vs {ref_v1}"
            assert abs(reloaded_v2[a] - ref_v2[a]) < 1e-4, f"v2 reload mismatch: {reloaded_v2} vs {ref_v2}"
        assert argmax_index(reloaded_v1) == int(case["v1_action"])
        assert argmax_index(reloaded_v2) == int(case["v2_action"])

    elapsed = time.perf_counter() - t0
    print(f"[export] elapsed={elapsed:.2f}s")
    print(f"  1. {v1_path} (eval_acc={v1_acc * 100:.1f}%)")
    print(f"  2. {v2_path} (eval_acc={v2_acc * 100:.1f}%, lora_rank={LORA_RANK}, scale={LORA_SCALE})")
    print(f"  3. {gguf_path} (GGUF v{loaded_gguf.version}, tensors={sorted(loaded_gguf.tensor_names())})")
    print(f"  4. {vision_path} (eval_acc={vision_acc * 100:.1f}%)")
    print(f"  5. {ref_path}")
    for case in cases_payload:
        print(
            f"  [ref:{case['name']}] "
            f"v1_action={case['v1_action']} ({ACTION_NAMES[int(case['v1_action'])]}) "
            f"logits={[round(float(x), 4) for x in case['v1_logits']]} | "
            f"v2_action={case['v2_action']} ({ACTION_NAMES[int(case['v2_action'])]}) "
            f"logits={[round(float(x), 4) for x in case['v2_logits']]}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export Zero-NumPy SynOP models for Unreal Engine 5 and Unity."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("target/game-engine-models"),
        help="Destination directory for exported .safetensors, .gguf, and reference_eval.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_all_artifacts(args.out_dir)


if __name__ == "__main__":
    main()
