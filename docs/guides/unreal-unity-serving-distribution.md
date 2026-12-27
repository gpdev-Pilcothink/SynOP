# Offline-to-Engine Serving & Model Distribution Guide (Unreal Engine 5 & Unity)

This guide covers the complete two-stage workflow for shipping neural policies, classifiers, and NPC language/multimodal models in **Unreal Engine 5 (5.3+)** and **Unity (2022.3 LTS / Unity 6)** using **SynOP**.

> **Design Philosophy**: Game engines do **not** need an embedded training framework. Keep training offline in Python (`synop-rs`) or Rust, export compact verified `.safetensors` or quantized `.gguf` (+ optional LoRA) weight bundles, distribute them alongside game assets or patches, and serve them in real time inside UE5 or Unity with deterministic frame budgets and zero-downtime hot-swap.

```mermaid
flowchart LR
    subgraph S1["Stage 1: Offline Training & Export (Python / Rust)"]
        TRAIN["Train / Distill / Quantize<br/>Python (synop-rs) or Rust"]
        EXP["Export Compact Weights<br/>.safetensors (+ optional LoRA)<br/>or quantized .gguf"]
        TRAIN --> EXP
    end

    subgraph S2["Stage 2: Content Distribution & Verification"]
        UE_PKG["UE5 Content/Models/<br/>Pak Memory or Non-UFS File"]
        UNI_PKG["Unity StreamingAssets /<br/>TextAsset (.bytes) / Addressables"]
        VAL["Manifest + Shape + FiniteState Gate<br/>(Reject NaN / Inf / Corrupt Weights)"]
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["Stage 3: Real-Time In-Engine Serving"]
        POL["Policy Tick (Frame Budget)"]
        NPC["NPC Dialogue<br/>PrefixCache + Multi-LoRA + Grammar FSM"]
        VIS["BGRA8 / Texture2D Vision"]
        AUD["PCM Audio Command Trigger"]
        SWAP["Zero-Downtime Hot-Swap & Rollback"]
        VAL --> POL
        VAL --> NPC
        VAL --> VIS
        VAL --> AUD
        VAL --> SWAP
    end
```

---

## 1. Stage 1 — Offline Training & Compact Model Export

### 1.1 Compact `.safetensors` Serving Schema (Unified Single-Artifact `[Out, In]` Layout)

Both the UE5 serving runtime (`FSynopLinearPolicyModel` in `SynopModelDistribution.h`) and the Unity serving runtime (`SynopLinearPolicyModel` in `SynopModelDistribution.cs`) consume the **exact same single `.safetensors` v1 artifact** using standard PyTorch `nn.Linear` / Rust `[Out, In]` weight orientation (`x @ W^T + b`) — export once from Python or Rust and drop the identical file into both UE5 and Unity with zero transposition:

| Key | Shape (`[Out, In]`) | DType | Required | Semantics |
| :--- | :--- | :--- | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **Yes** | First linear layer weights ($h = \sigma(x W_1^\top + b_1)$) |
| `b1` | `[HiddenDim]` | `F32` / `BF16` | **Yes** | First linear layer bias |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **Yes** | Output projection weights ($y = h W_2^\top + b_2$) |
| `b2` | `[ActionDim]` | `F32` / `BF16` | **Yes** | Output projection bias |
| `obs_mean` | `[ObsDim]` | `F32` | Optional | Input observation mean $\mu$ (paired with `obs_inv_std`) |
| `obs_inv_std` | `[ObsDim]` | `F32` | Optional | Input inverse std $\sigma^{-1}$: $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (or `[LoraRank, ObsDim]`) | `F32` / `BF16` | Optional | Low-rank adapter down-projection $A$ |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | Optional | Low-rank adapter up-projection $B$ (+ optional `lora_scale` `[1]`) |

Include lightweight string metadata under `"__metadata__"` (`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`) so game clients can validate compatibility before allocating buffers or promoting a hot-swap.

### 1.2 Export from Python (`synop-rs`, Zero NumPy / Zero PyTorch)

```python
import synop
from synop import compute, io

# Single unified [Out, In] export — drops identically into both UE5 and Unity.
obs_dim, hidden_dim, action_dim, lora_rank = 16, 64, 4, 4

tensors = {
    "w1": synop.Tensor.from_list([0.02] * (hidden_dim * obs_dim), [hidden_dim, obs_dim]),
    "b1": synop.Tensor.from_list([0.0] * hidden_dim, [hidden_dim]),
    "w2": synop.Tensor.from_list([0.02] * (action_dim * hidden_dim), [action_dim, hidden_dim]),
    "b2": synop.Tensor.from_list([0.0] * action_dim, [action_dim]),
    # Optional observation normalization
    "obs_mean": synop.Tensor.from_list([0.0] * obs_dim, [obs_dim]),
    "obs_inv_std": synop.Tensor.from_list([1.0] * obs_dim, [obs_dim]),
    # Optional hot-swappable LoRA head adapter
    "lora_a": synop.Tensor.from_list([0.01] * (lora_rank * hidden_dim), [lora_rank, hidden_dim]),
    "lora_b": synop.Tensor.from_list([0.0] * (action_dim * lora_rank), [action_dim, lora_rank]),
    "lora_scale": synop.Tensor.from_list([1.0], [1]),
}

# Verify every exported tensor is finite before shipping to a game client.
for name, tensor in tensors.items():
    compute.assert_finite(tensor, name)

metadata = {
    "model_id": "locomotion_policy",
    "version": "1.0.0",
    "activation": "relu",
    "lora_scale": "1.0",
    "obs_dim": str(obs_dim),
    "hidden_dim": str(hidden_dim),
    "action_dim": str(action_dim),
}

io.save_safetensors("dist/locomotion_policy_v1.safetensors", tensors, metadata)
```

### 1.3 Export from Rust (`synop-io` + `synop-compute`)

```rust
use std::fs;
use synop_compute::{ComputeContext, DenseTensor, Finite, TypedTensor};
use synop_io::serialize_safetensors_with_metadata;

pub fn export_policy_safetensors(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = ComputeContext::cpu(4)?;
    // Unified [Out, In] layout (`w1: [64, 16]`, `w2: [4, 64]`) shared by both UE5 and Unity.
    let w1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[64, 16], &vec![0.02; 64 * 16])?;
    let b1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[64], &vec![0.0; 64])?;
    let w2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4, 64], &vec![0.02; 4 * 64])?;
    let b2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4], &vec![0.0; 4])?;
    let obs_mean = TypedTensor::<Finite>::from_f32_slice(&ctx, &[16], &vec![0.0; 16])?;
    let obs_inv_std = TypedTensor::<Finite>::from_f32_slice(&ctx, &[16], &vec![1.0; 16])?;

    let entries: Vec<(&str, &DenseTensor)> = vec![
        ("w1", w1.as_dense()),
        ("b1", b1.as_dense()),
        ("w2", w2.as_dense()),
        ("b2", b2.as_dense()),
        ("obs_mean", obs_mean.as_dense()),
        ("obs_inv_std", obs_inv_std.as_dense()),
    ];
    let meta = [
        ("model_id", "locomotion_policy"),
        ("version", "1.0.0"),
        ("activation", "relu"),
    ];

    let bytes = serialize_safetensors_with_metadata(&entries, &meta, &ctx)?;
    fs::write(path, bytes)?;
    Ok(())
}
```

### 1.4 Export Compact Quantized `.gguf` Weights (On-Device NPC LLMs & Large Policies)

For larger models where disk footprint and memory bandwidth dominate (e.g., on-device NPC dialogue LLMs or distilled perception encoders), pack weights into **GGUF v3** (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) via `synop.io.GgufWriter` (or Rust `synop_io::GgufWriter`):

```python
import synop
from synop import compute, io

writer = io.GgufWriter()
writer.add_meta_str("general.architecture", "synop_npc")
writer.add_meta_str("general.name", "merchant_npc_v1")
writer.add_meta_u32("synop.context_length", 2048)

# Dense F32 / BF16 tensors can be added directly, or block-quantized (Q4_0 / Q8_0 / Q4_K / Q6_K)
# before writing raw bytes via writer.add_tensor(name, dims, io.GGML_TYPE_Q4_0, raw_bytes).
w_proj = synop.Tensor.from_list([0.01] * (128 * 128), [128, 128])
compute.assert_finite(w_proj, "w_proj")
writer.add_dense_tensor("blk.0.attn_q.weight", w_proj)
writer.save("dist/merchant_npc_v1.gguf")
```

In both engines, `synop::io::GgufFile` (C++20) and `SynOP.Io.GgufFile` (C#) parse `.gguf` files directly from disk or memory (`parse` / `Parse`) with zero external dependencies.

---

## 2. Stage 2 — Distributing & Validating Weights in UE5 and Unity

### 2.1 Channel Selection Matrix

| Target Platform | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | Recommended Format |
| :--- | :--- | :--- | :--- |
| **Desktop (Windows / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` direct `load_safetensors`, or `UFS` Pak `deserialize_safetensors`) | `StreamingAssets/Models/*.safetensors` (`SynopIo.LoadSafetensors`) or `TextAsset` | `.safetensors` (F32/BF16) or `.gguf` |
| **Consoles & Packaged Shipping** | Cooked `.pak` (`DirectoriesToAlwaysStageAsUFS`) → `FFileHelper::LoadFileToArray` → `deserialize_safetensors` | `TextAsset` (`.safetensors.bytes`) or `Addressables` → `SynopIo.DeserializeSafetensors` | `.safetensors` + `.gguf` |
| **Mobile (iOS / Android) & WebGL** | Pak memory (`FFileHelper::LoadFileToArray`) + static `libsynop_ffi.a` on iOS | `TextAsset.bytes` or `Addressables` (avoid direct `File.ReadAllBytes` on Android APK/WebGL) + `__Internal` static link on iOS/WebGL | Compact `.safetensors` / `Q4_0` `.gguf` |
| **Live-Ops / DLC Patches** | Mounted patch `.pak` or verified download buffer → hot-swap cutover | `Addressables` remote catalog update → hot-swap cutover | Small LoRA `.safetensors` (`lora_a`, `lora_b`) |

### 2.2 Manifest & `FiniteState` Validation Gate

Before any downloaded, Pak-loaded, or hot-reloaded bundle is promoted to the active serving slot, enforce three checks at the distribution boundary:
1. **Schema & Shape Check**: Verify required keys (`w1`, `b1`, `w2`, `b2`), matching `[Out, In]` dimensions across both engines (`w1.shape == [HiddenDim, ObsDim]`, `b1.numel == HiddenDim`, `w2.shape == [ActionDim, HiddenDim]`, `b2.numel == ActionDim`), optional normalization pair completeness (`obs_mean` iff `obs_inv_std` matching `[ObsDim]`), and optional LoRA pair completeness (`lora_a: [LoraRank, HiddenDim]` or `[LoraRank, ObsDim]` iff `lora_b: [ActionDim, LoraRank]`, plus optional `lora_scale: [1]`).
2. **`FiniteState` Numeric Proof**: Verify every tensor is free of `NaN` and `+/-Inf` via `synop::Tensor::assert_finite` / `TypedTensor<FiniteState>` (UE5 C++20) or `Tensor.AssertFinite()` / `TypedTensorOps.FromF32Finite` (Unity C#). Corrupt downloads or bad exports fail cleanly with `SYNOP_ERR_NON_FINITE` without crashing or poisoning game state.
3. **Immutable Staging Before Activation**: Keep the currently active weights untouched until all candidate tensors pass validation.

#### UE5 Pak-Memory Load & Validation Skeleton (`-fno-exceptions -fno-rtti`)
```cpp
#include "SynopUnrealTypes.h"
#include "synop/io.hpp"

// 1. Read cooked .pak or Content/Models file into TArray<uint8> Bytes via FFileHelper::LoadFileToArray
auto Bundle = synop::io::deserialize_safetensors(
    std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num()))
);
if (!Bundle) { /* log Bundle.error().message and keep previous model active */ }

auto W1 = Bundle.value().get_tensor("w1");
if (!W1 || !W1.value().assert_finite()) { /* reject non-finite or missing tensor */ }
```

#### Unity `TextAsset` Load & Validation Skeleton (Zero-Filesystem, IL2CPP Safe)
```csharp
using SynOP.Core;
using SynOP.Io;

// Rename policy.safetensors -> policy.safetensors.bytes and assign via Inspector or Addressables.
using SafetensorsBundle bundle = SynopIo.DeserializeSafetensors(modelTextAsset.bytes).Unwrap();
using Tensor w1 = bundle.GetTensor("w1").Unwrap();
if (!w1.AssertFinite().IsOk)
{
    // Reject corrupt / non-finite weights before touching the active serving handle.
    return;
}
```

---

## 3. Stage 3 — Real-Time In-Engine Serving Patterns

### Pattern 1 — Frame-Budgeted Policy Tick (Locomotion / Utility AI)
- **Where**: UE5 `USynopModelServingComponent` (`TickComponent`) / Unity `SynopModelServingBehaviour` (`FixedUpdate`).
- **Mechanics**:
  1. Pre-allocate fixed-size observation and action scratch buffers (`TArray<float>` in UE5; `float[]` or `NativeArray<float>` in Unity) at `BeginPlay` / `Awake` — **0B per-frame heap allocation**.
  2. Convert observations into a proven-finite input tensor (`FromTArrayViewFinite` / `SynopUnityExtensions.FromNativeArrayFinite`).
  3. Apply optional `(obs - obs_mean) * obs_inv_std`, execute `w1`/`b1` → activation → `w2`/`b2` (+ optional `lora_a`/`lora_b` delta), and write finite actions straight back into the scratch buffer.
  4. Enforce a per-frame inference budget (e.g., max `K` agents per tick with round-robin scheduling) so large crowds never blow a 16.6 ms (60 FPS) or 8.3 ms (120 FPS) frame budget.

### Pattern 2 — NPC Dialogue Serving (Prefix Cache + Multi-LoRA + Grammar FSM)
Use `synop-serve` primitives directly inside `SynopServingRuntime.{h,cs}` to serve rich NPC dialogue without duplicating base model weights per character:
1. **Shared World Lore via `PrefixRadixCache`**: Cache the KV pages of the shared world/faction system prompt once (`PagedKvPool` + `KvBlockQuantDesc` + `PrefixRadixCache::insert_prompt_pages` / `match_prefix`), cutting time-to-first-token across NPCs.
2. **Per-NPC Personas via `MultiLoraBatchDispatcher`**: Keep one resident base model (`ServingRuntimeBundle`) and attach compact per-archetype LoRA adapters (merchant, guard, companion) via `MultiLoraBatchDispatcher` (`max_active_adapters_per_batch`).
3. **Engine-Safe Structured Output via `GrammarBitmaskFsm`**: Mask logits (`GrammarBitmaskFsm::apply_mask` / `ApplyMask`) so the NPC can only emit valid game actions, dialogue tags, or strict JSON schemas — eliminating parser failures in gameplay code.
4. **Frame-Sliced Streaming Decode**: Step `StatelessTokenSampler`, `StopCriteriaEvaluator`, and `ByteVocabDetokenizer` for a bounded number of tokens per frame (e.g., 1–2 tokens/frame on a worker task) and stream UTF-8 deltas smoothly to subtitles/UI.

### Pattern 3 — Camera BGRA8 / Texture2D Vision Classification
- **UE5**: Read `UTextureRenderTarget2D` `FColor` (`PF_B8G8R8A8`) pixels into a `TArrayView<const FColor>`, call `synop::unreal::Bgra8PixelsToNchwF32(Pixels, Width, Height)` to produce a proven-finite `[1, 3, H, W]` RGB tensor normalized to `[0, 1]`, and pass it to the vision classifier bundle.
- **Unity**: Enable `Read/Write` on the input `Texture2D` (or async GPU readback into `NativeArray<Color32>`), call `MediaInterop.Texture2DToNchwF32(texture, _scratchBuffer, flipVertical: true)` with a pre-allocated `3 * W * H` buffer (0B GC), and classify on an interval (e.g., every 4–6 frames).

### Pattern 4 — Audio PCM Command Trigger
- **UE5**: Capture interleaved float PCM from `ISubmixBufferListener` or `USoundWave`, downmix & finite-check via `synop::unreal::InterleavedPcmToMonoTensorF32(PcmView, NumChannels)`, extract Log-Mel / MFCC features via `synop::audio`, and run the lightweight keyword/command trigger head.
- **Unity**: Pull ring-buffer samples from `AudioClip` via `MediaInterop.AudioClipToMonoTensorF32(clip, _pcmScratch)` into a proven-finite `[numSamples]` tensor, compute spectral features via `SynOP.Domains.Audio`, and trigger gameplay events when calibrated confidence exceeds threshold (`ServeRuntime.ScoreDecisionCandidates` / `EvaluateEscalationGate`).

### Pattern 5 — Zero-Downtime Hot-Swap & Rollback
Ship balance updates, seasonal NPC personas, or bug-fixed policies without restarting the game or dropping frames:

```mermaid
sequenceDiagram
    autonumber
    participant Loader as Asset / Patch Loader
    participant Dist as ModelDistribution
    participant Swap as WeightHotSwapCoordinator
    participant Tick as Frame Serving Loop

    Loader->>Dist: Load candidate .safetensors / LoRA bytes (async)
    Dist->>Dist: Verify schema, shapes, & FiniteState (NaN/Inf gate)
    alt Validation Failed
        Dist-->>Loader: Return SYNOP_ERR_NON_FINITE / INVALID_ARG (active model untouched)
    else Validation Passed
        Dist->>Swap: push_cutover(candidate_bundle, expected_prev_gen)
        Tick->>Swap: Execute next frame on candidate generation
        alt Smoke / First Frame OK
            Swap->>Swap: commit_cutover(new_gen)
        else Runtime Anomaly
            Swap->>Swap: rollback_cutover() -> restore previous generation immediately
        end
    end
```

Both `synop::serve::WeightHotSwapCoordinator` (C++20) and `SynOP.Serve.WeightHotSwapCoordinator` (C#) expose `push_cutover` / `PushCutover`, `commit_cutover` / `CommitCutover`, and `rollback_cutover` / `RollbackCutover` directly over `libsynop_ffi`.

---

## 4. Packaging Drop-In Engine Releases

Build and self-verify both release archives with zero external Python dependencies:

```bash
# Dry-run pre-flight check (no files written)
python3 scripts/package_game_engines.py --dry-run --verify

# Full release packaging with prebuilt native libraries and Unity netstandard2.1 DLL
python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

Produces:
- `target/release-artifacts/SynOP-UE5-Plugin-v<version>.zip` — self-contained UE 5.3+ plugin (`SynOP/Source/ThirdParty/SynOPFFI/Include/` bundled with all C99/C++20 headers + `synop_abi.h`).
- `target/release-artifacts/com.synop.runtime-<version>.tgz` — standard Unity UPM tarball (`package/` root with synced `package.json` version, `Samples~/`, `README.md`, and `LICENSE`).

On every `v*` tag push, `.github/workflows/release-polyglot.yml` automatically builds multi-platform `libsynop_ffi` binaries (`linux-x86_64`, `macos-arm64`, `windows-x64`) + `netstandard2.1` `SynOP.dll`, packages both archives with `--verify`, and attaches them to the GitHub Release.

---

## 5. Related Documentation

- [UE5 Plugin Drop-In Guide](../../unreal/README.md)
- [Unity UPM Drop-In Guide](../../unity/README.md)
- [08 — Polyglot Native Interop & Game / Mobile Engines](./08-polyglot-interop-and-engines.md)
- [11 — C# & Unity Interop Architecture](../architecture/11-csharp-unity-interop.md)
- [SynOP Release Runbook](../RELEASE.md)
