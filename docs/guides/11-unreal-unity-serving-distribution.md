# 11 — Unreal Engine 5 & Unity: Serving & Model Distribution

:::tldr
- **Goal** | Train policies, classifiers, and NPC models offline in Python (`synop-rs`) or Rust, export one unified `[Out, In]` `.safetensors` (v1 + v2 LoRA hot-swap) or quantized `.gguf` artifact, and serve it in real time inside **Unreal Engine 5.3+** and **Unity 2022.3 LTS / Unity 6** with deterministic frame budgets and zero-downtime rollback.
- **Order** | Export offline (`06_train_export_for_unreal_unity.py`) -> verify the cross-engine `[Out, In]` schema & `FiniteState` gate -> integrate UE5 (`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`) or Unity (`com.synop.runtime-0.1.0-alpha.1.tgz`) -> run the 9 engine examples -> package with `scripts/package_game_engines.py`.
- **Guarantee** | 0 in-engine training frameworks, 0 external NuGet/C++ deps, `-fno-exceptions -fno-rtti` UE5 C++20, 0B-GC Unity `Span<T>` / `NativeArray<T>` hot loops, IL2CPP AOT `__Internal` static-link safety, and atomic `WeightHotSwapCoordinator` rollback on NaN/Inf or schema mismatch.
:::

> **Design Philosophy**: Game engines do **not** need an embedded training framework. Keep training, distillation, and quantization offline in Python (`synop-rs`) or Rust, ship compact verified `.safetensors` or `.gguf` weight bundles alongside game content or live-ops patches, and execute deterministic inference strictly within 60 FPS (16.6 ms) or 120 FPS (8.3 ms) frame budgets.

## 1. End-to-End Offline-to-Engine Serving Topology

One offline export produces identical weight binaries consumed directly by both Unreal Engine 5 (`SynopModelDistribution.h`) and Unity (`SynopModelDistribution.cs`) over the same zero-dependency `libsynop_ffi` native core.

```mermaid
flowchart TD
    subgraph S1["Stage 1: Offline Training & Export (Python / Rust)"]
        TRAIN["Train / Distill / Quantize<br/>Python (synop-rs) or Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["Unified Single-Artifact Export<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>or Quantized .gguf v3"]
        TRAIN --> EXP
    end

    subgraph S2["Stage 2: Content Distribution & Manifest Gate"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS Pak or NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["Manifest + Shape + FiniteState Gate<br/>Reject Missing Keys, Shape Drift & NaN/Inf"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["Stage 3: Real-Time In-Engine Serving"]
        POL["Policy Tick (0B Frame Alloc)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["NPC Dialogue (Frame-Sliced)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["Vision & Audio Serving<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["Zero-Downtime Hot-Swap & Rollback<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [SINGLE ARTIFACT] Identical `[Out, In]` Contract Across Engines
Both `FSynopLinearPolicyModel` (UE5 C++20) and `SynopLinearPolicyModel` (Unity C#) use PyTorch `nn.Linear` / Rust `[Out, In]` weight orientation (`x @ W^T + b`). Export once in Python or Rust and drop the exact same `.safetensors` file into both UE5 and Unity with zero transposition.

@card [FRAME-SAFE] Zero-Exception UE5 & Zero-GC Unity Hot Loops
UE5 headers compile with `-fno-exceptions -fno-rtti` under full Unreal/Windows macro isolation (`THIRD_PARTY_INCLUDES_START` + 15 `#pragma push_macro` guards). Unity hot loops use `readonly struct SynopResult<T>`, `Span<float>`, and `NativeArray<float>` with 0B per-frame heap allocation.

@card [ATOMIC CUTOVER] `WeightHotSwapCoordinator` + `FiniteState` Gate
Candidate `.safetensors` or LoRA patches are parsed, schema-checked, and IEEE-754 finite-verified (`SYNOP_ERR_NON_FINITE`) before touching the live slot. Previous weights stay retained for instant one-call rollback until `CommitHotSwap()` / `CommitActiveModel()`.
:::

---

## 2. Cross-Engine `[Out, In]` Tensor Schema & Validation Contract

Both UE5 (`FSynopArtifactManifest` + `FSynopLinearPolicyModel`) and Unity (`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`) enforce the exact same `.safetensors` v1 key and shape contract:

| Tensor Key | Unified Shape (`[Out, In]`) | DType | Required | Mathematical Semantics |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **Yes** | Hidden projection $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]` (or `[1, HiddenDim]`) | `F32` / `BF16` | **Yes** | Hidden layer bias |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **Yes** | Output head $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]` (or `[1, ActionDim]`) | `F32` / `BF16` | **Yes** | Output head bias |
| `obs_mean` | `[ObsDim]` | `F32` | Optional | Input observation mean $\mu$ (must be paired with `obs_inv_std`) |
| `obs_inv_std` | `[ObsDim]` | `F32` | Optional | Input inverse std $\sigma^{-1}$: $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (or `[LoraRank, ObsDim]`) | `F32` / `BF16` | Optional | Low-rank adapter down-projection $A$ (paired with `lora_b`) |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | Optional | Low-rank adapter up-projection $B$: $y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | Optional | Scalar adapter strength $\alpha$ (defaults to `1.0` when omitted) |

Include lightweight string metadata under `"__metadata__"` (`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`) so game clients can inspect artifact compatibility before staging a hot-swap.

### Three-Stage Distribution Validation Gate

Before promoting any disk, Pak, `TextAsset`, or remote `Addressables` payload into the active serving slot, both engines run three checks automatically:
1. **Schema & Shape Check**: Confirm required keys (`w1`, `b1`, `w2`, `b2`), compatible `[Out, In]` matrix dimensions (`w1.shape == [HiddenDim, ObsDim]`, `w2.shape == [ActionDim, HiddenDim]`), pair completeness for `obs_mean`/`obs_inv_std`, and pair completeness + rank alignment for `lora_a`/`lora_b`.
2. **`FiniteState` Numeric Proof**: Verify every tensor contains zero `NaN` or `+/-Inf` values via `synop::Tensor::assert_finite` (UE5) or `Tensor.AssertFinite()` (Unity). Corrupt downloads or unstable exports fail cleanly with `SYNOP_ERR_NON_FINITE`.
3. **Immutable Staging Before Cutover**: Construct and validate the full candidate model before touching the active serving weights or incrementing the `WeightHotSwapCoordinator` generation.

---

## 3. Complete Playbooks: Python Export -> UE5 -> Unity

Select a tab below for runnable commands, complete integration code, and every included example for Python offline export, Unreal Engine 5.3+, and Unity 2022.3 LTS / Unity 6.

:::tabs group=engine
@tab [python] Python (Offline Train & Export)
**Runnable Script**: [`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — trains real 2-layer MLP steering policies and a 4×4 RGB vision classifier offline in zero-dependency Python (`synop-rs`, 0 NumPy / 0 PyTorch, Rust `Tape` autograd + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`), verifies every tensor is finite, and exports 5 ready-to-serve artifacts into `--out-dir` (`target/game-engine-models` by default):
- **`npc_policy_v1.safetensors`**: Base 2-layer steering MLP (`w1: [16, 8]`, `w2: [4, 16]`) + `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`**: Fine-tuned v2 weights + output-layer LoRA (`lora_a: [4, 16]`, `lora_b: [4, 4]`, `lora_scale: [1] = 0.5`) for live hot-swap
- **`npc_policy_v1.gguf`**: GGUF v3 dense F32 archive (`w1`, `b1`, `w2`, `b2`) with `synop.*` metadata via `synop.io.GgufWriter`
- **`vision_classifier_v1.safetensors`**: 3-class 4×4 RGB NCHW classifier (`obs_dim=48`, `hidden_dim=16`, `action_dim=3`) for UE5 `USynopCameraVisionComponent` & Unity `SynopTextureClassifier`
- **`reference_eval.json`**: Deterministic reference observations, logits, and argmax for Python ↔ UE5 C++20 ↔ Unity C# bit-parity verification

```bash
# Run offline training + unified export for BOTH Unreal Engine 5 and Unity (0 NumPy / 0 PyTorch)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### Export Unified `.safetensors` (v1 Base + v2 LoRA Hot-Swap) & `.gguf`

```python
import synop
from synop import compute, io

# Unified [Out, In] layout — drops identically into BOTH UE5 and Unity (zero transposition).
obs_dim, hidden_dim, action_dim, lora_rank = 8, 32, 4, 4

def export_policy_safetensors(path: str, version: str, lora_scale: float = 0.0) -> None:
    tensors = {
        "w1": synop.Tensor.from_list([0.02] * (hidden_dim * obs_dim), [hidden_dim, obs_dim]),
        "b1": synop.Tensor.from_list([0.0] * hidden_dim, [hidden_dim]),
        "w2": synop.Tensor.from_list([0.02] * (action_dim * hidden_dim), [action_dim, hidden_dim]),
        "b2": synop.Tensor.from_list([0.0] * action_dim, [action_dim]),
        "obs_mean": synop.Tensor.from_list([0.0] * obs_dim, [obs_dim]),
        "obs_inv_std": synop.Tensor.from_list([1.0] * obs_dim, [obs_dim]),
    }
    if lora_scale > 0.0:
        tensors["lora_a"] = synop.Tensor.from_list([0.01] * (lora_rank * hidden_dim), [lora_rank, hidden_dim])
        tensors["lora_b"] = synop.Tensor.from_list([0.05] * (action_dim * lora_rank), [action_dim, lora_rank])
        tensors["lora_scale"] = synop.Tensor.from_list([lora_scale], [1])

    # Hard finite gate: reject NaN/Inf before shipping to UE5 or Unity clients.
    for name, tensor in tensors.items():
        compute.assert_finite(tensor, name)

    metadata = {
        "model_id": "npc_locomotion_policy",
        "version": version,
        "activation": "relu",
        "lora_scale": str(lora_scale),
        "obs_dim": str(obs_dim),
        "hidden_dim": str(hidden_dim),
        "action_dim": str(action_dim),
    }
    io.save_safetensors(path, tensors, metadata)

# 1. Ship v1 base artifact + v2 LoRA hot-swap patch (identical file for UE5 Content/Models & Unity .bytes)
export_policy_safetensors("dist/npc_policy_v1.safetensors", version="1.0.0", lora_scale=0.0)
export_policy_safetensors("dist/npc_policy_v2_lora.safetensors", version="2.0.0", lora_scale=0.75)

# 2. Export compact GGUF v3 projection head (in_features multiple of 256 for Q4_K / 32 for Q8_0)
writer = io.GgufWriter()
writer.add_meta_str("general.architecture", "synop-npc-head")
writer.add_meta_str("general.name", "npc-intent-classifier")
writer.add_meta_u32("synop.in_features", 256)
writer.add_meta_u32("synop.out_features", 4)
writer.add_meta_bool("synop.finite_verified", True)

head_w = synop.Tensor.from_list([0.01] * (4 * 256), [4, 256])
head_b = synop.Tensor.from_list([0.1, -0.1, 0.2, 0.0], [4])
compute.assert_finite(head_w, "head.proj.weight")
compute.assert_finite(head_b, "head.proj.bias")
writer.add_dense_tensor("head.proj.weight", head_w)
writer.add_dense_tensor("head.proj.bias", head_b)
writer.save("dist/npc_head_v1.gguf")
```

### Exporting Directly from Pure Rust (`synop-io` + `synop-compute`)

```rust
use std::fs;
use synop_compute::{ComputeContext, DenseTensor, Finite, TypedTensor};
use synop_io::serialize_safetensors_with_metadata;

pub fn export_policy_safetensors(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = ComputeContext::cpu(4)?;
    let w1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[32, 8], &vec![0.02; 32 * 8])?;
    let b1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[32], &vec![0.0; 32])?;
    let w2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4, 32], &vec![0.02; 4 * 32])?;
    let b2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4], &vec![0.0; 4])?;

    let entries: Vec<(&str, &DenseTensor)> = vec![
        ("w1", w1.as_dense()), ("b1", b1.as_dense()),
        ("w2", w2.as_dense()), ("b2", b2.as_dense()),
    ];
    let meta = [("model_id", "npc_locomotion_policy"), ("version", "1.0.0"), ("activation", "relu")];
    let bytes = serialize_safetensors_with_metadata(&entries, &meta, &ctx)?;
    fs::write(path, bytes)?;
    Ok(())
}
```

@tab [ue5] Unreal Engine 5.3+
**Release Archive**: `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` (built via `scripts/package_game_engines.py` — self-contained `SynOP/` plugin with bundled `cpp/include/synop/`, `generated/include/synop_abi.h`, `unreal/README.md`, `LICENSE`, and platform `libsynop_ffi`).
**Plugin Guide**: [`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **Examples Directory**: [`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### Core UE5 Serving & Distribution Headers (`Source/SynOPRuntime/Public/`)

| Header | Primary Types | Responsibility |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, `FSynopLinearPolicyModel` | Load `.safetensors` / `.gguf` from disk or Pak `TArrayView<const uint8>`, enforce `[Out, In]` shapes & `FiniteState` (`NaN`/`Inf` rejection), execute `InferLogits` / `InferProbabilities`, and coordinate hot-swap / rollback via `WeightHotSwapCoordinator`. |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`, `FSynopPipelineServeBridge` | Pure C++20 (`-fno-exceptions -fno-rtti`) NPC streaming dialogue (`PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) and named multi-paradigm routes (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`). |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | Blueprint-spawnable `UCLASS()` component exposing `ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities`, and safe `EndPlay()` teardown (`*.generated.h` strictly last). |
| `SynopUnrealMedia.h` & `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`, `InterleavedPcmToMonoTensorF32`, `FromTArrayViewFinite` | Zero-exception bridges between UE5 `TArray<FColor>` (`PF_B8G8R8A8`), audio PCM, `TArrayView<const float>`, and `TypedTensor<FiniteState>`. |

### Drop-In UE5 Serving, Hot-Swap & NPC Streaming Code (`-fno-exceptions -fno-rtti`)

```cpp
#include "SynopModelDistribution.h"
#include "SynopServingRuntime.h"
#include "SynopModelServingComponent.h"

// 1. Load v1 policy from cooked Pak memory (FFileHelper::LoadFileToArray -> TArray<uint8>)
const auto Manifest = synop::unreal::FSynopLinearPolicyModel::BuildManifest(
    /*ObsDim=*/8, /*HiddenDim=*/32, /*ActionDim=*/4,
    /*bRequireObsNorm=*/true, /*bRequireLora=*/false, "npc_locomotion_policy", "v1");

synop::unreal::FSynopLinearPolicyModel Policy;
if (Policy.LoadFromMemory(TArrayView<const uint8>(PakBytesV1), &Manifest, "v1").has_value()) {
    TArray<float> ActionProbs;
    if (Policy.InferProbabilities(TArrayView<const float>(SensorObs), ActionProbs).has_value()) {
        // Apply finite action probabilities directly inside TickComponent
    }

    // 2. Zero-downtime v2 LoRA hot-swap: corrupt/NaN payloads fail without touching v1
    if (auto Swap = Policy.HotSwapFromMemory(TArrayView<const uint8>(PatchBytesV2), &Manifest, "v2")) {
        const bool bCanaryHealthy = RunPolicyHealthCheck(Policy);
        if (bCanaryHealthy) {
            (void)Policy.CommitHotSwap();
        } else {
            (void)Policy.Rollback(); // Instant cutover back to retained v1 weights
        }
    }
}

// 3. Frame-budgeted NPC dialogue with shared PrefixRadixCache + GrammarBitmaskFsm
synop::unreal::FSynopNpcDialogueConfig Cfg{};
Cfg.VocabSize = 8u;
Cfg.PageSizeTokens = 4u;
Cfg.PersonaLoraId = 101u;
Cfg.AllowedGrammarTokens = {0u, 1u, 2u, 3u, 4u, 5u}; // Constrain strictly to JSON command tokens
synop::unreal::FSynopNpcDialogueSession Dialogue;
if (Dialogue.Initialize(Cfg).has_value()) {
    (void)Dialogue.PrimeSystemPromptPrefix(WorldLorePrefixTokens);
    // Inside AActor::Tick: stream at most 2 tokens per frame via Dialogue.StepTokens(2u, LogitsProvider)
}
```

### All 4 Unreal Engine 5 Examples (`examples/unreal/`)

| Example | Kind | What It Demonstrates |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **Runnable CMake E2E** | Offline `.safetensors` export (`obs_mean`/`obs_inv_std` + LoRA), `FSynopArtifactManifest` validation, `FSynopLinearPolicyModel` inference from `TArray<float>`, NaN/corrupt payload rejection, atomic v2 hot-swap, and instant rollback. |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **Runnable CMake E2E** | GGUF v3 export (`GgufWriter`), `FSynopTrainedArtifactStore` loading & manifest verification, `F32` vs `Q8_0` vs `Q4_K` footprint checks, and quantized linear serving (`fp8_scaled_linear` & `gguf_linear`). |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **UE5 `AActor` Drop-In** | Frame-budgeted NPC dialogue & JSON command streaming (`TokensPerTickBudget`) via `FSynopNpcDialogueSession`, `PrefixRadixCache`, per-NPC `PersonaLoraId`, and `GrammarBitmaskFsm`. |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **UE5 `UActorComponent` Drop-In** | Converts `UTextureRenderTarget2D` `PF_B8G8R8A8` (`TArray<FColor>`) frames via `Bgra8PixelsToNchwF32` into proven-finite `[1, 3, H, W]` NCHW tensors and runs `.safetensors` classification. |

```bash
# Build and run the standalone C++20 UE5 E2E examples + macro-pollution adapter test via CTest
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**Release Archive**: `com.synop.runtime-0.1.0-alpha.1.tgz` (standard UPM tarball built via `scripts/package_game_engines.py`, bundling `SynOP.dll` (`netstandard2.1`, 0 NuGet deps), `Runtime/Unity/*.cs` under `SynOP.Unity.asmdef`, `Samples~/ServingAndDistribution/`, `unity/README.md`, and `LICENSE`).
**UPM Guide**: [`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **Examples Directory**: [`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### Core Unity Serving & Distribution Scripts (`Runtime/Unity/`)

| Script | Primary Types | Responsibility |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`, `SynopTrainedArtifactStore`, `SynopLinearPolicyModel` | Load `.safetensors` / `.gguf` from `TextAsset.bytes`, `StreamingAssets/`, or `Addressables`, enforce unified `[Out, In]` shapes & IEEE-754 finiteness, run 0B-GC `Span<float>` / `NativeArray<float>` inference (`InferLogitsInto`, `InferProbabilitiesInto`, `InferArgmax`), and manage hot-swap/rollback. |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`, `SynopNpcDialogueSession`, `SynopPipelineServeBridge` | Per-frame token & millisecond budget tracking (`BeginFrame`, `HasBudget`, `TryStepToken`), streaming NPC dialogue (`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`), and multi-route serving with deterministic `IDisposable`. |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | Drop-in `MonoBehaviour` with Inspector fields (`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes` / `LoadFromStreamingAssets`, `HotSwapFromBytes`, `RollbackModel`, `CommitActiveModel`, and automatic `OnDisable()`/`OnDestroy()` disposal. |
| `MediaInterop.cs` & `SynopUnityExtensions.cs` | `Texture2DToNchwF32`, `AudioClipToMonoTensorF32`, `FromNativeArrayFinite` | Zero-GC pixel, PCM audio, and `Unity.Collections.NativeArray<T>` bridges using caller-owned scratch buffers. |

### Drop-In Unity Serving, Hot-Swap & NPC Streaming Code (Mono & IL2CPP AOT Safe)

```csharp
using System;
using UnityEngine;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

public sealed class NpcServingController : MonoBehaviour
{
    [SerializeField] private SynopModelServingBehaviour? _policyServer;
    [SerializeField] private TextAsset? _v1PolicyBytes; // npc_policy_v1.safetensors.bytes
    [SerializeField] private TextAsset? _v2PatchBytes;  // npc_policy_v2_lora.safetensors.bytes

    // Pre-allocated scratch buffers guarantee 0B GC per FixedUpdate frame.
    private readonly float[] _obs = new float[8];
    private readonly float[] _action = new float[4];

    private void Start()
    {
        if (_policyServer != null && _v1PolicyBytes != null)
        {
            _policyServer.Configure(obsDim: 8, actionDim: 4, modelBytesAsset: _v1PolicyBytes, autoLoadOnEnable: false);
            SynopResult<WeightSwapReceipt> res = _policyServer.LoadFromBytes(_v1PolicyBytes.bytes, "v1");
            if (res.IsErr) Debug.LogError("[SynOP] v1 load rejected: " + res.Error.Message);
        }
    }

    private void FixedUpdate()
    {
        if (_policyServer == null || !_policyServer.IsModelLoaded) return;
        FillObservation(_obs);
        // Zero-GC inference directly into caller-owned Span<float> (or NativeArray<float>)
        SynopUnitResult ok = _policyServer.InferActionInto(_obs, _action);
        if (ok.IsOk) ApplyNpcAction(_action);
    }

    public void ApplyDlcHotSwap()
    {
        if (_policyServer == null || _v2PatchBytes == null) return;
        SynopResult<WeightSwapReceipt> swap = _policyServer.HotSwapFromBytes(_v2PatchBytes.bytes, "v2");
        if (swap.IsErr)
        {
            Debug.LogWarning("[SynOP] Patch rejected; v1 remains active: " + swap.Error.Message);
            return;
        }
        // Revert instantly if telemetry degrades, otherwise call _policyServer.CommitActiveModel().
    }

    private void FillObservation(float[] dst) { /* populate sensors */ }
    private void ApplyNpcAction(float[] act) { /* drive locomotion */ }
}
```

### All 5 Unity Examples (`examples/unity/` & UPM `Samples~/ServingAndDistribution/`)

| Script | Use Case | Key SynOP Unity APIs |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | 50–100 Hz `FixedUpdate` steering/behavior policy from `TextAsset` / `StreamingAssets` / `Addressables` with live v2 DLC hot-swap & instant rollback | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | Frame-budgeted streaming NPC dialogue (`_maxTokensPerFrame`, `_maxMillisecondsPerFrame`) with per-NPC LoRA persona switching & constrained gameplay command tokens | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | Zero-GC `Texture2D` frame classification with caller-owned scratch buffers, confidence gate, and hot-swap rollback | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | Microphone / `AudioClip` voice command trigger using zero-GC mono PCM conversion and temporal RMS + zero-crossing features | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | Low-VRAM quantized `.gguf` weight distribution & linear serving (`Q8_0`, `Q4_K`, `FP8 E4M3`) for mobile & handheld targets | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

- **UPM Install**: Open **Window -> Package Manager -> `+` -> Add package from tarball...** and select `com.synop.runtime-0.1.0-alpha.1.tgz` (or **Add package from disk...** on `unity/Packages/com.synop.runtime/package.json`), then click **Samples -> ServingAndDistribution -> Import**.
- **IL2CPP Static Linking**: On iOS, tvOS, visionOS, and WebGL player builds (`!UNITY_EDITOR`), `SynopNativeLib.LibName` automatically switches to `[DllImport("__Internal")]` for static `libsynop_ffi.a`.
:::

---

## 4. Distribution Channels, Frame Budgets & Zero-Downtime Hot-Swap

### 4.1 Platform Distribution Matrix

| Target Platform | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | Recommended Format |
| :--- | :--- | :--- | :--- |
| **Desktop (Win64 / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` `LoadFromFile` or `UFS` Pak `LoadFromMemory`) | `StreamingAssets/SynOP/*.safetensors` (`LoadFromStreamingAssets`) or `TextAsset` | `.safetensors` (`F32`/`BF16`) or `.gguf` |
| **Consoles & Packaged Shipping** | Cooked `.pak` (`DirectoriesToAlwaysStageAsUFS`) -> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset` (`.safetensors.bytes`) or `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **Mobile (iOS / Android) & WebGL** | Cooked Pak memory + static `libsynop_ffi.a` on iOS | `TextAsset.bytes` or `Addressables` (avoid `File.ReadAllBytes` inside Android APK/WebGL) + `__Internal` static link | Compact `.safetensors` / `Q4_K` `.gguf` |
| **Live-Ops / DLC Patches** | Mounted patch `.pak` or verified download buffer -> `HotSwapFromMemory` | `Addressables` remote catalog update -> `HotSwapFromBytes` | Small LoRA `.safetensors` (`lora_a`, `lora_b`, `lora_scale`) |

### 4.2 Real-Time Serving Patterns & Frame-Budget Guardrails

1. **Frame-Budgeted Policy Tick (60 FPS = 16.6 ms · 120 FPS = 8.3 ms)**: Pre-allocate observation and action scratch buffers (`TArray<float>` in UE5; `float[]` or `NativeArray<float>` in Unity) in `BeginPlay()` / `Awake()` for **0B per-frame heap allocation**. Round-robin large crowds across ticks (e.g., max `K` NPCs per tick) so AI inference never breaches the gameplay frame budget.
2. **Frame-Sliced NPC Dialogue (`PrefixRadixCache` + Multi-LoRA + Grammar FSM)**: Cache shared world-lore system prompts once per persona (`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`), switch archetypes without duplicating base weights (`PersonaLoraId` / `SwitchPersona`), mask logits to legal JSON/verb tokens (`GrammarBitmaskFsm`), and cap decode steps per frame (`TokensPerTickBudget` in UE5; `SynopInferenceBudget(maxTokensPerFrame, maxMillisecondsPerFrame)` in Unity).
3. **Zero-GC Camera & Audio Perception**:
   - **Vision**: UE5 `Bgra8PixelsToNchwF32` (`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`) and Unity `MediaInterop.Texture2DToNchwF32` (readable `Texture2D` -> caller-owned `3 * W * H` scratch buffer).
   - **Audio**: UE5 `InterleavedPcmToMonoTensorF32` (`ISubmixBufferListener` / `USoundWave`) and Unity `MediaInterop.AudioClipToMonoTensorF32` (caller-owned PCM scratch buffer) -> spectral/temporal feature head.
4. **Low-VRAM Quantized `.gguf` Serving**: Pack dense projection heads into `Q8_0` (block size 32), `Q4_K` (super-block size 256), or per-channel `FP8 E4M3` and run `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` or `fp8_scaled_linear` / `Fp8ScaledLinear` directly over `libsynop_ffi`.

### 4.3 Zero-Downtime Hot-Swap & Rollback Protocol

Both `FSynopTrainedArtifactStore` (UE5) and `SynopTrainedArtifactStore` (Unity) delegate generation tracking and rollback safety to Rust's `WeightHotSwapCoordinator`:

```mermaid
sequenceDiagram
    autonumber
    participant Loader as Patch / DLC Loader
    participant Store as ArtifactStore + Manifest
    participant Coord as WeightHotSwapCoordinator
    participant Loop as Frame Serving Tick

    Loader->>Store: Stage candidate v2 .safetensors / LoRA bytes (async)
    Store->>Store: Check [Out, In] shapes & FiniteState (reject NaN/Inf)
    Note over Loader,Store: On schema or NaN error -> return SYNOP_ERR_NON_FINITE (v1 stays active)
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: Serve next gameplay frame on v2 generation
    Note over Store,Coord: Healthy canary -> commit_cutover(v2) frees v1; anomaly -> rollback_cutover() restores v1
    Store->>Coord: commit_cutover(v2) or rollback_cutover()
```

---

## 5. Packaging Drop-In Engine Releases (`scripts/package_game_engines.py`)

Use the zero-dependency Python 3 packager [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py) to assemble and self-verify both release archives:

:::steps
#### 1. Pre-Flight Dry-Run Check
Validate plugin manifests (`SynOP.uplugin`, `package.json`), header inventory, `Samples~/ServingAndDistribution/`, and Unity `.asmdef` layout without writing files:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. Build Native & Managed Binaries
Compile release `libsynop_ffi` and the `netstandard2.1` `SynOP.dll`:

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. Package & Integrity-Verify Both Archives
Generate `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` and `com.synop.runtime-0.1.0-alpha.1.tgz` under `target/release-artifacts/`:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. Automated Multi-Platform GitHub Releases
On every `v*` tag push, `.github/workflows/release-polyglot.yml` compiles `libsynop_ffi` for `linux-x86_64`, `macos-arm64`, and `windows-x64` alongside `netstandard2.1` `SynOP.dll`, executes `package_game_engines.py --verify`, and attaches both engine archives to the GitHub Release.
:::

---

## 6. Verification Boundary & Honest Test Coverage

SynOP explicitly distinguishes what is verified locally against live `libsynop_ffi` from engine-editor builds that require licensed UE5 / Unity Editor installations:

| Verification Scope | Status | Evidence & Exact Boundary |
| :--- | :---: | :--- |
| **UE5 C++20 Headers (`-fno-exceptions -fno-rtti`) & Live FFI** | **Verified** | Compiled via CMake/CTest (`synop_ue5_adapter_no_except_test`) with all **15 invasive UE5/Windows macros** pre-defined (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`), executing live against `libsynop_ffi`. |
| **UE5 Standalone E2E Serving & GGUF Examples** | **Verified** | `synop_ue5_policy_serve_example` (`SynopPolicyExportAndServe.cpp`) and `synop_ue5_gguf_serve_example` (`SynopQuantizedGgufServe.cpp`) run live via `ctest --test-dir cpp/build -R "ue5"` verifying `.safetensors` v1/v2 hot-swap, NaN rejection, rollback, and `FP8`/`Q8_0`/`Q4_K` quantized linear parity. |
| **Unity `netstandard2.1` Core + Adapter Live Execution** | **Verified (via shims)** | `dotnet test csharp/SynOP.sln -c Release` compiles the real `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` files under `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` against Unity API shims and executes live `libsynop_ffi.so` serving, distribution, hot-swap, and 0-GC `Span<T>` paths. |
| **Release Archive Packaging (`.zip` & `.tgz`)** | **Verified** | `python3 scripts/package_game_engines.py --verify` checks self-contained C99/C++20 headers + `synop_abi.h`, `SynOP.uplugin` / `package.json` version sync, `Samples~/ServingAndDistribution/`, zero `.asmdef` collisions, `LICENSE`, and duplicate-free archive entries. |
| **Live UE5 Editor / UBT / UHT & Packaged Shipping Builds** | **Not yet tested** | Requires a licensed Unreal Engine 5.3+ installation running `UnrealBuildTool` / `UnrealHeaderTool` and cooking `.pak` bundles on `Win64`, `Linux`, `Mac`, `Android`, and `IOS`. |
| **Live Unity Editor (2022.3 LTS / Unity 6) & Device IL2CPP Builds** | **Not yet tested** | Live UPM tarball import in Unity Editor, Inspector serialization, and IL2CPP AOT player builds (`iOS`, `Android`, `WebGL`, `Windows`, `macOS`) require a Unity Editor installation. |

:::details Full Local Verification Commands (CPU-Safe with `CUDA_VISIBLE_DEVICES=`)
```bash
# 1. Build native C99 FFI core
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release

# 2. Run UE5 C++20 (-fno-exceptions -fno-rtti) macro-pollution + E2E serving/GGUF tests
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure

# 3. Run C# netstandard2.1/net8.0 + Unity adapter live FFI test suite
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 4. Run Python offline training & unified UE5/Unity export example
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py --out-dir target/game-engine-models

# 5. Pre-flight verify UE5 .zip and Unity UPM .tgz packaging
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```
:::

---

## 7. Related Guides & References

- [08 — Polyglot Native Interop & Game / Mobile Engines](08-polyglot-interop-and-engines.md)
- [04 — Models & High-Throughput Serving](04-models-and-serving.md)
- [10 — Model I/O (GGUF/Safetensors), HF Accelerate & Benchmarks](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — C# / Unity IL2CPP Interop Architecture](../architecture/11-csharp-unity-interop.md)
- [UE5 Plugin Drop-In README](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [Unity UPM Drop-In README](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [SynOP Release Runbook](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
