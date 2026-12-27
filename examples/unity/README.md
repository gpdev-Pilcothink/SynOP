# SynOP Unity Examples — Real-Time Model Serving & Trained Artifact Distribution

SynOP is designed for **offline training (Python [`examples/python/06_train_export_for_unreal_unity.py`](../python/06_train_export_for_unreal_unity.py) / Rust) + zero-GC, IL2CPP-safe real-time serving inside Unity (2022.3 LTS / Unity 6)**. Rather than shipping heavy training graphs inside game builds, you export compact `.safetensors` or `.gguf` artifacts offline, distribute them via `TextAsset` (`.bytes`), `StreamingAssets`, or `Addressables`, validate them at load time, and serve them strictly within your frame budget. See [Guide 11 — Unreal Engine 5 & Unity: Serving & Distribution](../../docs/guides/11-unreal-unity-serving-distribution.md) for the complete cross-engine workflow.

## One-Click Import via Unity Package Manager (UPM)

1. Open **Window -> Package Manager -> `+` -> Add package from disk...** and select `unity/Packages/com.synop.runtime/package.json` (or install via Git URL).
2. Select **SynOP Native Runtime** in Package Manager, open the **Samples** tab, and click **Import** on **Model Serving & Trained Artifact Distribution**.
3. Ensure `libsynop_ffi` (`.dll` / `.so` / `.dylib`) and `SynOP.dll` (`netstandard2.1`) are placed under the package's `Runtime/Plugins/<Platform>/` folder.

## Included Examples

| Script | Use Case | Key SynOP Unity APIs |
| --- | --- | --- |
| `SynopPolicyDistributionExample.cs` | NPC steering/behavior policy served at 50–100 Hz in `FixedUpdate` with live DLC v2 hot-swap & instant rollback | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| `SynopNpcDialogueBehaviour.cs` | Frame-budgeted streaming NPC dialogue with per-character LoRA switching, cached system prompts, and constrained command grammar | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| `SynopTextureClassifier.cs` | Zero-GC `Texture2D` vision classification into top-1 class label & confidence score with hot-swap support | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| `SynopAudioCommandTrigger.cs` | Microphone / `AudioClip` voice command trigger with zero-GC PCM conversion and temporal feature classification | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| `SynopGgufQuantizedServeExample.cs` | Low-VRAM quantized `.gguf` weight distribution & linear serving (`Q8_0`, `Q4_K`, `FP8 E4M3`) | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

## Packaging Offline-Trained Artifacts for Unity

### `.safetensors` Linear / MLP Policy Contract (`SynopLinearPolicyModel`)

Export the following FP32 tensors from Python (`safetensors.torch.save_file`) or Rust (`SynopIo.SerializeSafetensors`) using the standard PyTorch / Rust / Unreal Engine 5 **`[Out, In]`** `Linear` weight layout (so a single exported `.safetensors` drops into both Unity and UE5 unchanged):

- `w1`: `[hiddenDim, obsDim]` (required, evaluated as `x @ w1^T + b1`)
- `b1`: `[hiddenDim]` or `[1, hiddenDim]` (required)
- `w2`: `[actionDim, hiddenDim]` (required, evaluated as `h @ w2^T + b2`)
- `b2`: `[actionDim]` or `[1, actionDim]` (required)
- `obs_mean`: `[obsDim]`, `obs_inv_std`: `[obsDim]` (optional observation standardization)
- `lora_a`: `[rank, hiddenDim]` or `[rank, obsDim]`, `lora_b`: `[actionDim, rank]`, `lora_scale`: `[1]` (optional persona/patch LoRA delta, evaluated as `((h @ lora_a^T) @ lora_b^T) * lora_scale`)

### Distribution Channels in Unity

- **`TextAsset` (bundled in scenes/prefabs/Addressables):** Unity treats arbitrary binary files as `TextAsset` when they end in `.bytes` (for example `npc_steering_v1.safetensors.bytes`). Drag onto the Inspector slot and pass `asset.bytes` into `LoadFromBytes` or `HotSwapFromBytes`.
- **`StreamingAssets` (raw `.safetensors` / `.gguf` on desktop/console):** Place files under `Assets/StreamingAssets/SynOP/` and pass the relative path (e.g., `"SynOP/npc_steering_v1.safetensors"`) to `LoadFromStreamingAssets`.
- **Live Patches & Rollback:** Always validate incoming DLC/CDN bytes with `SynopArtifactManifest` (automatically enforced by `SynopModelServingBehaviour.HotSwapFromBytes`). Any missing tensor, dimension mismatch, or NaN/Inf weight is rejected before cutover, keeping the active model untouched.

## Zero-GC & IL2CPP AOT Checklist

- Pre-allocate `float[]` / `NativeArray<float>` scratch buffers in `Awake()` and reuse them every `Update()` / `FixedUpdate()`.
- Dispose `SynopTrainedArtifactStore`, `SynopLinearPolicyModel`, `SynopNpcDialogueSession`, and `SynopPipelineServeBridge` in `OnDisable()` / `OnDestroy()` (handled automatically by `SynopModelServingBehaviour`).
- Enable **Read/Write Enabled** on any `Texture2D` passed to `MediaInterop.Texture2DToNchwF32`.
- All SynOP C# runtime APIs avoid dynamic code generation (`System.Reflection.Emit`) and return stack-allocated `SynopResult<T>` / `SynopUnitResult` values instead of throwing exceptions on hot paths.
