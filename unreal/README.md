# SynOP Unreal Engine 5 Plugin (`UE 5.3+`)

Drop-in native C++20 (`-fno-exceptions -fno-rtti`) runtime plugin for **serving offline-trained models inside Unreal Engine 5** with compact `.safetensors` / `.gguf` weight distribution, finite numeric verification, frame budgets, and zero-downtime hot-swap.

> **Core Philosophy**: Unreal Engine 5 does **not** need an in-engine training framework. Train offline in Python (`synop-rs`) or Rust, export compact `.safetensors` or quantized `.gguf` weights (+ optional LoRA adapters), distribute them with your game content or patches, and serve them in real time inside UE5 with deterministic frame budgets.

---

## 1. Quick Start (Drop-In Install)

### Option A — From a GitHub Release Archive (Recommended)
1. Download `SynOP-UE5-Plugin-v<version>.zip` from the [SynOP Releases](https://github.com/synop-rs/SynOP/releases) page (it already bundles `cpp/include/synop/`, `generated/include/synop_abi.h`, and prebuilt platform libraries when packaged by CI).
2. Extract the archive so the plugin lives at `<YourUEProject>/Plugins/SynOP/SynOP.uplugin`.
3. Enable `"SynOP"` in `<YourUEProject>.uproject`:
   ```json
   {
     "Plugins": [
       { "Name": "SynOP", "Enabled": true }
     ]
   }
   ```
4. Add `"SynOPRuntime"` to `PublicDependencyModuleNames` in your game module's `*.Build.cs`, then regenerate project files.

### Option B — Stage Locally from Source
```bash
# 1. Build release libsynop_ffi and stage headers + native lib into unreal/Plugins/SynOP/
CUDA_VISIBLE_DEVICES= ./scripts/pack_unreal_plugin.sh

# 2. (Optional) Build the self-contained drop-in release archive and run integrity checks
python3 scripts/package_game_engines.py \
  --native-lib target/release/libsynop_ffi.so \
  --verify
```
Output archive: `target/release-artifacts/SynOP-UE5-Plugin-v<version>.zip`.

---

## 2. Plugin Architecture (`Source/SynOPRuntime` & `Source/ThirdParty/SynOPFFI`)

All plugin headers wrap `#include "synop/synop.hpp"` inside `THIRD_PARTY_INCLUDES_START` / `#pragma push_macro` / `#pragma pop_macro` guards so SynOP compiles cleanly alongside `CoreMinimal.h` and `Windows.h` with `bEnableExceptions = false` and `bUseRTTI = false`.

| Header (`Source/SynOPRuntime/Public/`) | Role |
| :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, and `FSynopLinearPolicyModel` — loads `.safetensors` / `.gguf` weights from `Content/Models/` or cooked Pak memory (`TArrayView<const uint8>`), checks manifest shapes & IEEE-754 finiteness (`NaN`/`Inf` rejection), and manages generation cutover/rollback. |
| `SynopServingRuntime.h` | Pure C++20 serving runtime (`-fno-exceptions -fno-rtti`): `FSynopNpcDialogueSession` (uniting `PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) and `FSynopPipelineServeBridge` for frame-budgeted streaming serving. |
| `SynopModelServingComponent.h` | Blueprint-spawnable `USynopModelServingComponent` (`UCLASS`) exposing `ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities`, and safe `EndPlay()` teardown (`*.generated.h` strictly last). |
| `SynOPRuntimeModule.h` | `IModuleInterface` loader handling platform dynamic libs (`Win64`/`Linux`/`Mac`/`Android`, Live Coding / `dlclose`-safe 1032B TLS `PanicFirewall`) and static linking (`IOS` `libsynop_ffi.a`). |
| `SynopUnrealTypes.h` | Zero-exception bridges between UE5 `TArrayView<const float>` / `TArray<float>` and proven-finite `synop::TypedTensor<synop::FiniteState>`. |
| `SynopUnrealMedia.h` | `Bgra8PixelsToNchwF32` (`PF_B8G8R8A8` `FColor` → NCHW `[1, 3, H, W]`) and `InterleavedPcmToMonoTensorF32` (`ISubmixBufferListener` / `USoundWave` PCM → `[NumFrames]`). |
| `SynopUnrealSpatial.h` | UE5 Left-Handed Z-Up (cm) ↔ OpenCV Right-Handed Y-Down (m) conversion plus 3DGS / NeRF camera intrinsics & pose interop. |
| `SynopVecEnvBridge.h` / `SynopVecEnvComponent.h` | Optional synchronous game-thread environment bridge for offline rollout collection or evaluation harnesses. |

---

## 3. Model Distribution (`Content/Models/*.safetensors`)

Export your trained model offline from Python (`examples/python/06_train_export_for_unreal_unity.py` / `synop.io.save_safetensors`) or Rust (`synop_io::serialize_safetensors_with_metadata`) using the unified PyTorch/Rust `[Out, In]` serving key schema (shared identically by both UE5 and Unity):

| Tensor Key | Unified Shape (`[Out, In]`) | Required | Purpose |
| :--- | :--- | :---: | :--- |
| `w1`, `b1` | `[HiddenDim, ObsDim]`, `[HiddenDim]` | Yes | Hidden projection weights & bias (`F32` / `BF16`, $h = \sigma(x W_1^\top + b_1)$) |
| `w2`, `b2` | `[ActionDim, HiddenDim]`, `[ActionDim]` | Yes | Output head weights & bias (`F32` / `BF16`, $y = h W_2^\top + b_2$) |
| `obs_mean`, `obs_inv_std` | `[ObsDim]`, `[ObsDim]` | Optional | Online observation normalization $(x - \mu) \odot \sigma^{-1}$ |
| `lora_a`, `lora_b`, `lora_scale` | `[LoraRank, HiddenDim]` (or `[LoraRank, ObsDim]`), `[ActionDim, LoraRank]`, `[1]` | Optional | Output-layer low-rank adapter hot-swappable per NPC / balance patch |

### Packaging Models in UE5
Place exported `.safetensors` (or `.gguf`) files under `Content/Models/` and configure `Config/DefaultGame.ini`:
- **Pak-resident memory load (recommended for shipping & consoles)**: add `(Path="Models")` to `DirectoriesToAlwaysStageAsUFS`, read bytes with `FFileHelper::LoadFileToArray(Bytes, *FullPath)`, and deserialize directly from memory via `SynopModelDistribution.h` / `synop::io::deserialize_safetensors(Bytes)`.
- **Direct OS file / mmap load (editor & desktop hot-reload)**: add `(Path="Models")` to `DirectoriesToAlwaysStageAsNonUFS` and load from `FPaths::ProjectContentDir() / TEXT("Models/policy_v1.safetensors")` via `synop::io::load_safetensors`.

### Zero-Downtime Hot-Swap & Rollback
1. Load candidate `.safetensors` (or LoRA delta) bytes from a patch Pak, DLC mount, or local watch directory off the hot tick path.
2. Validate manifest dimensions and `FiniteState` (`NaN`/`Inf` check) on the candidate bundle — invalid weights are rejected before touching the active model.
3. Perform atomic generation cutover (`synop::serve::WeightHotSwapCoordinator::push_cutover` → `commit_cutover`). If the candidate fails validation or its first health check, call `rollback_cutover()` to restore the previous known-good generation with zero dropped frames.

---

## 4. Examples (`examples/unreal/`)

Four practical UE5 serving and distribution examples live under [`examples/unreal/`](../examples/unreal/):
1. [`SynopPolicyExportAndServe.cpp`](../examples/unreal/SynopPolicyExportAndServe.cpp) (**Runnable CMake E2E**): Offline `.safetensors` export (`obs_mean`/`obs_inv_std` + LoRA adapter), `FSynopArtifactManifest` validation, real-time `FSynopLinearPolicyModel` inference from `TArray<float>`, corrupt-payload rejection, atomic v2 hot-swap, and instant rollback.
2. [`SynopQuantizedGgufServe.cpp`](../examples/unreal/SynopQuantizedGgufServe.cpp) (**Runnable CMake E2E**): GGUF v3 weight export (`GgufWriter`), `FSynopTrainedArtifactStore` loading & validation, compression inspection (`F32` vs `Q8_0` vs `Q4_K`), and quantized linear serving (`fp8_scaled_linear` / `gguf_linear`).
3. [`SynopNpcDialogueActor.h`](../examples/unreal/SynopNpcDialogueActor.h) (**UE5 `AActor` Drop-In**): Frame-budgeted NPC dialogue & structured command streaming via `FSynopNpcDialogueSession` (`PrefixRadixCache`, per-NPC `PersonaLoraId` routing, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`).
4. [`SynopCameraVisionComponent.h`](../examples/unreal/SynopCameraVisionComponent.h) (**UE5 `UActorComponent` Drop-In**): Converts UE5 `PF_B8G8R8A8` (`TArray<FColor>`) render-target pixels via `Bgra8PixelsToNchwF32` into proven-finite NCHW `[1, 3, H, W]` tensors for `.safetensors` vision classification.

For full offline-to-engine recipes (Python `examples/python/06_train_export_for_unreal_unity.py` / Rust export → UE5/Unity distribution → serving patterns), see [docs/guides/11-unreal-unity-serving-distribution.md](../docs/guides/11-unreal-unity-serving-distribution.md).

---

## 5. Verification Status

| Scope | Status | Details |
| :--- | :---: | :--- |
| **Native C++20 UE5 Headers & Live FFI** | **Verified** | Compiled with `g++ -std=c++20 -Wall -Wextra -Werror -fno-exceptions -fno-rtti` under full pollution of all **15 invasive UE5 `CoreMinimal.h` + `Windows.h` macros** (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`), verifying macro preservation and live execution against `libsynop_ffi` (`ctest --test-dir cpp/build -R synop_ue5_adapter`). |
| **Plugin Archive Packaging (`SynOP-UE5-Plugin-v*.zip`)** | **Verified** | Validated via `python3 scripts/package_game_engines.py --verify` (self-contained `Include/synop/` + `synop_abi.h`, `SynOP.uplugin` JSON version sync, `LICENSE`, zero duplicate entries). |
| **Live UE5 Editor / UBT / UHT & Packaged Shipping Builds** | **Not yet tested** | Requires a licensed Unreal Engine 5.3+ installation (`UnrealBuildTool` / `UnrealHeaderTool` compilation on `Win64`, `Linux`, `Mac`, `Android`, and `IOS`). |

---

## License

Distributed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [`LICENSE`](../LICENSE).
