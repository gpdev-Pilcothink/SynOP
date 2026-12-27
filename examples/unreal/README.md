# SynOP Unreal Engine 5 (UE 5.3+) Examples

Unreal Engine games rarely need an in-engine training framework. Instead, SynOP for UE5 focuses on:

1. **Trained Artifact Distribution**: loading, schema/finite-verifying, and zero-downtime hot-swapping `.safetensors` and `.gguf` weights trained offline in Python ([`examples/python/06_train_export_for_unreal_unity.py`](../python/06_train_export_for_unreal_unity.py)) or Rust.
2. **Real-Time Model Serving**: running deterministic, `-fno-exceptions -fno-rtti` C++20 inference inside strict UE5 gameplay frame budgets.

For the full cross-engine workflow (offline export → packaging → serving & hot-swap), see [Guide 11 — Unreal Engine 5 & Unity: Serving & Distribution](../../docs/guides/11-unreal-unity-serving-distribution.md).

## Examples Included

| File | Kind | What It Demonstrates |
| :--- | :--- | :--- |
| `SynopPolicyExportAndServe.cpp` | **Runnable CMake E2E** | Offline `.safetensors` export (with `obs_mean`/`obs_inv_std` + LoRA adapter), `FSynopArtifactManifest` validation, real-time `FSynopLinearPolicyModel` inference from `TArray<float>`, corrupt-payload rejection, atomic v2 hot-swap, and instant rollback. |
| `SynopQuantizedGgufServe.cpp` | **Runnable CMake E2E** | GGUF v3 weight export (`GgufWriter`), `FSynopTrainedArtifactStore` loading & manifest validation, compression-size inspection (`F32` vs `Q8_0` vs `Q4_K`), and quantized linear serving via `fp8_scaled_linear` and `gguf_linear`. |
| `SynopNpcDialogueActor.h` | **UE5 `AActor` Drop-In** | Frame-budgeted NPC dialogue & JSON command streaming via `FSynopNpcDialogueSession` (`PrefixRadixCache` world-lore reuse, per-NPC `PersonaLoraId` routing, `GrammarBitmaskFsm` constraints, and `ByteVocabDetokenizer`). |
| `SynopCameraVisionComponent.h` | **UE5 `UActorComponent` Drop-In** | Converting UE5 `PF_B8G8R8A8` (`TArray<FColor>`) render-target pixels to finite-verified NCHW `[1, 3, H, W]` RGB tensors (`SynopUnrealMedia.h`) and classifying frames with an offline-trained `.safetensors` model. |

## Building & Running the Standalone Demos

The two `.cpp` examples build directly against `libsynop_ffi` and the real UE5 plugin headers under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror` using lightweight `TArray`/`TArrayView` shims (no Unreal Editor installation required):

```bash
# 1. Build the Rust FFI shared library (if not already built)
cargo build -p synop-ffi

# 2. Configure & build the C++20 UE5 targets
cmake -S cpp -B cpp/build -DBUILD_TESTING=ON
cmake --build cpp/build --target \
    synop_ue5_adapter_no_except_test \
    synop_ue5_policy_serve_example \
    synop_ue5_gguf_serve_example

# 3. Run all UE5 tests and E2E examples via CTest
ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

## Integrating the Drop-In Headers in a UE5 Project

1. Copy `unreal/Plugins/SynOP` into your project's `Plugins/SynOP` directory and place the built `libsynop_ffi` binary in the plugin's `ThirdParty` library path.
2. Add `"SynOPRuntime"` to your game module's `PublicDependencyModuleNames` in `<Game>.Build.cs`.
3. Drop `SynopNpcDialogueActor.h` or `SynopCameraVisionComponent.h` into your game module's `Source/<Game>/Public/` folder, or attach `USynopModelServingComponent` directly to any `AActor`.
