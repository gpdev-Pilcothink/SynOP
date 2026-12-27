# SynOP Unity UPM Package (`com.synop.runtime`)

Drop-in Unity Package Manager (UPM) runtime for **Unity 2022.3 LTS** and **Unity 6 (`6000.x`)**, supporting both **Mono** and **IL2CPP AOT** with zero NuGet runtime dependencies and zero-GC frame-loop inference.

> **Core Philosophy**: Unity does **not** need an in-engine training framework. Train offline in Python (`synop-rs`) or Rust, export compact `.safetensors` or quantized `.gguf` weights (+ optional LoRA adapters), distribute them via `StreamingAssets`, `TextAsset`, or `Addressables`, and serve them in real time inside Unity with hot-swap and frame budgets.

---

## 1. Quick Start (UPM Install)

### Option A — From a GitHub Release Tarball (Recommended)
1. Download `com.synop.runtime-<version>.tgz` from [SynOP Releases](https://github.com/synop-rs/SynOP/releases).
2. In Unity Editor, open **Window → Package Manager → `+` → Add package from tarball...** and select `com.synop.runtime-<version>.tgz`.
3. Import the optional serving samples via **Package Manager → SynOP Native Runtime → Samples → ServingAndDistribution → Import**.

### Option B — Install Locally from Source
```bash
# 1. Build netstandard2.1 SynOP.dll + release libsynop_ffi and stage into unity/Packages/com.synop.runtime/Plugins/
CUDA_VISIBLE_DEVICES= ./scripts/pack_unity_upm.sh

# 2. (Optional) Build a distributable UPM .tgz and verify package.json + .asmdef layout
python3 scripts/package_game_engines.py \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --native-lib target/release/libsynop_ffi.so \
  --verify
```
Or point Unity Package Manager (**Add package from disk...**) directly at `unity/Packages/com.synop.runtime/package.json`.

---

## 2. Package Architecture (`com.synop.runtime`)

`SynOP.dll` targets `netstandard2.1` (C# 9.0, 0 external NuGet packages) and sits under `Plugins/Managed/`. Unity-specific scripts live in `Runtime/Unity/` under `SynOP.Unity.asmdef` (`defineConstraints: ["UNITY_5_3_OR_NEWER"]`, `allowUnsafeCode: true`) to guarantee zero `.asmdef` same-directory collisions.

| Script (`Runtime/Unity/`) | Role |
| :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest` (`ForLinearPolicy`, `ValidateSafetensors`), `SynopTrainedArtifactStore`, and `SynopLinearPolicyModel` — loads `.safetensors` / `.gguf` weights from `StreamingAssets/`, `TextAsset` (`.bytes`), or `Addressables`, validates shapes & IEEE-754 finiteness (`NaN`/`Inf` rejection), and manages generation cutover/rollback. |
| `SynopServingRuntime.cs` | `SynopInferenceBudget` (per-frame token & ms caps), `SynopNpcDialogueSession` (streaming NPC dialogue over `PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `ByteVocabDetokenizer`, `StopCriteriaEvaluator`), and `SynopPipelineServeBridge` with deterministic `IDisposable` cleanup. |
| `SynopModelServingBehaviour.cs` | Drop-in `MonoBehaviour` component exposing Inspector fields (`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes` / `LoadFromFile` / `LoadFromStreamingAssets`, live hot-swap & rollback, zero-GC inference, and deterministic `OnDisable()`/`OnDestroy()` disposal. |
| `SynopUnityExtensions.cs` | Zero-copy `Unity.Collections.NativeArray<T>` ↔ proven-finite `SynOP.Core.Tensor` bridges. |
| `MediaInterop.cs` | Zero-GC `Texture2DToNchwF32` (RGBA32/Color32 → `[1, 3, H, W]`) and `AudioClipToMonoTensorF32` (PCM → `[numSamples]`) using caller-owned scratch buffers. |
| `SpatialInterop.cs` | Unity `Camera` / `Transform` (LH Y-Up) ↔ OpenCV / 3DGS `CameraIntrinsics` & 7D pose conversions. |
| `SynopVecEnvBehaviour.cs` | Optional `FixedUpdate` multi-agent environment bridge using IL2CPP AOT-safe static trampolines. |

---

## 3. Model Distribution (`StreamingAssets` / `TextAsset` / `Addressables`)

Export compact `.safetensors` (v1 + v2 LoRA hot-swap) and `.gguf` weights offline in Python (`examples/python/06_train_export_for_unreal_unity.py`) or Rust using the unified PyTorch/Rust `[Out, In]` serving schema shared identically by both Unity and Unreal Engine 5 (`w1: [HiddenDim, ObsDim]`, `b1: [HiddenDim]`, `w2: [ActionDim, HiddenDim]`, `b2: [ActionDim]`, optional `obs_mean`/`obs_inv_std: [ObsDim]`, optional `lora_a: [LoraRank, HiddenDim]` or `[LoraRank, ObsDim]`, `lora_b: [ActionDim, LoraRank]`, `lora_scale: [1]`):

| Distribution Channel | Best For | Unity Loading Path |
| :--- | :--- | :--- |
| **`TextAsset` (`.safetensors.bytes`)** | Mobile (iOS/Android), WebGL, consoles, zero filesystem I/O | Rename `.safetensors` → `.safetensors.bytes`, assign in Inspector, pass `textAsset.bytes` to `SynopModelDistribution` / `SynopIo.DeserializeSafetensors`. |
| **`StreamingAssets/`** | Desktop / Steam builds, local hot-reload iteration | Desktop: `Path.Combine(Application.streamingAssetsPath, "Models/policy.safetensors")` → `SynopIo.LoadSafetensors`. Android/WebGL: `UnityWebRequest` → `SynopIo.DeserializeSafetensors`. |
| **`Addressables` / Remote DLC** | Live-ops balance updates, seasonal NPC LoRA packs | Load `TextAsset` handle asynchronously, stage into `SynopModelDistribution` for `FiniteState` validation, then hot-swap via `SynopServingRuntime` with automatic rollback on error. |

---

## 4. IL2CPP AOT & Platform Linking

| Target Platform | Native Binary Path (`Plugins/`) | Linking Mode |
| :--- | :--- | :--- |
| **Windows x64** | `Plugins/Windows/x86_64/synop_ffi.dll` | Dynamic (`[DllImport("synop_ffi")]`) |
| **Linux x86_64** | `Plugins/Linux/x86_64/libsynop_ffi.so` | Dynamic (`[DllImport("synop_ffi")]`) |
| **macOS arm64 / Universal** | `Plugins/macOS/arm64/libsynop_ffi.dylib` | Dynamic (`[DllImport("synop_ffi")]`) |
| **Android arm64-v8a** | `Plugins/Android/arm64-v8a/libsynop_ffi.so` | Dynamic (`[DllImport("synop_ffi")]`) |
| **iOS / tvOS / visionOS / WebGL** | `Plugins/iOS/libsynop_ffi.a` | Static IL2CPP AOT (`[DllImport("__Internal")]` under `(UNITY_IOS \|\| UNITY_TVOS \|\| UNITY_VISIONOS \|\| UNITY_WEBGL) && !UNITY_EDITOR`) |

- **Zero-GC hot loop**: Domain scalars (`FiniteF32`, `PositiveF32`, `DeviceAddr`) and `SynopResult<T>` are `readonly struct`s (0B heap allocation); tensor I/O uses `Span<float>` / `ReadOnlySpan<float>` + `fixed` pinning.
- **IL2CPP AOT callbacks**: All reverse P/Invoke callbacks use static `[AOT.MonoPInvokeCallback]` trampolines with `GCHandle` context pointers released deterministically by native `drop_fn` (never pass instance lambdas to native pointers).
- **Deterministic native cleanup**: Always dispose `Tensor`, `SafetensorsBundle`, and serving handles via `using` or `MonoBehaviour.OnDestroy()` to avoid finalizer lag or domain-reload leaks.

---

## 5. Examples (`examples/unity/` & `Samples~/ServingAndDistribution/`)

Five end-to-end Unity serving and distribution examples are provided in [`examples/unity/`](../examples/unity/) and bundled inside the UPM package under `unity/Packages/com.synop.runtime/Samples~/ServingAndDistribution/`:
1. [`SynopPolicyDistributionExample.cs`](../examples/unity/SynopPolicyDistributionExample.cs): Loads a compact `.safetensors` policy from `TextAsset` / `StreamingAssets` / `Addressables`, validates `SynopArtifactManifest`, runs zero-GC `FixedUpdate` inference, and demonstrates zero-downtime hot-swap & rollback.
2. [`SynopNpcDialogueBehaviour.cs`](../examples/unity/SynopNpcDialogueBehaviour.cs): Uses `SynopNpcDialogueSession` + `SynopInferenceBudget` (`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`) for frame-sliced structured NPC dialogue.
3. [`SynopTextureClassifier.cs`](../examples/unity/SynopTextureClassifier.cs): Converts a readable `Texture2D` via `MediaInterop.Texture2DToNchwF32` with a pre-allocated scratch buffer for 0B-GC frame vision classification.
4. [`SynopAudioCommandTrigger.cs`](../examples/unity/SynopAudioCommandTrigger.cs): Extracts mono PCM from `AudioClip` via `MediaInterop.AudioClipToMonoTensorF32` and runs lightweight audio feature + command trigger serving.
5. [`SynopGgufQuantizedServeExample.cs`](../examples/unity/SynopGgufQuantizedServeExample.cs): Loads and inspects compact quantized `.gguf` artifacts via `SynopTrainedArtifactStore` / `GgufFile` for memory-constrained runtime serving.

For the full cross-engine workflow (offline Python `examples/python/06_train_export_for_unreal_unity.py` / Rust export → Unity/UE5 distribution → serving patterns), see [docs/guides/11-unreal-unity-serving-distribution.md](../docs/guides/11-unreal-unity-serving-distribution.md).

---

## 6. Verification Status

| Scope | Status | Details |
| :--- | :---: | :--- |
| **Core C# (`netstandard2.1` + `net8.0`) & Live FFI** | **Verified** | Built with `TreatWarningsAsErrors=true` (0 warnings) and tested via `dotnet test csharp/SynOP.sln` against live `libsynop_ffi.so` (`SynOP.Tests`: C99 P/Invoke, Blittable `Unsafe.SizeOf`, `SynopIo`, `SynOP.Serve`, 0-GC `Span<T>`, GCHandle static trampolines). |
| **Unity Adapter Compilation & Live Execution** | **Verified (via shims)** | `csharp/tests/SynOP.UnityAdapterTests/` compiles the actual `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` files with `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` against Unity API shims and executes live FFI paths via `dotnet test`. |
| **UPM Tarball Packaging (`com.synop.runtime-*.tgz`)** | **Verified** | Validated via `python3 scripts/package_game_engines.py --verify` (`package/` root layout, `package.json` version sync, `Samples~/` inclusion, zero `.asmdef` directory collisions, `LICENSE`). |
| **Live Unity Editor (2022.3 LTS / Unity 6) & IL2CPP Player Builds** | **Not yet tested** | Live Editor UPM import, Inspector serialization, and device IL2CPP AOT builds (`iOS`, `Android`, `WebGL`, `Windows`, `macOS`) require a Unity Editor installation. |

---

## License

Distributed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**. See [`LICENSE`](../LICENSE).
