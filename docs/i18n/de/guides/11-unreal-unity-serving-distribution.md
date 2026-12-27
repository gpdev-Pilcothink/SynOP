# 11 — Unreal Engine 5 & Unity: Serving & Modell-Distribution

:::tldr
- **Ziel** | Policies, Klassifikatoren und NPC-Modelle offline in Python (`synop-rs`) oder Rust trainieren, ein einheitliches `[Out, In]`-`.safetensors`-Artefakt (v1 + v2-LoRA-Hot-Swap) oder quantisiertes `.gguf`-Artefakt exportieren und es in Echtzeit in **Unreal Engine 5.3+** sowie **Unity 2022.3 LTS / Unity 6** mit deterministischen Frame-Budgets und Zero-Downtime-Rollback ausliefern.
- **Reihenfolge** | Offline exportieren (`06_train_export_for_unreal_unity.py`) -> engine-übergreifendes `[Out, In]`-Schema & `FiniteState`-Gate verifizieren -> UE5 (`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`) oder Unity (`com.synop.runtime-0.1.0-alpha.1.tgz`) integrieren -> die 9 Engine-Beispiele ausführen -> mit `scripts/package_game_engines.py` paketieren.
- **Garantie** | 0 Trainings-Frameworks in der Engine, 0 externe NuGet-/C++-Abhängigkeiten, `-fno-exceptions -fno-rtti`-UE5-C++20, 0B-GC-Hot-Loops in Unity (`Span<T>` / `NativeArray<T>`), IL2CPP-AOT-`__Internal`-Static-Link-Sicherheit sowie atomares `WeightHotSwapCoordinator`-Rollback bei NaN/Inf oder Schema-Abweichung.
:::

> **Designphilosophie**: Game-Engines benötigen **kein** eingebettetes Trainings-Framework. Belassen Sie Training, Destillation und Quantisierung offline in Python (`synop-rs`) oder Rust, liefern Sie kompakte, verifizierte `.safetensors`- oder `.gguf`-Gewichtspakete gemeinsam mit Spielinhalten oder Live-Ops-Patches aus und führen Sie deterministische Inferenz strikt innerhalb von 60 FPS (16.6 ms) oder 120 FPS (8.3 ms) Frame-Budgets aus.

## 1. End-to-End-Serving-Topologie: Offline-Training bis in die Engine

Ein einziger Offline-Export erzeugt identische Gewichts-Binärdateien, die sowohl von Unreal Engine 5 (`SynopModelDistribution.h`) als auch von Unity (`SynopModelDistribution.cs`) direkt über denselben abhängigkeitsfreien nativen `libsynop_ffi`-Kern konsumiert werden.

```mermaid
flowchart TD
    subgraph S1["Stufe 1: Offline-Training & Export (Python / Rust)"]
        TRAIN["Training / Destillation / Quantisierung<br/>Python (synop-rs) oder Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["Einheitlicher Einzelartefakt-Export<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>oder quantisiertes .gguf v3"]
        TRAIN --> EXP
    end

    subgraph S2["Stufe 2: Content-Distribution & Manifest-Gate"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS-Pak oder NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["Manifest- + Shape- + FiniteState-Gate<br/>Fehlende Keys, Shape-Drift & NaN/Inf abweisen"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["Stufe 3: Echtzeit-Serving in der Engine"]
        POL["Policy-Tick (0B Frame-Allokation)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["NPC-Dialog (Frame-Sliced)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["Vision- & Audio-Serving<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["Zero-Downtime-Hot-Swap & Rollback<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [SINGLE ARTIFACT] Identischer `[Out, In]`-Vertrag über alle Engines
Sowohl `FSynopLinearPolicyModel` (UE5 C++20) als auch `SynopLinearPolicyModel` (Unity C#) verwenden die PyTorch-`nn.Linear`- / Rust-`[Out, In]`-Gewichtsorientierung (`x @ W^T + b`). Exportieren Sie einmalig in Python oder Rust und übernehmen Sie exakt dieselbe `.safetensors`-Datei ohne jede Transposition in UE5 und Unity.

@card [FRAME-SAFE] Exception-freie UE5- & Zero-GC-Unity-Hot-Loops
UE5-Header kompilieren mit `-fno-exceptions -fno-rtti` unter vollständiger Unreal-/Windows-Makro-Isolation (`THIRD_PARTY_INCLUDES_START` + 15 `#pragma push_macro`-Guards). Unity-Hot-Loops verwenden `readonly struct SynopResult<T>`, `Span<float>` und `NativeArray<float>` mit 0B Heap-Allokation pro Frame.

@card [ATOMIC CUTOVER] `WeightHotSwapCoordinator` + `FiniteState`-Gate
Kandidaten-`.safetensors` oder LoRA-Patches werden geparst, auf ihr Schema geprüft und IEEE-754-Endlichkeits-verifiziert (`SYNOP_ERR_NON_FINITE`), bevor der Live-Slot berührt wird. Vorherige Gewichte bleiben bis zum Aufruf von `CommitHotSwap()` / `CommitActiveModel()` für ein sofortiges Ein-Aufruf-Rollback erhalten.
:::

---

## 2. Engine-übergreifendes `[Out, In]`-Tensor-Schema & Validierungsvertrag

Sowohl UE5 (`FSynopArtifactManifest` + `FSynopLinearPolicyModel`) als auch Unity (`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`) erzwingen exakt denselben `.safetensors`-v1-Schlüssel- und Shape-Vertrag:

| Tensor-Schlüssel | Einheitliche Shape (`[Out, In]`) | DType | Erforderlich | Mathematische Semantik |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **Ja** | Verdeckte Projektion $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]` (oder `[1, HiddenDim]`) | `F32` / `BF16` | **Ja** | Bias der verdeckten Schicht |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **Ja** | Ausgabekopf $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]` (oder `[1, ActionDim]`) | `F32` / `BF16` | **Ja** | Bias des Ausgabekopfs |
| `obs_mean` | `[ObsDim]` | `F32` | Optional | Mittelwert der Eingabebeobachtung $\mu$ (muss mit `obs_inv_std` gepaart sein) |
| `obs_inv_std` | `[ObsDim]` | `F32` | Optional | Inverse Standardabweichung der Eingabe $\sigma^{-1}$: $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (oder `[LoraRank, ObsDim]`) | `F32` / `BF16` | Optional | Niedrigrang-Adapter-Abwärtsprojektion $A$ (gepaart mit `lora_b`) |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | Optional | Niedrigrang-Adapter-Aufwärtsprojektion $B$: $y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | Optional | Skalare Adapterstärke $\alpha$ (Standardwert `1.0`, falls weggelassen) |

Nehmen Sie leichtgewichtige String-Metadaten unter `"__metadata__"` (`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`) auf, damit Game-Clients die Artefakt-Kompatibilität prüfen können, bevor sie einen Hot-Swap stagen.

### Dreistufiges Distributions-Validierungs-Gate

Bevor eine Payload von der Festplatte, aus einem Pak, einem `TextAsset` oder über Remote-`Addressables` in den aktiven Serving-Slot übernommen wird, führen beide Engines automatisch drei Prüfungen aus:
1. **Schema- & Shape-Prüfung**: Bestätigung der Pflichtschlüssel (`w1`, `b1`, `w2`, `b2`), kompatibler `[Out, In]`-Matrixdimensionen (`w1.shape == [HiddenDim, ObsDim]`, `w2.shape == [ActionDim, HiddenDim]`), Paarvollständigkeit für `obs_mean`/`obs_inv_std` sowie Paarvollständigkeit + Rang-Übereinstimmung für `lora_a`/`lora_b`.
2. **Numerischer `FiniteState`-Nachweis**: Verifikation über `synop::Tensor::assert_finite` (UE5) bzw. `Tensor.AssertFinite()` (Unity), dass jeder Tensor null `NaN`- oder `+/-Inf`-Werte enthält. Beschädigte Downloads oder instabile Exporte scheitern sauber mit `SYNOP_ERR_NON_FINITE`.
3. **Unveränderliches Staging vor dem Cutover**: Das vollständige Kandidatenmodell wird aufgebaut und validiert, bevor die aktiven Serving-Gewichte berührt oder die Generation des `WeightHotSwapCoordinator` erhöht werden.

---

## 3. Vollständige Playbooks: Python-Export -> UE5 -> Unity

Wählen Sie unten einen Tab für ausführbare Befehle, vollständigen Integrationscode und jedes enthaltene Beispiel für den Offline-Export in Python, Unreal Engine 5.3+ und Unity 2022.3 LTS / Unity 6.

:::tabs group=engine
@tab [python] Python (Offline-Training & Export)
**Ausführbares Skript**: [`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — trainiert reale 2-schichtige MLP-Steuerungs-Policies sowie einen 4×4-RGB-Vision-Klassifikator offline in abhängigkeitsfreiem Python (`synop-rs`, 0 NumPy / 0 PyTorch, Rust-`Tape`-Autograd + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`), verifiziert die Endlichkeit jedes Tensors und exportiert 5 sofort einsatzbereite Artefakte in `--out-dir` (standardmäßig `target/game-engine-models`):
- **`npc_policy_v1.safetensors`**: 2-schichtiges Basis-Steuerungs-MLP (`w1: [16, 8]`, `w2: [4, 16]`) + `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`**: Feingetunte v2-Gewichte + LoRA für die Ausgabeschicht (`lora_a: [4, 16]`, `lora_b: [4, 4]`, `lora_scale: [1] = 0.5`) für Live-Hot-Swap
- **`npc_policy_v1.gguf`**: Dichtes GGUF-v3-F32-Archiv (`w1`, `b1`, `w2`, `b2`) mit `synop.*`-Metadaten über `synop.io.GgufWriter`
- **`vision_classifier_v1.safetensors`**: 3-Klassen-4×4-RGB-NCHW-Klassifikator (`obs_dim=48`, `hidden_dim=16`, `action_dim=3`) für UE5 `USynopCameraVisionComponent` & Unity `SynopTextureClassifier`
- **`reference_eval.json`**: Deterministische Referenz-Beobachtungen, Logits und Argmax für die Bit-Paritätsprüfung zwischen Python ↔ UE5 C++20 ↔ Unity C#

```bash
# Run offline training + unified export for BOTH Unreal Engine 5 and Unity (0 NumPy / 0 PyTorch)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### Einheitliches `.safetensors` (v1-Basis + v2-LoRA-Hot-Swap) & `.gguf` exportieren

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

### Direkt aus reinem Rust exportieren (`synop-io` + `synop-compute`)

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
**Release-Archiv**: `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` (erstellt über `scripts/package_game_engines.py` — eigenständiges `SynOP/`-Plugin mit gebündeltem `cpp/include/synop/`, `generated/include/synop_abi.h`, `unreal/README.md`, `LICENSE` und plattformspezifischer `libsynop_ffi`).
**Plugin-Leitfaden**: [`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **Beispielverzeichnis**: [`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### Zentrale UE5-Serving- & Distributions-Header (`Source/SynOPRuntime/Public/`)

| Header | Primäre Typen | Zuständigkeit |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, `FSynopLinearPolicyModel` | Lädt `.safetensors` / `.gguf` von der Festplatte oder aus Pak-`TArrayView<const uint8>`, erzwingt `[Out, In]`-Shapes & `FiniteState` (`NaN`/`Inf`-Abweisung), führt `InferLogits` / `InferProbabilities` aus und koordiniert Hot-Swap / Rollback über `WeightHotSwapCoordinator`. |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`, `FSynopPipelineServeBridge` | Reines C++20 (`-fno-exceptions -fno-rtti`) für NPC-Streaming-Dialoge (`PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) sowie benannte Multi-Paradigma-Routen (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`). |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | Blueprint-fähige `UCLASS()`-Komponente mit `ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities` und sicherem `EndPlay()`-Abbau (`*.generated.h` strikt zuletzt). |
| `SynopUnrealMedia.h` & `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`, `InterleavedPcmToMonoTensorF32`, `FromTArrayViewFinite` | Exception-freie Brücken zwischen UE5-`TArray<FColor>` (`PF_B8G8R8A8`), Audio-PCM, `TArrayView<const float>` und `TypedTensor<FiniteState>`. |

### Drop-in-Code für UE5-Serving, Hot-Swap & NPC-Streaming (`-fno-exceptions -fno-rtti`)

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

### Alle 4 Unreal-Engine-5-Beispiele (`examples/unreal/`)

| Beispiel | Typ | Demonstrierte Funktionen |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **Ausführbares CMake-E2E** | Offline-`.safetensors`-Export (`obs_mean`/`obs_inv_std` + LoRA), `FSynopArtifactManifest`-Validierung, `FSynopLinearPolicyModel`-Inferenz aus `TArray<float>`, Abweisung von NaN-/beschädigten Payloads, atomares v2-Hot-Swap und sofortiges Rollback. |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **Ausführbares CMake-E2E** | GGUF-v3-Export (`GgufWriter`), Laden & Manifest-Verifikation über `FSynopTrainedArtifactStore`, Speicherbedarfsprüfungen (`F32` vs. `Q8_0` vs. `Q4_K`) sowie quantisiertes lineares Serving (`fp8_scaled_linear` & `gguf_linear`). |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **UE5-`AActor`-Drop-in** | Frame-budgetiertes NPC-Dialog- und JSON-Befehls-Streaming (`TokensPerTickBudget`) über `FSynopNpcDialogueSession`, `PrefixRadixCache`, NPC-spezifische `PersonaLoraId` und `GrammarBitmaskFsm`. |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **UE5-`UActorComponent`-Drop-in** | Konvertiert `UTextureRenderTarget2D`-`PF_B8G8R8A8`-Frames (`TArray<FColor>`) über `Bgra8PixelsToNchwF32` in nachweislich endliche `[1, 3, H, W]`-NCHW-Tensoren und führt `.safetensors`-Klassifikation aus. |

```bash
# Build and run the standalone C++20 UE5 E2E examples + macro-pollution adapter test via CTest
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**Release-Archiv**: `com.synop.runtime-0.1.0-alpha.1.tgz` (standardkonformer UPM-Tarball, erstellt über `scripts/package_game_engines.py`, inklusive `SynOP.dll` (`netstandard2.1`, 0 NuGet-Abhängigkeiten), `Runtime/Unity/*.cs` unter `SynOP.Unity.asmdef`, `Samples~/ServingAndDistribution/`, `unity/README.md` und `LICENSE`).
**UPM-Leitfaden**: [`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **Beispielverzeichnis**: [`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### Zentrale Unity-Serving- & Distributions-Skripte (`Runtime/Unity/`)

| Skript | Primäre Typen | Zuständigkeit |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`, `SynopTrainedArtifactStore`, `SynopLinearPolicyModel` | Lädt `.safetensors` / `.gguf` aus `TextAsset.bytes`, `StreamingAssets/` oder `Addressables`, erzwingt einheitliche `[Out, In]`-Shapes & IEEE-754-Endlichkeit, führt 0B-GC-Inferenz auf `Span<float>` / `NativeArray<float>` aus (`InferLogitsInto`, `InferProbabilitiesInto`, `InferArgmax`) und steuert Hot-Swap/Rollback. |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`, `SynopNpcDialogueSession`, `SynopPipelineServeBridge` | Überwacht Token- und Millisekunden-Budgets pro Frame (`BeginFrame`, `HasBudget`, `TryStepToken`), führt Streaming-NPC-Dialoge aus (`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`) und bietet Multi-Routen-Serving mit deterministischem `IDisposable`. |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | Drop-in-`MonoBehaviour` mit Inspector-Feldern (`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes` / `LoadFromStreamingAssets`, `HotSwapFromBytes`, `RollbackModel`, `CommitActiveModel` und automatischer Freigabe in `OnDisable()`/`OnDestroy()`. |
| `MediaInterop.cs` & `SynopUnityExtensions.cs` | `Texture2DToNchwF32`, `AudioClipToMonoTensorF32`, `FromNativeArrayFinite` | Zero-GC-Brücken für Pixel, PCM-Audio und `Unity.Collections.NativeArray<T>` auf Basis aufrufereigener Scratch-Puffer. |

### Drop-in-Code für Unity-Serving, Hot-Swap & NPC-Streaming (Mono- & IL2CPP-AOT-sicher)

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

### Alle 5 Unity-Beispiele (`examples/unity/` & UPM `Samples~/ServingAndDistribution/`)

| Skript | Anwendungsfall | Zentrale SynOP-Unity-APIs |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | 50–100 Hz `FixedUpdate`-Steuerungs-/Verhaltens-Policy aus `TextAsset` / `StreamingAssets` / `Addressables` mit Live-v2-DLC-Hot-Swap & sofortigem Rollback | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | Frame-budgetierter Streaming-NPC-Dialog (`_maxTokensPerFrame`, `_maxMillisecondsPerFrame`) mit NPC-spezifischem LoRA-Persona-Wechsel & grammatikbeschränkten Gameplay-Befehlstokens | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | Zero-GC-`Texture2D`-Frame-Klassifikation mit aufrufereigenen Scratch-Puffern, Konfidenz-Gate und Hot-Swap-Rollback | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | Mikrofon- / `AudioClip`-Sprachbefehls-Auslöser mit Zero-GC-Mono-PCM-Konvertierung sowie zeitlichen RMS- und Nulldurchgangs-Merkmalen | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | VRAM-arme quantisierte `.gguf`-Gewichtsdistribution & lineares Serving (`Q8_0`, `Q4_K`, `FP8 E4M3`) für Mobile- und Handheld-Zielplattformen | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

- **UPM-Installation**: Öffnen Sie **Window -> Package Manager -> `+` -> Add package from tarball...** und wählen Sie `com.synop.runtime-0.1.0-alpha.1.tgz` aus (oder **Add package from disk...** auf `unity/Packages/com.synop.runtime/package.json`); klicken Sie anschließend auf **Samples -> ServingAndDistribution -> Import**.
- **Statisches IL2CPP-Linking**: In Player-Builds für iOS, tvOS, visionOS und WebGL (`!UNITY_EDITOR`) schaltet `SynopNativeLib.LibName` automatisch auf `[DllImport("__Internal")]` für das statische `libsynop_ffi.a` um.
:::

---

## 4. Distributionskanäle, Frame-Budgets & Zero-Downtime-Hot-Swap

### 4.1 Plattform-Distributionsmatrix

| Zielplattform | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | Empfohlenes Format |
| :--- | :--- | :--- | :--- |
| **Desktop (Win64 / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` `LoadFromFile` oder `UFS`-Pak `LoadFromMemory`) | `StreamingAssets/SynOP/*.safetensors` (`LoadFromStreamingAssets`) oder `TextAsset` | `.safetensors` (`F32`/`BF16`) oder `.gguf` |
| **Konsolen & paketierte Shipping-Builds** | Cooked `.pak` (`DirectoriesToAlwaysStageAsUFS`) -> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset` (`.safetensors.bytes`) oder `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **Mobile (iOS / Android) & WebGL** | Cooked-Pak-Speicher + statisches `libsynop_ffi.a` unter iOS | `TextAsset.bytes` oder `Addressables` (vermeiden Sie `File.ReadAllBytes` in Android-APKs/WebGL) + statisches `__Internal`-Linking | Kompaktes `.safetensors` / `Q4_K`-`.gguf` |
| **Live-Ops / DLC-Patches** | Eingehängtes Patch-`.pak` oder verifizierter Download-Puffer -> `HotSwapFromMemory` | Remote-Katalog-Update über `Addressables` -> `HotSwapFromBytes` | Kleines LoRA-`.safetensors` (`lora_a`, `lora_b`, `lora_scale`) |

### 4.2 Echtzeit-Serving-Muster & Frame-Budget-Leitplanken

1. **Frame-budgetierter Policy-Tick (60 FPS = 16.6 ms · 120 FPS = 8.3 ms)**: Allokieren Sie Beobachtungs- und Aktions-Scratch-Puffer (`TArray<float>` in UE5; `float[]` oder `NativeArray<float>` in Unity) bereits in `BeginPlay()` / `Awake()` vor, um **0B Heap-Allokation pro Frame** sicherzustellen. Verteilen Sie große NPC-Gruppen per Round-Robin über mehrere Ticks (z. B. maximal `K` NPCs pro Tick), damit die KI-Inferenz das Gameplay-Frame-Budget niemals überschreitet.
2. **Frame-geslicter NPC-Dialog (`PrefixRadixCache` + Multi-LoRA + Grammar-FSM)**: Cachen Sie gemeinsame World-Lore-System-Prompts einmal pro Persona (`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`), wechseln Sie Archetypen ohne Duplizierung der Basisgewichte (`PersonaLoraId` / `SwitchPersona`), maskieren Sie Logits auf zulässige JSON-/Verb-Tokens (`GrammarBitmaskFsm`) und begrenzen Sie die Decoding-Schritte pro Frame (`TokensPerTickBudget` in UE5; `SynopInferenceBudget(maxTokensPerFrame, maxMillisecondsPerFrame)` in Unity).
3. **Zero-GC-Kamera- & Audio-Wahrnehmung**:
   - **Vision**: UE5 `Bgra8PixelsToNchwF32` (`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`) und Unity `MediaInterop.Texture2DToNchwF32` (lesbare `Texture2D` -> aufrufereigener `3 * W * H`-Scratch-Puffer).
   - **Audio**: UE5 `InterleavedPcmToMonoTensorF32` (`ISubmixBufferListener` / `USoundWave`) und Unity `MediaInterop.AudioClipToMonoTensorF32` (aufrufereigener PCM-Scratch-Puffer) -> spektraler/zeitlicher Merkmalskopf.
4. **VRAM-armes quantisiertes `.gguf`-Serving**: Packen Sie dichte Projektionsköpfe in `Q8_0` (Blockgröße 32), `Q4_K` (Super-Blockgröße 256) oder kanalweises `FP8 E4M3` und führen Sie `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` bzw. `fp8_scaled_linear` / `Fp8ScaledLinear` direkt über `libsynop_ffi` aus.

### 4.3 Zero-Downtime-Hot-Swap- & Rollback-Protokoll

Sowohl `FSynopTrainedArtifactStore` (UE5) als auch `SynopTrainedArtifactStore` (Unity) delegieren die Generationsverfolgung und Rollback-Sicherheit an den Rust-`WeightHotSwapCoordinator`:

```mermaid
sequenceDiagram
    autonumber
    participant Loader as Patch- / DLC-Loader
    participant Store as ArtifactStore + Manifest
    participant Coord as WeightHotSwapCoordinator
    participant Loop as Frame-Serving-Tick

    Loader->>Store: Kandidaten-v2-.safetensors / LoRA-Bytes stagen (async)
    Store->>Store: [Out, In]-Shapes & FiniteState prüfen (NaN/Inf abweisen)
    Note over Loader,Store: Bei Schema- oder NaN-Fehler -> SYNOP_ERR_NON_FINITE zurückgeben (v1 bleibt aktiv)
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: Nächsten Gameplay-Frame mit Generation v2 ausführen
    Note over Store,Coord: Gesunder Canary -> commit_cutover(v2) gibt v1 frei; Anomalie -> rollback_cutover() stellt v1 wieder her
    Store->>Coord: commit_cutover(v2) oder rollback_cutover()
```

---

## 5. Paketierung von Drop-in-Engine-Releases (`scripts/package_game_engines.py`)

Verwenden Sie den abhängigkeitsfreien Python-3-Packager [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py), um beide Release-Archive zusammenzustellen und selbst zu verifizieren:

:::steps
#### 1. Pre-Flight-Dry-Run-Prüfung
Validieren Sie Plugin-Manifeste (`SynOP.uplugin`, `package.json`), Header-Bestand, `Samples~/ServingAndDistribution/` und das Unity-`.asmdef`-Layout, ohne Dateien zu schreiben:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. Native & verwaltete Binärdateien bauen
Kompilieren Sie die Release-Version von `libsynop_ffi` sowie die `netstandard2.1`-`SynOP.dll`:

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. Beide Archive paketieren & auf Integrität prüfen
Erzeugen Sie `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` und `com.synop.runtime-0.1.0-alpha.1.tgz` unter `target/release-artifacts/`:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. Automatisierte Multi-Plattform-GitHub-Releases
Bei jedem Push eines `v*`-Tags kompiliert `.github/workflows/release-polyglot.yml` `libsynop_ffi` für `linux-x86_64`, `macos-arm64` und `windows-x64` gemeinsam mit `netstandard2.1` `SynOP.dll`, führt `package_game_engines.py --verify` aus und hängt beide Engine-Archive an das GitHub-Release an.
:::

---

## 6. Verifikationsgrenze & transparente Testabdeckung

SynOP unterscheidet explizit zwischen lokal gegen Live-`libsynop_ffi` verifizierten Komponenten und Engine-Editor-Builds, die lizenzierte UE5- bzw. Unity-Editor-Installationen erfordern:

| Verifikationsbereich | Status | Nachweis & genaue Grenze |
| :--- | :---: | :--- |
| **UE5-C++20-Header (`-fno-exceptions -fno-rtti`) & Live-FFI** | **Verifiziert** | Über CMake/CTest (`synop_ue5_adapter_no_except_test`) mit allen **15 invasiven UE5-/Windows-Makros** vordefiniert (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`) kompiliert und live gegen `libsynop_ffi` ausgeführt. |
| **Eigenständige UE5-E2E-Serving- & GGUF-Beispiele** | **Verifiziert** | `synop_ue5_policy_serve_example` (`SynopPolicyExportAndServe.cpp`) und `synop_ue5_gguf_serve_example` (`SynopQuantizedGgufServe.cpp`) laufen live über `ctest --test-dir cpp/build -R "ue5"` und verifizieren `.safetensors`-v1/v2-Hot-Swap, NaN-Abweisung, Rollback sowie `FP8`/`Q8_0`/`Q4_K`-Quantisierungs-Linear-Parität. |
| **Unity-`netstandard2.1`-Kern + Adapter-Live-Ausführung** | **Verifiziert (über Shims)** | `dotnet test csharp/SynOP.sln -c Release` kompiliert die echten Dateien unter `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` mit `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` gegen Unity-API-Shims und führt Serving, Distribution, Hot-Swap sowie 0-GC-`Span<T>`-Pfade live gegen `libsynop_ffi.so` aus. |
| **Release-Archiv-Paketierung (`.zip` & `.tgz`)** | **Verifiziert** | `python3 scripts/package_game_engines.py --verify` prüft eigenständige C99/C++20-Header + `synop_abi.h`, Versionsabgleich zwischen `SynOP.uplugin` / `package.json`, `Samples~/ServingAndDistribution/`, null `.asmdef`-Kollisionen, `LICENSE` sowie duplikatfreie Archiveinträge. |
| **Live-UE5-Editor / UBT / UHT & paketierte Shipping-Builds** | **Noch nicht getestet** | Erfordert eine lizenzierte Unreal-Engine-5.3+-Installation zum Ausführen von `UnrealBuildTool` / `UnrealHeaderTool` und zum Cooking von `.pak`-Bundles für `Win64`, `Linux`, `Mac`, `Android` und `IOS`. |
| **Live-Unity-Editor (2022.3 LTS / Unity 6) & Geräte-IL2CPP-Builds** | **Noch nicht getestet** | Live-UPM-Tarball-Import im Unity-Editor, Inspector-Serialisierung und IL2CPP-AOT-Player-Builds (`iOS`, `Android`, `WebGL`, `Windows`, `macOS`) erfordern eine Unity-Editor-Installation. |

:::details Vollständige lokale Verifikationsbefehle (CPU-sicher mit `CUDA_VISIBLE_DEVICES=`)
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

## 7. Verwandte Leitfäden & Referenzen

- [08 — Polyglotte native Interop & Game- / Mobile-Engines](08-polyglot-interop-and-engines.md)
- [04 — Modelle & Hochdurchsatz-Serving](04-models-and-serving.md)
- [10 — Modell-I/O (GGUF/Safetensors), HF-Beschleunigung & Benchmarks](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — C#- / Unity-IL2CPP-Interop-Architektur](../architecture/11-csharp-unity-interop.md)
- [UE5-Plugin-Drop-in-README](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [Unity-UPM-Drop-in-README](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [SynOP-Release-Runbook](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
