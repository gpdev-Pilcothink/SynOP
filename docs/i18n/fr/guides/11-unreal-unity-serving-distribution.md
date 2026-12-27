# 11 — Unreal Engine 5 & Unity : Serving et distribution de modèles

:::tldr
- **Objectif** | Entraîner hors ligne des politiques, classifieurs et modèles de PNJ en Python (`synop-rs`) ou Rust, exporter un unique artefact unifié `[Out, In]` `.safetensors` (v1 + hot-swap LoRA v2) ou `.gguf` quantifié, puis le servir en temps réel dans **Unreal Engine 5.3+** et **Unity 2022.3 LTS / Unity 6** avec des budgets de frame déterministes et un rollback sans coupure.
- **Ordre** | Exporter hors ligne (`06_train_export_for_unreal_unity.py`) -> vérifier le schéma multi-moteurs `[Out, In]` et la porte `FiniteState` -> intégrer UE5 (`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`) ou Unity (`com.synop.runtime-0.1.0-alpha.1.tgz`) -> exécuter les 9 exemples moteur -> empaqueter avec `scripts/package_game_engines.py`.
- **Garantie** | 0 framework d'entraînement embarqué dans le moteur, 0 dépendance NuGet/C++ externe, UE5 C++20 `-fno-exceptions -fno-rtti`, boucles chaudes Unity 0B-GC sur `Span<T>` / `NativeArray<T>`, sûreté de liaison statique IL2CPP AOT `__Internal`, et rollback atomique via `WeightHotSwapCoordinator` en cas de NaN/Inf ou de dérive de schéma.
:::

> **Philosophie de conception** : Les moteurs de jeu n'ont **pas** besoin d'un framework d'entraînement embarqué. Gardez l'entraînement, la distillation et la quantification hors ligne en Python (`synop-rs`) ou Rust, distribuez des paquets de poids `.safetensors` ou `.gguf` compacts et vérifiés aux côtés du contenu du jeu ou des correctifs live-ops, et exécutez une inférence déterministe strictement dans les budgets de frame 60 FPS (16.6 ms) ou 120 FPS (8.3 ms).

## 1. Topologie de serving hors ligne vers moteur de bout en bout

Un unique export hors ligne produit des binaires de poids identiques consommés directement par Unreal Engine 5 (`SynopModelDistribution.h`) et Unity (`SynopModelDistribution.cs`) au-dessus du même cœur natif `libsynop_ffi` sans dépendance.

```mermaid
flowchart TD
    subgraph S1["Étape 1 : Entraînement hors ligne & export (Python / Rust)"]
        TRAIN["Entraîner / Distiller / Quantifier<br/>Python (synop-rs) ou Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["Export unifié en un seul artefact<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>ou .gguf v3 quantifié"]
        TRAIN --> EXP
    end

    subgraph S2["Étape 2 : Distribution de contenu & porte de manifeste"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS Pak ou NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["Porte Manifeste + Formes + FiniteState<br/>Rejette clés manquantes, dérive de forme & NaN/Inf"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["Étape 3 : Serving temps réel intégré au moteur"]
        POL["Tick de politique (0B alloc/frame)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["Dialogue PNJ (découpé par frame)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["Serving vision & audio<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["Hot-swap sans coupure & rollback<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [ARTEFACT UNIQUE] Contrat `[Out, In]` identique entre moteurs
`FSynopLinearPolicyModel` (UE5 C++20) et `SynopLinearPolicyModel` (Unity C#) utilisent tous deux l'orientation de poids `[Out, In]` de PyTorch `nn.Linear` / Rust (`x @ W^T + b`). Exportez une seule fois en Python ou Rust et déposez exactement le même fichier `.safetensors` dans UE5 et Unity sans aucune transposition.

@card [FRAME-SAFE] Boucles chaudes UE5 sans exception et Unity zéro-GC
Les en-têtes UE5 compilent avec `-fno-exceptions -fno-rtti` sous isolation complète des macros Unreal/Windows (`THIRD_PARTY_INCLUDES_START` + 15 gardes `#pragma push_macro`). Les boucles chaudes Unity utilisent `readonly struct SynopResult<T>`, `Span<float>` et `NativeArray<float>` avec 0B d'allocation sur le tas par frame.

@card [BASCULE ATOMIQUE] `WeightHotSwapCoordinator` + porte `FiniteState`
Les `.safetensors` ou correctifs LoRA candidats sont analysés, vérifiés au niveau du schéma et prouvés finis selon IEEE-754 (`SYNOP_ERR_NON_FINITE`) avant de toucher à l'emplacement actif. Les poids précédents restent conservés pour un rollback instantané en un appel jusqu'à `CommitHotSwap()` / `CommitActiveModel()`.
:::

---

## 2. Schéma de tenseurs `[Out, In]` multi-moteurs & contrat de validation

UE5 (`FSynopArtifactManifest` + `FSynopLinearPolicyModel`) et Unity (`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`) appliquent tous deux exactement le même contrat de clés et de formes `.safetensors` v1 :

| Clé de tenseur | Forme unifiée (`[Out, In]`) | DType | Requis | Sémantique mathématique |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **Oui** | Projection cachée $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]` (ou `[1, HiddenDim]`) | `F32` / `BF16` | **Oui** | Biais de la couche cachée |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **Oui** | Tête de sortie $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]` (ou `[1, ActionDim]`) | `F32` / `BF16` | **Oui** | Biais de la tête de sortie |
| `obs_mean` | `[ObsDim]` | `F32` | Optionnel | Moyenne de l'observation d'entrée $\mu$ (doit être appariée avec `obs_inv_std`) |
| `obs_inv_std` | `[ObsDim]` | `F32` | Optionnel | Inverse de l'écart-type d'entrée $\sigma^{-1}$ : $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (ou `[LoraRank, ObsDim]`) | `F32` / `BF16` | Optionnel | Projection descendante de l'adaptateur bas rang $A$ (appariée avec `lora_b`) |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | Optionnel | Projection ascendante de l'adaptateur bas rang $B$ : $y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | Optionnel | Facteur scalaire de l'adaptateur $\alpha$ (vaut `1.0` par défaut s'il est omis) |

Incluez des métadonnées textuelles légères sous `"__metadata__"` (`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`) afin que les clients de jeu puissent inspecter la compatibilité d'un artefact avant de préparer un hot-swap.

### Porte de validation de distribution en trois étapes

Avant de promouvoir toute charge utile issue du disque, d'un Pak, d'un `TextAsset` ou d'`Addressables` distants vers l'emplacement de serving actif, les deux moteurs exécutent automatiquement trois contrôles :
1. **Vérification du schéma et des formes** : Confirme la présence des clés requises (`w1`, `b1`, `w2`, `b2`), des dimensions matricielles `[Out, In]` compatibles (`w1.shape == [HiddenDim, ObsDim]`, `w2.shape == [ActionDim, HiddenDim]`), la complétude de la paire `obs_mean`/`obs_inv_std`, ainsi que la complétude de la paire et l'alignement du rang pour `lora_a`/`lora_b`.
2. **Preuve numérique `FiniteState`** : Vérifie que chaque tenseur contient zéro `NaN` et zéro `+/-Inf` via `synop::Tensor::assert_finite` (UE5) ou `Tensor.AssertFinite()` (Unity). Les téléchargements corrompus ou exports instables échouent proprement avec `SYNOP_ERR_NON_FINITE`.
3. **Préparation immuable avant bascule** : Construit et valide intégralement le modèle candidat avant de toucher aux poids de serving actifs ou d'incrémenter la génération de `WeightHotSwapCoordinator`.

---

## 3. Playbooks complets : Export Python -> UE5 -> Unity

Sélectionnez un onglet ci-dessous pour consulter les commandes exécutables, le code d'intégration complet et chacun des exemples inclus pour l'export hors ligne Python, Unreal Engine 5.3+ et Unity 2022.3 LTS / Unity 6.

:::tabs group=engine
@tab [python] Python (Entraînement hors ligne & export)
**Script exécutable** : [`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — entraîne hors ligne de véritables politiques de pilotage MLP à 2 couches et un classifieur visuel RGB 4×4 en Python sans dépendance (`synop-rs`, 0 NumPy / 0 PyTorch, autograd Rust `Tape` + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`), vérifie la finitude de chaque tenseur et exporte 5 artefacts prêts au serving dans `--out-dir` (`target/game-engine-models` par défaut) :
- **`npc_policy_v1.safetensors`** : MLP de pilotage de base à 2 couches (`w1: [16, 8]`, `w2: [4, 16]`) + `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`** : Poids v2 affinés + LoRA de couche de sortie (`lora_a: [4, 16]`, `lora_b: [4, 4]`, `lora_scale: [1] = 0.5`) pour le hot-swap à chaud
- **`npc_policy_v1.gguf`** : Archive GGUF v3 dense F32 (`w1`, `b1`, `w2`, `b2`) avec métadonnées `synop.*` via `synop.io.GgufWriter`
- **`vision_classifier_v1.safetensors`** : Classifieur NCHW RGB 4×4 à 3 classes (`obs_dim=48`, `hidden_dim=16`, `action_dim=3`) pour `USynopCameraVisionComponent` (UE5) et `SynopTextureClassifier` (Unity)
- **`reference_eval.json`** : Observations, logits et argmax de référence déterministes pour la vérification de parité binaire Python ↔ UE5 C++20 ↔ Unity C#

```bash
# Run offline training + unified export for BOTH Unreal Engine 5 and Unity (0 NumPy / 0 PyTorch)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### Exporter des fichiers unifiés `.safetensors` (base v1 + hot-swap LoRA v2) et `.gguf`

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

### Exporter directement depuis du Rust pur (`synop-io` + `synop-compute`)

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
**Archive de release** : `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` (générée via `scripts/package_game_engines.py` — plugin `SynOP/` autonome embarquant `cpp/include/synop/`, `generated/include/synop_abi.h`, `unreal/README.md`, `LICENSE` et la bibliothèque plateforme `libsynop_ffi`).
**Guide du plugin** : [`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **Dossier des exemples** : [`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### En-têtes principaux de serving et distribution UE5 (`Source/SynOPRuntime/Public/`)

| En-tête | Types principaux | Responsabilité |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, `FSynopLinearPolicyModel` | Charge `.safetensors` / `.gguf` depuis le disque ou un `TArrayView<const uint8>` issu d'un Pak, impose les formes `[Out, In]` et `FiniteState` (rejet `NaN`/`Inf`), exécute `InferLogits` / `InferProbabilities` et coordonne hot-swap / rollback via `WeightHotSwapCoordinator`. |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`, `FSynopPipelineServeBridge` | Dialogue PNJ en streaming en C++20 pur (`-fno-exceptions -fno-rtti`) (`PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) et routes nommées multi-paradigmes (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`). |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | Composant `UCLASS()` instanciable en Blueprint exposant `ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities`, ainsi qu'une libération sûre dans `EndPlay()` (`*.generated.h` strictement en dernier). |
| `SynopUnrealMedia.h` & `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`, `InterleavedPcmToMonoTensorF32`, `FromTArrayViewFinite` | Ponts sans exception entre `TArray<FColor>` (`PF_B8G8R8A8`) UE5, audio PCM, `TArrayView<const float>` et `TypedTensor<FiniteState>`. |

### Code prêt à l'emploi UE5 pour serving, hot-swap et streaming PNJ (`-fno-exceptions -fno-rtti`)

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

### Les 4 exemples Unreal Engine 5 (`examples/unreal/`)

| Exemple | Type | Ce qu'il démontre |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **CMake E2E exécutable** | Export hors ligne `.safetensors` (`obs_mean`/`obs_inv_std` + LoRA), validation `FSynopArtifactManifest`, inférence `FSynopLinearPolicyModel` depuis `TArray<float>`, rejet de charge utile NaN/corrompue, hot-swap atomique v2 et rollback instantané. |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **CMake E2E exécutable** | Export GGUF v3 (`GgufWriter`), chargement et vérification de manifeste `FSynopTrainedArtifactStore`, contrôles d'empreinte `F32` vs `Q8_0` vs `Q4_K` et serving linéaire quantifié (`fp8_scaled_linear` & `gguf_linear`). |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **`AActor` UE5 prêt à l'emploi** | Dialogue PNJ à budget par frame et streaming de commandes JSON (`TokensPerTickBudget`) via `FSynopNpcDialogueSession`, `PrefixRadixCache`, `PersonaLoraId` par PNJ et `GrammarBitmaskFsm`. |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **`UActorComponent` UE5 prêt à l'emploi** | Convertit les frames `UTextureRenderTarget2D` `PF_B8G8R8A8` (`TArray<FColor>`) via `Bgra8PixelsToNchwF32` en tenseurs NCHW `[1, 3, H, W]` prouvés finis et exécute une classification `.safetensors`. |

```bash
# Build and run the standalone C++20 UE5 E2E examples + macro-pollution adapter test via CTest
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**Archive de release** : `com.synop.runtime-0.1.0-alpha.1.tgz` (archive UPM standard générée via `scripts/package_game_engines.py`, embarquant `SynOP.dll` (`netstandard2.1`, 0 dépendance NuGet), `Runtime/Unity/*.cs` sous `SynOP.Unity.asmdef`, `Samples~/ServingAndDistribution/`, `unity/README.md` et `LICENSE`).
**Guide UPM** : [`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **Dossier des exemples** : [`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### Scripts principaux de serving et distribution Unity (`Runtime/Unity/`)

| Script | Types principaux | Responsabilité |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`, `SynopTrainedArtifactStore`, `SynopLinearPolicyModel` | Charge `.safetensors` / `.gguf` depuis `TextAsset.bytes`, `StreamingAssets/` ou `Addressables`, applique les formes unifiées `[Out, In]` et la finitude IEEE-754, exécute l'inférence 0B-GC sur `Span<float>` / `NativeArray<float>` (`InferLogitsInto`, `InferProbabilitiesInto`, `InferArgmax`) et gère hot-swap/rollback. |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`, `SynopNpcDialogueSession`, `SynopPipelineServeBridge` | Suivi des budgets par frame en jetons et millisecondes (`BeginFrame`, `HasBudget`, `TryStepToken`), dialogue PNJ en streaming (`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`) et serving multi-routes avec `IDisposable` déterministe. |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | `MonoBehaviour` prêt à l'emploi avec champs Inspector (`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes` / `LoadFromStreamingAssets`, `HotSwapFromBytes`, `RollbackModel`, `CommitActiveModel` et libération automatique dans `OnDisable()`/`OnDestroy()`. |
| `MediaInterop.cs` & `SynopUnityExtensions.cs` | `Texture2DToNchwF32`, `AudioClipToMonoTensorF32`, `FromNativeArrayFinite` | Ponts zéro-GC pour pixels, audio PCM et `Unity.Collections.NativeArray<T>` utilisant des tampons de travail détenus par l'appelant. |

### Code prêt à l'emploi Unity pour serving, hot-swap et streaming PNJ (sûr Mono & IL2CPP AOT)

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

### Les 5 exemples Unity (`examples/unity/` & UPM `Samples~/ServingAndDistribution/`)

| Script | Cas d'usage | API Unity SynOP clés |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | Politique de pilotage/comportement `FixedUpdate` à 50–100 Hz depuis `TextAsset` / `StreamingAssets` / `Addressables` avec hot-swap DLC v2 à chaud et rollback instantané | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | Dialogue PNJ en streaming à budget par frame (`_maxTokensPerFrame`, `_maxMillisecondsPerFrame`) avec changement de persona LoRA par PNJ et jetons de commandes de gameplay contraints | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | Classification zéro-GC de frames `Texture2D` avec tampons de travail détenus par l'appelant, seuil de confiance et rollback de hot-swap | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | Déclencheur de commandes vocales microphone / `AudioClip` via conversion PCM mono zéro-GC et caractéristiques temporelles RMS + passages par zéro | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | Distribution de poids `.gguf` quantifiés faible VRAM et serving linéaire (`Q8_0`, `Q4_K`, `FP8 E4M3`) pour cibles mobiles et consoles portables | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

- **Installation UPM** : Ouvrez **Window -> Package Manager -> `+` -> Add package from tarball...** et sélectionnez `com.synop.runtime-0.1.0-alpha.1.tgz` (ou **Add package from disk...** sur `unity/Packages/com.synop.runtime/package.json`), puis cliquez sur **Samples -> ServingAndDistribution -> Import**.
- **Liaison statique IL2CPP** : Sur les builds player iOS, tvOS, visionOS et WebGL (`!UNITY_EDITOR`), `SynopNativeLib.LibName` bascule automatiquement vers `[DllImport("__Internal")]` pour la bibliothèque statique `libsynop_ffi.a`.
:::

---

## 4. Canaux de distribution, budgets de frame et hot-swap sans coupure

### 4.1 Matrice de distribution par plateforme

| Plateforme cible | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | Format recommandé |
| :--- | :--- | :--- | :--- |
| **Desktop (Win64 / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` `LoadFromFile` ou `UFS` Pak `LoadFromMemory`) | `StreamingAssets/SynOP/*.safetensors` (`LoadFromStreamingAssets`) ou `TextAsset` | `.safetensors` (`F32`/`BF16`) ou `.gguf` |
| **Consoles & builds Shipping empaquetés** | `.pak` cuisiné (`DirectoriesToAlwaysStageAsUFS`) -> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset` (`.safetensors.bytes`) ou `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **Mobile (iOS / Android) & WebGL** | Mémoire Pak cuisinée + `libsynop_ffi.a` statique sur iOS | `TextAsset.bytes` ou `Addressables` (éviter `File.ReadAllBytes` dans APK Android/WebGL) + liaison statique `__Internal` | `.safetensors` compact / `.gguf` `Q4_K` |
| **Correctifs Live-Ops / DLC** | `.pak` de correctif monté ou tampon téléchargé vérifié -> `HotSwapFromMemory` | Mise à jour du catalogue distant `Addressables` -> `HotSwapFromBytes` | Petit `.safetensors` LoRA (`lora_a`, `lora_b`, `lora_scale`) |

### 4.2 Modèles de serving temps réel et garde-fous de budget de frame

1. **Tick de politique à budget de frame (60 FPS = 16.6 ms · 120 FPS = 8.3 ms)** : Pré-allouez les tampons de travail d'observation et d'action (`TArray<float>` dans UE5 ; `float[]` ou `NativeArray<float>` dans Unity) dans `BeginPlay()` / `Awake()` afin de garantir **0B d'allocation sur le tas par frame**. Répartissez les grandes foules en tourniquet sur plusieurs ticks (p. ex. au plus `K` PNJ par tick) afin que l'inférence IA ne dépasse jamais le budget de frame du gameplay.
2. **Dialogue PNJ découpé par frame (`PrefixRadixCache` + Multi-LoRA + FSM grammaticale)** : Mettez en cache les prompts système partagés de lore une seule fois par persona (`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`), changez d'archétype sans dupliquer les poids de base (`PersonaLoraId` / `SwitchPersona`), masquez les logits sur les jetons JSON/verbes autorisés (`GrammarBitmaskFsm`) et plafonnez le nombre d'étapes de décodage par frame (`TokensPerTickBudget` dans UE5 ; `SynopInferenceBudget(maxTokensPerFrame, maxMillisecondsPerFrame)` dans Unity).
3. **Perception caméra et audio zéro-GC** :
   - **Vision** : `Bgra8PixelsToNchwF32` sous UE5 (`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`) et `MediaInterop.Texture2DToNchwF32` sous Unity (`Texture2D` lisible -> tampon de travail `3 * W * H` détenu par l'appelant).
   - **Audio** : `InterleavedPcmToMonoTensorF32` sous UE5 (`ISubmixBufferListener` / `USoundWave`) et `MediaInterop.AudioClipToMonoTensorF32` sous Unity (tampon de travail PCM détenu par l'appelant) -> tête d'extraction de caractéristiques spectrales/temporelles.
4. **Serving `.gguf` quantifié faible VRAM** : Compactez les têtes de projection denses en `Q8_0` (taille de bloc 32), `Q4_K` (taille de super-bloc 256) ou `FP8 E4M3` par canal et exécutez `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` ou `fp8_scaled_linear` / `Fp8ScaledLinear` directement au-dessus de `libsynop_ffi`.

### 4.3 Protocole de hot-swap sans coupure et de rollback

`FSynopTrainedArtifactStore` (UE5) et `SynopTrainedArtifactStore` (Unity) délèguent tous deux le suivi des générations et la sûreté du rollback au composant Rust `WeightHotSwapCoordinator` :

```mermaid
sequenceDiagram
    autonumber
    participant Loader as Chargeur Patch / DLC
    participant Store as ArtifactStore + Manifest
    participant Coord as WeightHotSwapCoordinator
    participant Loop as Tick de serving par frame

    Loader->>Store: Préparer les octets candidats v2 .safetensors / LoRA (async)
    Store->>Store: Vérifier formes [Out, In] & FiniteState (rejeter NaN/Inf)
    Note over Loader,Store: En cas d'erreur schéma ou NaN -> retourne SYNOP_ERR_NON_FINITE (v1 reste actif)
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: Servir la frame de jeu suivante sur la génération v2
    Note over Store,Coord: Canary sain -> commit_cutover(v2) libère v1 ; anomalie -> rollback_cutover() restaure v1
    Store->>Coord: commit_cutover(v2) ou rollback_cutover()
```

---

## 5. Empaquetage des releases moteur prêtes à l'emploi (`scripts/package_game_engines.py`)

Utilisez l'outil d'empaquetage Python 3 sans dépendance [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py) pour assembler et auto-vérifier les deux archives de release :

:::steps
#### 1. Contrôle à blanc préalable (Dry-Run)
Validez les manifestes de plugin (`SynOP.uplugin`, `package.json`), l'inventaire des en-têtes, `Samples~/ServingAndDistribution/` et l'agencement `.asmdef` Unity sans écrire de fichiers :

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. Compiler les binaires natifs et managés
Compilez `libsynop_ffi` en release ainsi que `SynOP.dll` ciblant `netstandard2.1` :

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. Empaqueter et vérifier l'intégrité des deux archives
Générez `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` et `com.synop.runtime-0.1.0-alpha.1.tgz` sous `target/release-artifacts/` :

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. Releases GitHub multi-plateformes automatisées
À chaque push d'étiquette `v*`, `.github/workflows/release-polyglot.yml` compile `libsynop_ffi` pour `linux-x86_64`, `macos-arm64` et `windows-x64` aux côtés de `SynOP.dll` (`netstandard2.1`), exécute `package_game_engines.py --verify` et joint les deux archives moteur à la Release GitHub.
:::

---

## 6. Périmètre de vérification et couverture de tests honnête

SynOP distingue explicitement ce qui est vérifié localement sur une bibliothèque `libsynop_ffi` réelle de ce qui relève des builds d'éditeurs moteur nécessitant des installations licenciées d'UE5 / Unity Editor :

| Périmètre de vérification | Statut | Preuves et périmètre exact |
| :--- | :---: | :--- |
| **En-têtes C++20 UE5 (`-fno-exceptions -fno-rtti`) & FFI réel** | **Vérifié** | Compilé via CMake/CTest (`synop_ue5_adapter_no_except_test`) avec les **15 macros invasives UE5/Windows** prédéfinies (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`), exécuté en direct contre `libsynop_ffi`. |
| **Exemples autonomes E2E de serving & GGUF UE5** | **Vérifié** | `synop_ue5_policy_serve_example` (`SynopPolicyExportAndServe.cpp`) et `synop_ue5_gguf_serve_example` (`SynopQuantizedGgufServe.cpp`) tournent en direct via `ctest --test-dir cpp/build -R "ue5"` pour vérifier le hot-swap `.safetensors` v1/v2, le rejet NaN, le rollback et la parité linéaire quantifiée `FP8`/`Q8_0`/`Q4_K`. |
| **Exécution en direct cœur Unity `netstandard2.1` + adaptateur** | **Vérifié (via shims)** | `dotnet test csharp/SynOP.sln -c Release` compile les vrais fichiers `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` sous `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` face à des shims d'API Unity et exécute en direct le serving `libsynop_ffi.so`, la distribution, le hot-swap et les chemins 0-GC `Span<T>`. |
| **Empaquetage des archives de release (`.zip` & `.tgz`)** | **Vérifié** | `python3 scripts/package_game_engines.py --verify` vérifie les en-têtes autonomes C99/C++20 + `synop_abi.h`, la synchronisation de version `SynOP.uplugin` / `package.json`, `Samples~/ServingAndDistribution/`, zéro collision `.asmdef`, `LICENSE` et l'absence d'entrées dupliquées dans les archives. |
| **UE5 Editor / UBT / UHT réels & builds Shipping empaquetés** | **Pas encore testé** | Nécessite une installation licenciée d'Unreal Engine 5.3+ exécutant `UnrealBuildTool` / `UnrealHeaderTool` et cuisinant des paquets `.pak` sur `Win64`, `Linux`, `Mac`, `Android` et `IOS`. |
| **Unity Editor réel (2022.3 LTS / Unity 6) & builds IL2CPP sur appareil** | **Pas encore testé** | L'import direct de l'archive UPM dans Unity Editor, la sérialisation Inspector et les builds player IL2CPP AOT (`iOS`, `Android`, `WebGL`, `Windows`, `macOS`) nécessitent une installation de Unity Editor. |

:::details Commandes complètes de vérification locale (sûr CPU avec `CUDA_VISIBLE_DEVICES=`)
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

## 7. Guides associés et références

- [08 — Interop native polyglotte & moteurs de jeu / mobile](08-polyglot-interop-and-engines.md)
- [04 — Modèles & inférence haut débit](04-models-and-serving.md)
- [10 — E/S de modèles (GGUF/Safetensors), accélération HF et benchmarks](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — Architecture d'interopérabilité C# / Unity IL2CPP](../architecture/11-csharp-unity-interop.md)
- [README plug-and-play du plugin UE5](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [README plug-and-play UPM Unity](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [Guide de release SynOP](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
