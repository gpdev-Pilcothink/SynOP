# 11 — Unreal Engine 5 y Unity: Serving y distribución de modelos

:::tldr
- **Objetivo** | Entrenar políticas, clasificadores y modelos de NPC de forma offline en Python (`synop-rs`) o Rust, exportar un único artefacto unificado `.safetensors` `[Out, In]` (v1 + v2 con intercambio en caliente de LoRA) o `.gguf` cuantizado, y servirlo en tiempo real dentro de **Unreal Engine 5.3+** y **Unity 2022.3 LTS / Unity 6** con presupuestos de fotograma deterministas y reversión sin tiempo de inactividad.
- **Orden** | Exportar offline (`06_train_export_for_unreal_unity.py`) -> verificar el esquema multi-motor `[Out, In]` y la compuerta `FiniteState` -> integrar UE5 (`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`) o Unity (`com.synop.runtime-0.1.0-alpha.1.tgz`) -> ejecutar los 9 ejemplos de motores -> empaquetar con `scripts/package_game_engines.py`.
- **Garantía** | 0 frameworks de entrenamiento dentro del motor, 0 dependencias externas de NuGet/C++, C++20 para UE5 con `-fno-exceptions -fno-rtti`, bucles críticos de Unity con 0B de GC usando `Span<T>` / `NativeArray<T>`, seguridad de enlace estático `__Internal` para IL2CPP AOT y reversión atómica mediante `WeightHotSwapCoordinator` ante NaN/Inf o discrepancias de esquema.
:::

> **Filosofía de diseño**: Los motores de videojuegos **no** necesitan un framework de entrenamiento integrado. Mantenga el entrenamiento, la destilación y la cuantización de forma offline en Python (`synop-rs`) o Rust, distribuya paquetes compactos y verificados de pesos `.safetensors` o `.gguf` junto con el contenido del juego o parches de live-ops, y ejecute inferencia determinista estrictamente dentro de presupuestos de fotograma de 60 FPS (16.6 ms) o 120 FPS (8.3 ms).

## 1. Topología de serving de extremo a extremo (offline a motor)

Una única exportación offline produce binarios de pesos idénticos consumidos directamente tanto por Unreal Engine 5 (`SynopModelDistribution.h`) como por Unity (`SynopModelDistribution.cs`) sobre el mismo núcleo nativo sin dependencias `libsynop_ffi`.

```mermaid
flowchart TD
    subgraph S1["Etapa 1: Entrenamiento offline y exportación (Python / Rust)"]
        TRAIN["Entrenar / Destilar / Cuantizar<br/>Python (synop-rs) o Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["Exportación unificada de artefacto único<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>o .gguf v3 cuantizado"]
        TRAIN --> EXP
    end

    subgraph S2["Etapa 2: Distribución de contenido y compuerta de manifiesto"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS Pak o NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["Compuerta de manifiesto + formas + FiniteState<br/>Rechaza claves faltantes, deriva de formas y NaN/Inf"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["Etapa 3: Serving en tiempo real dentro del motor"]
        POL["Tick de política (0B asign. por fotograma)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["Diálogo de NPC (fragmentado por fotograma)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["Serving de visión y audio<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["Intercambio en caliente sin interrupciones y reversión<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [ARTEFACTO ÚNICO] Contrato `[Out, In]` idéntico entre motores
Tanto `FSynopLinearPolicyModel` (UE5 C++20) como `SynopLinearPolicyModel` (Unity C#) utilizan la orientación de pesos `[Out, In]` de PyTorch `nn.Linear` / Rust (`x @ W^T + b`). Exporte una sola vez en Python o Rust e incorpore exactamente el mismo archivo `.safetensors` tanto en UE5 como en Unity con cero transposición.

@card [SEGURO POR FOTOGRAMA] Bucles críticos sin excepciones en UE5 y sin GC en Unity
Las cabeceras de UE5 compilan con `-fno-exceptions -fno-rtti` bajo aislamiento completo de macros de Unreal/Windows (`THIRD_PARTY_INCLUDES_START` + 15 guardas `#pragma push_macro`). Los bucles críticos de Unity emplean `readonly struct SynopResult<T>`, `Span<float>` y `NativeArray<float>` con 0B de asignación en heap por fotograma.

@card [CONMUTACIÓN ATÓMICA] `WeightHotSwapCoordinator` + compuerta `FiniteState`
Los archivos `.safetensors` o parches LoRA candidatos se analizan, validan en esquema y verifican en finitud IEEE-754 (`SYNOP_ERR_NON_FINITE`) antes de tocar la ranura activa. Los pesos anteriores permanecen retenidos para una reversión instantánea en una sola llamada hasta invocar `CommitHotSwap()` / `CommitActiveModel()`.
:::

---

## 2. Esquema de tensores `[Out, In]` multi-motor y contrato de validación

Tanto UE5 (`FSynopArtifactManifest` + `FSynopLinearPolicyModel`) como Unity (`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`) aplican exactamente el mismo contrato de claves y formas `.safetensors` v1:

| Clave de tensor | Forma unificada (`[Out, In]`) | DType | Obligatorio | Semántica matemática |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **Sí** | Proyección oculta $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]` (o `[1, HiddenDim]`) | `F32` / `BF16` | **Sí** | Sesgo de la capa oculta |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **Sí** | Cabezal de salida $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]` (o `[1, ActionDim]`) | `F32` / `BF16` | **Sí** | Sesgo del cabezal de salida |
| `obs_mean` | `[ObsDim]` | `F32` | Opcional | Media de observación de entrada $\mu$ (debe emparejarse con `obs_inv_std`) |
| `obs_inv_std` | `[ObsDim]` | `F32` | Opcional | Desviación estándar inversa de entrada $\sigma^{-1}$: $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (o `[LoraRank, ObsDim]`) | `F32` / `BF16` | Opcional | Proyección descendente de adaptador de bajo rango $A$ (emparejada con `lora_b`) |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | Opcional | Proyección ascendente de adaptador de bajo rango $B$: $y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | Opcional | Intensidad escalar del adaptador $\alpha$ (toma `1.0` por defecto si se omite) |

Incluya metadatos ligeros de cadena bajo `"__metadata__"` (`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`) para que los clientes de juego puedan inspeccionar la compatibilidad del artefacto antes de preparar un intercambio en caliente.

### Compuerta de validación de distribución en tres etapas

Antes de promover cualquier carga útil de disco, Pak, `TextAsset` o `Addressables` remoto a la ranura de serving activa, ambos motores ejecutan automáticamente tres comprobaciones:
1. **Comprobación de esquema y formas**: Confirma las claves obligatorias (`w1`, `b1`, `w2`, `b2`), dimensiones matriciales `[Out, In]` compatibles (`w1.shape == [HiddenDim, ObsDim]`, `w2.shape == [ActionDim, HiddenDim]`), integridad de pareja para `obs_mean`/`obs_inv_std` e integridad de pareja + alineación de rango para `lora_a`/`lora_b`.
2. **Prueba numérica `FiniteState`**: Verifica que cada tensor contenga cero valores `NaN` o `+/-Inf` mediante `synop::Tensor::assert_finite` (UE5) o `Tensor.AssertFinite()` (Unity). Las descargas corruptas o exportaciones inestables fallan limpiamente con `SYNOP_ERR_NON_FINITE`.
3. **Preparación inmutable antes de la conmutación**: Construye y valida el modelo candidato completo antes de tocar los pesos de serving activos o incrementar la generación de `WeightHotSwapCoordinator`.

---

## 3. Guías completas: exportación en Python -> UE5 -> Unity

Seleccione una pestaña a continuación para consultar comandos ejecutables, código completo de integración y cada ejemplo incluido para la exportación offline en Python, Unreal Engine 5.3+ y Unity 2022.3 LTS / Unity 6.

:::tabs group=engine
@tab [python] Python (Entrenamiento offline y exportación)
**Script ejecutable**: [`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — entrena políticas reales de dirección MLP de 2 capas y un clasificador de visión RGB 4×4 de forma offline en Python sin dependencias (`synop-rs`, 0 NumPy / 0 PyTorch, autograd `Tape` en Rust + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`), verifica que cada tensor sea finito y exporta 5 artefactos listos para servir en `--out-dir` (`target/game-engine-models` por defecto):
- **`npc_policy_v1.safetensors`**: MLP base de dirección de 2 capas (`w1: [16, 8]`, `w2: [4, 16]`) + `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`**: Pesos v2 ajustados + LoRA de capa de salida (`lora_a: [4, 16]`, `lora_b: [4, 4]`, `lora_scale: [1] = 0.5`) para intercambio en caliente en vivo
- **`npc_policy_v1.gguf`**: Archivo GGUF v3 denso en F32 (`w1`, `b1`, `w2`, `b2`) con metadatos `synop.*` mediante `synop.io.GgufWriter`
- **`vision_classifier_v1.safetensors`**: Clasificador NCHW RGB 4×4 de 3 clases (`obs_dim=48`, `hidden_dim=16`, `action_dim=3`) para `USynopCameraVisionComponent` de UE5 y `SynopTextureClassifier` de Unity
- **`reference_eval.json`**: Observaciones, logits y argmax de referencia deterministas para verificación de paridad bit a bit entre Python ↔ UE5 C++20 ↔ Unity C#

```bash
# Run offline training + unified export for BOTH Unreal Engine 5 and Unity (0 NumPy / 0 PyTorch)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### Exportar `.safetensors` unificados (v1 base + v2 LoRA en caliente) y `.gguf`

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

### Exportación directa desde Rust puro (`synop-io` + `synop-compute`)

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
**Archivo de lanzamiento**: `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` (generado mediante `scripts/package_game_engines.py` — plugin `SynOP/` autocontenido con `cpp/include/synop/`, `generated/include/synop_abi.h`, `unreal/README.md`, `LICENSE` y `libsynop_ffi` por plataforma integrados).
**Guía del plugin**: [`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **Directorio de ejemplos**: [`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### Cabeceras principales de serving y distribución en UE5 (`Source/SynOPRuntime/Public/`)

| Cabecera | Tipos principales | Responsabilidad |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, `FSynopLinearPolicyModel` | Cargar `.safetensors` / `.gguf` desde disco o memoria Pak `TArrayView<const uint8>`, imponer formas `[Out, In]` y `FiniteState` (rechazo de `NaN`/`Inf`), ejecutar `InferLogits` / `InferProbabilities` y coordinar intercambio en caliente / reversión mediante `WeightHotSwapCoordinator`. |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`, `FSynopPipelineServeBridge` | Diálogo en streaming para NPC en C++20 puro (`-fno-exceptions -fno-rtti`) (`PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) y rutas multiparadigma con nombre (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`). |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | Componente `UCLASS()` instanciable desde Blueprint que expone `ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities` y liberación segura en `EndPlay()` (`*.generated.h` estrictamente al final). |
| `SynopUnrealMedia.h` y `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`, `InterleavedPcmToMonoTensorF32`, `FromTArrayViewFinite` | Puentes sin excepciones entre `TArray<FColor>` de UE5 (`PF_B8G8R8A8`), audio PCM, `TArrayView<const float>` y `TypedTensor<FiniteState>`. |

### Código listo para integrar en UE5: serving, intercambio en caliente y streaming de NPC (`-fno-exceptions -fno-rtti`)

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

### Los 4 ejemplos de Unreal Engine 5 (`examples/unreal/`)

| Ejemplo | Tipo | Qué demuestra |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **CMake E2E ejecutable** | Exportación offline `.safetensors` (`obs_mean`/`obs_inv_std` + LoRA), validación con `FSynopArtifactManifest`, inferencia con `FSynopLinearPolicyModel` desde `TArray<float>`, rechazo de cargas `NaN`/corruptas, intercambio en caliente atómico a v2 y reversión instantánea. |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **CMake E2E ejecutable** | Exportación GGUF v3 (`GgufWriter`), carga y verificación de manifiesto en `FSynopTrainedArtifactStore`, comprobaciones de huella `F32` frente a `Q8_0` frente a `Q4_K` y serving lineal cuantizado (`fp8_scaled_linear` y `gguf_linear`). |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **`AActor` drop-in de UE5** | Diálogo de NPC y streaming de comandos JSON con presupuesto por fotograma (`TokensPerTickBudget`) mediante `FSynopNpcDialogueSession`, `PrefixRadixCache`, `PersonaLoraId` por NPC y `GrammarBitmaskFsm`. |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **`UActorComponent` drop-in de UE5** | Convierte fotogramas `UTextureRenderTarget2D` `PF_B8G8R8A8` (`TArray<FColor>`) mediante `Bgra8PixelsToNchwF32` en tensores NCHW `[1, 3, H, W]` con finitud demostrada y ejecuta clasificación con `.safetensors`. |

```bash
# Build and run the standalone C++20 UE5 E2E examples + macro-pollution adapter test via CTest
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**Archivo de lanzamiento**: `com.synop.runtime-0.1.0-alpha.1.tgz` (tarball UPM estándar generado mediante `scripts/package_game_engines.py`, que incluye `SynOP.dll` (`netstandard2.1`, 0 dependencias NuGet), `Runtime/Unity/*.cs` bajo `SynOP.Unity.asmdef`, `Samples~/ServingAndDistribution/`, `unity/README.md` y `LICENSE`).
**Guía UPM**: [`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **Directorio de ejemplos**: [`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### Scripts principales de serving y distribución en Unity (`Runtime/Unity/`)

| Script | Tipos principales | Responsabilidad |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`, `SynopTrainedArtifactStore`, `SynopLinearPolicyModel` | Cargar `.safetensors` / `.gguf` desde `TextAsset.bytes`, `StreamingAssets/` o `Addressables`, imponer formas unificadas `[Out, In]` y finitud IEEE-754, ejecutar inferencia con 0B de GC sobre `Span<float>` / `NativeArray<float>` (`InferLogitsInto`, `InferProbabilitiesInto`, `InferArgmax`) y gestionar intercambio en caliente y reversión. |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`, `SynopNpcDialogueSession`, `SynopPipelineServeBridge` | Seguimiento de presupuesto de tokens y milisegundos por fotograma (`BeginFrame`, `HasBudget`, `TryStepToken`), diálogo de NPC en streaming (`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`) y serving multirruta con `IDisposable` determinista. |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | `MonoBehaviour` listo para integrar con campos en el Inspector (`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes` / `LoadFromStreamingAssets`, `HotSwapFromBytes`, `RollbackModel`, `CommitActiveModel` y liberación automática en `OnDisable()`/`OnDestroy()`. |
| `MediaInterop.cs` y `SynopUnityExtensions.cs` | `Texture2DToNchwF32`, `AudioClipToMonoTensorF32`, `FromNativeArrayFinite` | Puentes con cero GC para píxeles, audio PCM y `Unity.Collections.NativeArray<T>` mediante búferes temporales propiedad del llamador. |

### Código listo para integrar en Unity: serving, intercambio en caliente y streaming de NPC (seguro para Mono e IL2CPP AOT)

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

### Los 5 ejemplos de Unity (`examples/unity/` y UPM `Samples~/ServingAndDistribution/`)

| Script | Caso de uso | APIs clave de SynOP Unity |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | Política de dirección/comportamiento en `FixedUpdate` a 50–100 Hz desde `TextAsset` / `StreamingAssets` / `Addressables` con intercambio en caliente de DLC v2 en vivo y reversión instantánea | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | Diálogo de NPC en streaming con presupuesto por fotograma (`_maxTokensPerFrame`, `_maxMillisecondsPerFrame`), cambio de arquetipo LoRA por NPC y tokens de comandos de juego restringidos | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | Clasificación de fotogramas `Texture2D` sin GC con búferes temporales propiedad del llamador, compuerta de confianza y reversión de intercambio en caliente | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | Disparador de comandos de voz por micrófono / `AudioClip` usando conversión PCM mono sin GC y características temporales RMS + cruces por cero | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | Distribución de pesos `.gguf` cuantizados de bajo consumo de VRAM y serving lineal (`Q8_0`, `Q4_K`, `FP8 E4M3`) para dispositivos móviles y portátiles | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

- **Instalación UPM**: Abra **Window -> Package Manager -> `+` -> Add package from tarball...** y seleccione `com.synop.runtime-0.1.0-alpha.1.tgz` (o **Add package from disk...** en `unity/Packages/com.synop.runtime/package.json`), y después haga clic en **Samples -> ServingAndDistribution -> Import**.
- **Enlace estático IL2CPP**: En compilaciones de reproductor para iOS, tvOS, visionOS y WebGL (`!UNITY_EDITOR`), `SynopNativeLib.LibName` cambia automáticamente a `[DllImport("__Internal")]` para la biblioteca estática `libsynop_ffi.a`.
:::

---

## 4. Canales de distribución, presupuestos de fotograma e intercambio en caliente sin interrupciones

### 4.1 Matriz de distribución por plataforma

| Plataforma destino | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | Formato recomendado |
| :--- | :--- | :--- | :--- |
| **Escritorio (Win64 / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` `LoadFromFile` o `UFS` Pak `LoadFromMemory`) | `StreamingAssets/SynOP/*.safetensors` (`LoadFromStreamingAssets`) o `TextAsset` | `.safetensors` (`F32`/`BF16`) o `.gguf` |
| **Consolas y compilaciones Shipping empaquetadas** | `.pak` cocinado (`DirectoriesToAlwaysStageAsUFS`) -> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset` (`.safetensors.bytes`) o `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **Móvil (iOS / Android) y WebGL** | Memoria Pak cocinada + `libsynop_ffi.a` estática en iOS | `TextAsset.bytes` o `Addressables` (evite `File.ReadAllBytes` dentro de APK de Android/WebGL) + enlace estático `__Internal` | `.safetensors` compacto / `.gguf` `Q4_K` |
| **Live-Ops / Parches DLC** | `.pak` de parche montado o búfer de descarga verificado -> `HotSwapFromMemory` | Actualización de catálogo remoto `Addressables` -> `HotSwapFromBytes` | `.safetensors` LoRA pequeño (`lora_a`, `lora_b`, `lora_scale`) |

### 4.2 Patrones de serving en tiempo real y guardas de presupuesto de fotograma

1. **Tick de política con presupuesto por fotograma (60 FPS = 16.6 ms · 120 FPS = 8.3 ms)**: Preasigne búferes temporales de observación y acción (`TArray<float>` en UE5; `float[]` o `NativeArray<float>` en Unity) en `BeginPlay()` / `Awake()` para lograr **0B de asignación en heap por fotograma**. Distribuya grandes multitudes por turnos entre ticks (por ejemplo, máximo `K` NPCs por tick) para que la inferencia de IA nunca exceda el presupuesto de fotograma de la lógica de juego.
2. **Diálogo de NPC fragmentado por fotograma (`PrefixRadixCache` + Multi-LoRA + FSM gramatical)**: Almacene en caché los prompts de sistema compartidos del trasfondo del mundo una vez por arquetipo (`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`), cambie de arquetipo sin duplicar pesos base (`PersonaLoraId` / `SwitchPersona`), enmascare los logits a tokens JSON/verbo válidos (`GrammarBitmaskFsm`) y limite los pasos de decodificación por fotograma (`TokensPerTickBudget` en UE5; `SynopInferenceBudget(maxTokensPerFrame, maxMillisecondsPerFrame)` en Unity).
3. **Percepción de cámara y audio con cero GC**:
   - **Visión**: `Bgra8PixelsToNchwF32` en UE5 (`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`) y `MediaInterop.Texture2DToNchwF32` en Unity (`Texture2D` legible -> búfer temporal `3 * W * H` propiedad del llamador).
   - **Audio**: `InterleavedPcmToMonoTensorF32` en UE5 (`ISubmixBufferListener` / `USoundWave`) y `MediaInterop.AudioClipToMonoTensorF32` en Unity (búfer temporal PCM propiedad del llamador) -> cabezal de características espectrales/temporales.
4. **Serving `.gguf` cuantizado de bajo consumo de VRAM**: Empaquete cabezales de proyección densos en `Q8_0` (tamaño de bloque 32), `Q4_K` (tamaño de superbloque 256) o `FP8 E4M3` por canal y ejecute `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` o `fp8_scaled_linear` / `Fp8ScaledLinear` directamente sobre `libsynop_ffi`.

### 4.3 Protocolo de intercambio en caliente sin interrupciones y reversión

Tanto `FSynopTrainedArtifactStore` (UE5) como `SynopTrainedArtifactStore` (Unity) delegan el seguimiento de generaciones y la seguridad de reversión en `WeightHotSwapCoordinator` de Rust:

```mermaid
sequenceDiagram
    autonumber
    participant Loader as Cargador de parches / DLC
    participant Store as ArtifactStore + Manifiesto
    participant Coord as WeightHotSwapCoordinator
    participant Loop as Tick de serving por fotograma

    Loader->>Store: Preparar bytes candidatos v2 .safetensors / LoRA (asíncrono)
    Store->>Store: Comprobar formas [Out, In] y FiniteState (rechazar NaN/Inf)
    Note over Loader,Store: Ante error de esquema o NaN -> devolver SYNOP_ERR_NON_FINITE (v1 sigue activo)
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: Servir el siguiente fotograma de juego en la generación v2
    Note over Store,Coord: Canario saludable -> commit_cutover(v2) libera v1; anomalía -> rollback_cutover() restaura v1
    Store->>Coord: commit_cutover(v2) o rollback_cutover()
```

---

## 5. Empaquetado de versiones listas para integrar en motores (`scripts/package_game_engines.py`)

Utilice el empaquetador en Python 3 sin dependencias [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py) para ensamblar y autoverificar ambos archivos de lanzamiento:

:::steps
#### 1. Comprobación previa en simulación (dry-run)
Valide los manifiestos de plugin (`SynOP.uplugin`, `package.json`), el inventario de cabeceras, `Samples~/ServingAndDistribution/` y la estructura de `.asmdef` de Unity sin escribir archivos:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. Compilar binarios nativos y administrados
Compile `libsynop_ffi` en modo release y `SynOP.dll` para `netstandard2.1`:

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. Empaquetar y verificar la integridad de ambos archivos
Genere `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` y `com.synop.runtime-0.1.0-alpha.1.tgz` en `target/release-artifacts/`:

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. Lanzamientos multiplataforma automatizados en GitHub Releases
En cada publicación de etiqueta `v*`, `.github/workflows/release-polyglot.yml` compila `libsynop_ffi` para `linux-x86_64`, `macos-arm64` y `windows-x64` junto con `SynOP.dll` de `netstandard2.1`, ejecuta `package_game_engines.py --verify` y adjunta ambos archivos de motor a la GitHub Release.
:::

---

## 6. Frontera de verificación y cobertura de pruebas honesta

SynOP distingue explícitamente lo que se verifica localmente contra `libsynop_ffi` en vivo de las compilaciones en editores de motores que requieren instalaciones con licencia de UE5 / Unity Editor:

| Alcance de verificación | Estado | Evidencia y frontera exacta |
| :--- | :---: | :--- |
| **Cabeceras UE5 C++20 (`-fno-exceptions -fno-rtti`) y FFI en vivo** | **Verificado** | Compiladas vía CMake/CTest (`synop_ue5_adapter_no_except_test`) con las **15 macros invasivas de UE5/Windows** predefinidas (`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`), ejecutándose en vivo contra `libsynop_ffi`. |
| **Ejemplos E2E independientes de serving y GGUF para UE5** | **Verificado** | `synop_ue5_policy_serve_example` (`SynopPolicyExportAndServe.cpp`) y `synop_ue5_gguf_serve_example` (`SynopQuantizedGgufServe.cpp`) se ejecutan en vivo mediante `ctest --test-dir cpp/build -R "ue5"` verificando el intercambio en caliente `.safetensors` v1/v2, el rechazo de `NaN`, la reversión y la paridad lineal cuantizada de `FP8`/`Q8_0`/`Q4_K`. |
| **Núcleo Unity `netstandard2.1` + ejecución en vivo de adaptadores** | **Verificado (mediante shims)** | `dotnet test csharp/SynOP.sln -c Release` compila los archivos reales `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` bajo `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` frente a shims de la API de Unity y ejecuta en vivo contra `libsynop_ffi.so` las rutas de serving, distribución, intercambio en caliente y `Span<T>` sin GC. |
| **Empaquetado de archivos de lanzamiento (`.zip` y `.tgz`)** | **Verificado** | `python3 scripts/package_game_engines.py --verify` comprueba las cabeceras autocontenidas C99/C++20 + `synop_abi.h`, la sincronización de versión entre `SynOP.uplugin` / `package.json`, `Samples~/ServingAndDistribution/`, cero colisiones de `.asmdef`, `LICENSE` y entradas de archivo sin duplicados. |
| **UE5 Editor / UBT / UHT en vivo y compilaciones Shipping empaquetadas** | **Aún no probado** | Requiere una instalación con licencia de Unreal Engine 5.3+ ejecutando `UnrealBuildTool` / `UnrealHeaderTool` y cocinando paquetes `.pak` en `Win64`, `Linux`, `Mac`, `Android` e `IOS`. |
| **Unity Editor en vivo (2022.3 LTS / Unity 6) y compilaciones IL2CPP en dispositivo** | **Aún no probado** | La importación en vivo del tarball UPM en Unity Editor, la serialización del Inspector y las compilaciones de reproductor IL2CPP AOT (`iOS`, `Android`, `WebGL`, `Windows`, `macOS`) requieren una instalación de Unity Editor. |

:::details Comandos completos de verificación local (seguros para CPU con `CUDA_VISIBLE_DEVICES=`)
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

## 7. Guías relacionadas y referencias

- [08 — Interoperabilidad nativa políglota y motores de juegos / móviles](08-polyglot-interop-and-engines.md)
- [04 — Modelos y serving de alto rendimiento](04-models-and-serving.md)
- [10 — E/S de modelos (GGUF/Safetensors), aceleración HF y benchmarks](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — Arquitectura de interoperabilidad C# / Unity IL2CPP](../architecture/11-csharp-unity-interop.md)
- [README del plugin drop-in de UE5](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [README del paquete UPM drop-in de Unity](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [Runbook de lanzamientos de SynOP](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
