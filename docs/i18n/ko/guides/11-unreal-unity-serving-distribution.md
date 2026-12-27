# 11 — Unreal Engine 5 & Unity: 서빙 및 모델 배포

:::tldr
- **목표** | Python(`synop-rs`) 또는 Rust에서 정책·분류기·NPC 모델을 오프라인으로 학습하고, 단일 통합 `[Out, In]` `.safetensors`(v1 + v2 LoRA 핫스왑) 또는 양자화 `.gguf` 아티팩트를 내보내 **Unreal Engine 5.3+**와 **Unity 2022.3 LTS / Unity 6**에서 결정론적 프레임 버짓과 무중단 롤백으로 실시간 서빙합니다.
- **순서** | 오프라인 학습·내보내기(`06_train_export_for_unreal_unity.py`) -> 엔진 공통 `[Out, In]` 스키마 및 `FiniteState` 게이트 검증 -> UE5(`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`) 또는 Unity(`com.synop.runtime-0.1.0-alpha.1.tgz`) 통합 -> 엔진별 실전 예제 9종 실행 -> `scripts/package_game_engines.py` 패키징.
- **보장** | 엔진 내 학습 프레임워크 0, 외부 NuGet/C++ 의존성 0, UE5 C++20 `-fno-exceptions -fno-rtti`, Unity 0B-GC `Span<T>`/`NativeArray<T>` 핫 루프, IL2CPP AOT `__Internal` 정적 링크 안전성, NaN/Inf·스키마 불일치 차단 및 `WeightHotSwapCoordinator` 원자적 롤백을 제공합니다.
:::

> **설계 철학**: 게임 엔진 안에 무거운 학습 프레임워크를 내장할 필요가 없습니다. 학습·증류·양자화는 Python(`synop-rs`) 또는 Rust에서 오프라인으로 수행하고, 검증된 경량 `.safetensors` / `.gguf` 가중치 번들을 게임 콘텐츠나 라이브옵스 패치와 함께 배포한 뒤 UE5·Unity에서는 60 FPS(16.6 ms) 또는 120 FPS(8.3 ms) 프레임 버짓 안에서 결정론적 추론만 실행합니다.

## 1. 오프라인 학습 → 엔진 실시간 서빙 전체 토폴로지

오프라인에서 한 번 내보낸 가중치 바이너리를 Unreal Engine 5(`SynopModelDistribution.h`)와 Unity(`SynopModelDistribution.cs`)가 동일한 무의존성 `libsynop_ffi` 네이티브 코어 위에서 전치(transpose) 없이 그대로 소비합니다.

```mermaid
flowchart TD
    subgraph S1["1단계: 오프라인 학습 및 내보내기 (Python / Rust)"]
        TRAIN["학습 / 증류 / 양자화<br/>Python (synop-rs) 또는 Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["단일 통합 아티팩트 내보내기<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>또는 양자화 .gguf v3"]
        TRAIN --> EXP
    end

    subgraph S2["2단계: 콘텐츠 배포 및 매니페스트 검증 게이트"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS Pak 또는 NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["매니페스트 + 형상 + FiniteState 게이트<br/>누락 키·형상 불일치·NaN/Inf 사전 거부"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["3단계: 엔진 내 실시간 서빙"]
        POL["정책 틱 (0B 프레임 할당)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["NPC 대화 (프레임 분할 스트리밍)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["비전 및 오디오 서빙<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["무중단 핫스왑 및 즉시 롤백<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [단일 아티팩트] UE5 · Unity 공통 `[Out, In]` 스키마
UE5 `FSynopLinearPolicyModel`과 Unity `SynopLinearPolicyModel`이 PyTorch `nn.Linear` / Rust 표준 `[Out, In]` 가중치 방향(`x @ W^T + b`)을 공유합니다. Python이나 Rust에서 한 번만 내보내면 동일한 `.safetensors` 파일을 양쪽 엔진에 전치 없이 그대로 투입합니다.

@card [프레임 안전] UE5 무예외 C++20 · Unity 0B-GC 핫 루프
UE5 헤더는 `THIRD_PARTY_INCLUDES_START` 및 15종 `#pragma push_macro` 격리로 `-fno-exceptions -fno-rtti` 환경에서 클린 컴파일됩니다. Unity 핫 루프는 `readonly struct SynopResult<T>`, `Span<float>`, `NativeArray<float>`로 프레임당 0B 힙 할당을 유지합니다.

@card [원자적 컷오버] `WeightHotSwapCoordinator` + `FiniteState` 게이트
후보 `.safetensors` / LoRA 패치는 활성 슬롯을 건드리기 전에 스키마 검증과 IEEE-754 유한성 증명(`SYNOP_ERR_NON_FINITE`)을 통과해야 합니다. 이전 세대 가중치는 `CommitHotSwap()` / `CommitActiveModel()` 전까지 보존되어 단 한 번의 호출로 즉시 롤백할 수 있습니다.
:::

---

## 2. 엔진 공통 `[Out, In]` 텐서 스키마 및 검증 계약

UE5(`FSynopArtifactManifest` + `FSynopLinearPolicyModel`)와 Unity(`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`) 모두 아래 `.safetensors` v1 키와 형상 계약을 동일하게 강제합니다.

| 텐서 키 | 통합 형상 (`[Out, In]`) | DType | 필수 여부 | 수학적 의미 |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **필수** | 은닉층 투영 $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]` (또는 `[1, HiddenDim]`) | `F32` / `BF16` | **필수** | 은닉층 편향 |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **필수** | 출력 헤드 $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]` (또는 `[1, ActionDim]`) | `F32` / `BF16` | **필수** | 출력 헤드 편향 |
| `obs_mean` | `[ObsDim]` | `F32` | 선택 | 관측값 평균 $\mu$ (`obs_inv_std`와 반드시 쌍으로 존재) |
| `obs_inv_std` | `[ObsDim]` | `F32` | 선택 | 관측값 역표준편차 $\sigma^{-1}$: $x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]` (또는 `[LoraRank, ObsDim]`) | `F32` / `BF16` | 선택 | 저랭크 어댑터 하향 투영 $A$ (`lora_b`와 쌍으로 존재) |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | 선택 | 저랭크 어댑터 상향 투영 $B$: $y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | 선택 | 어댑터 스케일 스칼라 $\alpha$ (생략 시 기본값 `1.0`) |

`"__metadata__"`에 문자열 메타데이터(`model_id`, `version`, `activation`, `lora_scale`, `obs_dim`, `hidden_dim`, `action_dim`)를 함께 기록하면 게임 클라이언트가 버퍼 할당이나 핫스왑 승격 전에 버전 호환성을 즉시 판별할 수 있습니다.

### 3단계 배포 경계 검증 게이트

디스크, Pak, `TextAsset`, 원격 `Addressables` 등 어떤 경로로 들어온 가중치든 활성 서빙 슬롯에 승격되기 전에 3단계 게이트를 거칩니다.
1. **스키마·형상 검사**: 필수 키(`w1`, `b1`, `w2`, `b2`), 양쪽 엔진 공통 `[Out, In]` 차원 정합성(`w1.shape == [HiddenDim, ObsDim]`, `w2.shape == [ActionDim, HiddenDim]`), `obs_mean`/`obs_inv_std` 쌍 완결성, `lora_a`/`lora_b` 쌍 완결성 및 랭크 일치 여부를 검증합니다.
2. **`FiniteState` 수치 증명**: `synop::Tensor::assert_finite`(UE5) 또는 `Tensor.AssertFinite()`(Unity)로 모든 텐서에 `NaN` / `+/-Inf`가 없음을 확인합니다. 손상된 다운로드나 불안정한 내보내기는 게임 상태를 오염시키지 않고 `SYNOP_ERR_NON_FINITE`로 깔끔하게 거부됩니다.
3. **활성화 전 불변 스테이징**: 후보 모델이 모든 검증을 마칠 때까지 현재 실행 중인 서빙 가중치 핸들은 전혀 건드리지 않습니다.

---

## 3. 단계별 통합 플레이북: Python 내보내기 → UE5 → Unity

아래 탭에서 Python 오프라인 학습·내보내기, Unreal Engine 5.3+, Unity 2022.3 LTS / Unity 6의 실행 명령, 통합 코드, 전체 예제를 바로 확인할 수 있습니다.

:::tabs group=engine
@tab [python] Python (오프라인 학습 및 내보내기)
**실행 스크립트**: [`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — NumPy·PyTorch 없는 순수 `synop-rs` Python 환경(Rust `Tape` 자동미분 + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`)에서 2층 MLP 조향 정책과 4×4 RGB 비전 분류기를 오프라인 학습하고 유한성 검증을 마친 뒤 `--out-dir`(기본 `target/game-engine-models`)에 아래 5종 산출물을 생성합니다.
- **`npc_policy_v1.safetensors`**: 기본 2층 조향 MLP(`w1: [16, 8]`, `w2: [4, 16]`) + `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`**: 미세조정된 v2 가중치 + 출력층 LoRA(`lora_a: [4, 16]`, `lora_b: [4, 4]`, `lora_scale: [1] = 0.5`) 핫스왑 패치
- **`npc_policy_v1.gguf`**: `synop.io.GgufWriter`로 생성한 `synop.*` 메타데이터 포함 GGUF v3 밀집 F32 아카이브(`w1`, `b1`, `w2`, `b2`)
- **`vision_classifier_v1.safetensors`**: UE5 `USynopCameraVisionComponent` 및 Unity `SynopTextureClassifier`용 3클래스 4×4 RGB NCHW 분류기(`obs_dim=48`, `hidden_dim=16`, `action_dim=3`)
- **`reference_eval.json`**: Python ↔ UE5 C++20 ↔ Unity C# 간 수치 동등성 검증용 결정론적 관측값·로짓·argmax 레퍼런스

```bash
# UE5와 Unity 양쪽에서 공통으로 로드할 단일 .safetensors (v1/v2 LoRA/비전) + .gguf 생성 (NumPy/PyTorch 0)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### 단일 통합 `.safetensors` (v1 + v2 LoRA 핫스왑) 및 `.gguf` 내보내기

```python
import synop
from synop import compute, io

# UE5와 Unity에 전치 없이 동일하게 배포되는 표준 [Out, In] 레이아웃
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

    # 게임 클라이언트 배포 전 모든 텐서의 유한성(NaN/Inf 차단) 검증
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

# 1. v1 기본 모델 + v2 LoRA 핫스왑 패치 내보내기 (UE5 Content/Models & Unity .bytes 공통 사용)
export_policy_safetensors("dist/npc_policy_v1.safetensors", version="1.0.0", lora_scale=0.0)
export_policy_safetensors("dist/npc_policy_v2_lora.safetensors", version="2.0.0", lora_scale=0.75)

# 2. 경량 GGUF v3 투영 헤드 내보내기 (Q4_K용 256 배수 / Q8_0용 32 배수 입력 차원)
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

### 순수 Rust(`synop-io` + `synop-compute`)에서 직접 내보내기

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
**릴리스 아카이브**: `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` (`scripts/package_game_engines.py`로 패키징 — `cpp/include/synop/`, `generated/include/synop_abi.h`, `unreal/README.md`, `LICENSE`, 플랫폼별 `libsynop_ffi`를 포함한 독립 `SynOP/` 플러그인).
**플러그인 안내서**: [`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **예제 디렉터리**: [`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### UE5 서빙·배포 핵심 헤더 (`Source/SynOPRuntime/Public/`)

| 헤더 | 주요 타입 | 역할 |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`, `FSynopArtifactManifest`, `FSynopTrainedArtifactStore`, `FSynopLinearPolicyModel` | 디스크 또는 쿠킹된 Pak 메모리(`TArrayView<const uint8>`)에서 `.safetensors` / `.gguf` 로드, `[Out, In]` 형상·`FiniteState`(`NaN`/`Inf` 거부) 검증, `InferLogits`/`InferProbabilities` 실행, `WeightHotSwapCoordinator` 기반 핫스왑·롤백 관리 |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`, `FSynopPipelineServeBridge` | 순수 C++20(`-fno-exceptions -fno-rtti`) NPC 스트리밍 대화(`PrefixRadixCache`, `PagedKvPool`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `StatelessTokenSampler`, `StopCriteriaEvaluator`, `ByteVocabDetokenizer`) 및 다중 패러다임 라우트(`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`) |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | 블루프린트 부착 가능 `UCLASS()` 컴포넌트 (`ModelAssetPath`, `ObsDim`, `ActionDim`, `LoadModelFromMemory`, `HotSwapModelFromMemory`, `RollbackLastModel`, `InferAction`, `InferActionProbabilities`, 안전한 `EndPlay()` 해제, `*.generated.h` 마지막 include) |
| `SynopUnrealMedia.h` · `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`, `InterleavedPcmToMonoTensorF32`, `FromTArrayViewFinite` | UE5 `TArray<FColor>`(`PF_B8G8R8A8`), 오디오 PCM, `TArrayView<const float>`와 `TypedTensor<FiniteState>` 사이의 무예외 변환 브리지 |

### UE5 서빙·핫스왑·NPC 스트리밍 드롭인 코드 (`-fno-exceptions -fno-rtti`)

```cpp
#include "SynopModelDistribution.h"
#include "SynopServingRuntime.h"
#include "SynopModelServingComponent.h"

// 1. 쿠킹된 Pak 메모리(FFileHelper::LoadFileToArray -> TArray<uint8>)에서 v1 정책 로드
const auto Manifest = synop::unreal::FSynopLinearPolicyModel::BuildManifest(
    /*ObsDim=*/8, /*HiddenDim=*/32, /*ActionDim=*/4,
    /*bRequireObsNorm=*/true, /*bRequireLora=*/false, "npc_locomotion_policy", "v1");

synop::unreal::FSynopLinearPolicyModel Policy;
if (Policy.LoadFromMemory(TArrayView<const uint8>(PakBytesV1), &Manifest, "v1").has_value()) {
    TArray<float> ActionProbs;
    if (Policy.InferProbabilities(TArrayView<const float>(SensorObs), ActionProbs).has_value()) {
        // TickComponent 안에서 유한성이 보장된 행동 확률을 즉시 적용
    }

    // 2. 무중단 v2 LoRA 핫스왑: 손상·NaN 페이로드는 v1에 영향을 주지 않고 거부
    if (auto Swap = Policy.HotSwapFromMemory(TArrayView<const uint8>(PatchBytesV2), &Manifest, "v2")) {
        const bool bCanaryHealthy = RunPolicyHealthCheck(Policy);
        if (bCanaryHealthy) {
            (void)Policy.CommitHotSwap();
        } else {
            (void)Policy.Rollback(); // 보존된 v1 가중치로 즉시 롤백
        }
    }
}

// 3. 공유 PrefixRadixCache + GrammarBitmaskFsm 기반 프레임 버짓 NPC 대화
synop::unreal::FSynopNpcDialogueConfig Cfg{};
Cfg.VocabSize = 8u;
Cfg.PageSizeTokens = 4u;
Cfg.PersonaLoraId = 101u;
Cfg.AllowedGrammarTokens = {0u, 1u, 2u, 3u, 4u, 5u}; // 유효한 JSON 명령 토큰만 허용
synop::unreal::FSynopNpcDialogueSession Dialogue;
if (Dialogue.Initialize(Cfg).has_value()) {
    (void)Dialogue.PrimeSystemPromptPrefix(WorldLorePrefixTokens);
    // AActor::Tick 내부에서 프레임당 최대 2토큰씩 스트리밍: Dialogue.StepTokens(2u, LogitsProvider)
}
```

### Unreal Engine 5 실전 예제 4종 (`examples/unreal/`)

| 예제 파일 | 유형 | 시연 내용 |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **실행 가능 CMake E2E** | 오프라인 `.safetensors` 내보내기(`obs_mean`/`obs_inv_std` + LoRA), `FSynopArtifactManifest` 검증, `TArray<float>` 기반 `FSynopLinearPolicyModel` 추론, NaN/손상 패치 거부, 원자적 v2 핫스왑 및 즉시 롤백 |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **실행 가능 CMake E2E** | GGUF v3 내보내기(`GgufWriter`), `FSynopTrainedArtifactStore` 로드 및 매니페스트 검증, `F32` vs `Q8_0` vs `Q4_K` 용량 비교, 양자화 선형 추론(`fp8_scaled_linear` · `gguf_linear`) |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **UE5 `AActor` 드롭인** | `FSynopNpcDialogueSession`, `PrefixRadixCache`, NPC별 `PersonaLoraId`, `GrammarBitmaskFsm`을 조합한 프레임 버짓(`TokensPerTickBudget`) 대화·JSON 명령 스트리밍 |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **UE5 `UActorComponent` 드롭인** | `UTextureRenderTarget2D` `PF_B8G8R8A8`(`TArray<FColor>`) 프레임을 `Bgra8PixelsToNchwF32`로 유한 NCHW `[1, 3, H, W]` 텐서로 변환해 `.safetensors` 분류기로 실시간 추론 |

```bash
# CMake/CTest로 UE5 C++20 E2E 예제 2종 + 15종 매크로 오염 어댑터 테스트 실행
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**릴리스 아카이브**: `com.synop.runtime-0.1.0-alpha.1.tgz` (`scripts/package_game_engines.py`로 패키징된 표준 UPM 타르볼 — `netstandard2.1` `SynOP.dll`(NuGet 의존성 0), `SynOP.Unity.asmdef` 하위 `Runtime/Unity/*.cs`, `Samples~/ServingAndDistribution/`, `unity/README.md`, `LICENSE` 포함).
**UPM 안내서**: [`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **예제 디렉터리**: [`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### Unity 서빙·배포 핵심 스크립트 (`Runtime/Unity/`)

| 스크립트 | 주요 타입 | 역할 |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`, `SynopTrainedArtifactStore`, `SynopLinearPolicyModel` | `TextAsset.bytes`, `StreamingAssets/`, `Addressables`에서 `.safetensors` / `.gguf` 로드, 통합 `[Out, In]` 형상·IEEE-754 유한성 검증, 0B-GC `Span<float>`/`NativeArray<float>` 추론(`InferLogitsInto`, `InferProbabilitiesInto`, `InferArgmax`) 및 핫스왑·롤백 관리 |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`, `SynopNpcDialogueSession`, `SynopPipelineServeBridge` | 프레임당 토큰·밀리초 예산 제한(`BeginFrame`, `HasBudget`, `TryStepToken`), NPC 스트리밍 대화(`PrefixRadixCache`, `MultiLoraBatchDispatcher`, `GrammarBitmaskFsm`, `ByteVocabDetokenizer`) 및 결정론적 `IDisposable` 다중 라우트 서빙 |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | Inspector 필드(`_modelBytesAsset`, `_streamingAssetsRelativePath`, `_obsDim`, `_actionDim`, `_hiddenActivation`, `_loraScale`), `LoadFromBytes`/`LoadFromStreamingAssets`, `HotSwapFromBytes`, `RollbackModel`, `CommitActiveModel`, 자동 `OnDisable()`/`OnDestroy()` 정리를 갖춘 드롭인 `MonoBehaviour` |
| `MediaInterop.cs` · `SynopUnityExtensions.cs` | `Texture2DToNchwF32`, `AudioClipToMonoTensorF32`, `FromNativeArrayFinite` | 호출자 소유 스크래치 버퍼를 사용한 0B-GC 픽셀·오디오 PCM·`Unity.Collections.NativeArray<T>` 브리지 |

### Unity 서빙·핫스왑·NPC 스트리밍 드롭인 코드 (Mono & IL2CPP AOT 안전)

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

    // 사전 할당 스크래치 버퍼로 FixedUpdate 프레임당 0B GC 보장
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
        // 호출자 소유 Span<float>(또는 NativeArray<float>) 대상 0B-GC 추론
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
        // 지표 이상 시 _policyServer.RollbackModel(), 정상 확인 시 _policyServer.CommitActiveModel() 호출
    }

    private void FillObservation(float[] dst) { /* 센서 관측값 기록 */ }
    private void ApplyNpcAction(float[] act) { /* 이동/조향 적용 */ }
}
```

### Unity 실전 예제 5종 (`examples/unity/` 및 UPM `Samples~/ServingAndDistribution/`)

| 스크립트 | 활용 시나리오 | 핵심 SynOP Unity API |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | `TextAsset`/`StreamingAssets`/`Addressables` 기반 50–100 Hz `FixedUpdate` NPC 조향 정책 서빙 + 라이브 v2 DLC 핫스왑 및 즉시 롤백 | `SynopModelServingBehaviour`, `SynopTrainedArtifactStore`, `WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | 프레임 예산(`_maxTokensPerFrame`, `_maxMillisecondsPerFrame`) 안에서 캐릭터별 LoRA 페르소나 전환과 제약 명령 문법으로 스트리밍하는 NPC 대화 | `SynopNpcDialogueSession`, `SynopInferenceBudget`, `PrefixRadixCache`, `GrammarBitmaskFsm`, `MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | 사전 할당 스크래치 버퍼 기반 0B-GC `Texture2D` 프레임 분류, 신뢰도 게이트 및 핫스왑 롤백 | `MediaInterop.Texture2DToNchwF32`, `SynopLinearPolicyModel`, `SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | 마이크 / `AudioClip` 모노 PCM 제로-GC 변환 및 시간 구간 RMS·영교차 특징 기반 음성 명령 트리거 | `MediaInterop.AudioClipToMonoTensorF32`, `SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | 모바일·휴대용 기기를 위한 저VRAM 양자화 `.gguf` 배포 및 선형 추론(`Q8_0`, `Q4_K`, `FP8 E4M3`) | `GgufFile`, `SynopArtifactManifest.ValidateGguf`, `SynopCompute.GgufLinear`, `SynopCompute.Fp8ScaledLinear` |

- **UPM 설치**: Unity Editor에서 **Window -> Package Manager -> `+` -> Add package from tarball...**로 `com.synop.runtime-0.1.0-alpha.1.tgz`를 선택(또는 **Add package from disk...**로 `unity/Packages/com.synop.runtime/package.json` 지정)한 뒤 **Samples -> ServingAndDistribution -> Import**로 5종 샘플을 즉시 가져올 수 있습니다.
- **IL2CPP 정적 링크**: iOS·tvOS·visionOS·WebGL 플레이어 빌드(`!UNITY_EDITOR`)에서는 `SynopNativeLib.LibName`이 자동으로 `[DllImport("__Internal")]`(정적 `libsynop_ffi.a`)로 전환됩니다.
:::

---

## 4. 배포 채널, 프레임 버짓 및 무중단 핫스왑

### 4.1 플랫폼별 배포 채널 선택표

| 타깃 플랫폼 | Unreal Engine 5 (`SynopModelDistribution.h`) | Unity (`SynopModelDistribution.cs`) | 권장 포맷 |
| :--- | :--- | :--- | :--- |
| **데스크톱 (Win64 / Linux / macOS)** | `Content/Models/*.safetensors` (`NonUFS` `LoadFromFile` 또는 `UFS` Pak `LoadFromMemory`) | `StreamingAssets/SynOP/*.safetensors`(`LoadFromStreamingAssets`) 또는 `TextAsset` | `.safetensors`(`F32`/`BF16`) 또는 `.gguf` |
| **콘솔 및 패키징 배포 빌드** | 쿠킹된 `.pak`(`DirectoriesToAlwaysStageAsUFS`) -> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset`(`.safetensors.bytes`) 또는 `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **모바일 (iOS / Android) 및 WebGL** | 쿠킹 Pak 메모리 로드 + iOS 정적 `libsynop_ffi.a` | `TextAsset.bytes` 또는 `Addressables`(Android APK/WebGL에서 `File.ReadAllBytes` 회피) + `__Internal` 정적 링크 | 경량 `.safetensors` / `Q4_K` `.gguf` |
| **라이브옵스 / DLC 패치** | 마운트된 패치 `.pak` 또는 검증된 다운로드 버퍼 -> `HotSwapFromMemory` | `Addressables` 원격 카탈로그 갱신 -> `HotSwapFromBytes` | 경량 LoRA `.safetensors`(`lora_a`, `lora_b`, `lora_scale`) |

### 4.2 실시간 서빙 패턴 및 프레임 버짓 가드레일

1. **프레임 버짓 정책 틱 (60 FPS = 16.6 ms · 120 FPS = 8.3 ms)**: `BeginPlay()` / `Awake()`에서 관측·행동 스크래치 버퍼(`TArray<float>` / `float[]` / `NativeArray<float>`)를 미리 할당해 **프레임당 0B 힙 할당**을 유지합니다. 대규모 NPC 군중은 틱당 최대 `K`명씩 라운드로빈 분산해 프레임 드롭을 방지합니다.
2. **프레임 분할 NPC 대화 (`PrefixRadixCache` + Multi-LoRA + Grammar FSM)**: 세계관 시스템 프롬프트 KV 페이지를 페르소나별로 한 번만 캐시(`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`)하고, 기본 모델 가중치 복제 없이 페르소나를 전환(`PersonaLoraId` / `SwitchPersona`)하며, `GrammarBitmaskFsm`으로 유효한 JSON/게임 명령 토큰만 허용한 채 프레임당 토큰 예산(`TokensPerTickBudget` / `SynopInferenceBudget`) 내에서 스트리밍합니다.
3. **0-GC 카메라 비전 및 오디오 인식**:
   - **비전**: UE5 `Bgra8PixelsToNchwF32`(`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`), Unity `MediaInterop.Texture2DToNchwF32`(읽기 가능 `Texture2D` -> 호출자 소유 `3 * W * H` 버퍼).
   - **오디오**: UE5 `InterleavedPcmToMonoTensorF32`(`ISubmixBufferListener` / `USoundWave`), Unity `MediaInterop.AudioClipToMonoTensorF32`(호출자 소유 PCM 버퍼) -> 특징 추출 및 명령 분류 헤드.
4. **저VRAM 양자화 `.gguf` 서빙**: 밀집 투영 헤드를 `Q8_0`(블록 크기 32), `Q4_K`(슈퍼블록 크기 256), 채널별 `FP8 E4M3`로 패킹하고 `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` 또는 `fp8_scaled_linear` / `Fp8ScaledLinear`로 서빙합니다.

### 4.3 무중단 핫스왑 및 즉시 롤백 프로토콜

UE5 `FSynopTrainedArtifactStore`와 Unity `SynopTrainedArtifactStore` 모두 Rust `WeightHotSwapCoordinator`에 세대 추적과 롤백 안전성을 위임합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Loader as 패치 / DLC 로더
    participant Store as ArtifactStore + 매니페스트
    participant Coord as WeightHotSwapCoordinator
    participant Loop as 프레임 서빙 루프

    Loader->>Store: 후보 v2 .safetensors / LoRA 바이트 비동기 스테이징
    Store->>Store: [Out, In] 형상 및 FiniteState 검증 (NaN/Inf 차단)
    Note over Loader,Store: 스키마 또는 NaN 오류 시 SYNOP_ERR_NON_FINITE 반환 (활성 v1 유지)
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: 다음 게임플레이 프레임을 v2 세대로 서빙
    Note over Store,Coord: 정상 확인 시 commit_cutover(v2)로 v1 해제 / 이상 시 rollback_cutover()로 즉시 복원
    Store->>Coord: commit_cutover(v2) 또는 rollback_cutover()
```

---

## 5. 드롭인 엔진 릴리스 패키징 (`scripts/package_game_engines.py`)

무의존성 Python 3 패키저 [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py)로 두 엔진의 독립 배포 아카이브를 생성하고 무결성을 자체 검증합니다.

:::steps
#### 1. 사전 드라이런 점검
파일을 쓰지 않고 플러그인 매니페스트(`SynOP.uplugin`, `package.json`), 헤더 목록, `Samples~/ServingAndDistribution/`, Unity `.asmdef` 충돌 여부를 점검합니다.

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. 네이티브 및 관리 바이너리 빌드
릴리스 `libsynop_ffi`와 `netstandard2.1` `SynOP.dll`을 컴파일합니다.

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. 두 아카이브 생성 및 무결성 검증
`target/release-artifacts/` 아래에 `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`과 `com.synop.runtime-0.1.0-alpha.1.tgz`를 생성·검증합니다.

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. 멀티플랫폼 GitHub Release 자동화
`v*` 태그를 푸시하면 `.github/workflows/release-polyglot.yml`이 `linux-x86_64`, `macos-arm64`, `windows-x64`용 `libsynop_ffi`와 `netstandard2.1` `SynOP.dll`을 빌드한 뒤 `package_game_engines.py --verify`로 두 아카이브를 GitHub Release에 자동 첨부합니다.
:::

---

## 6. 검증 범위 및 미검증 경계 명시

SynOP은 로컬 실기 `libsynop_ffi` 기반으로 직접 검증된 영역과 라이선스된 UE5 / Unity 에디터 설치 환경이 필요한 미검증 영역을 투명하게 구분합니다.

| 검증 대상 | 상태 | 근거 및 검증 경계 |
| :--- | :---: | :--- |
| **UE5 C++20 헤더 (`-fno-exceptions -fno-rtti`) 및 라이브 FFI** | **검증 완료** | **15종 침습적 UE5/Windows 매크로**(`check`, `verify`, `ensure`, `checkf`, `TEXT`, `PI`, `TRUE`, `FALSE`, `ERROR`, `near`, `far`, `small`, `interface`, `min`, `max`)가 사전 정의된 CMake/CTest(`synop_ue5_adapter_no_except_test`)로 실제 `libsynop_ffi` 링크 실행 검증. |
| **UE5 독립 E2E 서빙 및 GGUF 예제** | **검증 완료** | `synop_ue5_policy_serve_example`(`SynopPolicyExportAndServe.cpp`)과 `synop_ue5_gguf_serve_example`(`SynopQuantizedGgufServe.cpp`)을 `ctest --test-dir cpp/build -R "ue5"`로 실행해 `.safetensors` v1/v2 핫스왑, NaN 거부, 롤백 및 `FP8`/`Q8_0`/`Q4_K` 선형 연산 정합성 확인. |
| **Unity `netstandard2.1` 코어 + 어댑터 라이브 실행** | **검증 완료 (심 경유)** | `dotnet test csharp/SynOP.sln -c Release`가 실제 `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs`를 `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true`로 Unity API 심 대비 실컴파일하고 라이브 `libsynop_ffi.so` 서빙·배포·핫스왑·0-GC `Span<T>` 경로를 실행 검증. |
| **릴리스 아카이브 패키징 (`.zip` · `.tgz`)** | **검증 완료** | `python3 scripts/package_game_engines.py --verify`로 독립 C99/C++20 헤더·`synop_abi.h` 포함 여부, `SynOP.uplugin`/`package.json` 버전 동기화, `Samples~/ServingAndDistribution/`, `.asmdef` 무충돌, `LICENSE`, 중복 엔트리 0건 검증. |
| **실제 UE5 Editor / UBT / UHT 및 쿠킹 배포 빌드** | **미검증** | 라이선스된 Unreal Engine 5.3+ 환경에서 `UnrealBuildTool`/`UnrealHeaderTool` 컴파일 및 `Win64`/`Linux`/`Mac`/`Android`/`IOS` `.pak` 쿠킹 빌드가 별도로 필요합니다. |
| **실제 Unity Editor (2022.3 LTS / Unity 6) 및 실기 IL2CPP 빌드** | **미검증** | Unity Editor 내 UPM 타르볼 Import, Inspector 직렬화, `iOS`/`Android`/`WebGL`/`Windows`/`macOS` 실기 IL2CPP AOT 플레이어 빌드는 Unity 설치 환경에서 별도 확인이 필요합니다. |

:::details 전체 로컬 검증 명령어 (활성 GPU 작업 보호용 `CUDA_VISIBLE_DEVICES=`)
```bash
# 1. 네이티브 C99 FFI 코어 빌드
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release

# 2. UE5 C++20 (-fno-exceptions -fno-rtti) 매크로 오염 + E2E 서빙/GGUF 테스트 실행
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure

# 3. C# netstandard2.1/net8.0 + Unity 어댑터 라이브 FFI 테스트 스위트 실행
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 4. Python 오프라인 학습 및 UE5/Unity 공통 아티팩트 내보내기 예제 실행
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py --out-dir target/game-engine-models

# 5. UE5 .zip 및 Unity UPM .tgz 패키징 사전 검증
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```
:::

---

## 7. 관련 가이드 및 문서

- [08 — 다중 언어 네이티브 상호운용 및 게임 / 모바일 엔진](08-polyglot-interop-and-engines.md)
- [04 — 모델 및 추론 서빙](04-models-and-serving.md)
- [10 — 모델 I/O (GGUF/Safetensors), HF 가속 및 벤치마크](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — C# / Unity IL2CPP 상호운용 아키텍처](../architecture/11-csharp-unity-interop.md)
- [UE5 플러그인 드롭인 README](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [Unity UPM 드롭인 README](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [SynOP 릴리스 런북](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
