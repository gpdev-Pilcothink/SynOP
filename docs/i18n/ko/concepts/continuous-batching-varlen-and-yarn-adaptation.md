# 연속 배칭, 제로 패딩 Varlen 패킹 및 YaRN 장문맥 적응

:::tldr
- **목적** | L1 연산, L3 자동 미분, L5 순수 추론 서빙, L6 문맥 확장 학습 및 외부 `SynOP-Serve` 전 계층에 걸쳐 서빙에서의 패딩 낭비와 장문맥 학습(`32K–128K`)에서의 제곱 $[T, T]$ 마스크/어텐션 메모리를 제거합니다.
- **4대 핵심 기둥** | (1) **제로 패딩 Varlen 시퀀스 패킹** (`varlen_pack`, `VarlenBatchPacker`, `ComposableKvCache::attend_varlen_packed_layer` 단일 커널 고속 경로, `max_abs_err < 1e-5`); (2) 외부 `SynOP-Serve`의 **온라인 반복 단위 연속 배칭** (`LlmModel::forward_varlen_packed`, `UniversalLlmEngine::step_continuous_varlen` + PyO3 바인딩, 그리디 토큰 100% 일치); (3) **7종 변형 YaRN / 장문맥 RoPE 스케일링** (`RopeScalingConfig`, `rope_scaled_varlen_{fwd,bwd}`, `UniversalHfConfig::parse_rope_scaling()`을 통한 자동 로드); (4) **$O(T)$-메모리 문서 패킹 학습** (`flash_attn_varlen_bwd` CPU + 경합 없는 3단계 CUDA NVRTC, `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`).
- **검증 범위** | 모든 CPU 경로, 유한 차분 기울기, 그리디 서빙 일치성 및 `32,768`-토큰 $O(T)$ 패킹 불변식은 `CUDA_VISIBLE_DEVICES=` 환경에서 검증되었습니다. CUDA NVRTC 커널(`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)은 정적 컴파일 및 점검이 완료되었으며 실제 GPU 실행 검증을 대기 중입니다.
:::

---

## 1. 전 계층 아키텍처 (`L1` → `L3` → `L5` → `L6` → 외부 `SynOP-Serve`)

SynOP은 코어 크레이트를 철저히 모델 비종속적으로 유지(`INV-5`, `synop-serve` 내 학습 루프 0건, 외부 서드파티 Rust 크레이트 0개)하면서도 추론과 학습 전반에 걸쳐 래그드(ragged) 시퀀스 패킹, 장문맥 RoPE 스케일링, $O(T)$-메모리 varlen 어텐션을 하나로 통합합니다.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (래그드 패킹, 7종 변형 RoPE 및 O(T) Varlen FlashAttn)"]
        VP["varlen_pack.rs: VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs: RopeScalingConfig (7종 변형) | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd: O(T) 스트리밍 CPU + 3단계 경합 없는 CUDA NVRTC (delta -> dq -> dkv, atomicAdd 0회)"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math (역방향 모드 자동 미분)"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve (순수 추론 Varlen 패킹 및 KV 고속 경로, INV-5)"]
        PACK["VarlenBatchPacker: pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer: 단일 커널 고속 경로 + 안전 폴백"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework (32K-128K 문서 패킹 길이 적응)"]
        DOC["pack_documents_for_length_adaptation: DocumentPackedBatch (pos 초기화=0, -100 경계 마스크, O(T))"]:::slate
        TRN["ContextExtensionCurriculum (4K->128K ABF+YaRN) -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["외부 SynOP-Serve (INV-5 단방향 경계)"]
        LLM["LlmModel::forward_varlen_packed | StandardDecoderLlm 네이티브 래그드 GEMM | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine: ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"INV-5 공개 API 전용"| LLM
    RS -.->|"INV-5 공개 API 전용"| LLM
```

:::cards
@card [VARLEN PACK] 제로 패딩 래그드 패킹
`synop_compute::varlen_pack`과 `synop_serve::VarlenBatchPacker`는 패딩 토큰을 제거하여 누적 `cu_seqlens`가 동반된 `[total_tokens, H]` 형태로 압축하고, 이를 `ComposableKvCache::attend_varlen_packed_layer`의 단일 커널 고속 경로(순차 실행 대비 `max_abs_err < 1e-5`)에 전달합니다.

@card [CONT BATCH] 온라인 연속 배칭 (`INV-5`)
외부 `SynOP-Serve`는 `LlmModel::forward_varlen_packed`와 `UniversalLlmEngine::step_continuous_varlen`(+ PyO3 바인딩)을 통해 청크 프리필과 디코드를 단일 래그드 GEMM에서 공동 실행하며, 그리디 100% 일치성과 `AutoPrefixCache` 적중을 보장합니다.

@card [YARN ROPE] 7종 변형 장문맥 RoPE
`RopeScalingConfig`(`Standard`, `Linear`, `NtkAware`, `DynamicNtk`, `YaRN`, `Llama3`, `LongRoPE`)는 정확한 순전파/역전파(36개 조합 기준 `5.65e-5 < 1e-4`)를 제공하며 HF `rope_scaling`을 Standard, MoE, DeepSeek MLA LLM에 자동 로드합니다.

@card [O(T) TRAIN] 32K–128K 문서 패킹 학습
`flash_attn_varlen_bwd`(CPU + 경합 없는 3단계 CUDA NVRTC, `atomicAdd` 0회), `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`는 `[T, T]` 할당을 완전히 제거하면서 문서 간 누수 `0.000e0`을 달성합니다.
:::

:::compare
@col a 밀집 패딩 배칭 및 $O(T^2)$ 마스킹
- 배치 내 모든 시퀀스를 `max_seqlen`까지 패딩하여 선형/FFN FLOPs와 HBM 대역폭을 패드 토큰에 낭비합니다.
- 프리필과 디코드 단계를 분리하거나 긴 신규 프롬프트 뒤에서 활성 디코드가 지연됩니다.
- 인과/문서 어텐션 마스크 `[T, T]`를 즉시 할당합니다($T = 32{,}768$에서 `F32` 마스크 하나만으로 마이크로 배치당 `4 GiB`를 소비합니다).
- 주파수 대역 스케일링 없는 단순 문맥 외삽은 `orig_max_pos`를 넘어서면 퍼플렉시티가 급격히 붕괴합니다.

@col b SynOP Varlen 패킹, 연속 배칭 및 YaRN
- **제로 패딩**: 활성 프리필 청크와 디코드 토큰을 `cu_seqlens` 메타데이터와 함께 `[total_tokens, H]`로 패킹합니다(`padding_tokens_saved > 0`).
- **혼합 반복 스텝**: 청크 프리필과 디코드를 단일 래그드 GEMM과 단일 `flash_attn_varlen` 호출로 공동 실행합니다.
- **엄격한 $O(T)$ 메모리**: `[T, T]` 마스크나 스코어 행렬을 전혀 실체화하지 않으며, `cu_seqlens`가 `0.000e0`의 문서 간 누수 차단을 강제합니다.
- **7종 변형 RoPE + 커리큘럼**: 서빙 시 HF `rope_scaling`을 자동 로드하고, 단계적 ABF + YaRN을 통해 모델을 `4K`에서 `128K`까지 적응시킵니다.
:::

---

## 2. 기둥 1: 제로 패딩 Varlen 시퀀스 패킹 (`L1` & `L5`)

### 2.1 Layer 1 래그드 패킹 프리미티브 (`synop_compute::varlen_pack`)

`synop_compute::varlen_pack`은 학습과 서빙 전반에서 공유되는 `#![forbid(unsafe_code)]` 래그드 시퀀스 패킹, 언패킹 및 선택적 토큰 추출 기능을 제공합니다.

- **`VarlenCuSeqlensMeta`**: 시퀀스별 길이를 검증하고 누적 오프셋 `cu_seqlens: Vec<i32>`(`length = num_seqs + 1`)를 구성하며, `max_seqlen`, `total_tokens`, `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`를 추적하고 디바이스 `I32` 텐서(`to_i32_tensor`) 실체화 및 `last_token_indices()` 추출을 지원합니다.
- **`pack_varlen_f32` / `unpack_varlen_f32`**: `[B, max_S, D]` 또는 `[B, max_S, H, D]` F32 텐서에서 패딩을 제거해 래그드 `[total_tokens, D]` / `[total_tokens, H, D]` 형태로 변환하며, 호출자가 지정한 `pad_value`로 밀집 패딩 레이아웃을 복원합니다.
- **`pack_varlen_slices`**: 서로 다른 길이의 `[S_i, ...]` 슬라이스들을 dtype과 디바이스 배치를 유지한 채 축 `0`을 따라 `[total_tokens, ...]`로 연결합니다.
- **`gather_varlen_indices` & `gather_varlen_last_tokens`**: `[active_outputs, vocab_size]`로 투영하기 전에 LM-헤드 로짓이 필요한 토큰 행(예: 디코드 토큰 및 마지막 프리필 청크 토큰)만 선택적으로 추출합니다.

### 2.2 Layer 5 배치 패킹 및 `ComposableKvCache` 단일 커널 고속 경로 (`synop_serve`)

Layer 5(`synop_serve`)에서 `VarlenBatchPacker`는 `ContinuousBatchScheduler`의 `StepSchedulePlan`을 래그드 실행에 직접 연결합니다.

- **디스크립터**: `VarlenSlotKind`는 프리필 청크와 디코드 스텝을 구분하며, 각 시퀀스는 `VarlenBatchPacker::pack_step_plan` 또는 `VarlenBatchPacker::pack_mixed_inputs`를 통해 `VarlenSequenceInput`으로부터 생성된 `VarlenPackedBatch` 내부의 `VarlenSeqSlot`을 차지합니다.
- **`ComposableKvCache::attend_varlen_packed_layer`**:
  1. **단일 커널 고속 경로**: 해당 레이어가 이기종 축출 정책 없이 표준 연속/페이징 밀집 어텐션을 사용하는 경우, 신규 K/V 토큰을 추가한 뒤 **우하단 인과 정렬(bottom-right causal alignment)**을 적용하여 모든 패킹된 쿼리와 캐시된 키/값에 대해 **단 한 번의** `flash_attn_varlen` 호출을 디스패치합니다.
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     이 단일 정렬 규칙만으로 신규 프리필($k_{\text{len}} = q_{\text{len}}$), 이어지는 청크 프리필($k_{\text{len}} > q_{\text{len}} > 1$), 그리고 디코드 토큰($q_{\text{len}} = 1$)을 하나의 커널 실행에서 동시에 처리합니다.
  2. **안전 정책 폴백**: 혼합 배치가 특수 KV 정책(`DuoAttention`, `AttentionSink`, `SnapKV`, `FastKV` 또는 양자화 코덱)을 활성화하는 경우, `attend_varlen_packed_layer`는 축출되거나 양자화된 캐시를 조용히 손상시키지 않도록 자동으로 슬롯별 폴백 경로로 우회합니다.
  3. **검증된 일치성**: 혼합 청크 프리필 + 디코드 배치는 순차 요청별 어텐션과 **`max_abs_err < 1e-5`** 이내로 일치합니다.

---

## 3. 기둥 2: 외부 `SynOP-Serve`의 온라인 반복 단위 연속 배칭 (`INV-5`)

`INV-5`(모델 특화 서빙 루프를 코어 `SynOP/crates/` 외부에 격리)를 준수하며, 외부 **`SynOP-Serve`**는 Layer 1/5 varlen 패킹을 다중 요청 온라인 LLM 서빙에 직접 연결합니다.

- **`LlmModel::forward_varlen_packed`**: 모든 아키텍처에 대한 안전한 순차 기본 구현을 제공하는 범용 트레이트 진입점이며, **`StandardDecoderLlm`**에서는 네이티브 **단일 GEMM 래그드 `[total_tokens, H]`** 구현을 통해 패딩 없이 패킹된 토큰 스트림 전반에 QKV, RoPE, `ComposableKvCache::attend_varlen_packed_layer`, 출력 투영, SwiGLU MLP를 실행하고 LM 헤드에서는 로짓을 생성하는 행만 수집합니다.
- **`UniversalLlmEngine` 온라인 루프**:
  - **구성 및 텔레메트리**: `ContinuousBatchConfig`는 토큰 예산과 배치 동시성을 제어하며, `ContinuousBatchTelemetry`는 누적 `padding_tokens_saved`, `mixed_prefill_decode_steps` 및 처리량 카운터를 기록하고, 각 반복은 `ContinuousStepOutcome`을 반환합니다.
  - **수명 주기 API (+ PyO3 Python 바인딩)**: `submit_continuous_request`는 프롬프트를 대기열에 등록하고(이전 요청이 디코딩 중일 때의 중간 도착 포함), `step_continuous_varlen`은 반복 단위 혼합 청크 프리필 + 디코드 스텝 1회를 실행하며, `take_continuous_output`은 완료된 시퀀스를 회수하고, `generate_continuous_varlen_batch`는 전체 배치를 완료까지 구동합니다.
- **검증된 온라인 일치성**: 이기종 프롬프트 길이 `(3, 11, 5, 17)`, 동적 중간 도착 요청 및 `AutoPrefixCache` 적중 상황에서 연속 varlen 서빙은 단일 시퀀스 `generate()` 대비 **100% 정확한 그리디 토큰 일치**를 달성하면서 **`padding_tokens_saved > 0`** 및 **`mixed_prefill_decode_steps > 0`**를 입증합니다.

:::tabs group=varlen-api
@tab [py] Python (`SynOP-Serve` PyO3 연속 Varlen 배치)
```python
# Submit heterogeneous prompts (3, 11, 5, 17 tokens) with zero-padding continuous batching
cfg = ContinuousBatchConfig(max_batch_tokens=256, max_active_seqs=16)
req_ids = [engine.submit_continuous_request(p, max_new_tokens=32) for p in prompts]

# Drive iteration-level mixed prefill + decode steps (new requests can arrive mid-flight)
while True:
    outcome = engine.step_continuous_varlen()
    if outcome.active_seqs == 0:
        break

outputs = [engine.take_continuous_output(rid) for rid in req_ids]
assert telemetry.padding_tokens_saved > 0 and telemetry.mixed_prefill_decode_steps > 0
```

@tab [rs] Rust (`synop_compute` YaRN + `synop_framework` `ContextExtensionTrainer`)
```rust
use synop_compute::{RopeFreqTable, RopeScalingConfig};
use synop_framework::supervised::context_extension::{
    pack_documents_for_length_adaptation, ContextExtensionCurriculum, ContextExtensionTrainer,
};

// 1. Pack variable-length docs into O(T) batch (position_ids reset to 0, -100 doc-end mask)
let batch = pack_documents_for_length_adaptation(&docs, 32_768)?;
assert_eq!(batch.position_ids[batch.cu_seqlens[1] as usize], 0);

// 2. Build YaRN frequency table (4K -> 128K, factor = 32.0) and staged 4K->128K curriculum
let yarn = RopeScalingConfig::yarn(32.0, 4_096);
let freq_table = RopeFreqTable::build(500_000.0, 128, &yarn, 131_072)?;
let curriculum = ContextExtensionCurriculum::standard_yarn_4k_to_128k(128, 1_000)?;
let _ = (freq_table.mscale, curriculum.total_steps(), core::any::type_name::<ContextExtensionTrainer>());
```
:::

---

## 4. 기둥 3: YaRN 및 장문맥 RoPE 스케일링 (7종 변형 + 정확한 역전파 + HF 자동 로드)

`synop_compute::rope_scaling`은 7가지 프로덕션 장문맥 RoPE 주파수 스케일링 계열을 하나의 통합 `RopeScalingConfig` 열거형과 `RopeFreqTable::build` 뒤에 구현합니다.

| 변형 (`RopeScalingConfig`) | 매개변수 | 주파수 및 온도 메커니즘 |
| :--- | :--- | :--- |
| **`Standard`** | *(없음)* | 기본 기준선 $\omega_i = \theta^{-2i/d}$, `mscale = 1.0`. |
| **`Linear`** | `factor` | 위치 보간(Position Interpolation, Chen et al., 2023): $\omega_i' = \omega_i / s$. |
| **`NtkAware`** | `factor` | 정적 기저 스케일링 $\theta' = \theta \cdot s^{d/(d-2)}$. |
| **`DynamicNtk`** | `factor`, `orig_max_pos` | `active_seq_len > orig_max_pos`일 때 NTK 기저 스케일링을 동적으로 활성화합니다. |
| **`YaRN`** | `factor`, `orig_max_pos`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim` | 저파장/고파장 대역 간 NTK-by-parts 선형 램프(`beta_fast = 32`, `beta_slow = 1`)와 어텐션 온도 `yarn_get_mscale` 결합(표준 YaRN 및 DeepSeek-V3 `mscale_all_dim` 지원). |
| **`Llama3`** | `factor`, `low_freq_factor`, `high_freq_factor`, `orig_max_pos` | Llama-3.1/3.2/3.3에서 사용하는 매끄러운 3-구간 파장 임계값 보간. |
| **`LongRoPE`** | `short_factor`, `long_factor`, `orig_max_pos`, `factor` | 차원별 진화 계수(`short_factor` vs. `long_factor`) + `mscale` (Microsoft LongRoPE / Phi-3). |

### YaRN 온도 및 정확한 역방향 회전

`yarn_get_mscale(scale, mscale)`는 회전된 쿼리/키 크기에 대칭적으로 적용되는 어텐션 온도 승수를 계산합니다.

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

각도 $\phi = p \cdot \omega_i'$만큼 회전되고 $m_{\text{attn}}$으로 스케일링되는 임의의 회전 쌍 $(x_a, x_b)$에 대해, 순전파 연산자 `rope_scaled_varlen_fwd`는 $m_{\text{attn}} R(\phi)$를 적용하므로 `rope_scaled_varlen_bwd`의 정확한 수반(adjoint) 연산자는 전치 회전 $m_{\text{attn}} R(-\phi)$를 적용하며, Partial RoPE 하에서 회전되지 않는 차원 `rotary_dim..D`에는 `1.0` 통과 스케일링을 그대로 보존합니다.

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **레이아웃 및 형상 지원 범위**: **3D 래그드 `[T, H, D]`**(문서 경계 초기화와 연속 배칭을 위한 토큰별 임의 `position_ids` 지원)와 **4D 배치 `[B, H, S, D]`**, Partial RoPE(`rotary_dim <= D`), 그리고 **NeoX 반분할(half-split)**과 **짝/홀수 인터리브(even/odd interleaved)** 레이아웃을 모두 지원합니다.
- **기울기 정밀도**: **36개 레이아웃/변형/형상 조합**에 대해 중앙 유한 차분 검증을 수행하여 최대 절대 오차 **`5.65e-5 < 1e-4`**를 확인하였습니다.
- **외부 `SynOP-Serve` HF 자동 로드**: `UniversalHfConfig::parse_rope_scaling()`이 HuggingFace `config.json`의 `rope_scaling` 딕셔너리를 자동 파싱하여 활성 `RopeScalingConfig`를 **`StandardDecoderLlm`**, **`MoeDecoderLlm`**, **`DeepSeekMlaLlm`**에 주입합니다.

---

## 5. 기둥 4: $O(T)$-메모리 장문맥 문서 패킹 학습 (`32K–128K`)

### 5.1 $O(T)$ `flash_attn_varlen_bwd` (CPU + 경합 없는 3단계 CUDA NVRTC)

표준 어텐션 역전파는 `[T, T]` 스코어/확률 행렬을 실체화하여 `32K–128K` 구간에서 HBM을 초과합니다. `synop_compute::flash_attn_varlen_bwd`는 저장된 log-sum-exp(`lse`)로부터 어텐션 타일을 즉석에서 재계산하여 엄격한 **$O(T)$ 메모리**로 동작합니다.

- **스트리밍 CPU 커널**: 패킹된 각 시퀀스 `[cu_q[s]..cu_q[s+1])`를 독립적으로 처리하여 문서 간 읽기 0회와 `[T, T]` 할당 0회를 달성합니다.
- **경합 없는 3단계 CUDA NVRTC 파이프라인** (**`atomicAdd` 0회**, **`[T, T]` 할당 0회**):
  1. `synop_flash_attn_varlen_bwd_delta`: 각 쿼리 토큰 및 헤드별로 $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$를 계산합니다.
  2. `synop_flash_attn_varlen_bwd_dq`: 쿼리 행 `i`에 걸쳐 병렬화하며 스레드 로컬 레지스터 내에서만 $dQ_i$를 누적합니다.
  3. `synop_flash_attn_varlen_bwd_dkv`: KV 행 `j`에 걸쳐 병렬화(경합 없이 GQA 쿼리 헤드 그룹을 리듀스)하여 원자 연산 없이 $dK_j, dV_j$를 직접 기록합니다.
- **검증된 수치 정밀도**: **10개 조합**(MHA/GQA, 인과/비인과, 이기종 `cu_seqlens`, 우하단 정렬) 전반에서 중앙 유한 차분 오차는 **`5.75e-6` ~ `4.12e-5`** 범위에 있으며, **문서 간 기울기 격리 = `0.000e0`**을 달성합니다.

### 5.2 역방향 모드 자동 미분 (`synop_math`)

`synop_math::Tape`는 두 varlen 연산자를 일급 미분 가능 프리미티브(`OpRecord::RopeScaledVarlen`, `OpRecord::FlashAttnVarlen`)로서 **`Tape::rope_scaled_varlen`**과 **`Tape::flash_attn_varlen`**을 통해 제공합니다.

- 종단 간 자동 미분 유한 차분 점검에서 **`dq = 2.87e-5`**, **`dk = 5.65e-5`**, **`dv = 1.25e-5`**가 확인되었습니다.
- 전체 역전파 스윕 **`Tape::backward`**는 합성된 `rope_scaled_varlen` → `flash_attn_varlen` 그래프 전반에서 선택적 **`Tape::grad`**와 비트 단위로 일치합니다.

### 5.3 Layer 6 길이 적응 (`synop_framework::supervised::context_extension`)

Layer 6은 이러한 프리미티브들을 조합해 종단 간 `32K–128K` 연속 사전학습 트레이너를 구성합니다.

- **`pack_documents_for_length_adaptation`**: 엄격한 **$O(T)$ 호스트 메모리**로 `DocumentPackedBatch`를 구축하고(**`max_seq_len = 32_768`**에서 어떠한 `[T, T]` 마스크 할당도 없이 검증), 모든 문서 경계에서 `position_ids`를 `0`으로 초기화하며 모든 문서 끝 타깃에 **`-100` (`IGNORE_INDEX`)**을 배치해 다음 토큰 손실이 패킹된 문서 경계를 넘어 번지지 않도록 차단합니다.
- **`ContextExtensionCurriculum`**: ABF `rope_theta` 증가와 YaRN(또는 7종 `RopeScalingConfig` 변형 중 임의 선택), 단계별 `lr_scale`, 스텝 예산을 결합한 단계적 길이 확장(`4K → 128K`)을 관리합니다.
- **`ContextExtensionTrainer`**: 실제 `synop_math::Tape` 스텝(`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → 경계 마스크 교차 엔트로피 → `VerifiedGrads` → `AdamW`/`Sgd`)을 실행합니다. 실제 학습 테스트에서 손실이 **`loss 3.6987 → 0.3051`**로 깔끔하게 수렴하며, 후행 패킹 문서를 변형했을 때 **`0.00e0`의 문서 간 로짓 섭동**을 입증합니다.

---

## 6. 검증 매트릭스 및 하드웨어 범위 경계

| 컴포넌트 / 서브시스템 | 실측 지표 / 불변식 | 검증 상태 |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | 혼합 프리필 + 디코드 vs. 순차 실행 `max_abs_err < 1e-5`; 안전 정책 폴백 | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **외부 `SynOP-Serve` `UniversalLlmEngine` 연속 배칭** | 프롬프트 `(3, 11, 5, 17)`, 중간 도착, `AutoPrefixCache`에서 그리디 토큰 100% 일치; `padding_tokens_saved > 0`, `mixed_prefill_decode_steps > 0` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`rope_scaled_varlen_{fwd,bwd}` (7종 변형) & HF `parse_rope_scaling`** | 36개 조합 중앙 유한 차분 최대 오차 `5.65e-5 < 1e-4`; Standard/MoE/MLA LLM 자동 로드 | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`flash_attn_varlen_bwd` (CPU) & `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | 10개 조합 유한 차분 `5.75e-6 ~ 4.12e-5`; 문서 간 기울기 `0.000e0`; Autograd `dq=2.87e-5`, `dk=5.65e-5`, `dv=1.25e-5`, `backward == grad` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | `max_seq_len = 32_768`에서 엄격한 $O(T)$ 검증; 손실 `3.6987 -> 0.3051`; 문서 간 로짓 차이 `0.00e0` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC 커널 (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)** | 경합 없는 3단계 `delta`/`dq`/`dkv` 셰이더 소스 및 Rust 런치 바인딩이 `atomicAdd` 0회로 정상 컴파일 | **정적 컴파일 및 점검 완료; 실제 GPU 실행 대기 중** |

**연계 문서**:
- [03 — 코어 스택: HAL, Compute, Autograd, NN & Domains](../guides/03-core-stack-compute-nn-domains.md)
- [04 — 모델 및 고처리량 서빙](../guides/04-models-and-serving.md)
- [네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [루프 모델 및 DLoop 가속 아키텍처](looped-models-and-dloop-acceleration.md)
