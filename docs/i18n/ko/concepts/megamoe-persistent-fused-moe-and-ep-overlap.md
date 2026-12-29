# MegaMoE: 영속 융합 MoE, 블록 스케일 FP8/NVFP4 및 EP 연산-통신 중첩

:::tldr
- **목적** | L1 연산, L1.5 분산 EP, L2/L3 자동 미분 및 외부 `SynOP-Serve` 전 계층에 걸쳐 Mixture-of-Experts FFN 레이어의 중간 HBM 왕복을 제거하고 Expert-Parallel(EP) All-to-All 지연을 은닉합니다.
- **4대 핵심 기둥** | (1) **L1 영속 융합 MoE 및 블록 스케일 양자화** (`synop-compute::megamoe`: `megamoe_fused_{fwd,bwd}`, 참조 테스트 기준 `9,984 B` HBM 절감 및 `max_abs_err = 7.451e-9`를 달성하는 `MegaMoePersistentPlan`, `MXFP8 W8A8` `3.556x` & `NVFP4 W4A4` `5.333x`, 그리고 CUDA NVRTC 메가커널 `megamoe.cu`); (2) **L1.5 3단계 EP 중첩** (`synop-dist::megamoe_ep`: `EpSymmetricBuffer`, `2.250x` 웨이브 가속 / `0.750` 중첩률의 `MegaMoeEpOverlapScheduler`, `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`의 `megamoe_ep_overlapped_all_ranks`); (3) **역방향 모드 자동 미분** (`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`, `Tape::backward == Tape::grad`); (4) **외부 `SynOP-Serve` `MoeDecoderLlm` 통합 (`INV-5`)** (`set_megamoe_fused`, `F32` `max_err = 1.79e-7`, `MXFP8` `cos_sim = 0.999993`).
- **검증 범위** | 모든 CPU 경로, 중앙 유한 차분 검증, `EP=2/4` 일치성 및 `SynOP-Serve` 통합 테스트는 `CUDA_VISIBLE_DEVICES=` 환경에서 검증되었습니다. 실제 GPU NVRTC 메가커널 실행과 멀티 GPU NVSHMEM 하드웨어 벤치마크는 GPU 가용 시점까지 대기 중입니다.
:::

---

## 1. 전 계층 아키텍처 (`L1` → `L1.5` → `L2` → 외부 `SynOP-Serve`)

SynOP은 코어 MoE 커널을 철저히 모델 비종속적으로 유지(`INV-5`, 외부 서드파티 Rust 크레이트 0개, `synop-dist::megamoe_ep` 내 `#![forbid(unsafe_code)]`)하면서 단일 랭크 학습, 멀티 랭크 Expert Parallelism, 프로덕션 LLM 서빙 전반에 걸쳐 `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine`(+ 선택적 공유 전문가)을 하나로 융합합니다.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe (영속 융합 MoE &amp; 블록 스케일 양자화)"]
        PLAN["MegaMoePersistentPlan: MegaMoeTileWorkItem CTA 작업 목록 &amp; 정확한 HBM 절감량"]:::teal
        QUANT["MegaMoeQuantMode: F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd (O(I) 스크래치) + CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep (3단계 EP 연산-통신 중첩)"]
        SYM["EpSymmetricBuffer: NVSHMEM 스타일 청크 링 버퍼 + MXFP8 전송 압축"]:::slate
        SCHED["MegaMoeEpOverlapScheduler: Dispatch(w) | Compute(w-1) | Combine(w-2) (2.250x 웨이브 가속)"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks: 샤딩된 EP=2/4 실행 (EP=1 대비 max_abs_err = 1.863e-9)"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math (역방향 모드 자동 미분)"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> megamoe_fused_bwd 기반 VJP"]:::teal
    end

    subgraph EXT["외부 SynOP-Serve (INV-5 단방향 경계)"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | 기본값 false로 기존 폴백 보존"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"INV-5 공개 API 전용"| MOE
```

:::cards
@card [L1 FUSED MOE] 단일 패스 영속 융합
`synop_compute::megamoe`는 permute, Gate/Up 그룹 GEMM, SwiGLU, Down 그룹 GEMM 및 가중 결합을 `megamoe_fused_fwd` + `megamoe_fused_bwd`로 통합하여, 참조 형상에서 `9,984 B`의 HBM을 절감하고 비융합 기준 대비 `7.451e-9`의 일치성을 달성합니다.

@card [BLOCK QUANT] `MXFP8` 및 `NVFP4` 그룹 GEMM
`MegaMoeQuantizedWeights`와 `quantize_dequantize_block_scaled`는 가중치와 활성화를 `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` 및 `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`로 패킹합니다.

@card [L1.5 EP OVERLAP] 3단계 소프트웨어 파이프라인
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler`는 `Dispatch(w)`, `Compute(w-1)`, `Combine(w-2)`를 중첩 실행(`8` 웨이브 vs. 순차 `18` 웨이브 = `2.250x` 가속, `0.750` 중첩률)하며 `MXFP8` 전송 압축으로 `3,680 B`를 절감합니다.

@card [AUTOGRAD + SERVE] `Tape` VJP 및 `MoeDecoderLlm`
`Tape::megamoe_fused`는 정확한 역방향 모드 VJP(`Tape::backward == Tape::grad`)를 연결하고, 외부 `SynOP-Serve`는 기존 폴백 경로를 깨뜨리지 않고 `MoeDecoderLlm::set_megamoe_fused`(`F32` `1.79e-7`, `MXFP8` `cos_sim = 0.999993`)를 제공합니다.
:::

:::compare
@col a 비융합 다중 런치 MoE 및 동기식 EP
- 토큰 순열(permutation), Gate/Up GEMM, SwiGLU, Down GEMM, 역순열/결합을 각각 별도 커널로 실행합니다.
- `[M, H]`, `[M, 2*I]`, `[M, I]`, `[M, H]` F32 중간 텐서를 HBM에 실체화(단계별 쓰기 + 읽기)하여 메모리 대역폭을 포화시킵니다.
- Expert-Parallel `All-to-All Dispatch → 로컬 전문가 → All-to-All Combine`을 순차 실행(`C`개 청크 기준 `3 * C` 웨이브)하여 통신 지연 동안 연산이 정지합니다.
- 랭크 간 링크를 통해 비압축 FP32 토큰 은닉 벡터 전체를 전송합니다.

@col b SynOP MegaMoE 영속 융합 및 3단계 EP 중첩
- **중간 HBM 제로**: 영속 CTA 타일 계획(`MegaMoePersistentPlan`)이 Gate/Up/SwiGLU/Down 중간 값을 레지스터/공유 스크래치에 유지합니다(`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`).
- **블록 스케일 저정밀도**: 가중치/활성화와 EP 디스패치 전송 페이로드 모두에 `MXFP8 W8A8`(`3.556x`) 및 `NVFP4 W4A4`(`5.333x`)를 지원합니다.
- **3단계 EP 파이프라이닝**: `Dispatch(w)`, `Compute(w-1)`, `Combine(w-2)`를 `C + 2` 웨이브로 중첩합니다(`6`개 청크 기준 `2.250x` 가속).
- **미분 가능 및 `INV-5` 준수**: `synop-math::Tape`에 연결된 정확한 $O(I)$-스크래치 융합 역전파와 외부 `SynOP-Serve`의 옵트인 `MoeDecoderLlm::set_megamoe_fused`를 제공합니다.
:::

---

## 2. 기둥 1: Layer 1 영속 융합 MoE 및 블록 스케일 양자화 (`synop_compute::megamoe`)

### 2.1 영속 CTA 타일 플래너 및 정확한 HBM 트래픽 제거

라우팅된 토큰-전문가 할당 $M = T \cdot K$, 은닉 차원 $H$, 중간 차원 $I$를 갖는 비융합 MoE FFN은 네 개의 전역 FP32 텐서(`permuted_x [M, H]`, `gate_up [M, 2I]`, `swiglu [M, I]`, `expert_out [M, H]`)를 HBM에 쓰고 다시 읽습니다. `MegaMoePersistentPlan::build(topk_ids, &cfg)`는 전문가별로 라우팅된 토큰을 `persistent_cta_count` 슬롯에 걸친 `MegaMoeTileWorkItem` 타일(`expert_id`, `token_start`, `token_len`, `cta_slot`)로 분할하고 제거되는 정확한 HBM 트래픽을 계산합니다.

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`**: `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine`(및 `MegaMoeConfig::shared_gate_sigmoid`를 통한 선택적 시그모이드 게이팅이 포함된 상시 활성 공유 전문가 `(shared_w_gate_up, shared_w_down)`)을 실행하고 `MegaMoeFwdOutput { out, plan }`을 반환합니다.
- **검증된 융합 일치성**: 참조 검증 워크로드에서 `megamoe_fused_fwd`는 **`hbm_bytes_saved_vs_unfused = 9,984 B`**를 제거하면서 비융합 참조 경로와 **`max_abs_err = 7.451e-9`** 이내로 일치합니다.

### 2.2 블록 스케일 `MXFP8 (W8A8)` 및 `NVFP4 (W4A4)` 양자화

`MegaMoeQuantMode`, `quantize_dequantize_block_scaled`, `MegaMoeQuantizedWeights`는 가중치(`w_gate_up`, `w_down`)와 라우팅된 활성화 모두에 대해 블록 단위 마이크로 스케일링(microscaling)을 구현합니다.

| `MegaMoeQuantMode` | 포맷 및 코드북 | 기본 `block_size` | FP32 대비 실측 압축률 | 실측 `rel_l2` 오차 |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | 전체 IEEE 754 `F32` 가중치 및 활성화 | — | `1.000x` | `0.0` (기준선) |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN` (`MXFP8_E4M3FN_MAX = 448.0`) + 블록별 FP32 스케일 | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, 2개 원소/바이트) + 블록별 FP32 스케일 | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 정확한 해석적 융합 역전파 및 CUDA NVRTC 메가커널

- **`megamoe_fused_bwd`**: 엄격한 **$O(I)$ 스크래치 메모리**(`[M, 2*I]` 또는 `[M, I]` 전역 실체화 0회) 내에서 할당별 `(gate, up, swiglu)` 은닉 상태를 즉석 재계산하고, `f64` 정밀도로 정확한 해석적 기울기 `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }`을 누적합니다. 중앙 유한 차분 검증 결과는 다음과 같습니다.
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**.
- **CUDA NVRTC 영속 메가커널 (`crates/synop-compute/src/kernels/shaders/megamoe.cu`)**:
  - `synop_megamoe_persistent_fwd_f32`: CTA 타일 작업 항목별로 `Gate/Up → SwiGLU → Down → Weighted Combine`을 수행하는 단일 런치 영속 그리드입니다.
  - `synop_megamoe_shared_expert_add_f32`: 선택적 상시 활성 공유 전문가 잔차 분기를 출력 텐서에 직접 융합합니다.

---

## 3. 기둥 2: Layer 1.5 Expert-Parallel 연산-통신 중첩 (`synop_dist::megamoe_ep`)

`synop-dist::megamoe_ep`(`#![forbid(unsafe_code)]`)은 영속 융합 MegaMoE를 `ep_world_size`(`1..=64`)개의 Expert-Parallel 랭크로 확장하며, 각 랭크는 `E_local = num_experts / ep_world_size`개의 샤딩된 전문가(`[E_local, 2*I, H]` 및 `[E_local, H, I]`)를 소유합니다.

- **NVSHMEM 스타일 `EpSymmetricBuffer`**: 비행 중 청크(`max_inflight_chunks`, 기본값 `3`)당 `ep_world_size`개의 대칭 피어 슬롯을 모델링하고, `ready_mask`(`u64` 비트마스크)로 피어 도착을 추적하며, `EpDispatchedToken` 및 `EpCombinedToken` 전송 전반의 `dispatched_bytes`, `combined_bytes`, `wire_bytes_saved_by_quant`를 집계합니다.
- **3단계 파이프라인 중첩 스케줄러 (`MegaMoeEpOverlapScheduler`)**: 토큰을 `chunk_tokens` 크기의 마이크로 청크로 분할하고 `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}`의 동시 실행 웨이브(`EpOverlapOp`)를 스케줄링합니다.
  - 정상 상태(steady state)에서 웨이브 $w$는 **`Dispatch(w)`**, **`Compute(w - 1)`**, **`Combine(w - 2)`**를 동시에 실행합니다.
  - 링 깊이가 $\ge 3$인 $C$개 청크의 경우 총 웨이브 수가 순차 $3C$개에서 중첩 $C + 2$개로 단축됩니다. 6-청크 참조 워크로드에서 **중첩 `8` 웨이브 vs. 순차 `18` 웨이브** → **`wave_speedup_ratio = 2.250x`**, **`compute_comm_overlap_ratio = 0.750`**을 달성합니다.
- **멀티 랭크 일치성 및 전송 압축 (`megamoe_ep_overlapped_all_ranks`)**:
  - `EP=2` 및 `EP=4` 샤딩 실행은 단일 랭크(`EP=1`) `megamoe_fused_fwd`와 **`max_abs_err = 1.863e-9`** 이내로 일치합니다.
  - `MegaMoeQuantMode::Mxfp8W8A8`를 활성화하면 대칭 버퍼 전송 전에 디스패치되는 토큰 벡터를 압축하여 **`wire_bytes_saved_by_quant = 3,680 B`** 절감과 종단 간 **`rel_l2 = 0.0124`**를 기록합니다.

:::tabs group=megamoe-api
@tab [rs-core] Rust (`synop_compute` + `synop_dist` + `synop_math::Tape`)
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. MXFP8 W8A8 블록 스케일 양자화를 적용한 L1 영속 융합 MoE
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. L1.5 3단계 EP 중첩 (6 청크 -> 중첩 8 웨이브 vs 순차 18 웨이브, 2.250x 가속)
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. Tape::megamoe_fused를 통한 L2 역방향 모드 자동 미분
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust (외부 `SynOP-Serve` `MoeDecoderLlm`)
```rust
use synop_compute::MegaMoeQuantMode;

// 기본값은 false: 기존 비융합 및 양자화 폴백 경로를 보존
assert!(!moe_model.is_megamoe_fused());

// F32 영속 융합 MoE 활성화 (비융합 대비 max_err = 1.79e-7)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// MXFP8 W8A8 블록 스케일 융합 MoE로 전환 (F32 대비 cos_sim = 0.999993)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. 기둥 3: 역방향 모드 자동 미분 (`synop_math::Tape::megamoe_fused`)

`synop-math`는 영속 융합 MegaMoE를 `Tape` 위의 일급 미분 가능 연산자로 제공합니다.

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`**: 순전파 기록 시 `synop_compute::megamoe_fused_fwd`를 실행하고, 미분 가능한 입력(`x`, `topk_weights`, `w_gate_up`, `w_down`) 중 하나라도 기울기가 필요하면 **`OpRecord::MegaMoeFused`**를 테이프에 적재합니다.
- **정확한 역방향 모드 VJP**: 역전파 시 `OpRecord::MegaMoeFused`는 `synop_compute::megamoe_fused_bwd`에 직접 위임하여 `[M, 2*I]` / `[M, I]` 활성화 테이프 비대화를 방지하면서 네 개의 미분 가능 리프 모두에 기울기를 전파합니다.
- **검증된 수치 정밀도**:
  - 전체 `Tape` 그래프에 대한 중앙 유한 차분 점검에서 **`dx = 5.42e-6`**, **`d_topk_weights = 7.91e-6`**, **`dw_gate_up = 5.10e-6`**, **`dw_down = 2.43e-6`**(모두 `< 1e-4`)이 확인되었습니다.
  - 전체 역전파 스윕 **`Tape::backward`**는 네 개의 기울기 텐서 모두에서 선택적 **`Tape::grad`**와 비트 단위로 일치합니다.

---

## 5. 기둥 4: 외부 `SynOP-Serve` `MoeDecoderLlm` 통합 (`INV-5`)

`INV-5`(모델 특화 서빙 루프를 코어 `SynOP/crates/` 외부에 유지)를 준수하며, 외부 **`SynOP-Serve`**는 `synop_compute::megamoe_fused_fwd`를 **`MoeDecoderLlm`**에 통합합니다.

- **옵트인 런타임 토글**: `MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)`(`is_megamoe_fused()` 및 `megamoe_quant_mode()`와 쌍을 이룸)은 밀집 F32 SwiGLU 전문가 가중치를 사용하는 레이어에서 단일 패스 영속 융합 MoE를 활성화합니다.
- **기존 경로 무회귀**: 플래그 기본값은 **`false`**이며, 비활성화되어 있거나 레이어가 비-F32/양자화 전문가 스토리지를 사용하는 경우 기존 비융합 밀집 MoE 및 양자화 전문가 폴백 경로를 그대로 유지합니다.
- **검증된 서빙 일치성**:
  - **`MegaMoeQuantMode::F32`**: 종단 간 `MoeDecoderLlm` 로짓이 비융합 MoE 경로와 **`max_err = 1.79e-7`** 이내로 일치합니다.
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`**: 종단 간 `MoeDecoderLlm` 로짓이 FP32 기준선 대비 **`cos_sim = 0.999993`**을 달성합니다.

---

## 6. 검증 매트릭스 및 하드웨어 범위 경계

| 컴포넌트 / 서브시스템 | 실측 지표 / 불변식 | 검증 상태 |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` & `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B`; 비융합 대비 `max_abs_err = 7.451e-9` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 블록 스케일 `MXFP8` & `NVFP4` 양자화** | `MXFP8 (bs=32)`: `3.556x`, `rel_l2 = 0.01027`; `NVFP4 (bs=16)`: `5.333x`, `rel_l2 = 0.03604` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 `megamoe_fused_bwd` 해석적 기울기** | 중앙 유한 차분: `dx = 2.579e-7`, `d_topk_weights = 1.393e-7`, `dw_gate_up = 2.551e-7`, `dw_down = 1.581e-7` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1.5 `MegaMoeEpOverlapScheduler` & `megamoe_ep_overlapped_all_ranks`** | 6 청크 → `8` vs. `18` 웨이브 (`2.250x`, `0.750` 중첩); `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`; `MXFP8` 전송 절감 `3,680 B` (`rel_l2 = 0.0124`) | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L2 `synop-math` `Tape::megamoe_fused` (`OpRecord::MegaMoeFused`)** | 중앙 유한 차분: `dx = 5.42e-6`, `d_topk_weights = 7.91e-6`, `dw_gate_up = 5.10e-6`, `dw_down = 2.43e-6`; `Tape::backward == Tape::grad` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **외부 `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused`** | 기본값 `false` 폴백 보존; `F32` `max_err = 1.79e-7`; `MXFP8 W8A8` `cos_sim = 0.999993` | **검증 완료 (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC `megamoe.cu` & 멀티 GPU NVSHMEM 하드웨어** | `synop_megamoe_persistent_fwd_f32` 및 `synop_megamoe_shared_expert_add_f32` 정적 컴파일 완료 | **실제 GPU NVRTC 및 멀티 GPU NVSHMEM 벤치마크 GPU 가용 대기 중** |

:::note 검증 범위
모든 CPU 실행 경로, 해석적 유한 차분 기울기 점검, 멀티 랭크 `EP=2/4` 일치성 테스트, `Tape::megamoe_fused` 자동 미분 점검 및 외부 `SynOP-Serve` `MoeDecoderLlm` 통합 테스트는 `CUDA_VISIBLE_DEVICES=` 환경에서 검증되었습니다. NVRTC 영속 메가커널(`crates/synop-compute/src/kernels/shaders/megamoe.cu`)의 실제 GPU 실행과 멀티 GPU NVSHMEM 하드웨어 벤치마크는 GPU 가용 시점까지 대기 중입니다.
:::

**연계 문서**:
- [03 — 코어 스택: HAL, Compute, Autograd, NN & Domains](../guides/03-core-stack-compute-nn-domains.md)
- [04 — 모델 및 고처리량 서빙](../guides/04-models-and-serving.md)
- [연속 배칭, 제로 패딩 Varlen 패킹 및 YaRN 장문맥 적응](continuous-batching-varlen-and-yarn-adaptation.md)
- [네이티브 CUTLASS 3.x 엔진(CuTe + PVT/EVT) 및 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
