# Multimodale Architektur, Looped Diffusion, Intern-S2-Mobius, Streaming-ASR, Video-/Weltmodelle & Physical AI

:::tldr
- **Einheitliche 6-Domänen-Architektur** | SynOP vereint **Bild-Diffusion & Flow Matching**, **Looped Diffusion**, **Shanghai AI Lab Intern-Serie & `Intern-S2-Mobius`**, **Streaming-ASR & Vollduplex-Sprache**, **Videogenerierung & Weltmodelle** sowie **Physical AI / Robotik-VLA & WAM** auf einem einzigen strikten, modellagnostischen Schichten-Substrat (`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> externes `SynOP-Serve`).
- **Strikte Taxonomie & Isolation** | Reine Inferenz-Laufzeiten in Schicht 5 wahren `INV-5` (null Trainingsschleifen, null Optimierer, null Modellfamilien-Verzweigungen); Schicht 6 trennt strikt `distill::` (11 Nicht-RL-Distillations-/Direkt-Reward-Trainer), `rl::` (15 Online-/Offline-RL-Trainer), `alignment::` (4 Offline-Präferenz-Trainer) und `supervised::` (1 SFT-Trainer) für insgesamt **31 Live-Trainer**.
- **7-Sprachen-Polyglot-Parität** | **15 neue C99-FFI-Symbole** (`1,857` insgesamt) und **8 Fixed-Layout-PODs** (`193` insgesamt) stellen Compute-, Looped-Diffusion-, RTC-Inpainting-, Distillations- und Robotik-RL-Primitiven ohne externe Abhängigkeiten über **Rust, Python (Zero-NumPy), TypeScript (Node-API v9), C99/C++20, C#/.NET 8, Java 23 (Panama FFM) und Go 1.22+ (cgo)** bereit.
:::

---

## 1. Strikte 6-Schichten-Zuständigkeitskarte über alle 6 Domänen

Anstatt modalitätsspezifische Pipelines zu duplizieren, zerlegt SynOP alle sechs Frontier-Domänen in orthogonale, modellagnostische Primitiven, die exakt ihrer jeweiligen azyklischen Architekturschicht zugeordnet sind. Konkrete Modell-Checkpoints und Serving-Kataloge (z. B. `intern_s2_mobius`, `internvl3_5`, `internvideo3`, `internvla_n1`, `looped_dit`, `loop_mdm`, `parakeet_tdt`, `moonshine_v2`, `wan2_2_moe`, `pi0_5_fast_rtc`, `helix`) verbleiben unter `INV-5` strikt außerhalb der Kern-Crates im eigenständigen **`SynOP-Serve`**.

```mermaid
flowchart TD
    subgraph L0["Schicht 0: synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard &amp; L2AccessPolicyWindow<br/>Persistentes CUDA-L2-Pinning für Shared-FFN / Looped Core"]:::copper
    end

    subgraph L1["Schicht 1: synop-compute (CPU + CUDA NVRTC, ZERO_EXT)"]
        C1["radial_spatiotemporal_attn &amp;<br/>svg2_semantic_block_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn<br/>Kanalgeglättete INT8-Attention"]:::teal
        C3["tdt_transducer_forward_loss &amp;<br/>tdt_greedy_decode (Token + Dauer)"]:::teal
        C4["fast_dct_action_encode &amp;<br/>fast_dct_action_decode (FAST DCT-II)"]:::teal
    end

    subgraph L3["Schicht 3: synop-nn / synop-vision / synop-audio"]
        N1["Diffusion &amp; Looped Core (synop-nn)<br/>FlowMapConditioner · LoopedDiTBlock · DualLoopStateCarry<br/>TaylorSeerForecaster · LatentCycleShiftSchedule"]:::teal
        N2["Intern-S2-Mobius &amp; Router (synop-nn / synop-vision)<br/>SharedMemoryFfnPool · MobiusBackwardResidual · MobiusDecoupledBlock<br/>VisualResolutionRouter (ViR) · HierarchicalVideoCompressor (HiCo)"]:::teal
        N3["Streaming-Sprache &amp; Physical AI (synop-audio / synop-nn / synop-vision)<br/>TdtTransducerHead · ErgodicSlidingWindowEncoder · DelayedStreamsCodecAdapter<br/>RtcChunkStitcher · Vjepa3dPredictorBlock"]:::teal
    end

    subgraph L5["Schicht 5: synop-serve (Reine Inferenz, INV-5: 0 Framework)"]
        S1["Diffusions- &amp; Vision-Laufzeiten<br/>DiffusionStepCacheRuntime (TeaCache + TaylorSeer)<br/>DecoupledVisionPrefillPipeline (DvD)"]:::copper
        S2["Video- &amp; Audio-Streaming-Laufzeiten<br/>RollingVideoKvCache · FramePackContextCompressor<br/>UnifiedAsrStreamController · AsrStreamSession"]:::copper
        S3["Physical-AI-Steuerungslaufzeit<br/>AsyncDualSystemCoordinator (S2 VLM + S1 200Hz RTC)<br/>ActionSafetySpec &amp; CoW-Grenzen"]:::copper
    end

    subgraph L6["Schicht 6: synop-framework (31 Live-Trainer, strikte Taxonomie)"]
        F1["distill:: (11 Nicht-RL)<br/>MeanFlowTrainer · ShortcutScfmTrainer · CausVidWorldDistillTrainer<br/>OfflineStreamingConsistencyTrainer · DepthDistillation · SelfForcing"]:::slate
        F2["rl:: (15 reines RL)<br/>FlowGrpoTrainer (+ GrpoGuardConfig) · AudioLmGrpo (+ -WER)<br/>CascadeRlOrchestrator · ReinFlowTrainer · FlowQlearningTrainer (FQL)"]:::slate
        F3["alignment:: (4) &amp; supervised:: (1)<br/>DpoTrainer · DiffusionDpo · AudioLmDpo · RewardTrainer · SftTrainer"]:::slate
    end

    subgraph EXT["Extern: SynOP-Serve (Modellkatalog, INV-5-isoliert)"]
        E1["Bild / Looped / VideoGen<br/>FLUX · Looped-DiT · LoopMDM · Wan2.2 · FramePack"]:::warn
        E2["Intern- &amp; Sprach-/VLA-Katalog<br/>Intern-S2-Mobius · InternVL3.5 · Parakeet-TDT · Moonshine v2<br/>pi0.5-FAST-RTC · GR00T N1 · Helix · InternVLA-N1 · V-JEPA 2-AC"]:::warn
    end

    H0 --> C1
    H0 --> N2
    C1 --> N1
    C2 --> N1
    C3 --> N3
    C4 --> N3
    N1 --> S1
    N2 --> S1
    N3 --> S2
    N3 --> S3
    N1 --> F1
    N2 --> F2
    N3 --> F2
    F3 --> F2
    S1 --> E1
    S2 --> E2
    S3 --> E2
    F1 -.->|"WeightHotSwap (unidirektional)"| E1
    F2 -.->|"WeightHotSwap (unidirektional)"| E2
```

---

## 2. Technische Architektur nach Domäne

### 2.1 Domäne 1 — Bild-Diffusion & Flow Matching

SynOP trennt Flow-Map-Conditioning, Inferenz-Feature-Forecasting, quantisierte Attention, Wenig-Schritt-Flow-Distillation (`distill::`) und varianzreguliertes Online-RL (`rl::`) über die Schichten 1, 3, 5 und 6 hinweg:

- **Kanalgeglättete quantisierte Attention (L1 `synop-compute::sage_smooth_quant_attn`)**: Subtrahiert kanalweise Key-Mittelwerte $\bar{K}_c$ vor der blockweisen INT8-Quantisierung (`block_size`, Standard `16`) und skaliert die $Q K^\top$-Skalarprodukte sauber zurück, sodass die Softmax-Verschiebungsinvarianz selbst bei Kanalausreißern von $\pm 500$ erhalten bleibt — bei identischen CPU- und CUDA-NVRTC-Pfaden.
- **Einheitliches Flow-Map-Conditioning & Forecasting (L3 `synop-nn`)**:
  - `TransportFormulation` vereint `RectifiedFlow`, `MeanFlow { r_t_ratio }`, `ShortcutFlow { step_size_d }`, `DiffusionForcing { per_frame_t }` und `FlowSdeExploration { sigma_scale }`.
  - `FlowMapConditioner` kodiert den primären Zeitschritt $t$ gepaart mit dem sekundären Intervallendpunkt $r$ (MeanFlow) oder der Schrittweite $d$ (Shortcut/SCFM) über sinusoidale Fourier-Embeddings und validierte Conditioning-Kanäle.
  - `TaylorSeerForecaster` implementiert `FeatureCacheForecaster` und extrapoliert verborgene Aktivierungen von Denoising-Schritten zwischen vollständigen DiT-Auswertungen mithilfe von Finite-Differenzen-Taylor-Polynomen $k$-ter Ordnung.
- **Step-Skip-Caching-Laufzeit (L5 `synop-serve::DiffusionStepCacheRuntime`)**: Kombiniert `DiffusionCachePolicy` (TeaCache-Gating auf relativer L1-Embedding-Drift + TaylorSeer-Finite-Differenzen-Forecasting) mit lock-freier `DiffusionCacheTelemetry` unter `INV-5`.
- **1-Schritt- & Wenig-Schritt-Geschwindigkeitsdistillation (L6 `synop-framework::distill`)**:
  - **`MeanFlowTrainer` (`mean_flow_step`, `MeanFlowConfig`)**: Lernt die mittlere Geschwindigkeit $u_\theta(z_t, r, t)$ über $[r, t]$ mithilfe der MeanFlow-JVP-Identität:
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    mit optionaler `jvp_clip_norm`-Stabilisierung und exaktem analytischem Gradienten `d_u_pred`.
  - **`ShortcutScfmTrainer` (`shortcut_scfm_step`, `ShortcutScfmConfig`)**: Erzwingt Zwei-Schritt-Selbstkonsistenz $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$ für die doppelte Schrittweite $2d$ (`sc_weight = 1.0`), optional verankert durch Basis-Flow-Matching (`fm_weight = 0.25`) und kumulative Trajektorienkonsistenz (`cumulative_weight = 0.1`).
- **Varianzreguliertes Flow-RL (L6 `synop-framework::rl::GrpoGuardConfig`)**: Erweitert `FlowGrpoTrainer` über `grpo_guard_regulated_ratio` und normalisiert die gruppenübergreifende Log-Ratio-Varianz pro Zeitschritt vor dem asymmetrischen Clipping (`eps_low = 0.2`, `eps_high = 0.28`) auf `target_std` (`0.2`), wodurch Reward-Hacking infolge hoher Ratio-Streuung bei stark verrauschten Zeitschritten verhindert wird.

### 2.2 Domäne 2 — Looped Diffusion (`Looped-DiT` · `LoopMDM` · `dLoop` · Latent Cycle Shift)

Looped Diffusion iteriert einen geteilten Kern entlang zweier orthogonaler Achsen: externe Denoising-Zeitschritte $t$ und interne Tiefenschleifen $k$. SynOP integriert diese direkt mit dem L2-Pinning in Schicht 0 und den Laufzeiten `CrossLoop` / `CDB` / `LoopFold` in Schicht 5:

- **`LoopedDiTBlock` (`synop-nn`)**: Führt einen gewichtsgeteilten DiT-Kern pro Denoising-Schritt $K$-mal mit `zero_init_adaln`, schleifenindiziertem AdaLN-Conditioning (`adaln_rmsnorm`), selbstmodulierender Attention gegen Feature-Kollaps zwischen Schleifen sowie Deep-Supervision-Hooks für Zwischenschleifen (`forward_looped`, `forward_looped_with_overlay`) aus.
- **`DualLoopStateCarry` (`synop-nn`)**: Implementiert zweiachsige rekurrente Zustandspersistenz für maskierte und kontinuierliche Looped Diffusion (`LoopMDM`, `dLoop`, *Don't Restart the Loop*) — und bewahrt sowohl die **horizontale Fortführung** über externe Denoising-Schritte $t \to t - 1$ als auch die **vertikale Fortführung** über interne Tiefeniterationen $k \to k + 1$, ohne den latenten Zustand an Schleifengrenzen zurückzusetzen.
- **`LatentCycleShiftSchedule` & `latent_cycle_shift_frames` (`synop-nn`)**: Wendet deterministische zeitliche zirkuläre Verschiebungen (`shift_offset = step_idx * stride % num_frames`) und exakte inverse Rückverschiebungen auf 4D-`[B, F, S, D]`-Video-Latent-Tokentensoren über Denoising-Schritte hinweg an und erzeugt nahtlos schleifende Videos ohne zusätzliche Trainingsparameter.
- **Kausale Intra-Block-Looped-Spekulation**: Kombiniert `DFlashBlockDiffusionDrafter` mit `DLoopSpeculativeDrafter<D>` für konfidenzgesteuertes mehrstufiges paralleles Drafting (siehe [Looped-Modelle & DLoop-Beschleunigung](looped-models-and-dloop-acceleration.md)).

### 2.3 Domäne 3 — Shanghai AI Lab Intern-Serie & `Intern-S2-Mobius`

SynOP implementiert die modellagnostischen Bausteine des Intern-Ökosystems — darunter entkoppeltes Wissen/Schlussfolgern aus `Intern-S2-Mobius` (`Mobius-v0`), dynamisches Vision-Routing, Deployment und Cascade RL aus `InternVL3.5` sowie hierarchische Videokompression aus `InternVideo` — über die Schichten 0, 3, 5 und 6 hinweg:

- **Entkoppeltes Wissen & Schlussfolgern (`Intern-S2-Mobius` / `Mobius-v0`, L3 `synop-nn` + L0/L5 L2-Pinning)**:
  - **`SharedMemoryFfnPool`**: Zentraler, global geteilter FFN-Speicherpool, der über rekurrente Schlussfolgerungsschritte hinweg abgefragt wird, statt statische FFNs pro Schicht zu duplizieren. Arbeitet direkt mit `StreamL2PinGuard` (Schicht 0) und `LoopedL2ResidencyPlanner` (Schicht 5) zusammen, um aktive Gewichtsblöcke des geteilten FFN im GPU-L2-Cache zu pinnen.
  - **`MobiusBackwardResidual`**: Indirekte Rückwärts-Residualverbindung, die es tieferen Schlussfolgerungsdurchläufen erlaubt, auf Repräsentationen flacher Schichten zuzugreifen, während flache Schichten Zugriff auf global geteilten Kontext erhalten.
  - **`MobiusDecoupledBlock` & `MobiusAttentionReasoner`**: Koordiniert mehrere leichtgewichtige Self-Attention-Reasoner, die verborgene Zustände über wiederholte Abfragen in den `SharedMemoryFfnPool` weitertragen und ein strukturiertes `MobiusReasoningOutput` zurückgeben.
- **Dynamisches visuelles Token-Routing & Videokompression (L3 `synop-vision`)**:
  - **`VisualResolutionRouter` (ViR, `InternVL3.5`)**: Bewertet die visuelle Komplexität pro Patch, um einfache Patches in komprimierte Token-Budgets und komplexe Patches in hochauflösende Streams zu leiten (`VisualRoutingOutput`).
  - **`HierarchicalVideoCompressor` (HiCo, `InternVideo 2.5 / 3`)**: Komprimiert lange Video-Feature-Sequenzen hierarchisch entlang zeitlicher Keyframes (`new_with_keyframe_stride`) und meldet `HiCoCompressionStats`.
- **Entkoppeltes Vision-Language-Deployment (L5 `synop-serve::DecoupledVisionPrefillPipeline`, DvD)**: Entkoppelt die asynchrone Vision-Kodierung (`VisionEncodeTicket`) von LLM-Text-Prefill-/Decode-Warteschlangen mit lock-freier `DvDTelemetry` und erweitert SynOPs disaggregiertes Serving-Modell sauber auf multimodale Eingaben.
- **Cascade RL (`InternVL3.5`, L6 `synop-framework::rl::CascadeRlOrchestrator`)**: Orchestriert serialisiertes **Stufe-1-Offline-Präferenz-Alignment (`alignment::` MPO/DPO)** in **Stufe-2-Online-RL (`rl::` GRPO)** unter einem einheitlichen `CascadeKlHandoff`-KL-Budget (`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`) und schlägt so eine saubere Brücke zwischen `alignment::` und `rl::`, ohne Modulgrenzen zu verwischen.

### 2.4 Domäne 4 — Spracherkennung (ASR) & Vollduplex-Streaming-Audio

SynOP vereint dauerbewusste Transducer, Streaming-Encoder mit begrenztem Speicher, verzögerte Vollduplex-Codec-Streams, Offline-Streaming-Konsistenzdistillation und WER-basiertes Sprach-RL:

- **Token-and-Duration-Transducer (L1 `synop-compute` + L3 `synop-audio`)**:
  - `tdt_transducer_forward_loss`: Exakter Log-Semiring-Forward-Backward-Gitterverlust, der Token-Logits `[B, T, U+1, V]` und Duration-Skip-Logits `[B, T, U+1, D]` gemeinsam über beliebige ganzzahlige Frame-Skip-Mengen (z. B. `durations = [0, 1, 2, 4]`) bewertet und redundante Akustik-Frames nativ auf CPU und CUDA NVRTC überspringt.
  - `tdt_greedy_decode`: Deterministischer, Frame-überspringender Greedy-Decoder, der `(tokens, timestamps, frames_skipped)` mit begrenzter Null-Dauer-Emissionssicherheit (`max_symbols_per_step`) zurückgibt.
  - `TdtTransducerHead` (`synop-audio`): Zustandsbehafteter gemeinsamer Encoder-Prädiktor-Duration-Kopf mit Unterstützung für Streaming-Äußerungen (`greedy_decode_with_pred_state`).
- **Streaming mit begrenztem Speicher & Vollduplex-Codecs (L3 `synop-audio` + L5 `synop-serve`)**:
  - `ErgodicSlidingWindowEncoder` (`Moonshine v2`-Muster): Ersetzt die $O(T^2)$-Encoder-Attention über gesamte Äußerungen durch Sliding-Window-1D-RoPE-Self-Attention und begrenzten `ErgodicEncoderState` für Streaming-Chunks mit konstantem Speicherbedarf (`forward_streaming_chunk`).
  - `DelayedStreamsCodecAdapter` (`Moshi`- / `Kyutai STT`-Muster): Richtet Multi-Codebook-Akustik-Frames mit Text-Tokens aus, die um konfigurierbare `text_delay_frames` und `acoustic_delay` verschoben sind (`AlignedDuplexStreams`, `pack_joint_frame_tokens`).
  - `UnifiedAsrStreamController` & `AsrStreamSession` (`synop-serve`): Schaltet einen einzigen Checkpoint sauber zwischen Offline- und Streaming-Chunks (`AsrExecutionMode`) um und verwaltet `AsrVadState`, `TdtEmittedToken`-Streaming-Ausgaben sowie CoW-Barge-in-Rollback.
- **Streaming-Distillation & Sprach-RL (L6 `synop-framework`)**:
  - `distill::OfflineStreamingConsistencyTrainer` (`AsrConsistencyConfig`, Standard `streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`): Destilliert Offline-Akustik-Text-Verteilungen mit vollem Kontext in kausale Streaming-Chunks niedriger Latenz (`asr_consistency_frame_step`, `asr_consistency_sequence_step`).
  - `rl::negative_wer_reward`: Exakte Levenshtein-Wort-Editierdistanz mittels dynamischer Programmierung mit Rückgabewert $-\text{WER} \in (-\infty, 0.0]$ für `AudioLmGrpoTrainer`.

### 2.5 Domäne 5 — Videogenerierung & interaktive Weltmodelle

Langfristige Videogenerierung und interaktive Weltsimulation erfordern subquadratische raumzeitliche Attention, rollierende Kontextkompression mit konstantem Budget und kausale Distillation ohne Exposure-Bias:

- **Subquadratische raumzeitliche Attention (L1 `synop-compute`)**:
  - `radial_spatiotemporal_attn` (`Radial Attention`-Muster): Wendet eine statische hierarchische raumzeitliche $O(n \log n)$-Energieabfall-Bandmaske über `(frames, spatial_tokens, base_band_width)` mit optionaler `causal_temporal`-Durchsetzung (strikt null Leckage aus zukünftigen Frames) an und gibt `(output, active_density)` zurück.
  - `svg2_semantic_block_sparse_attn` (`Sparse VideoGen 2`-Muster): Führt deterministisches $k$-Means-Clustering (`num_clusters`, `kmeans_iters`) aus, um Key-/Value-Cluster zu permutieren und strikt über die Top-$K$ semantisch relevantesten Cluster (`top_k_clusters`) zu attendieren; gibt `(output, active_density)` zurück und geht für `top_k_clusters == num_clusters` identisch in dichte SDPA über.
- **Rollierender Video-KV-Cache mit konstantem Budget & Frame-Packing (L5 `synop-serve`)**:
  - `FramePackContextCompressor` (`FramePackConfig`): Komprimiert historische Video-Frames entlang einer geometrischen Wichtigkeitspyramide (`tokens_at_level`), sodass die Gesamtzahl der Kontext-Tokens unabhängig von der Videodauer $O(1)$ bleibt (`pack_middle_frames`).
  - `RollingVideoKvCache`: Verfolgt Rauschpegel pro Frame (`Diffusion Forcing` über `update_frame_noise`), verwaltet `VideoFrameSlot`-Fenster, unterstützt atomares `rewind_to_frame(frame_idx)` für interaktive Rollbacks und stellt `RollingVideoContextStats` bereit.
- **Kausale Weltmodell-Distillation (L6 `synop-framework::distill::CausVidWorldDistillTrainer`)**: Kombiniert Score-Matching (`score_matching_weight = 1.0`), DMD-Verteilungsabgleich (`dmd_weight = 0.5`, `normalize_dmd = true`) und `ActionGuidanceScores` (`action_guidance_weight = 0.25`) mit zeitlichem `frame_weight_decay`, um bidirektionale Video-DiTs in kausale, aktionskonditionierte Weltmodelle zu destillieren (`causvid_world_distill_step`).

### 2.6 Domäne 6 — Physical AI, Robotik-VLA & World Action Models (WAM)

Echtzeit-Robotersteuerung verbindet langsame multimodale semantische Planung (System-2-VLM bei 7–9 Hz) mit hochfrequenter kontinuierlicher Motorausführung (System-1-Flow-/Diffusions-Policy bei 50–200 Hz) und erzwingt dabei deterministische Aktions-Sicherheitsgrenzen:

- **Hochfrequenter kontinuierlicher Aktions-Codec (L1 `synop-compute::fast_dct_action_encode` / `decode`)**: Implementiert den orthonormalen $\pi_0$-FAST-DCT-II-Aktions-Tokenizer — transformiert kontinuierliche `[..., horizon, action_dim]`-Motor-Chunks in skalierte quantisierte `I32`-Spektral-Tokens (`fast_dct_action_encode(actions, scale)`) und rekonstruiert glatte kontinuierliche Motortrajektorien via inverser DCT-III (`fast_dct_action_decode(tokens, scale)`).
- **Real-Time Chunking (RTC) Präfix-Inpainting (L3 `synop-nn::RtcChunkStitcher` & `rtc_blend_prefix_inpaint`)**: Friert das festgelegte Aktionspräfix der Länge `committed_prefix_len` während der Inferenzverzögerung `delay_steps` ein und überblendet den neu vorgeschlagenen Chunk über den verbleibenden Horizont hinweg glatt mit einer exponentiellen Soft-Mask (`soft_mask_decay`), wodurch Ruck-Unstetigkeiten an Chunk-Grenzen eliminiert werden.
- **3D-RoPE-Latent-Weltprädiktor (L3 `synop-vision::Vjepa3dPredictorBlock`)**: Sagt zukünftige raumzeitliche 3D-Latent-Repräsentationen bedingt auf kontinuierliche Aktionen voraus (`forward_predict`, `rollout_latent_plan`) und bewertet Bildziel-MPC-Trajektorien (`mpc_goal_l1_energy`).
- **Asynchrone Dual-System-Steuerungslaufzeit (L5 `synop-serve::AsyncDualSystemCoordinator`)**: Koordiniert langsame System-2-Latent-Plan-Veröffentlichungen (`System2LatentPlan`, Prüfung auf Veraltungsfristen) mit hochfrequentem System-1-RTC-Präfix-Inpainting (`RtcChunkConfig`) und `GATE-07`-`F32`-CoW-Sicherheitsgrenzen (`ActionSafetySpec`: Gelenkgrenzen + Slew-Rate-Begrenzung aufeinanderfolgender Schritte + NaN-Not-Aus) und vereint so `GR00T N1`, `Helix`, `SmolVLA`, `InternVLA-N1 (DualVLN)` und `pi0.5 + RTC` auf einer einzigen `INV-5`-Laufzeit.
- **Online- & Offline-Flow-Policy-RL (L6 `synop-framework::rl`)**:
  - **`ReinFlowTrainer` (`reinflow_step_loss`, `ReinFlowConfig`)**: Injiziert lernbares, begrenztes Gauß-Explorationsrauschen ($\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$) entlang von Flow-Denoising-Trajektorien und berechnet geclippten PPO-/GRPO-Surrogatverlust, Entropiebonus, K3-KL-Regularisierung sowie exakte analytische `(d_mu, d_log_sigma)`-Gradienten.
  - **`FlowQlearningTrainer` (FQL, `fql_step`, `FlowQlearningConfig`)**: Eliminiert instabile Backpropagation-through-Time (BPTT) über mehrstufige Flow-ODEs hinweg durch ein 3-Term-Update:
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    und liefert exakte `d_v_pred`, `d_q_pred` und `d_a_1step` ganz ohne ODE-Entrollung.

---

## 3. Asynchrones Dual-System-Ausführungsprotokoll: S2-VLM <-> S1-200-Hz-RTC

Das folgende Diagramm zeigt, wie `AsyncDualSystemCoordinator` (Schicht 5), `RtcChunkStitcher` (Schicht 3), `fast_dct_action_decode` (Schicht 1) und `ActionSafetySpec` nicht-blockierende 7–9-Hz-VLM-Latent-Planung mit deterministischen 200-Hz-Motortakten koordinieren:

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Sensor &amp; Zustand
    participant S2 as System-2-VLM (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as System-1-Policy (200 Hz)
    participant RTC as RtcChunkStitcher + Grenzen
    participant Motor as Roboter-Aktoren

    Cam->>S2: RGB-D-Frame + Aufgaben-Prompt
    S2-->>Coord: System2LatentPlan veröffentlichen (Epoche e, Stale-Budget)
    Note over Coord,S1: S1 läuft asynchron mit 200 Hz, ohne auf S2 zu warten
    Cam->>S1: Propriozeptiver Zustand bei Takt t
    Coord->>S1: Aktuellsten nicht-veralteten System2LatentPlan lesen (CoW-Snapshot)
    S1-->>RTC: Vorgeschlagener Aktions-Chunk (oder fast_dct_action_decode)
    RTC->>RTC: Festgelegtes Präfix einfrieren (Verzögerung d) + Soft-Mask-Inpainting-Blending
    RTC->>RTC: ActionSafetySpec-Begrenzung (Gelenkgrenzen + max. Slew-Delta + Finitheits-Guard)
    RTC-->>Motor: Sicherer 5-ms-Motorbefehl + DualSystemTelemetry
    Note over Coord,Motor: Falls S2-Plan max_stale_ms überschreitet oder NaN auftritt, begrenztes Hold/Not-Aus auslösen
```

---

## 4. Vollständige 15-Symbol-Polyglot-API-Referenz & 8 Fixed-Layout-C99-PODs

Jede neue domänenübergreifende Primitive wird über `crates/synop-ffi` (`libsynop_ffi`, **1,857** C99-Symbole, **193** größenfixierte PODs) ohne externe Laufzeitabhängigkeiten für alle 7 Host-Sprachen exportiert.

### 4.1 15 exportierte Polyglot-Symbole (alle 7 Host-Sprachen)

| # | Domäne / Schicht | Rust & Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C99-ABI (`synop_c_*.h`) & C++20 | C# / .NET 8 (`SynOP.*`) | Java 23 Panama FFM (`rs.synop.*`) | Go 1.22+ cgo (`synop.*`) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Video / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | Video / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | Diffusion / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | Robotik / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | Robotik / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | Robotik / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | Looped Video / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | Distill / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | Distill / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | Diffusions-RL / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | Audio-RL / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | Robotik-RL / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | Robotik-RL / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8 neue Fixed-Layout-C99-ABI-PODs (`synop_c_rl.h`)

| POD-Struct | Fixierte Größe | Zentrale Felder |
| :--- | :---: | :--- |
| `SynopMeanFlowResult` | `64 B` | `r`, `t`, `interval_span`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss`, `one_step_nfe_residual` |
| `SynopShortcutScfmResult` | `48 B` | `t`, `step_size_d`, `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss` |
| `SynopGrpoGuardConfig` | `40 B` | `target_std`, `variance_eps`, `eps_low`, `eps_high`, `center_log_ratios`, `always_normalize`, `_pad0[6]` |
| `SynopGrpoGuardResult` | `32 B` | `raw_mean`, `raw_std`, `normalization_scale`, `clip_fraction` |
| `SynopReinFlowConfig` | `56 B` | `clip_low`, `clip_high`, `entropy_coef`, `kl_beta`, `min_log_sigma`, `max_log_sigma`, `kl_kind`, `use_dr_grpo`, `_pad0[3]` |
| `SynopReinFlowResult` | `64 B` | `total_log_prob`, `importance_ratio`, `policy_loss`, `entropy`, `kl_loss`, `approx_kl`, `total_loss`, `clipped`, `_pad0[7]` |
| `SynopFqlConfig` | `40 B` | `gamma`, `alpha_distill`, `bc_weight`, `critic_weight`, `actor_weight` |
| `SynopFqlResult` | `64 B` | `bc_loss`, `td_target`, `td_error`, `critic_loss`, `distill_mse`, `actor_loss`, `total_loss`, `d_q_pred` |

---

## 5. Mehrsprachige Nutzung in allen 7 Host-Sprachen

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss, ComputeContext, DenseTensor,
};
use synop_framework::{
    fql_step, grpo_guard_regulated_ratio, mean_flow_step, negative_wer_reward,
    reinflow_step_loss, shortcut_scfm_step, FlowQlearningConfig, FqlStepInput,
    GrpoGuardConfig, MeanFlowConfig, ReinFlowConfig, ReinFlowTrajectoryInput,
    ShortcutScfmConfig,
};
use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

let ctx = ComputeContext::cpu(4)?;
// Video sparse attention + Sage smooth-quant attention
let (rad_out, rad_density) = radial_spatiotemporal_attn(&ctx, &q, &k, &v, 4, 8, 4, true)?;
let (svg_out, svg_density) = svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 4, 2, 4, false)?;
let _sage_out = sage_smooth_quant_attn(&ctx, &q, &k, &v, 8, false)?;

// ASR TDT loss + greedy decode + -WER reward
let _tdt_loss = tdt_transducer_forward_loss(&ctx, &tok_logits, &dur_logits, &[&[1, 2]], &[4], &[0, 1, 2], 0)?;
let (_toks, _ts, _skipped) = tdt_greedy_decode(&ctx, &frame_tok, &frame_dur, &[0, 1, 2], 0, 4)?;
let _wer_r = negative_wer_reward(&["pick", "red", "cube"], &["pick", "blue", "cube"]);

// FAST DCT action codec + RTC prefix inpainting + Latent Cycle Shift
let (toks_i32, _coeffs) = fast_dct_action_encode(&ctx, &actions, 10.0)?;
let _recon = fast_dct_action_decode(&ctx, &toks_i32, 10.0)?;
let _blended = RtcChunkStitcher::new(4, 2, 1, 1, 2.0)?.blend_prefix_inpaint(&prev_chunk, &prop_chunk)?;
let _shifted = LatentCycleShiftSchedule::new(4, 1)?.shift_frames(&ctx, &vid_latent, 1)?;

// L6 Distill (MeanFlow, Shortcut/SCFM) & RL (GRPO-Guard, ReinFlow, FQL)
let _mf = mean_flow_step(&[0.5, -0.2], &[0.6, -0.1], &[0.1, 0.05], 0.2, 0.8, &MeanFlowConfig::default())?;
let _sc = shortcut_scfm_step(&[0.4, 0.2], &[0.5, 0.1], &[0.3, 0.3], 0.25, 0.25, None, None, &ShortcutScfmConfig::default())?;
let _gg = grpo_guard_regulated_ratio(&[-0.6, -0.1, 0.2, 0.7], &GrpoGuardConfig::default())?;
let _rf = reinflow_step_loss(&ReinFlowTrajectoryInput { mu: &[&[0.1, -0.2]], log_sigma: &[&[-1.0, -1.0]], next_actions: &[&[0.12, -0.18]], old_log_prob: -0.5, advantage: 1.0, ref_log_prob: Some(-0.55) }, &ReinFlowConfig::default())?;
let _fq = fql_step(&FqlStepInput { v_pred: &[0.4, -0.3], a0_noise: &[0.1, 0.2], a1_data: &[0.5, -0.1], q_pred: 1.1, reward: 0.8, done: false, next_target_q: 0.9, a_1step: &[0.45, -0.12], a_flow_sg: &[0.48, -0.1], q_1step: 1.25, d_q_da: &[0.2, -0.1] }, &FlowQlearningConfig::default())?;
let _ = (rad_out, rad_density, svg_out, svg_density);
```

@tab [py] Python (Zero-NumPy)
```python
import synop
from synop import compute, distill, nn, rl

# Video sparse & Sage smooth-quant attention (0 NumPy)
rad_out, rad_density = compute.radial_spatiotemporal_attn(q, k, v, frames=4, spatial_tokens=8, base_band_width=4, causal_temporal=True)
svg_out, svg_density = compute.svg2_semantic_block_sparse_attn(q, k, v, num_clusters=4, top_k_clusters=2, kmeans_iters=4, causal=False)
sage_out = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=False)

# Streaming ASR TDT loss + greedy decode + -WER reward
tdt_loss = compute.tdt_transducer_forward_loss(tok_logits, dur_logits, targets=[[1, 2]], input_lengths=[4], durations=[0, 1, 2], blank_id=0)
tokens, timestamps, skipped = compute.tdt_greedy_decode(frame_tok, frame_dur, durations=[0, 1, 2], blank_id=0, max_symbols_per_step=4)
wer_r = rl.negative_wer_reward("pick red cube", "pick blue cube")

# FAST DCT action codec, RTC prefix inpainting & Looped Video Latent Cycle Shift
tok_i32, coeffs_f32 = compute.fast_dct_action_encode(actions, scale=10.0)
recon_actions = compute.fast_dct_action_decode(tok_i32, scale=10.0)
blended = nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon=4, action_dim=2, committed_prefix_len=1, delay_steps=1, soft_mask_decay=2.0)
shifted = nn.latent_cycle_shift_frames(video_latent, shift_offset=1, inverse=False)

# L6 Distillation (distill::) & Online/Offline RL (rl::)
mf = distill.mean_flow_step([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], r=0.2, t=0.8)
sc = distill.shortcut_scfm_step([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], t=0.25, step_size_d=0.25)
gg = rl.grpo_guard_regulated_ratio([-0.6, -0.1, 0.2, 0.7])
rf = rl.reinflow_step_loss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], old_log_prob=-0.5, advantage=1.0, ref_log_prob=-0.55)
fq = rl.fql_step([0.4, -0.3], [0.1, 0.2], [0.5, -0.1], 1.1, 0.8, False, 0.9, [0.45, -0.12], [0.48, -0.1], 1.25, [0.2, -0.1])
```

Vollständiges ausführbares Zero-NumPy-Skript: [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py).

@tab [ts] TypeScript (Node-API v9)
```ts
import { Tensor, compute, framework, nn, rl } from "@synop-rs/synop";

// Video sparse attention + Sage smooth-quant attention + FAST DCT codec
const rad = compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true);
const svg = compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false);
using sageOut = compute.sageSmoothQuantAttn(q, k, v, 8, false);
const tdtLoss = compute.tdtTransducerForwardLoss(tokLogits, durLogits, [[1, 2]], [4], [0, 1, 2], 0);
const tdtDec = compute.tdtGreedyDecode(frameTok, frameDur, [0, 1, 2], 0, 4);
const dct = compute.fastDctActionEncode(actions, 10.0);
using recon = compute.fastDctActionDecode(dct.tokens, 10.0);

// Looped video cycle shift + RTC prefix inpainting
using shifted = nn.latentCycleShiftFrames(videoLatent, 1, false);
const blended = nn.rtcBlendPrefixInpaint(prevChunk, proposedChunk, 4, 2, 1, 1, 2.0);

// L6 Distill & RL
const mf = framework.meanFlowStep([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], 0.2, 0.8);
const sc = framework.shortcutScfmStep([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], 0.25, 0.25);
const gg = rl.grpoGuardRegulatedRatio([-0.6, -0.1, 0.2, 0.7]);
const werR = rl.negativeWerReward(["pick", "red", "cube"], ["pick", "blue", "cube"]);
const rf = rl.reinflowStepLoss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], -0.5, 1.0, { refLogProb: -0.55 });
const fq = rl.fqlStep({ vPred: [0.4, -0.3], a0Noise: [0.1, 0.2], a1Data: [0.5, -0.1], qPred: 1.1, reward: 0.8, done: false, nextTargetQ: 0.9, a1Step: [0.45, -0.12], aFlowSg: [0.48, -0.1], q1Step: 1.25, dQDa: [0.2, -0.1] });
rad.out[Symbol.dispose](); svg.out[Symbol.dispose](); dct.tokens[Symbol.dispose](); dct.coeffs[Symbol.dispose]();
```

@tab [cpp] C99 / C++20
```cpp
#include "synop/synop.hpp"

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (-fno-exceptions -fno-rtti)
auto rad = synop::compute::radial_spatiotemporal_attn(q, k, v, 4, 8, 4, true);
auto svg = synop::compute::svg2_semantic_block_sparse_attn(q, k, v, 4, 2, 4, false);
auto sage = synop::compute::sage_smooth_quant_attn(q, k, v, 8, false);
auto tdt_l = synop::compute::tdt_transducer_forward_loss(tok_l, dur_l, targets_flat, tgt_lens, in_lens, durs, 0);
auto tdt_d = synop::compute::tdt_greedy_decode(frame_tok, frame_dur, durs, 0, 4);
auto enc = synop::compute::fast_dct_action_encode(actions, 10.0f);
auto dec = synop::compute::fast_dct_action_decode(enc.value().tokens_i32, 10.0f);

// L3 NN: RTC prefix inpainting + Latent Cycle Shift
auto blended = synop::nn::rtc_blend_prefix_inpaint(prev_chunk, prop_chunk, 4, 2, 1, 1, 2.0f);
auto shifted = synop::nn::latent_cycle_shift_frames(video_latent, 1, false);

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
auto mf = synop::rl::mean_flow_step(u_pred, v_t, jvp, 0.2, 0.8);
auto sc = synop::rl::shortcut_scfm_step(s_2d, s_1, s_2, 0.25, 0.25);
auto gg = synop::rl::grpo_guard_regulated_ratio(group_log_ratios);
auto wer = synop::rl::negative_wer_reward(ref_words, hyp_words);
auto rf = synop::rl::reinflow_step_loss(mu_flat, log_sig_flat, next_act_flat, 1, 2, -0.5, 1.0, -0.55);
auto fq = synop::rl::fql_step(v_pred, a0, a1, a_1step, a_flow_sg, d_q_da, 1.1, 0.8, false, 0.9, 1.25);
```

@tab [cs] C# / .NET 8
```csharp
using SynOP.Compute;
using SynOP.Nn;
using SynOP.Rl;

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (0 NuGet runtime deps)
using var rad = SynopCompute.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, causalTemporal: true).Unwrap();
using var svg = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, causal: false).Unwrap();
using var sage = SynopCompute.SageSmoothQuantAttn(q, k, v, 8, causal: false).Unwrap();
float tdtLoss = SynopCompute.TdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).Unwrap();
var tdtDec = SynopCompute.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4).Unwrap();
using var dct = SynopCompute.FastDctActionEncode(actions, scale: 10.0f).Unwrap();
using var recon = SynopCompute.FastDctActionDecode(dct.TokensI32, scale: 10.0f).Unwrap();

// L3 NN: RTC prefix inpainting + Looped Video Latent Cycle Shift
float[] blended = NnUtils.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).Unwrap();
using var shifted = NnUtils.LatentCycleShiftFrames(videoLatent, shiftOffset: 1, inverse: false).Unwrap();

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
var mf = RlOps.MeanFlowStep(uPred, vT, jvp, r: 0.2, t: 0.8).Unwrap();
var sc = RlOps.ShortcutScfmStep(s2d, s1, s2, t: 0.25, stepSizeD: 0.25).Unwrap();
var gg = RlOps.GrpoGuardRegulatedRatio(groupLogRatios).Unwrap();
double wer = RlOps.NegativeWerReward(new[] { "pick", "red", "cube" }, new[] { "pick", "blue", "cube" }).Unwrap();
var rf = RlOps.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, refLogProb: -0.55).Unwrap();
var fq = RlOps.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25).Unwrap();
```

@tab [java] Java 23 (Panama FFM)
```java
import java.util.List;
import rs.synop.compute.Compute;
import rs.synop.nn.Nn;
import rs.synop.rl.Rl;

// L1 Compute + L3 NN (0 runtime JARs, AutoCloseable RAII)
try (var rad = Compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true).unwrap();
     var svg = Compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false).unwrap();
     var sage = Compute.sageSmoothQuantAttn(q, k, v, 8, false).unwrap();
     var dct = Compute.fastDctActionEncode(actions, 10.0f, true).unwrap();
     var recon = Compute.fastDctActionDecode(dct.tokens(), 10.0f).unwrap();
     var shifted = Nn.latentCycleShiftFrames(videoLatent, 1, false).unwrap()) {
    float tdtLoss = Compute.tdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).unwrap();
    var tdtDec = Compute.tdtGreedyDecode(frameTok, frameDur, durations, 0, 4).unwrap();
    float[] blended = Nn.rtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).unwrap();

    // L6 Distill & RL
    var mf = Rl.meanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, null, true).unwrap();
    var sc = Rl.shortcutScfmStep(s2d, s1, s2, 0.25, 0.25, null, null, null, 1.0, 0.25, 0.1, true).unwrap();
    var gg = Rl.grpoGuardRegulatedRatio(groupLogRatios, null, true).unwrap();
    double wer = Rl.negativeWerReward(List.of("pick", "red", "cube"), List.of("pick", "blue", "cube")).unwrap();
    var rf = Rl.reinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, -0.55, null, true).unwrap();
    var fq = Rl.fqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, null, true).unwrap();
}
```

@tab [go] Go 1.22+ (cgo)
```go
import "github.com/synop-rs/SynOP/go/synop"

// L1 Compute + L3 NN (0 external Go modules, io.Closer RAII + LockOSThread TLS)
radOut, radDensity, err := synop.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, true)
defer radOut.Close()
svgOut, svgDensity, err := synop.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false)
defer svgOut.Close()
sageOut, err := synop.SageSmoothQuantAttn(q, k, v, 8, false)
defer sageOut.Close()
tdtLoss, err := synop.TdtTransducerForwardLoss(tokLogits, durLogits, targets, inLens, durations, 0)
tdtDec, err := synop.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4)
tokI32, coeffsF32, err := synop.FastDctActionEncode(actions, 10.0, true)
defer tokI32.Close(); defer coeffsF32.Close()
recon, err := synop.FastDctActionDecode(tokI32, 10.0)
defer recon.Close()
blended, err := synop.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0)
shifted, err := synop.LatentCycleShiftFrames(videoLatent, 1, false)
defer shifted.Close()

// L6 Distill & RL
mf, err := synop.MeanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, nil)
sc, err := synop.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1)
gg, err := synop.GrpoGuardRegulatedRatio(groupLogRatios, nil)
wer, err := synop.NegativeWerReward([]string{"pick", "red", "cube"}, []string{"pick", "blue", "cube"})
refLp := -0.55
rf, err := synop.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, &refLp, nil)
fq, err := synop.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, nil)
```
:::

---

**Verwandte Leitfäden**: [04 — Modelle & Hochdurchsatz-Serving](../guides/04-models-and-serving.md) · [05 — Universelles RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglotte Interop & Game-/Mobile-Engines](../guides/08-polyglot-interop-and-engines.md) · [Looped-Modelle & DLoop-Beschleunigung](looped-models-and-dloop-acceleration.md) · [Kalibrierte System-1-Entscheidungen & RLCD](calibrated-decisions-and-rlcd.md)
