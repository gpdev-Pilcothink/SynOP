# Kalibrierte System-1-Entscheidungen & RLCD (`synop-serve::exec::decision` & `synop-framework::rl::calibrated_decision`)

:::tldr
- **Gelöstes Problem** | Freiformulierte autoregressive Chain-of-Thought verursacht bei Klassifikation, Routing, Safety-Gating und Rubrikbewertung einen Multi-Token-Verbalisierungsaufwand und liefert zugleich unkalibrierte verbale Konfidenz.
- **Einheitliches Design** | Schicht 5 (`synop-serve::exec::decision`) wertet präfixfreie `CandidateSuffixTrie`-Pfade, typisierte `DecisionPrimitive`-Varianten, exakte statistische Kalibrierung (`ECE`, `MCE`, `Brier`, `NLL`, gedämpfter Newton-Raphson-`TemperatureScaler`) und `EscalationPolicy`-Gating aus; Schicht 6 (`synop-framework::rl::calibrated_decision`) trainiert Policies direkt mit streng eigentlichen Bewertungsregeln (`ProperScoringRule`), glatten Listwise-Margins (`TreeListwiseMarginLoss`), eingefrorener Referenz-`KL(p_θ || p_ref)`-Verankerung und exakter Trie-Kanten-Backpropagation (`tree_path_calibrated_step`).
- **Umfang & Parität** | 100% modellagnostisch (`INV-5`: null Trainingsimporte in Schicht 5, null Modellfamilien-Annahmen in beiden Schichten) mit C99-FFI (`synop_c_serve.h`, `synop_c_rl.h`) und 7-Sprachen-Bindings (**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**).
:::

---

## 1. Kalibrierte System-1-Entscheidungen vs. autoregressiver Verbalisierungsaufwand

Wenn eine Serving-Laufzeit ein begrenztes Urteil benötigt — binäres Bestanden/Nicht-Bestanden, $K$-Wege-Tool-/Routenauswahl oder eine ordinale Rubrikbewertung —, verursacht das Generieren einer freiformulierten natürlichsprachlichen Erklärung drei Kosten:

1. **Sequenzielle Decode-Latenz**: Autoregressive Generierung führt $O(L_{\text{out}})$ serielle, speicherbandbreitenbegrenzte Forward-Schritte aus, bevor das finale Antwort-Token ausgegeben wird.
2. **Parsing-Fragilität**: Nachgelagerte Controller müssen strukturierte Urteile aus unbeschränkten Textzeichenketten extrahieren.
3. **Unkalibrierte Konfidenz**: Selbstberichtete Konfidenzangaben als Text (zum Beispiel `"90% sure"`) sind nur schwach an die tatsächlichen Sequenz-Likelihoods gekoppelt und verletzen routinemäßig Fehlerschranken für selektive Vorhersage.

SynOP trennt schnelle **kalibrierte System-1-Entscheidungen** von kostspieliger **System-2-Deliberation**:

```mermaid
flowchart LR
    CTX["Kontext-Logits / Präfix-KV"]:::copper
    TRIE["CandidateSuffixTrie<br/>Präfixfreier Arena-Trie"]:::teal
    PRIM["DecisionPrimitive<br/>Binary · Choice · OrdinalScore"]:::teal
    TEMP["TemperatureScaler<br/>u = ln(T) Newton-Raphson"]:::copper
    GATE["EscalationPolicy<br/>Konfidenz · Margin · Entropie"]:::slate
    S1["FastAccept (System-1)<br/>Urteil mit 0 Zusatzschritten"]:::teal
    S2["EscalateSystem2<br/>Volle Deliberation / CoT"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"alle Schranken erfüllt"| S1
    GATE -->|"eine Schranke verletzt"| S2
```

:::compare
@col a Autoregressive Verbalisierung (System-2 immer)
- Dekodiert $L_{\text{out}}$ Token sequenziell für jede Anfrage unabhängig von der Problemschwierigkeit.
- Erzeugt unnormalisierten Freitext, der Regex- oder JSON-Nachverarbeitung erfordert.
- Kann die Kalibrierung von Kandidatenwahrscheinlichkeiten nicht direkt ohne externe Reward-Modelle optimieren.

@col b Nicht-autoregressives System-1 + selektive Eskalation
- **Single-Token-Kandidaten**: Bewertet alle $K$ Kandidaten in **$O(1)$ mit null zusätzlichen Decode-Schritten** direkt aus dem Logit-Vektor am Kontextende.
- **Multi-Token-Kandidaten**: Teilt jede gemeinsame Präfixkante genau einmal in einem präfixfreien Arena-Trie.
- Leitet sichere Entscheidungen über `FastAccept` weiter und reserviert System-2-Rechenleistung strikt für `EscalateSystem2`-Fälle.
:::

---

## 2. Präfixfreier `CandidateSuffixTrie` in Schicht 5

`CandidateSuffixTrie` (`crates/synop-serve/src/exec/decision.rs`) kompiliert $K$ Kandidaten-Tokensequenzen $\{c_1, \dots, c_K\}$ in einen kompakten Arena-allokierten Trie (`Vec<TrieNode>`, Wurzel an Index `0`) und garantiert, dass jeder Kandidat an einem wechselseitig exklusiven Blatt endet:

- **Strikte Konstruktion (`from_candidates`)**: Lehnt leere Kandidatenlisten, leere Tokensequenzen, doppelte Sequenzen und strikte Präfix-Überlappungen ab.
- **EOS-Disambiguierung (`from_candidates_with_eos`)**: Erkennt jeden Kandidaten, der ein striktes Präfix eines anderen Kandidaten ist, in $O(\sum_k |c_k|)$ und hängt `eos_token_id` an, sodass jeder Kandidat ein disjunktes Blatt belegt.
- **Single-Token-Fast-Path ohne Zusatzschritt (`is_single_token_all` / `score_single_token_logits`)**: Bei `max_depth() == 1` werden exakte Log-Likelihoods über das gesamte Vokabular in `f64` berechnet:
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  gefolgt von temperaturskalierter Kandidatennormalisierung $p_k = \operatorname{softmax}_k(\ell_k / T)$.
- **Multi-Token-Faktorisierung mit geteiltem Präfix (`score_trie_log_probs`)**: Fragt `node_log_probs(parent_idx, token_id)` **höchstens einmal pro Trie-Kante** ab (`unique_prefix_paths` / `internal_prefix_nodes` zählen minimale interne Nicht-Wurzel-Präfixe in BFS-Reihenfolge auf) und akkumuliert exakte Wurzel-zu-Blatt-Summen:
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  Jeder ausgegebene `CandidateScoreVector` liefert `probabilities`, `log_probabilities`, `raw_log_likelihoods`, `best_index`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), Shannon-`entropy` ($H(p) = -\sum_k p_k \ln p_k$) sowie `normalized_entropy` ($H(p) / \ln K \in [0, 1]$).

---

## 3. Typisierte `DecisionPrimitive`-Varianten & `DecisionRuntime`

Schicht 5 bindet Kandidaten-Tries an stark typisierte Entscheidungsschemata (`DecisionPrimitive`), die strukturierte `DecisionOutput`-Varianten liefern:

| Primitiv-Variante | Schema-Eingaben | Strukturierte Ausgabe (`DecisionOutput`) | Zentrale Kennzahlen |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict` (`p_positive >= p_negative`), `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels` ($K \ge 2$), `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>` ($K \ge 2$, endlich), `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std` sowie `confidence`, `margin`, `entropy` |

Für `OrdinalScore` werden Erwartungswert, Varianz und Streuungs-Standardabweichung direkt aus der kalibrierten Stufenverteilung berechnet:

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime` kombiniert `TemperatureScaler`, `EscalationPolicy` und lock-freie atomare `DecisionGateTelemetry` (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) hinter drei Einstiegspunkten: `evaluate_single_token`, `evaluate_trie` und `evaluate_log_scores`.

---

## 4. Statistische Kalibrierung & gedämpfter Newton-Raphson-`TemperatureScaler`

### Exakte Mehrklassen-Kalibrierungsmetriken (`compute_calibration_metrics`)

Gegeben seien Held-out-Wahrscheinlichkeitsvektoren $\{p_i\}_{i=1}^N$ und Ground-Truth-Labels $\{y_i\}_{i=1}^N$, partitioniert in $M$ gleich breite Konfidenz-Bins $B_b = [b/M, (b+1)/M)$ (letztes Bin bei $1.0$ abgeschlossen):

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### Gedämpftes Newton-Raphson-Temperature-Scaling auf $u = \ln T$

`TemperatureScaler::fit_from_logits` optimiert eine positive Temperatur $T = e^u$ (äquivalent die inverse Temperatur $\beta = e^{-u}$, begrenzt auf $u \in [-10, 10]$), um die exakte Batch-NLL zu minimieren:

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

Mit analytischen Ableitungen nach $u$ (wobei $p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$ und Zufallsvariable $Z_i \sim p_i$):

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

In jeder Iteration nutzt der Optimierer eine positiv-definite Krümmungsabsicherung ($\kappa = H(u)$, falls $H(u) > 10^{-8}$, sonst $\max(F(u), 10^{-6})$), begrenzt den Newton-Schritt $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$ und führt eine Armijo-Backtracking-Liniensuche ($c_1 = 10^{-4}$) durch, bis $|g(u)| \le 10^{-10}$ oder $|\Delta u| < 10^{-13}$ gilt.

---

## 5. Konfidenzbeschränkte `EscalationPolicy`

`EscalationPolicy::evaluate` prüft vier orthogonale Unsicherheitskriterien gegen ein kalibriertes `DecisionOutput`:

| Schwellenwert-Feld | Standard | Verletzungsvariante (`EscalationReason`) | C99-Flag-Bit (`synop_c_serve.h`) |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence` ($\max_k p_k < \tau_{\text{conf}}$) | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE` (`1 << 0`) |
| `min_margin` | `0.15` | `NarrowMargin` ($p_{(1)} - p_{(2)} < \tau_{\text{margin}}$) | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN` (`1 << 1`) |
| `max_normalized_entropy` | `0.65` | `HighEntropy` ($H(p)/\ln K > \tau_{H}$) | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY` (`1 << 2`) |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion` ($\sigma_L > \tau_{\sigma}$, nur ordinal) | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION` (`1 << 3`) |

Werden null Kriterien verletzt, gibt das Gate `EscalationDecision::FastAccept` aus; andernfalls gibt es `EscalationDecision::EscalateSystem2` mit allen verletzten Gründen für nachgelagertes Routing und Telemetrie aus.

---

## 6. Schicht 6 RLCD: Streng eigentliche Bewertungsregeln, Referenz-KL & Trie-Backprop

Schicht 6 (`crates/synop-framework/src/rl/calibrated_decision.rs`) trainiert kalibrierte Entscheidungs-Policies direkt über temperaturskalierte Kandidatenwahrscheinlichkeiten $p = \operatorname{softmax}(s / \tau)$ sowohl für harte Ziele (`DecisionTarget::Hard(y)`) als auch für Simplex-Soft-Ziele (`DecisionTarget::Soft(q)` mit $q \in \Delta^{K-1}$).

### Streng eigentliche Bewertungsregeln (`ProperScoringRule`)

| Variante | Formel | Exakte Gradienteneigenschaft |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *(Standard)* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | Beschränkt auf $[0, 2]$; exakter Softmax-Jacobi-Pullback $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | Skalennormalisierter Kosinus-Score mit exaktem Softmax-Jacobi-Pullback |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | Verbindet strenge Kalibrierung mit glatter Listwise-Trennung |

### Glatter Listwise-Margin (`TreeListwiseMarginLoss`) & eingefrorener Referenz-KL-Anker

Für Zielklasse $y$ unter $K \ge 2$ Kandidaten sei $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ mit $u_k = s_k / \tau$:

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

Für Soft-Ziele $q$ wertet der Loss $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$ aus.

Werden optionale eingefrorene Referenz-Scores $r$ zusammen mit `kl_coef` ($\beta_{\text{KL}} \ge 0$) übergeben, teilen Policy- und Referenz-Scores dieselbe Temperatur $\tau$, sodass $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$ identisch gilt, sobald $s = r + c\mathbf{1}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### Exakte Trie-Kanten-Backpropagation (`tree_path_calibrated_step`)

Für Multi-Token-Kandidaten mit gemeinsamen Trie-Kanten $e$ und Kanten-Log-Wahrscheinlichkeiten $z_e$:

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

Da jede Loss-Komponente invariant gegenüber konstanten Verschiebungen $s \mapsto s + c\mathbf{1}$ ist, gilt $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$, sodass jede von allen $K$ Kandidaten geteilte Wurzel-Präfixkante automatisch exakt den Gradienten `0.0` erhält.

### Streng eigentlicher beschränkter RL-Reward (`rlcd_reward_from_outcome`)

Für On-Policy-RLVR-/RLCD-Rollout-Trainer (`GrpoTrainer`, `AgenticGrpoTrainer`) bildet `rlcd_reward_from_outcome(probs, target_class, rule)` Wahrscheinlichkeiten auf beschränkte streng eigentliche Rewards in $[0, 1]$ ab, deren Erwartungswert unter der wahren Verteilung $q^*$ eindeutig bei $p = q^*$ maximiert wird:

- `LogScore`: $1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore`: $1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore`: $p_y / \|p\|_2$
- `CalibratedHybrid`: konvex gewichtsnormierter Durchschnitt der streng eigentlichen Terme (ohne Margin-Term, damit strenge Eigentlichkeit erhalten bleibt).

---

## 7. End-to-End-Ablauf & polyglotte 7-Sprachen-Aufrufmatrix

```mermaid
sequenceDiagram
    autonumber
    participant Model as Policy- / Serving-Logits
    participant L5 as Schicht 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Schicht 6 RLCD-Zielfunktion

    Model->>L5: Kontext-Logits oder Trie-Kanten-Log-Wahrscheinlichkeiten
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept oder EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| Sprache | Schicht 5 Entscheidungs-Scoring & Kalibrierung | Schicht 5 Eskalations-Gate | Schicht 6 RLCD-Loss & Reward |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | P/Invoke über `synop_c_serve.h` (`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`) | P/Invoke über `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`) | P/Invoke über `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Java 23 / KMP** | Panama FFM `MethodHandle` über `synop_c_serve.h` (`StructLayout` verifiziert) | Panama FFM über `synop_serve_evaluate_escalation_gate` | Panama FFM über `synop_c_rl.h` (`SynopRlCalibratedLossResult`) |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details C99-ABI-Fixed-Layout-PODs & Regelkonstanten
| Symbol / Konstante | Exakte Größe / Wert | Header | Felder / Semantik |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | `uint32_t`-Regel-Tag, übergeben an `synop_rl_calibrated_decision_loss` und `synop_rl_rlcd_reward` |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | Bitmasken-Flags, befüllt in `SynopServeEscalationResult.reason_bits` |
:::

---

**Verwandte Leitfäden**: [04 — Modelle & Hochdurchsatz-Serving](../guides/04-models-and-serving.md) · [05 — Universelles RL & Post-Training](../guides/05-universal-rl-and-post-training.md) · [08 — Polyglotte Interop & Engines](../guides/08-polyglot-interop-and-engines.md)
