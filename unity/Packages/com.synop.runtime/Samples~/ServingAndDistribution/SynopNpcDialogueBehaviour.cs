#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// Frame-budgeted streaming NPC dialogue &amp; structured command generation example.
    /// Combines Rust Layer 5 `PrefixRadixCache` (reusing cached system-prompt KV pages),
    /// per-NPC LoRA persona routing (`MultiLoraBatchDispatcher`), optional `GrammarBitmaskFsm`
    /// for constrained JSON/command actions, and `SynopInferenceBudget` inside Unity `Update()`.
    /// </summary>
    public class SynopNpcDialogueBehaviour : MonoBehaviour
    {
        [Header("Frame Budget (prevents 60fps hitches)")]
        [SerializeField] private int _maxTokensPerFrame = 2;
        [SerializeField] private float _maxMillisecondsPerFrame = 2.5f;

        [Header("Optional Offline-Trained Next-Token Head (.safetensors.bytes)")]
        [SerializeField] private TextAsset? _dialogueHeadAsset = null;
        [SerializeField] private uint _maxNewTokens = 24u;
        [SerializeField] private float _temperature = 0.7f;

        public event Action<string>? OnTextDelta;
        public event Action<string, StopReason>? OnTurnCompleted;

        private static readonly string[] DemoVocab = new string[]
        {
            "<eos>",
            "Welcome",
            " traveler",
            "!",
            " Iron",
            " blades",
            " potions",
            " ready",
            ".",
            " [TRADE]",
            " [QUEST]",
            " [FAREWELL]",
        };

        // Shared system-prompt token prefixes (aligned to kvPageSizeTokens = 4).
        private static readonly uint[] BlacksmithSystemPrompt = new uint[] { 1u, 2u, 4u, 5u };
        private static readonly uint[] AlchemistSystemPrompt = new uint[] { 1u, 2u, 6u, 7u };

        private SynopNpcDialogueSession? _session;
        private SynopLinearPolicyModel? _headModel;
        private SynopInferenceBudget _budget;

        private float[] _stateScratch = Array.Empty<float>();
        private float[] _logitsScratch = Array.Empty<float>();
        private bool _isStreaming;
        private string _accumulatedResponse = string.Empty;

        private void Awake()
        {
            _budget = new SynopInferenceBudget(_maxTokensPerFrame, _maxMillisecondsPerFrame);
            _logitsScratch = new float[DemoVocab.Length];

            if (_dialogueHeadAsset != null && _dialogueHeadAsset.bytes != null && _dialogueHeadAsset.bytes.Length > 0)
            {
                SynopResult<SynopLinearPolicyModel> headRes = SynopLinearPolicyModel.FromSafetensorsBytes(_dialogueHeadAsset.bytes);
                if (headRes.IsOk && headRes.Value.ActionDim == DemoVocab.Length)
                {
                    _headModel = headRes.Value;
                    _stateScratch = new float[_headModel.ObsDim];
                }
                else if (headRes.IsOk)
                {
                    headRes.Value.Dispose();
                    Debug.LogWarning("[SynOP] Dialogue head ActionDim mismatch; falling back to local demo logits.");
                }
            }

            SynopResult<SamplingParams> spRes = ServeRuntime.SamplingParamsStochastic(
                seed: 2026UL,
                temperature: _temperature,
                topK: 6u,
                topP: 0.95f,
                maxNewTokens: _maxNewTokens);
            if (spRes.IsErr)
            {
                Debug.LogError("[SynOP] Failed to configure sampling params: " + spRes.Error.Message);
                enabled = false;
                return;
            }

            SynopResult<SynopNpcDialogueSession> sessRes = SynopNpcDialogueSession.Create(
                vocabEntries: DemoVocab,
                eosTokenIds: new uint[] { 0u },
                samplingParams: spRes.Value,
                maxNewTokens: _maxNewTokens,
                kvPageSizeTokens: 4u,
                kvPoolBlocks: 32u);
            if (sessRes.IsErr)
            {
                Debug.LogError("[SynOP] Failed to create NPC dialogue session: " + sessRes.Error.Message);
                enabled = false;
                return;
            }

            _session = sessRes.Value;

            // Register distinct NPC LoRA persona slots and warm their isolated prefix caches.
            _session.RegisterPersona("blacksmith", adapterSlotId: 101UL);
            _session.RegisterPersona("alchemist", adapterSlotId: 202UL);

            _session.SwitchPersona("blacksmith");
            _session.CacheSystemPromptPrefix(BlacksmithSystemPrompt);

            _session.SwitchPersona("alchemist");
            _session.CacheSystemPromptPrefix(AlchemistSystemPrompt);

            _session.SwitchPersona("blacksmith");
        }

        /// <summary>Starts a streaming dialogue turn for the requested NPC persona, reusing its cached system prompt.</summary>
        public void StartNpcReply(string personaName, uint[] playerTokens, bool restrictToGameplayCommands = false)
        {
            if (_session == null || !_session.IsValid)
            {
                return;
            }

            SynopUnitResult switchRes = _session.SwitchPersona(personaName);
            if (switchRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Unknown persona '" + personaName + "': " + switchRes.Error.Message);
                return;
            }

            if (restrictToGameplayCommands)
            {
                // Constrain sampling strictly to structured gameplay command tokens + EOS.
                _session.SetGrammarAllowedTokens(new uint[] { 0u, 9u, 10u, 11u });
            }
            else
            {
                _session.ClearGrammar();
            }

            uint[] sysPrompt = string.Equals(personaName, "alchemist", StringComparison.Ordinal)
                ? AlchemistSystemPrompt
                : BlacksmithSystemPrompt;
            uint[] fullPrompt = new uint[sysPrompt.Length + (playerTokens != null ? playerTokens.Length : 0)];
            Array.Copy(sysPrompt, 0, fullPrompt, 0, sysPrompt.Length);
            if (playerTokens != null && playerTokens.Length > 0)
            {
                Array.Copy(playerTokens, 0, fullPrompt, sysPrompt.Length, playerTokens.Length);
            }

            SynopUnitResult turnRes = _session.BeginTurn(fullPrompt, out PrefixMatchInfo match);
            if (turnRes.IsErr)
            {
                Debug.LogError("[SynOP] BeginTurn failed: " + turnRes.Error.Message);
                return;
            }

            Debug.Log(
                "[SynOP] NPC '" + personaName + "' turn started (prefixCacheHitTokens=" +
                match.MatchedTokens + ", recomputeSaved=" + match.RecomputeSavedTokens + ")");

            _accumulatedResponse = string.Empty;
            _isStreaming = true;
        }

        private void Update()
        {
            if (!_isStreaming || _session == null || !_session.IsValid)
            {
                return;
            }

            _budget.MaxTokensPerFrame = _maxTokensPerFrame;
            _budget.MaxMillisecondsPerFrame = _maxMillisecondsPerFrame;
            _budget.BeginFrame();

            while (_isStreaming && _budget.HasBudget && !_session.IsFinished)
            {
                ComputeStepLogits(_logitsScratch);

                SynopResult<bool> stepRes = _session.TryStepToken(
                    _logitsScratch,
                    ref _budget,
                    out SynopNpcDialogueStepResult emission);
                if (stepRes.IsErr)
                {
                    Debug.LogError("[SynOP] Dialogue step error: " + stepRes.Error.Message);
                    _isStreaming = false;
                    return;
                }
                if (!stepRes.Value)
                {
                    break;
                }

                if (!string.IsNullOrEmpty(emission.TextDelta))
                {
                    _accumulatedResponse += emission.TextDelta;
                    OnTextDelta?.Invoke(emission.TextDelta);
                }

                if (emission.IsFinished)
                {
                    _isStreaming = false;
                    OnTurnCompleted?.Invoke(_accumulatedResponse, emission.StopReason);
                }
            }
        }

        private void ComputeStepLogits(Span<float> logitsOut)
        {
            if (_headModel != null && _headModel.IsValid)
            {
                // Encode lightweight persona + step state into the offline-trained linear head.
                Array.Clear(_stateScratch, 0, _stateScratch.Length);
                if (_stateScratch.Length > 0)
                {
                    _stateScratch[0] = _session != null ? (_session.ActivePersonaAdapterId % 10UL) * 0.25f : 0f;
                }
                if (_stateScratch.Length > 1 && _session != null)
                {
                    _stateScratch[1] = _session.GeneratedCount * 0.1f;
                }
                if (_headModel.InferLogitsInto(_stateScratch, logitsOut).IsOk)
                {
                    return;
                }
            }

            // Deterministic persona-conditioned demo logits when no external `.safetensors` head is attached.
            for (int i = 0; i < logitsOut.Length; i++)
            {
                logitsOut[i] = -2.0f;
            }

            int gen = _session != null ? _session.GeneratedCount : 0;
            bool isAlchemist = _session != null && _session.ActivePersonaAdapterId == 202UL;
            if (gen == 0) logitsOut[1] = 4.0f;            // "Welcome"
            else if (gen == 1) logitsOut[2] = 4.0f;       // " traveler"
            else if (gen == 2) logitsOut[isAlchemist ? 6 : 5] = 4.0f; // " potions" vs " blades"
            else if (gen == 3) logitsOut[7] = 4.0f;       // " ready"
            else if (gen == 4) logitsOut[9] = 3.5f;       // " [TRADE]"
            else logitsOut[0] = 5.0f;                     // "<eos>"
        }

        private void OnDestroy()
        {
            _headModel?.Dispose();
            _headModel = null;
            _session?.Dispose();
            _session = null;
        }
    }
}
#endif
