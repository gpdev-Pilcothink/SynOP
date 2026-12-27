#if UNITY_5_3_OR_NEWER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using Unity.Collections;
using SynOP.Core;
using SynOP.Safety;
using SynOP.Serve;

namespace SynOP.Unity
{
    /// <summary>
    /// Zero-GC frame-budget tracker for real-time Unity `Update()` / `FixedUpdate()` inference loops.
    /// Caps per-frame token count and wall-clock milliseconds so AI generation never causes frame hitches.
    /// </summary>
    public struct SynopInferenceBudget
    {
        private static readonly double TicksToMs = 1000.0 / Stopwatch.Frequency;

        private long _frameStartTimestamp;

        public int MaxTokensPerFrame { get; set; }
        public double MaxMillisecondsPerFrame { get; set; }
        public int TokensUsedThisFrame { get; private set; }

        public SynopInferenceBudget(int maxTokensPerFrame = 4, double maxMillisecondsPerFrame = 4.0)
        {
            MaxTokensPerFrame = maxTokensPerFrame;
            MaxMillisecondsPerFrame = maxMillisecondsPerFrame;
            TokensUsedThisFrame = 0;
            _frameStartTimestamp = Stopwatch.GetTimestamp();
        }

        /// <summary>Resets per-frame token and wall-clock counters at the beginning of a Unity frame.</summary>
        public void BeginFrame()
        {
            TokensUsedThisFrame = 0;
            _frameStartTimestamp = Stopwatch.GetTimestamp();
        }

        public double ElapsedMillisecondsThisFrame
        {
            get
            {
                if (_frameStartTimestamp == 0L)
                {
                    return 0.0;
                }
                long delta = Stopwatch.GetTimestamp() - _frameStartTimestamp;
                return delta > 0L ? delta * TicksToMs : 0.0;
            }
        }

        public int RemainingTokens => MaxTokensPerFrame <= 0
            ? int.MaxValue
            : Math.Max(0, MaxTokensPerFrame - TokensUsedThisFrame);

        public double RemainingMilliseconds => MaxMillisecondsPerFrame <= 0.0
            ? double.PositiveInfinity
            : Math.Max(0.0, MaxMillisecondsPerFrame - ElapsedMillisecondsThisFrame);

        public bool HasBudget
        {
            get
            {
                if (MaxTokensPerFrame > 0 && TokensUsedThisFrame >= MaxTokensPerFrame)
                {
                    return false;
                }
                if (MaxMillisecondsPerFrame > 0.0 && ElapsedMillisecondsThisFrame >= MaxMillisecondsPerFrame)
                {
                    return false;
                }
                return true;
            }
        }

        public void RecordToken(int count = 1)
        {
            if (count > 0)
            {
                TokensUsedThisFrame += count;
            }
        }

        public bool TryConsumeToken()
        {
            if (!HasBudget)
            {
                return false;
            }
            TokensUsedThisFrame++;
            return true;
        }
    }

    /// <summary>Single streaming token emission from `SynopNpcDialogueSession`.</summary>
    public readonly struct SynopNpcDialogueStepResult
    {
        public readonly uint TokenId;
        public readonly string TextDelta;
        public readonly StopReason StopReason;
        public readonly double Logprob;
        public readonly double CumulativeLogprob;
        public readonly uint GeneratedCount;
        public readonly ulong ActivePersonaAdapterId;

        public bool IsFinished => StopReason != StopReason.NotStopped;

        public SynopNpcDialogueStepResult(
            uint tokenId,
            string textDelta,
            StopReason stopReason,
            double logprob,
            double cumulativeLogprob,
            uint generatedCount,
            ulong activePersonaAdapterId)
        {
            TokenId = tokenId;
            TextDelta = textDelta ?? string.Empty;
            StopReason = stopReason;
            Logprob = logprob;
            CumulativeLogprob = cumulativeLogprob;
            GeneratedCount = generatedCount;
            ActivePersonaAdapterId = activePersonaAdapterId;
        }
    }

    /// <summary>
    /// Frame-budgeted streaming NPC dialogue &amp; structured command generation session backed by
    /// live Rust Layer 5 primitives: `PrefixRadixCache`, `StatelessTokenSampler`, `StopCriteriaEvaluator`,
    /// `ByteVocabDetokenizer`, optional `GrammarBitmaskFsm`, and `MultiLoraBatchDispatcher`.
    /// </summary>
    public sealed class SynopNpcDialogueSession : IDisposable
    {
        private KvBlockQuantDesc? _kvQuantDesc;
        private PagedKvPool? _kvPool;
        private PrefixRadixCache? _prefixCache;
        private StatelessTokenSampler? _sampler;
        private StopCriteriaEvaluator? _stopEvaluator;
        private ByteVocabDetokenizer? _detokenizer;
        private GrammarBitmaskFsm? _grammarFsm;
        private ServingRuntimeBundle? _runtimeBundle;
        private MultiLoraBatchDispatcher? _loraDispatcher;

        private readonly uint _vocabSize;
        private readonly uint[] _eosTokenIds;
        private SamplingParams _samplingParams;

        private readonly Dictionary<string, ulong> _personaAdapters;
        private string _activePersonaName = "default";
        private ulong _activeAdapterId;

        private uint[] _historyBuf;
        private int _historyLen;
        private uint[] _generatedBuf;
        private int _generatedLen;

        private ulong _seqId = 1UL;
        private ulong _stepIndex;
        private double _cumLogprob;
        private StopReason _lastStopReason = StopReason.NotStopped;
        private bool _disposed;

        private SynopNpcDialogueSession(
            uint vocabSize,
            uint[] eosTokenIds,
            SamplingParams samplingParams,
            KvBlockQuantDesc kvQuantDesc,
            PagedKvPool kvPool,
            PrefixRadixCache prefixCache,
            StatelessTokenSampler sampler,
            StopCriteriaEvaluator stopEvaluator,
            ByteVocabDetokenizer detokenizer,
            GrammarBitmaskFsm? grammarFsm,
            ServingRuntimeBundle runtimeBundle,
            MultiLoraBatchDispatcher loraDispatcher)
        {
            _vocabSize = vocabSize;
            _eosTokenIds = eosTokenIds;
            _samplingParams = samplingParams;
            _kvQuantDesc = kvQuantDesc;
            _kvPool = kvPool;
            _prefixCache = prefixCache;
            _sampler = sampler;
            _stopEvaluator = stopEvaluator;
            _detokenizer = detokenizer;
            _grammarFsm = grammarFsm;
            _runtimeBundle = runtimeBundle;
            _loraDispatcher = loraDispatcher;

            _personaAdapters = new Dictionary<string, ulong>(StringComparer.Ordinal)
            {
                ["default"] = 0UL,
            };
            _historyBuf = new uint[128];
            _generatedBuf = new uint[64];
        }

        public bool IsValid => !_disposed && _sampler != null && _sampler.IsValid && _prefixCache != null && _prefixCache.IsValid;
        public uint VocabSize => _vocabSize;
        public string ActivePersonaName => _activePersonaName;
        public ulong ActivePersonaAdapterId => _activeAdapterId;
        public bool IsFinished => _lastStopReason != StopReason.NotStopped;
        public StopReason LastStopReason => _lastStopReason;
        public int GeneratedCount => _generatedLen;
        public ReadOnlySpan<uint> GeneratedTokens => new ReadOnlySpan<uint>(_generatedBuf, 0, _generatedLen);
        public ReadOnlySpan<uint> HistoryTokens => new ReadOnlySpan<uint>(_historyBuf, 0, _historyLen);
        public bool HasGrammarConstraint => _grammarFsm != null && _grammarFsm.IsValid;

        public static SynopResult<SynopNpcDialogueSession> Create(
            ReadOnlySpan<string> vocabEntries,
            ReadOnlySpan<uint> eosTokenIds,
            in SamplingParams samplingParams,
            ReadOnlySpan<uint> specialTokenIds = default,
            ReadOnlySpan<uint> allowedGrammarTokens = default,
            uint maxNewTokens = 64u,
            uint minNewTokens = 0u,
            uint kvPageSizeTokens = 4u,
            uint kvPoolBlocks = 64u,
            uint maxActiveLoraAdapters = 16u,
            ulong seed = 42UL,
            string? runtimeConfigJson = null)
        {
            if (vocabEntries.Length == 0)
            {
                return SynopResult<SynopNpcDialogueSession>.Err(
                    SynopStatus.ErrInvalidArg,
                    "vocabEntries must contain at least one token");
            }

            uint vocabSize = checked((uint)vocabEntries.Length);
            uint[] eosCopy = eosTokenIds.Length > 0 ? eosTokenIds.ToArray() : Array.Empty<uint>();

            KvBlockQuantDesc? kvDesc = null;
            PagedKvPool? kvPool = null;
            PrefixRadixCache? prefixCache = null;
            StatelessTokenSampler? sampler = null;
            StopCriteriaEvaluator? stopEval = null;
            ByteVocabDetokenizer? detok = null;
            GrammarBitmaskFsm? grammar = null;
            ServingRuntimeBundle? bundle = null;
            MultiLoraBatchDispatcher? lora = null;

            try
            {
                SynopResult<KvBlockQuantDesc> descRes = KvBlockQuantDesc.DenseF32(
                    pageSizeTokens: kvPageSizeTokens,
                    numKvHeads: 2u,
                    headDim: 8u,
                    numLayers: 1u);
                if (descRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(descRes.Error);
                kvDesc = descRes.Value;

                SynopResult<PagedKvPool> poolRes = PagedKvPool.Create(kvDesc, kvPoolBlocks);
                if (poolRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(poolRes.Error);
                kvPool = poolRes.Value;

                SynopResult<PrefixRadixCache> cacheRes = PrefixRadixCache.Create(kvPool, kvDesc, kvPoolBlocks);
                if (cacheRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(cacheRes.Error);
                prefixCache = cacheRes.Value;

                SynopResult<StatelessTokenSampler> sampRes = StatelessTokenSampler.Create(seed);
                if (sampRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(sampRes.Error);
                sampler = sampRes.Value;

                SynopResult<StopCriteriaEvaluator> stopRes = StopCriteriaEvaluator.Create(
                    eosCopy,
                    maxNewTokens,
                    minNewTokens);
                if (stopRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(stopRes.Error);
                stopEval = stopRes.Value;

                SynopResult<ByteVocabDetokenizer> detokRes = ByteVocabDetokenizer.Create(vocabEntries, specialTokenIds);
                if (detokRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(detokRes.Error);
                detok = detokRes.Value;

                if (allowedGrammarTokens.Length > 0)
                {
                    SynopResult<GrammarBitmaskFsm> gramRes = GrammarBitmaskFsm.FromAllowedTokens(
                        vocabSize,
                        allowedGrammarTokens);
                    if (gramRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(gramRes.Error);
                    grammar = gramRes.Value;
                }

                string json = string.IsNullOrEmpty(runtimeConfigJson)
                    ? SynopTrainedArtifactStore.DefaultCoordinatorHfJson
                    : runtimeConfigJson!;
                SynopResult<ServingRuntimeBundle> rbRes = ServingRuntimeBundle.FromHfJson(
                    json,
                    seed,
                    Math.Max(1u, maxActiveLoraAdapters));
                if (rbRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(rbRes.Error);
                bundle = rbRes.Value;

                SynopResult<MultiLoraBatchDispatcher> loraRes = MultiLoraBatchDispatcher.Create(
                    bundle,
                    Math.Max(1u, maxActiveLoraAdapters));
                if (loraRes.IsErr) return SynopResult<SynopNpcDialogueSession>.Err(loraRes.Error);
                lora = loraRes.Value;

                SynopNpcDialogueSession session = new SynopNpcDialogueSession(
                    vocabSize,
                    eosCopy,
                    samplingParams,
                    kvDesc,
                    kvPool,
                    prefixCache,
                    sampler,
                    stopEval,
                    detok,
                    grammar,
                    bundle,
                    lora);

                kvDesc = null;
                kvPool = null;
                prefixCache = null;
                sampler = null;
                stopEval = null;
                detok = null;
                grammar = null;
                bundle = null;
                lora = null;

                return SynopResult<SynopNpcDialogueSession>.Ok(session);
            }
            finally
            {
                grammar?.Dispose();
                detok?.Dispose();
                stopEval?.Dispose();
                sampler?.Dispose();
                prefixCache?.Dispose();
                kvPool?.Dispose();
                kvDesc?.Dispose();
                lora?.Dispose();
                bundle?.Dispose();
            }
        }

        /// <summary>Registers a named NPC persona bound to a distinct LoRA / prefix-cache adapter slot ID.</summary>
        public SynopResult<ulong> RegisterPersona(string personaName, ulong adapterSlotId)
        {
            if (!IsValid)
            {
                return SynopResult<ulong>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            if (string.IsNullOrEmpty(personaName))
            {
                return SynopResult<ulong>.Err(SynopStatus.ErrInvalidArg, "personaName must not be empty");
            }
            _personaAdapters[personaName] = adapterSlotId;
            return SynopResult<ulong>.Ok(adapterSlotId);
        }

        /// <summary>Switches the active NPC persona, isolating KV prefix cache lookups by adapter slot ID.</summary>
        public SynopUnitResult SwitchPersona(string personaName)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Dialogue session is disposed"));
            }
            if (string.IsNullOrEmpty(personaName) || !_personaAdapters.TryGetValue(personaName, out ulong slotId))
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "Unknown NPC persona '" + (personaName ?? string.Empty) + "'"));
            }
            _activePersonaName = personaName;
            _activeAdapterId = slotId;
            return SynopUnitResult.Ok();
        }

        /// <summary>Queries resident LoRA adapter count from the live Rust `MultiLoraBatchDispatcher`.</summary>
        public SynopResult<uint> ResidentLoraAdapterCount()
        {
            if (!IsValid || _loraDispatcher == null)
            {
                return SynopResult<uint>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            return _loraDispatcher.AdapterCount();
        }

        /// <summary>Inserts a shared NPC system prompt into the 4-tuple isolated `PrefixRadixCache` for the active persona.</summary>
        public SynopResult<ulong> CacheSystemPromptPrefix(
            ReadOnlySpan<uint> systemPromptTokens,
            ReadOnlySpan<byte> multimodalHash = default)
        {
            if (!IsValid || _prefixCache == null)
            {
                return SynopResult<ulong>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            return _prefixCache.InsertPromptPages(systemPromptTokens, _activeAdapterId, multimodalHash);
        }

        /// <summary>Matches the longest cached system-prompt prefix for the active NPC persona.</summary>
        public SynopResult<PrefixMatchInfo> MatchCachedPrefix(
            ReadOnlySpan<uint> promptTokens,
            ReadOnlySpan<byte> multimodalHash = default)
        {
            if (!IsValid || _prefixCache == null)
            {
                return SynopResult<PrefixMatchInfo>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            return _prefixCache.MatchPrefix(promptTokens, _activeAdapterId, multimodalHash);
        }

        /// <summary>Snapshots live prefix-cache hit/miss metrics.</summary>
        public SynopResult<PrefixCacheMetrics> PrefixCacheMetrics()
        {
            if (!IsValid || _prefixCache == null)
            {
                return SynopResult<PrefixCacheMetrics>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            return _prefixCache.Metrics();
        }

        /// <summary>Registers a multi-token stop sequence (e.g., `&lt;/cmd&gt;` or newline delimiter) on `StopCriteriaEvaluator`.</summary>
        public SynopUnitResult AddStopSequence(ReadOnlySpan<uint> stopSequenceTokens)
        {
            if (!IsValid || _stopEvaluator == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Dialogue session is disposed"));
            }
            return _stopEvaluator.AddStopSequence(stopSequenceTokens);
        }

        /// <summary>Installs or replaces a `GrammarBitmaskFsm` restricting sampling to structured command tokens.</summary>
        public SynopUnitResult SetGrammarAllowedTokens(ReadOnlySpan<uint> allowedTokens)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Dialogue session is disposed"));
            }
            SynopResult<GrammarBitmaskFsm> fsmRes = GrammarBitmaskFsm.FromAllowedTokens(_vocabSize, allowedTokens);
            if (fsmRes.IsErr)
            {
                return SynopUnitResult.Err(fsmRes.Error);
            }
            _grammarFsm?.Dispose();
            _grammarFsm = fsmRes.Value;
            return SynopUnitResult.Ok();
        }

        /// <summary>Removes any active grammar mask constraint.</summary>
        public void ClearGrammar()
        {
            _grammarFsm?.Dispose();
            _grammarFsm = null;
        }

        /// <summary>Updates sampling parameters (temperature, top-k, top-p, seed, max tokens) for subsequent turns.</summary>
        public void SetSamplingParams(in SamplingParams samplingParams)
        {
            _samplingParams = samplingParams;
        }

        /// <summary>Starts a new dialogue turn, probing the prefix cache for the active persona.</summary>
        public SynopUnitResult BeginTurn(
            ReadOnlySpan<uint> promptTokens,
            out PrefixMatchInfo prefixMatch,
            ulong? seqId = null,
            ReadOnlySpan<byte> multimodalHash = default)
        {
            prefixMatch = default;
            if (!IsValid || _prefixCache == null)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Dialogue session is disposed"));
            }

            if (seqId.HasValue && seqId.Value != 0UL)
            {
                _seqId = seqId.Value;
            }
            else
            {
                _seqId = _seqId == ulong.MaxValue ? 1UL : _seqId + 1UL;
            }

            _historyLen = 0;
            _generatedLen = 0;
            _stepIndex = 0UL;
            _cumLogprob = 0.0;
            _lastStopReason = StopReason.NotStopped;

            if (promptTokens.Length > 0)
            {
                EnsureCapacity(ref _historyBuf, promptTokens.Length);
                promptTokens.CopyTo(_historyBuf);
                _historyLen = promptTokens.Length;

                SynopResult<PrefixMatchInfo> matchRes = _prefixCache.MatchPrefix(
                    promptTokens,
                    _activeAdapterId,
                    multimodalHash);
                if (matchRes.IsErr)
                {
                    return SynopUnitResult.Err(matchRes.Error);
                }
                prefixMatch = matchRes.Value;
            }

            return SynopUnitResult.Ok();
        }

        /// <summary>
        /// Samples and detokenizes one token if `budget.HasBudget` permits.
        /// Returns `Ok(false)` without advancing if the frame budget is exhausted.
        /// </summary>
        public SynopResult<bool> TryStepToken(
            ReadOnlySpan<float> logits,
            ref SynopInferenceBudget budget,
            out SynopNpcDialogueStepResult stepResult)
        {
            stepResult = default;
            if (!IsValid)
            {
                return SynopResult<bool>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            if (IsFinished)
            {
                return SynopResult<bool>.Ok(false);
            }
            if (!budget.HasBudget)
            {
                return SynopResult<bool>.Ok(false);
            }

            SynopResult<SynopNpcDialogueStepResult> res = StepToken(logits);
            if (res.IsErr)
            {
                return SynopResult<bool>.Err(res.Error);
            }

            budget.RecordToken(1);
            stepResult = res.Value;
            return SynopResult<bool>.Ok(true);
        }

        /// <summary>Samples one token through `StatelessTokenSampler` (+ optional `GrammarBitmaskFsm`), evaluates stop criteria, and detokenizes UTF-8 text.</summary>
        public SynopResult<SynopNpcDialogueStepResult> StepToken(ReadOnlySpan<float> logits)
        {
            if (!IsValid || _sampler == null || _stopEvaluator == null || _detokenizer == null)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "Dialogue session is disposed");
            }
            if (IsFinished)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "Dialogue turn is already finished; call BeginTurn before stepping again");
            }
            if (logits.Length != (int)_vocabSize)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(
                    SynopStatus.ErrInvalidArg,
                    "logits length (" + logits.Length + ") must equal vocabSize (" + _vocabSize + ")");
            }

            ReadOnlySpan<uint> historySpan = new ReadOnlySpan<uint>(_historyBuf, 0, _historyLen);
            ReadOnlySpan<uint> prevGeneratedSpan = new ReadOnlySpan<uint>(_generatedBuf, 0, _generatedLen);

            SynopResult<SampledTokenInfo> sampleRes = _sampler.SampleStep(
                logits,
                _samplingParams,
                _seqId,
                _stepIndex,
                (uint)_generatedLen,
                (float)_cumLogprob,
                historySpan,
                _eosTokenIds,
                _grammarFsm,
                0u);
            if (sampleRes.IsErr)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(sampleRes.Error);
            }

            SampledTokenInfo sampled = sampleRes.Value;
            uint nextGenLen = (uint)(_generatedLen + 1);

            SynopResult<StopReason> evalRes = _stopEvaluator.Evaluate(
                prevGeneratedSpan,
                sampled.TokenId,
                nextGenLen,
                grammarAccept: false);
            if (evalRes.IsErr)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(evalRes.Error);
            }

            StopReason stopReason = sampled.StopReason != StopReason.NotStopped
                ? sampled.StopReason
                : evalRes.Value;

            AppendToken(ref _historyBuf, ref _historyLen, sampled.TokenId);
            AppendToken(ref _generatedBuf, ref _generatedLen, sampled.TokenId);
            _stepIndex++;
            _cumLogprob = sampled.CumulativeLogprob;
            _lastStopReason = stopReason;

            SynopResult<string> deltaRes = _detokenizer.PushToken(sampled.TokenId);
            if (deltaRes.IsErr)
            {
                return SynopResult<SynopNpcDialogueStepResult>.Err(deltaRes.Error);
            }

            string textDelta = deltaRes.Value;
            if (stopReason != StopReason.NotStopped)
            {
                SynopResult<string> flushRes = _detokenizer.Flush();
                if (flushRes.IsOk && !string.IsNullOrEmpty(flushRes.Value))
                {
                    textDelta += flushRes.Value;
                }
            }

            return SynopResult<SynopNpcDialogueStepResult>.Ok(new SynopNpcDialogueStepResult(
                sampled.TokenId,
                textDelta,
                stopReason,
                sampled.Logprob,
                sampled.CumulativeLogprob,
                nextGenLen,
                _activeAdapterId));
        }

        /// <summary>Flushes any pending multi-byte UTF-8 fragments from `ByteVocabDetokenizer`.</summary>
        public SynopResult<string> FlushDetokenizer()
        {
            if (!IsValid || _detokenizer == null)
            {
                return SynopResult<string>.Err(SynopStatus.ErrInvalidArg, "Dialogue session is disposed");
            }
            return _detokenizer.Flush();
        }

        private static void EnsureCapacity(ref uint[] buffer, int needed)
        {
            if (buffer.Length >= needed)
            {
                return;
            }
            int nextCap = buffer.Length == 0 ? 64 : buffer.Length * 2;
            while (nextCap < needed)
            {
                nextCap *= 2;
            }
            uint[] grown = new uint[nextCap];
            Array.Copy(buffer, grown, buffer.Length);
            buffer = grown;
        }

        private static void AppendToken(ref uint[] buffer, ref int length, uint token)
        {
            EnsureCapacity(ref buffer, length + 1);
            buffer[length++] = token;
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _grammarFsm?.Dispose();
            _detokenizer?.Dispose();
            _stopEvaluator?.Dispose();
            _sampler?.Dispose();
            _prefixCache?.Dispose();
            _kvPool?.Dispose();
            _kvQuantDesc?.Dispose();
            _loraDispatcher?.Dispose();
            _runtimeBundle?.Dispose();

            _grammarFsm = null;
            _detokenizer = null;
            _stopEvaluator = null;
            _sampler = null;
            _prefixCache = null;
            _kvPool = null;
            _kvQuantDesc = null;
            _loraDispatcher = null;
            _runtimeBundle = null;
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Lightweight Unity facade over Rust's `PipelineRegistry` for registering and invoking named
    /// multi-paradigm serving routes (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`)
    /// directly from `ReadOnlySpan&lt;float&gt;` and `NativeArray&lt;float&gt;` with finite-value enforcement.
    /// </summary>
    public sealed class SynopPipelineServeBridge : IDisposable
    {
        private PipelineRegistry? _registry;
        private ServingRuntimeBundle? _defaultBundle;
        private readonly List<StopCriteriaEvaluator> _ownedStopEvaluators = new List<StopCriteriaEvaluator>();
        private bool _disposed;

        private SynopPipelineServeBridge(PipelineRegistry registry, ServingRuntimeBundle defaultBundle)
        {
            _registry = registry;
            _defaultBundle = defaultBundle;
        }

        public bool IsValid => !_disposed && _registry != null && _registry.IsValid && _defaultBundle != null && _defaultBundle.IsValid;

        public static SynopResult<SynopPipelineServeBridge> Create(
            string? defaultHfConfigJson = null,
            ulong seed = 42UL,
            uint maxResidentAdapters = 16u)
        {
            string json = string.IsNullOrEmpty(defaultHfConfigJson)
                ? SynopTrainedArtifactStore.DefaultCoordinatorHfJson
                : defaultHfConfigJson!;

            SynopResult<ServingRuntimeBundle> rbRes = ServingRuntimeBundle.FromHfJson(json, seed, maxResidentAdapters);
            if (rbRes.IsErr)
            {
                return SynopResult<SynopPipelineServeBridge>.Err(rbRes.Error);
            }

            ServingRuntimeBundle rb = rbRes.Value;
            SynopResult<PipelineRegistry> regRes = PipelineRegistry.Create();
            if (regRes.IsErr)
            {
                rb.Dispose();
                return SynopResult<SynopPipelineServeBridge>.Err(regRes.Error);
            }

            return SynopResult<SynopPipelineServeBridge>.Ok(new SynopPipelineServeBridge(regRes.Value, rb));
        }

        public SynopResult<uint> RouteCount()
        {
            if (!IsValid) return SynopResult<uint>.Err(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed");
            return _registry!.RouteCount();
        }

        public SynopResult<PipelineKind?> GetRouteKind(string route)
        {
            if (!IsValid) return SynopResult<PipelineKind?>.Err(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed");
            return _registry!.RouteKind(route);
        }

        public SynopUnitResult RegisterAutoregressive(
            string route,
            in SamplingParams sampling,
            ReadOnlySpan<uint> eosTokenIds,
            uint maxNewTokens = 16u,
            uint minNewTokens = 0u,
            ulong seed = 42UL,
            ServingRuntimeBundle? customBundle = null)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed"));
            }

            SynopResult<StopCriteriaEvaluator> stopRes = StopCriteriaEvaluator.Create(
                eosTokenIds,
                maxNewTokens,
                minNewTokens);
            if (stopRes.IsErr)
            {
                return SynopUnitResult.Err(stopRes.Error);
            }

            StopCriteriaEvaluator stopEval = stopRes.Value;
            SynopUnitResult regRes = _registry!.RegisterAutoregressive(
                route,
                customBundle ?? _defaultBundle!,
                sampling,
                stopEval,
                seed);
            if (regRes.IsErr)
            {
                stopEval.Dispose();
                return regRes;
            }

            _ownedStopEvaluators.Add(stopEval);
            return SynopUnitResult.Ok();
        }

        public SynopUnitResult RegisterEncoder(
            string route,
            EncoderPoolingMode pooling = EncoderPoolingMode.MeanPool,
            bool l2Normalize = true,
            ServingRuntimeBundle? customBundle = null)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed"));
            }
            return _registry!.RegisterEncoder(route, customBundle ?? _defaultBundle!, pooling, l2Normalize);
        }

        public SynopUnitResult RegisterRealtimeControl(
            string route,
            ReadOnlySpan<float> lowerBounds,
            ReadOnlySpan<float> upperBounds,
            float defaultHz = 50.0f,
            uint historyWindow = 4u,
            ServingRuntimeBundle? customBundle = null)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed"));
            }
            return _registry!.RegisterRealtimeControl(
                route,
                customBundle ?? _defaultBundle!,
                lowerBounds,
                upperBounds,
                defaultHz,
                historyWindow);
        }

        public SynopUnitResult RegisterWorldRollout(
            string route,
            ServingRuntimeBundle? customBundle = null)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed"));
            }
            return _registry!.RegisterWorldRollout(route, customBundle ?? _defaultBundle!);
        }

        /// <summary>Executes a registered route from a finite `ReadOnlySpan&lt;float&gt;` tensor buffer.</summary>
        public SynopResult<PipelineExecutionResult> InvokeSpan(
            string route,
            ReadOnlySpan<float> inputData,
            ReadOnlySpan<long> dims,
            ulong reqId = 1UL,
            uint maxSteps = 2u,
            int maxOutputTokens = 64)
        {
            if (!IsValid)
            {
                return SynopResult<PipelineExecutionResult>.Err(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed");
            }

            SynopResult<Tensor> tensorRes = Tensor.FromF32Finite(inputData, dims);
            if (tensorRes.IsErr)
            {
                return SynopResult<PipelineExecutionResult>.Err(tensorRes.Error);
            }

            using Tensor inputTensor = tensorRes.Value;
            return _registry!.ExecuteTensor(route, inputTensor, reqId, maxSteps, maxOutputTokens);
        }

        /// <summary>Executes a registered route from a finite Unity `NativeArray&lt;float&gt;` buffer.</summary>
        public SynopResult<PipelineExecutionResult> InvokeNativeArray(
            string route,
            NativeArray<float> inputData,
            ReadOnlySpan<long> dims,
            ulong reqId = 1UL,
            uint maxSteps = 2u,
            int maxOutputTokens = 64)
        {
            if (!IsValid)
            {
                return SynopResult<PipelineExecutionResult>.Err(SynopStatus.ErrInvalidArg, "PipelineServeBridge is disposed");
            }

            SynopResult<Tensor> tensorRes = SynopUnityExtensions.FromNativeArrayFinite(inputData, dims);
            if (tensorRes.IsErr)
            {
                return SynopResult<PipelineExecutionResult>.Err(tensorRes.Error);
            }

            using Tensor inputTensor = tensorRes.Value;
            return _registry!.ExecuteTensor(route, inputTensor, reqId, maxSteps, maxOutputTokens);
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _registry?.Dispose();
            _registry = null;
            for (int i = 0; i < _ownedStopEvaluators.Count; i++)
            {
                _ownedStopEvaluators[i].Dispose();
            }
            _ownedStopEvaluators.Clear();
            _defaultBundle?.Dispose();
            _defaultBundle = null;
            GC.SuppressFinalize(this);
        }
    }
}
#endif
