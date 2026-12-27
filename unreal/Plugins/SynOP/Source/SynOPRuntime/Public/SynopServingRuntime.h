#pragma once

#include "SynopUnrealTypes.h"

THIRD_PARTY_INCLUDES_START
#pragma push_macro("check")
#pragma push_macro("verify")
#pragma push_macro("ensure")
#pragma push_macro("checkf")
#pragma push_macro("TEXT")
#pragma push_macro("PI")
#pragma push_macro("TRUE")
#pragma push_macro("FALSE")
#pragma push_macro("ERROR")
#pragma push_macro("near")
#pragma push_macro("far")
#pragma push_macro("small")
#pragma push_macro("interface")
#pragma push_macro("min")
#pragma push_macro("max")
#undef check
#undef verify
#undef ensure
#undef checkf
#undef TEXT
#undef PI
#undef TRUE
#undef FALSE
#undef ERROR
#undef near
#undef far
#undef small
#undef interface
#undef min
#undef max

#include <string>
#include <string_view>

namespace synop::unreal {

namespace detail {

inline constexpr std::string_view kDefaultServingRuntimeJson =
    R"({"model_type":"llama","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"max_position_embeddings":32})";

} // namespace detail

/**
 * Configuration for `FSynopNpcDialogueSession`, uniting prefix KV caching, multi-LoRA NPC
 * persona routing, grammar-constrained command decoding, stop criteria, and UTF-8 streaming.
 */
struct FSynopNpcDialogueConfig
{
    uint32_t VocabSize{32u};
    uint32_t PageSizeTokens{4u};
    uint32_t KvNumHeads{2u};
    uint32_t KvHeadDim{16u};
    uint32_t KvNumLayers{1u};
    uint32_t KvTotalBlocks{64u};
    uint32_t MaxCachedPrefixPages{32u};
    uint32_t MaxNewTokens{64u};
    uint32_t MinNewTokens{0u};
    uint32_t MaxActiveAdaptersPerBatch{16u};
    uint64_t Seed{42u};
    uint64_t SeqId{1u};
    uint64_t PersonaLoraId{0u};
    bool bGreedy{true};
    float Temperature{0.8f};
    uint32_t TopK{0u};
    float TopP{0.95f};
    float MinP{0.0f};
    float RepetitionPenalty{1.0f};
    std::vector<std::string> VocabEntries{};
    std::vector<uint32_t> SpecialTokenIds{};
    std::vector<uint32_t> EosTokenIds{};
    std::vector<std::vector<uint32_t>> StopSequences{};
    std::vector<uint32_t> AllowedGrammarTokens{};
    std::string RuntimeModelConfigJson{detail::kDefaultServingRuntimeJson};
};

/**
 * Result returned by a single frame-budgeted `FSynopNpcDialogueSession::StepTokens` tick.
 */
struct FSynopNpcDialogueStepResult
{
    std::string DeltaText{};
    std::vector<uint32_t> EmittedTokenIds{};
    uint32_t TokensEmittedThisTick{0u};
    uint32_t TotalGeneratedTokens{0u};
    double CumulativeLogprob{0.0};
    synop::serve::StopReason StopReason{synop::serve::StopReason::NotStopped};
    uint64_t ActivePersonaLoraId{0u};
    bool bFinished{false};
};

/**
 * Frame-budgeted UE5 NPC dialogue & structured command serving session.
 *
 * Wraps SynOP Layer 5 serving primitives:
 * - `PrefixRadixCache` (shared world-lore / system-prompt KV page reuse keyed by persona LoRA ID)
 * - `StatelessTokenSampler` (deterministic Philox4x32 sampling)
 * - `StopCriteriaEvaluator` (EOS tokens, multi-token stop sequences, max tokens, grammar close)
 * - `ByteVocabDetokenizer` (incremental UTF-8 safe text streaming across frames)
 * - Optional `GrammarBitmaskFsm` (constrained JSON / gameplay verb output)
 * - `MultiLoraBatchDispatcher` (per-NPC persona adapter dispatch & resident adapter telemetry)
 */
class FSynopNpcDialogueSession
{
public:
    FSynopNpcDialogueSession() noexcept = default;
    FSynopNpcDialogueSession(FSynopNpcDialogueSession&&) noexcept = default;
    FSynopNpcDialogueSession& operator=(FSynopNpcDialogueSession&&) noexcept = default;
    FSynopNpcDialogueSession(const FSynopNpcDialogueSession&) = delete;
    FSynopNpcDialogueSession& operator=(const FSynopNpcDialogueSession&) = delete;
    ~FSynopNpcDialogueSession() noexcept { Shutdown(); }

    [[nodiscard]] synop::Expected<void> Initialize(const FSynopNpcDialogueConfig& Config)
    {
        Shutdown();

        if (Config.VocabSize == 0u || Config.PageSizeTokens == 0u || Config.MaxNewTokens == 0u)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "VocabSize, PageSizeTokens, and MaxNewTokens must all be > 0"
            );
        }

        auto QuantRes = synop::serve::KvBlockQuantDesc::dense_f32(
            Config.PageSizeTokens,
            Config.KvNumHeads,
            Config.KvHeadDim,
            Config.KvNumLayers
        );
        if (!QuantRes) return QuantRes.error();

        auto PoolRes = synop::serve::PagedKvPool::create(QuantRes.value(), Config.KvTotalBlocks);
        if (!PoolRes) return PoolRes.error();

        auto PrefixRes = synop::serve::PrefixRadixCache::create(
            PoolRes.value(),
            QuantRes.value(),
            Config.MaxCachedPrefixPages
        );
        if (!PrefixRes) return PrefixRes.error();

        auto SamplerRes = synop::serve::StatelessTokenSampler::create(Config.Seed);
        if (!SamplerRes) return SamplerRes.error();

        auto ParamsRes = Config.bGreedy
            ? synop::serve::sampling_params_greedy(Config.MaxNewTokens)
            : synop::serve::sampling_params_stochastic(
                  Config.Seed,
                  Config.Temperature,
                  Config.TopK,
                  Config.TopP,
                  Config.MaxNewTokens,
                  Config.MinP,
                  Config.RepetitionPenalty
              );
        if (!ParamsRes) return ParamsRes.error();

        auto StopRes = synop::serve::StopCriteriaEvaluator::create(
            Config.EosTokenIds,
            Config.MaxNewTokens,
            Config.MinNewTokens
        );
        if (!StopRes) return StopRes.error();
        for (const std::vector<uint32_t>& StopSeq : Config.StopSequences)
        {
            if (!StopSeq.empty())
            {
                auto AddSeqRes = StopRes.value().add_stop_sequence(StopSeq);
                if (!AddSeqRes) return AddSeqRes.error();
            }
        }

        // Build vocab entries (default to placeholder byte strings if caller left VocabEntries empty).
        std::vector<std::string> OwnedVocab = Config.VocabEntries;
        if (OwnedVocab.empty())
        {
            OwnedVocab.reserve(Config.VocabSize);
            for (uint32_t Id = 0u; Id < Config.VocabSize; ++Id)
            {
                OwnedVocab.push_back("<t" + std::to_string(Id) + ">");
            }
        }
        auto DetokRes = CreateDetokenizerFromVocab(OwnedVocab, Config.SpecialTokenIds);
        if (!DetokRes) return DetokRes.error();

        std::optional<synop::serve::GrammarBitmaskFsm> Grammar;
        if (!Config.AllowedGrammarTokens.empty())
        {
            auto GramRes = synop::serve::GrammarBitmaskFsm::from_allowed_tokens(
                Config.VocabSize,
                Config.AllowedGrammarTokens
            );
            if (!GramRes) return GramRes.error();
            Grammar = std::move(GramRes.value());
        }

        const std::string_view RuntimeJson = Config.RuntimeModelConfigJson.empty()
            ? detail::kDefaultServingRuntimeJson
            : std::string_view(Config.RuntimeModelConfigJson);
        auto BundleRes = synop::serve::ServingRuntimeBundle::from_hf_json(
            RuntimeJson,
            Config.Seed,
            Config.MaxActiveAdaptersPerBatch
        );
        if (!BundleRes) return BundleRes.error();

        auto LoraRes = synop::serve::MultiLoraBatchDispatcher::create(
            BundleRes.value(),
            Config.MaxActiveAdaptersPerBatch
        );
        if (!LoraRes) return LoraRes.error();

        QuantDesc_ = std::move(QuantRes.value());
        KvPool_ = std::move(PoolRes.value());
        PrefixCache_ = std::move(PrefixRes.value());
        Sampler_ = std::move(SamplerRes.value());
        StopEval_ = std::move(StopRes.value());
        Detokenizer_ = std::move(DetokRes.value());
        Grammar_ = std::move(Grammar);
        RuntimeBundle_ = std::move(BundleRes.value());
        LoraDispatcher_ = std::move(LoraRes.value());

        SamplingParams_ = ParamsRes.value();
        VocabSize_ = Config.VocabSize;
        PageSizeTokens_ = Config.PageSizeTokens;
        SeqId_ = (Config.SeqId == 0u) ? 1u : Config.SeqId;
        ActivePersonaLoraId_ = Config.PersonaLoraId;
        VocabEntries_ = std::move(OwnedVocab);
        SpecialTokenIds_ = Config.SpecialTokenIds;
        EosTokenIds_ = Config.EosTokenIds;

        HistoryTokens_.clear();
        GeneratedTokens_.clear();
        CumLogprob_ = 0.0;
        StepIndex_ = 0u;
        LastStopReason_ = synop::serve::StopReason::NotStopped;
        bFinished_ = false;
        TotalPrefixLookups_ = 0u;
        TotalPrefixHitTokens_ = 0u;
        LastPrefixMatch_ = SynopServePrefixMatchInfo{};
        bInitialized_ = true;
        return {};
    }

    void SetPersonaLoraId(uint64_t NewPersonaLoraId) noexcept
    {
        ActivePersonaLoraId_ = NewPersonaLoraId;
    }

    [[nodiscard]] uint64_t ActivePersonaLoraId() const noexcept { return ActivePersonaLoraId_; }

    [[nodiscard]] synop::Expected<uint32_t> ResidentLoraAdapterCount() const noexcept
    {
        if (!LoraDispatcher_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        return LoraDispatcher_.adapter_count();
    }

    [[nodiscard]] synop::Expected<void> SetGrammarAllowedTokens(
        std::span<const uint32_t> AllowedTokens
    ) noexcept
    {
        if (!bInitialized_)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        if (AllowedTokens.empty())
        {
            Grammar_.reset();
            return {};
        }
        auto GramRes = synop::serve::GrammarBitmaskFsm::from_allowed_tokens(VocabSize_, AllowedTokens);
        if (!GramRes)
        {
            return GramRes.error();
        }
        Grammar_ = std::move(GramRes.value());
        return {};
    }

    void ClearGrammarConstraint() noexcept { Grammar_.reset(); }
    [[nodiscard]] bool HasGrammarConstraint() const noexcept { return Grammar_.has_value() && Grammar_->valid(); }

    /**
     * Checks the 4-tuple `PrefixRadixCache` (keyed by token prefix + active persona LoRA ID +
     * optional multimodal hash) and caches any missing full prompt pages for future turns.
     */
    [[nodiscard]] synop::Expected<SynopServePrefixMatchInfo> PrimeSystemPromptPrefix(
        std::span<const uint32_t> PromptTokens,
        std::span<const uint8_t> MultimodalHash = {}
    ) noexcept
    {
        if (!bInitialized_ || !PrefixCache_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        if (PromptTokens.empty())
        {
            return SynopServePrefixMatchInfo{};
        }

        auto MatchRes = PrefixCache_.match_prefix(PromptTokens, ActivePersonaLoraId_, MultimodalHash);
        if (!MatchRes)
        {
            return MatchRes.error();
        }

        const SynopServePrefixMatchInfo Match = MatchRes.value();
        TotalPrefixLookups_ += 1u;
        TotalPrefixHitTokens_ += Match.matched_tokens;
        LastPrefixMatch_ = Match;

        const size_t FullPageTokens = (PromptTokens.size() / static_cast<size_t>(PageSizeTokens_)) *
                                      static_cast<size_t>(PageSizeTokens_);
        if (FullPageTokens > 0u && static_cast<size_t>(Match.matched_tokens) < FullPageTokens)
        {
            auto InsertRes = PrefixCache_.insert_prompt_pages(
                PromptTokens,
                ActivePersonaLoraId_,
                MultimodalHash
            );
            if (!InsertRes)
            {
                return InsertRes.error();
            }
        }
        return Match;
    }

    /**
     * Resets per-turn generation state while keeping the `PrefixRadixCache` and LoRA dispatcher warm.
     */
    [[nodiscard]] synop::Expected<void> ResetTurn(std::span<const uint32_t> PromptTokens = {})
    {
        if (!bInitialized_)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        auto DetokRes = CreateDetokenizerFromVocab(VocabEntries_, SpecialTokenIds_);
        if (!DetokRes)
        {
            return DetokRes.error();
        }
        Detokenizer_ = std::move(DetokRes.value());
        HistoryTokens_.assign(PromptTokens.begin(), PromptTokens.end());
        GeneratedTokens_.clear();
        CumLogprob_ = 0.0;
        StepIndex_ = 0u;
        LastStopReason_ = synop::serve::StopReason::NotStopped;
        bFinished_ = false;
        return {};
    }

    /**
     * Executes a single decode step from precomputed vocabulary logits.
     */
    [[nodiscard]] synop::Expected<FSynopNpcDialogueStepResult> StepOneToken(
        std::span<const float> Logits,
        uint32_t GrammarStateId = 0u,
        bool bGrammarAccept = false
    )
    {
        if (!bInitialized_)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        if (Logits.size() != static_cast<size_t>(VocabSize_))
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "logits length must match VocabSize");
        }

        FSynopNpcDialogueStepResult StepOut{};
        StepOut.ActivePersonaLoraId = ActivePersonaLoraId_;
        StepOut.TotalGeneratedTokens = static_cast<uint32_t>(GeneratedTokens_.size());
        StepOut.CumulativeLogprob = CumLogprob_;
        StepOut.StopReason = LastStopReason_;
        StepOut.bFinished = bFinished_;

        if (bFinished_)
        {
            return StepOut;
        }

        const synop::serve::GrammarBitmaskFsm* GrammarPtr =
            (Grammar_.has_value() && Grammar_->valid()) ? &Grammar_.value() : nullptr;

        auto SampledRes = Sampler_.sample_step(
            Logits,
            SamplingParams_,
            SeqId_,
            StepIndex_,
            static_cast<uint32_t>(GeneratedTokens_.size()),
            static_cast<float>(CumLogprob_),
            HistoryTokens_,
            EosTokenIds_,
            GrammarPtr,
            GrammarStateId
        );
        if (!SampledRes)
        {
            return SampledRes.error();
        }
        const SynopServeSampledTokenInfo Sampled = SampledRes.value();

        const uint32_t NextGenLen = static_cast<uint32_t>(GeneratedTokens_.size() + 1u);
        auto StopRes = StopEval_.evaluate(
            GeneratedTokens_,
            Sampled.token_id,
            NextGenLen,
            bGrammarAccept
        );
        if (!StopRes)
        {
            return StopRes.error();
        }

        auto TextRes = Detokenizer_.push_token(Sampled.token_id);
        if (!TextRes)
        {
            return TextRes.error();
        }
        StepOut.DeltaText = std::move(TextRes.value());

        GeneratedTokens_.push_back(Sampled.token_id);
        HistoryTokens_.push_back(Sampled.token_id);
        CumLogprob_ = Sampled.cumulative_logprob;
        StepIndex_ += 1u;
        LastStopReason_ = StopRes.value();
        bFinished_ = (LastStopReason_ != synop::serve::StopReason::NotStopped);

        if (bFinished_)
        {
            auto FlushRes = Detokenizer_.flush();
            if (!FlushRes)
            {
                return FlushRes.error();
            }
            StepOut.DeltaText += FlushRes.value();
        }

        StepOut.EmittedTokenIds.push_back(Sampled.token_id);
        StepOut.TokensEmittedThisTick = 1u;
        StepOut.TotalGeneratedTokens = static_cast<uint32_t>(GeneratedTokens_.size());
        StepOut.CumulativeLogprob = CumLogprob_;
        StepOut.StopReason = LastStopReason_;
        StepOut.bFinished = bFinished_;
        return StepOut;
    }

    /**
     * Streams up to `TokenBudgetThisTick` tokens within a single UE5 frame tick.
     *
     * `LogitsProvider` signature:
     * `synop::Expected<void>(uint32_t LocalStepIdx, std::span<const uint32_t> HistoryTokens, std::span<float> OutLogits)`
     */
    template <typename LogitsProviderFn>
    [[nodiscard]] synop::Expected<FSynopNpcDialogueStepResult> StepTokens(
        uint32_t TokenBudgetThisTick,
        LogitsProviderFn&& LogitsProvider,
        uint32_t GrammarStateId = 0u
    )
    {
        if (!bInitialized_)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }

        FSynopNpcDialogueStepResult Agg{};
        Agg.ActivePersonaLoraId = ActivePersonaLoraId_;
        Agg.TotalGeneratedTokens = static_cast<uint32_t>(GeneratedTokens_.size());
        Agg.CumulativeLogprob = CumLogprob_;
        Agg.StopReason = LastStopReason_;
        Agg.bFinished = bFinished_;

        if (TokenBudgetThisTick == 0u || bFinished_)
        {
            return Agg;
        }

        ScratchLogits_.assign(VocabSize_, 0.0f);
        Agg.EmittedTokenIds.reserve(TokenBudgetThisTick);

        for (uint32_t LocalStep = 0u; LocalStep < TokenBudgetThisTick && !bFinished_; ++LocalStep)
        {
            auto FillRes = LogitsProvider(
                LocalStep,
                std::span<const uint32_t>(HistoryTokens_.data(), HistoryTokens_.size()),
                std::span<float>(ScratchLogits_.data(), ScratchLogits_.size())
            );
            if (!FillRes)
            {
                return FillRes.error();
            }

            auto OneRes = StepOneToken(ScratchLogits_, GrammarStateId, false);
            if (!OneRes)
            {
                return OneRes.error();
            }

            Agg.DeltaText += OneRes.value().DeltaText;
            for (uint32_t Tok : OneRes.value().EmittedTokenIds)
            {
                Agg.EmittedTokenIds.push_back(Tok);
            }
            Agg.TokensEmittedThisTick += OneRes.value().TokensEmittedThisTick;
            Agg.TotalGeneratedTokens = OneRes.value().TotalGeneratedTokens;
            Agg.CumulativeLogprob = OneRes.value().CumulativeLogprob;
            Agg.StopReason = OneRes.value().StopReason;
            Agg.bFinished = OneRes.value().bFinished;
        }

        return Agg;
    }

    [[nodiscard]] synop::Expected<SynopServePrefixCacheMetrics> PrefixCacheMetrics() const noexcept
    {
        if (!PrefixCache_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopNpcDialogueSession is not initialized");
        }
        return PrefixCache_.metrics();
    }

    void Shutdown() noexcept
    {
        LoraDispatcher_.reset();
        RuntimeBundle_.reset();
        Grammar_.reset();
        Detokenizer_.reset();
        StopEval_.reset();
        Sampler_.reset();
        PrefixCache_.reset();
        KvPool_.reset();
        QuantDesc_.reset();
        VocabEntries_.clear();
        SpecialTokenIds_.clear();
        EosTokenIds_.clear();
        HistoryTokens_.clear();
        GeneratedTokens_.clear();
        ScratchLogits_.clear();
        CumLogprob_ = 0.0;
        StepIndex_ = 0u;
        TotalPrefixLookups_ = 0u;
        TotalPrefixHitTokens_ = 0u;
        LastPrefixMatch_ = SynopServePrefixMatchInfo{};
        LastStopReason_ = synop::serve::StopReason::NotStopped;
        bFinished_ = false;
        bInitialized_ = false;
    }

    [[nodiscard]] bool IsInitialized() const noexcept { return bInitialized_; }
    [[nodiscard]] bool IsFinished() const noexcept { return bFinished_; }
    [[nodiscard]] uint32_t VocabSize() const noexcept { return VocabSize_; }
    [[nodiscard]] synop::serve::StopReason LastStopReason() const noexcept { return LastStopReason_; }
    [[nodiscard]] const std::vector<uint32_t>& GeneratedTokens() const noexcept { return GeneratedTokens_; }
    [[nodiscard]] const std::vector<uint32_t>& HistoryTokens() const noexcept { return HistoryTokens_; }
    [[nodiscard]] uint64_t TotalPrefixLookups() const noexcept { return TotalPrefixLookups_; }
    [[nodiscard]] uint64_t TotalPrefixHitTokens() const noexcept { return TotalPrefixHitTokens_; }
    [[nodiscard]] const SynopServePrefixMatchInfo& LastPrefixMatch() const noexcept { return LastPrefixMatch_; }

private:
    [[nodiscard]] static synop::Expected<synop::serve::ByteVocabDetokenizer> CreateDetokenizerFromVocab(
        const std::vector<std::string>& OwnedVocab,
        std::span<const uint32_t> SpecialIds
    )
    {
        std::vector<std::string_view> Views;
        Views.reserve(OwnedVocab.size());
        for (const std::string& TokenStr : OwnedVocab)
        {
            Views.emplace_back(TokenStr);
        }
        return synop::serve::ByteVocabDetokenizer::create(Views, SpecialIds);
    }

    synop::serve::KvBlockQuantDesc QuantDesc_{};
    synop::serve::PagedKvPool KvPool_{};
    synop::serve::PrefixRadixCache PrefixCache_{};
    synop::serve::StatelessTokenSampler Sampler_{};
    synop::serve::StopCriteriaEvaluator StopEval_{};
    synop::serve::ByteVocabDetokenizer Detokenizer_{};
    std::optional<synop::serve::GrammarBitmaskFsm> Grammar_{std::nullopt};
    synop::serve::ServingRuntimeBundle RuntimeBundle_{};
    synop::serve::MultiLoraBatchDispatcher LoraDispatcher_{};

    SynopServeSamplingParams SamplingParams_{};
    uint32_t VocabSize_{0u};
    uint32_t PageSizeTokens_{4u};
    uint64_t SeqId_{1u};
    uint64_t ActivePersonaLoraId_{0u};
    std::vector<std::string> VocabEntries_{};
    std::vector<uint32_t> SpecialTokenIds_{};
    std::vector<uint32_t> EosTokenIds_{};
    std::vector<uint32_t> HistoryTokens_{};
    std::vector<uint32_t> GeneratedTokens_{};
    std::vector<float> ScratchLogits_{};
    double CumLogprob_{0.0};
    uint64_t StepIndex_{0u};
    uint64_t TotalPrefixLookups_{0u};
    uint64_t TotalPrefixHitTokens_{0u};
    SynopServePrefixMatchInfo LastPrefixMatch_{};
    synop::serve::StopReason LastStopReason_{synop::serve::StopReason::NotStopped};
    bool bFinished_{false};
    bool bInitialized_{false};
};

/**
 * Lightweight UE5 bridge over `synop::serve::PipelineRegistry` for registering and executing
 * named inference routes (`Autoregressive`, `Encoder`, `RealtimeControl`, `WorldRollout`) from
 * UE5 `TArrayView<const float>` inputs with strict finite ingress verification.
 */
class FSynopPipelineServeBridge
{
public:
    FSynopPipelineServeBridge() noexcept = default;
    FSynopPipelineServeBridge(FSynopPipelineServeBridge&&) noexcept = default;
    FSynopPipelineServeBridge& operator=(FSynopPipelineServeBridge&&) noexcept = default;
    FSynopPipelineServeBridge(const FSynopPipelineServeBridge&) = delete;
    FSynopPipelineServeBridge& operator=(const FSynopPipelineServeBridge&) = delete;
    ~FSynopPipelineServeBridge() noexcept { Shutdown(); }

    [[nodiscard]] synop::Expected<void> Initialize() noexcept
    {
        Shutdown();
        auto RegRes = synop::serve::PipelineRegistry::create();
        if (!RegRes)
        {
            return RegRes.error();
        }
        Registry_ = std::move(RegRes.value());
        NextReqId_ = 1u;
        return {};
    }

    void Shutdown() noexcept
    {
        Registry_.reset();
        NextReqId_ = 1u;
    }

    [[nodiscard]] bool IsInitialized() const noexcept { return Registry_.valid(); }

    [[nodiscard]] synop::Expected<void> RegisterAutoregressive(
        std::string_view Route,
        const synop::serve::ServingRuntimeBundle& Bundle,
        const SynopServeSamplingParams& Sampling,
        const synop::serve::StopCriteriaEvaluator& StopEval,
        uint64_t Seed = 42u
    )
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.register_autoregressive(Route, Bundle, Sampling, StopEval, Seed);
    }

    [[nodiscard]] synop::Expected<void> RegisterEncoder(
        std::string_view Route,
        const synop::serve::ServingRuntimeBundle& Bundle,
        synop::serve::EncoderPoolingMode Pooling = synop::serve::EncoderPoolingMode::MeanPool,
        bool bL2Normalize = true
    )
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.register_encoder(Route, Bundle, Pooling, bL2Normalize);
    }

    [[nodiscard]] synop::Expected<void> RegisterRealtimeControl(
        std::string_view Route,
        const synop::serve::ServingRuntimeBundle& Bundle,
        std::span<const float> LowerBounds,
        std::span<const float> UpperBounds,
        float DefaultHz = 60.0f,
        uint32_t HistoryWindow = 4u
    )
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.register_realtime_control(
            Route,
            Bundle,
            LowerBounds,
            UpperBounds,
            DefaultHz,
            HistoryWindow
        );
    }

    [[nodiscard]] synop::Expected<void> RegisterRealtimeControl(
        std::string_view Route,
        const synop::serve::ServingRuntimeBundle& Bundle,
        const TArrayView<const float>& LowerBounds,
        const TArrayView<const float>& UpperBounds,
        float DefaultHz = 60.0f,
        uint32_t HistoryWindow = 4u
    )
    {
        if (LowerBounds.Num() <= 0 || UpperBounds.Num() <= 0 ||
            LowerBounds.GetData() == nullptr || UpperBounds.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "RealtimeControl action bounds must be non-empty"
            );
        }
        return RegisterRealtimeControl(
            Route,
            Bundle,
            std::span<const float>(LowerBounds.GetData(), static_cast<size_t>(LowerBounds.Num())),
            std::span<const float>(UpperBounds.GetData(), static_cast<size_t>(UpperBounds.Num())),
            DefaultHz,
            HistoryWindow
        );
    }

    [[nodiscard]] synop::Expected<void> RegisterWorldRollout(
        std::string_view Route,
        const synop::serve::ServingRuntimeBundle& Bundle
    )
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.register_world_rollout(Route, Bundle);
    }

    [[nodiscard]] synop::Expected<uint32_t> RouteCount() const noexcept
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.route_count();
    }

    [[nodiscard]] synop::Expected<std::optional<synop::serve::PipelineKind>> RouteKind(
        std::string_view Route
    ) const
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }
        return Registry_.route_kind(Route);
    }

    /**
     * Finite-verifies `InputData` (`[InputDims]`) across the Rust boundary, executes the named
     * serving pipeline route, and populates `OutValues`:
     * - For token-generating pipelines (e.g. `Autoregressive`), writes generated token IDs as floats.
     * - For non-token pipelines (e.g. `Encoder`, `RealtimeControl`), writes finite execution
     *   summary scalars `[steps_executed, deadline_met, safety_clamped, latency_us]`.
     */
    [[nodiscard]] synop::Expected<synop::serve::PipelineExecutionResult> ExecuteRoute(
        std::string_view Route,
        const TArrayView<const float>& InputData,
        std::span<const int64_t> InputDims,
        TArray<float>& OutValues,
        uint32_t MaxSteps = 1u,
        size_t MaxOutputTokens = 64u
    )
    {
        if (!Registry_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopPipelineServeBridge is not initialized");
        }

        auto FiniteRes = FromTArrayViewFinite(InputData, InputDims);
        if (!FiniteRes)
        {
            return FiniteRes.error();
        }

        auto ExecRes = Registry_.execute_tensor(
            Route,
            FiniteRes.value().as_tensor(),
            NextReqId_++,
            MaxSteps,
            MaxOutputTokens
        );
        if (!ExecRes)
        {
            return ExecRes.error();
        }

        const synop::serve::PipelineExecutionResult& Result = ExecRes.value();
        if (!Result.generated_tokens.empty())
        {
            const size_t Count = Result.generated_tokens.size();
            OutValues.SetNumUninitialized(static_cast<int32_t>(Count));
            for (size_t Idx = 0u; Idx < Count; ++Idx)
            {
                OutValues[static_cast<int32_t>(Idx)] =
                    static_cast<float>(Result.generated_tokens[Idx]);
            }
        }
        else
        {
            OutValues.SetNumUninitialized(4);
            OutValues[0] = static_cast<float>(Result.info.steps_executed);
            OutValues[1] = static_cast<float>(Result.info.deadline_met);
            OutValues[2] = static_cast<float>(Result.info.safety_clamped);
            OutValues[3] = static_cast<float>(Result.info.latency_us);
        }

        for (int32_t Idx = 0; Idx < OutValues.Num(); ++Idx)
        {
            if (!std::isfinite(OutValues[Idx]))
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_NON_FINITE,
                    "pipeline output buffer contains non-finite value"
                );
            }
        }

        return ExecRes;
    }

    [[nodiscard]] synop::serve::PipelineRegistry& RawRegistry() noexcept { return Registry_; }
    [[nodiscard]] const synop::serve::PipelineRegistry& RawRegistry() const noexcept { return Registry_; }

private:
    synop::serve::PipelineRegistry Registry_{};
    uint64_t NextReqId_{1u};
};

} // namespace synop::unreal

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("interface")
#pragma pop_macro("small")
#pragma pop_macro("far")
#pragma pop_macro("near")
#pragma pop_macro("ERROR")
#pragma pop_macro("FALSE")
#pragma pop_macro("TRUE")
#pragma pop_macro("PI")
#pragma pop_macro("TEXT")
#pragma pop_macro("checkf")
#pragma pop_macro("ensure")
#pragma pop_macro("verify")
#pragma pop_macro("check")
THIRD_PARTY_INCLUDES_END
