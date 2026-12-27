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

#include <cstring>
#include <initializer_list>
#include <string>
#include <string_view>

namespace synop::unreal {

namespace detail {

inline constexpr std::string_view kDefaultHotSwapRuntimeConfigJson =
    R"({"model_type":"llama","vocab_size":16,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"max_position_embeddings":16})";

[[nodiscard]] inline bool DecodeLittleEndianF32Buffer(
    std::span<const uint8_t> RawBytes,
    std::vector<float>& OutValues
) noexcept
{
    if ((RawBytes.size() % sizeof(float)) != 0u)
    {
        return false;
    }
    const size_t Count = RawBytes.size() / sizeof(float);
    OutValues.resize(Count);
    for (size_t Idx = 0u; Idx < Count; ++Idx)
    {
        const size_t Off = Idx * sizeof(float);
        const uint32_t Bits =
            static_cast<uint32_t>(RawBytes[Off + 0u]) |
            (static_cast<uint32_t>(RawBytes[Off + 1u]) << 8u) |
            (static_cast<uint32_t>(RawBytes[Off + 2u]) << 16u) |
            (static_cast<uint32_t>(RawBytes[Off + 3u]) << 24u);
        float Value = 0.0f;
        std::memcpy(&Value, &Bits, sizeof(float));
        OutValues[Idx] = Value;
    }
    return true;
}

[[nodiscard]] inline synop::Expected<bool> TryGetBundleTensor(
    const synop::io::SafetensorsBundle& Bundle,
    std::string_view Name,
    synop::Tensor& OutTensor
)
{
    auto KeysRes = Bundle.keys();
    if (!KeysRes)
    {
        return KeysRes.error();
    }
    for (const std::string& Key : KeysRes.value())
    {
        if (Key == Name)
        {
            auto TensorRes = Bundle.get_tensor(Name);
            if (!TensorRes)
            {
                return TensorRes.error();
            }
            OutTensor = std::move(TensorRes.value());
            return true;
        }
    }
    return false;
}

} // namespace detail

/**
 * Expected contract for a single weight tensor inside a distributed `.safetensors` or `.gguf` artifact.
 */
struct FSynopTensorSpec
{
    std::string Name{};
    std::vector<int64_t> ExpectedDims{};
    std::optional<size_t> ExpectedRank{std::nullopt};
    std::optional<size_t> ExpectedNumel{std::nullopt};
    bool bRequired{true};
    bool bRequireFinite{true};

    [[nodiscard]] static FSynopTensorSpec Exact(
        std::string_view InName,
        std::initializer_list<int64_t> InDims,
        bool bInRequired = true,
        bool bInRequireFinite = true
    )
    {
        FSynopTensorSpec Spec{};
        Spec.Name = std::string(InName);
        Spec.ExpectedDims.assign(InDims.begin(), InDims.end());
        Spec.ExpectedRank = Spec.ExpectedDims.size();
        bool bHasWildcard = false;
        size_t Prod = 1u;
        for (int64_t Dim : Spec.ExpectedDims)
        {
            if (Dim < 0)
            {
                bHasWildcard = true;
                break;
            }
            Prod *= static_cast<size_t>(Dim);
        }
        if (!bHasWildcard)
        {
            Spec.ExpectedNumel = Prod;
        }
        Spec.bRequired = bInRequired;
        Spec.bRequireFinite = bInRequireFinite;
        return Spec;
    }

    [[nodiscard]] static FSynopTensorSpec WithRank(
        std::string_view InName,
        size_t InRank,
        bool bInRequired = true,
        bool bInRequireFinite = true
    )
    {
        FSynopTensorSpec Spec{};
        Spec.Name = std::string(InName);
        Spec.ExpectedRank = InRank;
        Spec.bRequired = bInRequired;
        Spec.bRequireFinite = bInRequireFinite;
        return Spec;
    }

    [[nodiscard]] static FSynopTensorSpec WithNumel(
        std::string_view InName,
        size_t InNumel,
        bool bInRequired = true,
        bool bInRequireFinite = true
    )
    {
        FSynopTensorSpec Spec{};
        Spec.Name = std::string(InName);
        Spec.ExpectedNumel = InNumel;
        Spec.bRequired = bInRequired;
        Spec.bRequireFinite = bInRequireFinite;
        return Spec;
    }
};

/**
 * Schema and finite-value manifest used by UE5 clients to verify offline-trained `.safetensors`
 * and `.gguf` weight artifacts before activating or hot-swapping them in gameplay.
 */
struct FSynopArtifactManifest
{
    std::string ModelName{};
    std::string VersionTag{};
    std::vector<FSynopTensorSpec> Tensors{};

    FSynopArtifactManifest& AddTensor(FSynopTensorSpec Spec)
    {
        Tensors.push_back(std::move(Spec));
        return *this;
    }

    [[nodiscard]] synop::Expected<void> ValidateSafetensors(
        const synop::io::SafetensorsBundle& Bundle
    ) const
    {
        if (!Bundle.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "SafetensorsBundle handle is null");
        }

        auto KeysRes = Bundle.keys();
        if (!KeysRes)
        {
            return KeysRes.error();
        }
        const std::vector<std::string>& Keys = KeysRes.value();

        for (const FSynopTensorSpec& Spec : Tensors)
        {
            bool bFound = false;
            for (const std::string& Key : Keys)
            {
                if (Key == Spec.Name)
                {
                    bFound = true;
                    break;
                }
            }
            if (!bFound)
            {
                if (Spec.bRequired)
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "required tensor missing from safetensors artifact: " + Spec.Name
                    );
                }
                continue;
            }

            auto TensorRes = Bundle.get_tensor(Spec.Name);
            if (!TensorRes)
            {
                return TensorRes.error();
            }
            const synop::Tensor& Weight = TensorRes.value();

            if (Spec.bRequireFinite)
            {
                auto FiniteRes = Weight.assert_finite();
                if (!FiniteRes)
                {
                    return FiniteRes.error();
                }
            }

            auto ShapeRes = Weight.shape();
            if (!ShapeRes)
            {
                return ShapeRes.error();
            }
            const std::vector<int64_t>& ActualDims = ShapeRes.value();

            if (Spec.ExpectedRank.has_value() && ActualDims.size() != Spec.ExpectedRank.value())
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG,
                    "tensor rank mismatch in safetensors artifact: " + Spec.Name
                );
            }

            if (!Spec.ExpectedDims.empty())
            {
                if (ActualDims.size() != Spec.ExpectedDims.size())
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "tensor shape rank mismatch in safetensors artifact: " + Spec.Name
                    );
                }
                for (size_t Axis = 0u; Axis < Spec.ExpectedDims.size(); ++Axis)
                {
                    if (Spec.ExpectedDims[Axis] >= 0 && ActualDims[Axis] != Spec.ExpectedDims[Axis])
                    {
                        return synop::ErrorInfo::make(
                            SYNOP_ERR_INVALID_ARG,
                            "tensor shape dimension mismatch in safetensors artifact: " + Spec.Name
                        );
                    }
                }
            }

            if (Spec.ExpectedNumel.has_value())
            {
                auto NumelRes = Weight.numel();
                if (!NumelRes)
                {
                    return NumelRes.error();
                }
                if (NumelRes.value() != Spec.ExpectedNumel.value())
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "tensor element count mismatch in safetensors artifact: " + Spec.Name
                    );
                }
            }
        }

        return {};
    }

    [[nodiscard]] synop::Expected<void> ValidateGguf(
        const synop::io::GgufFile& File,
        bool bCheckF32Finite = true
    ) const
    {
        if (!File.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "GgufFile handle is null");
        }

        auto CountRes = File.tensor_count();
        if (!CountRes)
        {
            return CountRes.error();
        }
        const size_t Count = CountRes.value();

        std::vector<SynopGgufTensorInfo> Entries;
        Entries.reserve(Count);
        for (size_t Idx = 0u; Idx < Count; ++Idx)
        {
            auto InfoRes = File.tensor_info_at(Idx);
            if (!InfoRes)
            {
                return InfoRes.error();
            }
            Entries.push_back(InfoRes.value());
        }

        auto ConstsRes = synop::io::ggml_constants();
        if (!ConstsRes)
        {
            return ConstsRes.error();
        }
        const SynopGgmlConstants Consts = ConstsRes.value();

        for (const FSynopTensorSpec& Spec : Tensors)
        {
            const SynopGgufTensorInfo* Found = nullptr;
            for (const SynopGgufTensorInfo& Entry : Entries)
            {
                if (synop::io::tensor_name_view(Entry) == Spec.Name)
                {
                    Found = &Entry;
                    break;
                }
            }

            if (Found == nullptr)
            {
                if (Spec.bRequired)
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "required tensor missing from gguf artifact: " + Spec.Name
                    );
                }
                continue;
            }

            const size_t Rank = static_cast<size_t>(Found->rank);
            if (Rank > 8u)
            {
                return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gguf tensor rank exceeds 8");
            }

            if (Spec.ExpectedRank.has_value() && Rank != Spec.ExpectedRank.value())
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG,
                    "tensor rank mismatch in gguf artifact: " + Spec.Name
                );
            }

            size_t Numel = (Rank > 0u) ? 1u : 0u;
            for (size_t Axis = 0u; Axis < Rank; ++Axis)
            {
                Numel *= static_cast<size_t>(Found->dims[Axis]);
            }

            if (!Spec.ExpectedDims.empty())
            {
                if (Rank != Spec.ExpectedDims.size())
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "tensor shape rank mismatch in gguf artifact: " + Spec.Name
                    );
                }
                for (size_t Axis = 0u; Axis < Rank; ++Axis)
                {
                    if (Spec.ExpectedDims[Axis] >= 0 &&
                        static_cast<int64_t>(Found->dims[Axis]) != Spec.ExpectedDims[Axis])
                    {
                        return synop::ErrorInfo::make(
                            SYNOP_ERR_INVALID_ARG,
                            "tensor shape dimension mismatch in gguf artifact: " + Spec.Name
                        );
                    }
                }
            }

            if (Spec.ExpectedNumel.has_value() && Numel != Spec.ExpectedNumel.value())
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG,
                    "tensor element count mismatch in gguf artifact: " + Spec.Name
                );
            }

            if (Spec.bRequireFinite && bCheckF32Finite && Found->ggml_type == Consts.f32)
            {
                auto BytesRes = File.tensor_bytes(Spec.Name);
                if (!BytesRes)
                {
                    return BytesRes.error();
                }
                std::vector<float> Values;
                if (!detail::DecodeLittleEndianF32Buffer(BytesRes.value(), Values) ||
                    Values.size() != Numel)
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "gguf F32 tensor byte length mismatch: " + Spec.Name
                    );
                }
                for (float Val : Values)
                {
                    if (!std::isfinite(Val))
                    {
                        return synop::ErrorInfo::make(
                            SYNOP_ERR_NON_FINITE,
                            "gguf F32 tensor contains non-finite value: " + Spec.Name
                        );
                    }
                }
            }
        }

        return {};
    }
};

/**
 * Snapshot metadata describing the active or retained artifact generation in `FSynopTrainedArtifactStore`.
 */
struct FSynopArtifactSlotInfo
{
    uint64_t Generation{0u};
    std::string VersionTag{};
    size_t TensorCount{0u};
    uint64_t LoadedAtNs{0u};
};

/**
 * UE5-friendly distribution store for offline-trained `.safetensors` and `.gguf` artifacts.
 *
 * Supports loading from disk or in-memory Pak/Asset byte spans, verifying manifests & finite
 * invariants before cutover, and coordinating zero-downtime weight hot-swaps and rollback via
 * `synop::serve::WeightHotSwapCoordinator`.
 */
class FSynopTrainedArtifactStore
{
public:
    FSynopTrainedArtifactStore() noexcept = default;
    FSynopTrainedArtifactStore(FSynopTrainedArtifactStore&&) noexcept = default;
    FSynopTrainedArtifactStore& operator=(FSynopTrainedArtifactStore&&) noexcept = default;
    FSynopTrainedArtifactStore(const FSynopTrainedArtifactStore&) = delete;
    FSynopTrainedArtifactStore& operator=(const FSynopTrainedArtifactStore&) = delete;
    ~FSynopTrainedArtifactStore() noexcept { Shutdown(); }

    /**
     * Explicitly initializes the Rust `WeightHotSwapCoordinator` backing versioned cutovers.
     * Called lazily by load/hot-swap methods if not invoked ahead of time.
     */
    [[nodiscard]] synop::Expected<void> InitializeHotSwapCoordinator(
        std::string_view RuntimeConfigJson = detail::kDefaultHotSwapRuntimeConfigJson,
        uint64_t Seed = 42u,
        uint32_t MaxResidentAdapters = 16u
    )
    {
        auto BundleRes = synop::serve::ServingRuntimeBundle::from_hf_json(
            RuntimeConfigJson,
            Seed,
            MaxResidentAdapters
        );
        if (!BundleRes)
        {
            return BundleRes.error();
        }
        auto CoordRes = synop::serve::WeightHotSwapCoordinator::create(BundleRes.value());
        if (!CoordRes)
        {
            return CoordRes.error();
        }
        HotSwapRuntimeBundle_ = std::move(BundleRes.value());
        HotSwapCoordinator_ = std::move(CoordRes.value());
        return {};
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadSafetensorsFromFile(
        std::string_view Path,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        auto BundleRes = synop::io::load_safetensors(Path);
        if (!BundleRes)
        {
            return BundleRes.error();
        }
        return InstallInitialSafetensors(std::move(BundleRes.value()), Manifest, VersionTag);
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadSafetensorsFromMemory(
        std::span<const uint8_t> Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.empty())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "safetensors buffer must be non-empty");
        }
        auto BundleRes = synop::io::deserialize_safetensors(Bytes);
        if (!BundleRes)
        {
            return BundleRes.error();
        }
        return InstallInitialSafetensors(std::move(BundleRes.value()), Manifest, VersionTag);
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadSafetensorsFromMemory(
        const TArrayView<const uint8_t>& Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.Num() <= 0 || Bytes.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "safetensors TArrayView is empty or null");
        }
        return LoadSafetensorsFromMemory(
            std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num())),
            Manifest,
            VersionTag
        );
    }

    /**
     * Validates a candidate `.safetensors` buffer before atomically cutting over to the new weights
     * while retaining the previous generation for instant zero-downtime rollback.
     */
    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapSafetensorsFromMemory(
        std::span<const uint8_t> Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (!ActiveSafetensors_.valid())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "cannot hot-swap safetensors before an initial model artifact is loaded"
            );
        }
        if (Bytes.empty())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "safetensors buffer must be non-empty");
        }

        auto CandidateRes = synop::io::deserialize_safetensors(Bytes);
        if (!CandidateRes)
        {
            return CandidateRes.error();
        }
        return ExecuteSafetensorsHotSwap(std::move(CandidateRes.value()), Manifest, VersionTag);
    }

    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapSafetensorsFromMemory(
        const TArrayView<const uint8_t>& Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.Num() <= 0 || Bytes.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "safetensors TArrayView is empty or null");
        }
        return HotSwapSafetensorsFromMemory(
            std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num())),
            Manifest,
            VersionTag
        );
    }

    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapSafetensorsFromFile(
        std::string_view Path,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (!ActiveSafetensors_.valid())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "cannot hot-swap safetensors before an initial model artifact is loaded"
            );
        }
        auto CandidateRes = synop::io::load_safetensors(Path);
        if (!CandidateRes)
        {
            return CandidateRes.error();
        }
        return ExecuteSafetensorsHotSwap(std::move(CandidateRes.value()), Manifest, VersionTag);
    }

    /**
     * Commits the currently active generation and releases retained rollback weights.
     */
    [[nodiscard]] synop::Expected<void> CommitHotSwap() noexcept
    {
        if (!HotSwapCoordinator_.valid() || ActiveInfo_.Generation == 0u)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "hot-swap coordinator is not initialized");
        }
        auto Res = HotSwapCoordinator_.commit_cutover(ActiveInfo_.Generation);
        if (!Res)
        {
            return Res.error();
        }
        PreviousSafetensors_.reset();
        PreviousGguf_.reset();
        PreviousInfo_.reset();
        return {};
    }

    /**
     * Atomically rolls back to the retained previous `.safetensors` generation.
     */
    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> RollbackHotSwap() noexcept
    {
        if (!HotSwapCoordinator_.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "hot-swap coordinator is not initialized");
        }
        if (!PreviousSafetensors_.valid() || !PreviousInfo_.has_value())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "no retained previous artifact for rollback");
        }

        auto ReceiptRes = HotSwapCoordinator_.rollback_cutover();
        if (!ReceiptRes)
        {
            return ReceiptRes.error();
        }

        ActiveSafetensors_ = std::move(PreviousSafetensors_);
        PreviousSafetensors_.reset();
        ActiveInfo_ = std::move(PreviousInfo_.value());
        ActiveInfo_.Generation = ReceiptRes.value().active_gen;
        PreviousInfo_.reset();
        return ReceiptRes.value();
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadGgufFromFile(
        std::string_view Path,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        auto FileRes = synop::io::GgufFile::load(Path);
        if (!FileRes)
        {
            return FileRes.error();
        }
        return InstallGguf(std::move(FileRes.value()), Manifest, VersionTag);
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadGgufFromMemory(
        std::span<const uint8_t> Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.empty())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gguf buffer must be non-empty");
        }
        auto FileRes = synop::io::GgufFile::parse(Bytes);
        if (!FileRes)
        {
            return FileRes.error();
        }
        return InstallGguf(std::move(FileRes.value()), Manifest, VersionTag);
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> LoadGgufFromMemory(
        const TArrayView<const uint8_t>& Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.Num() <= 0 || Bytes.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "gguf TArrayView is empty or null");
        }
        return LoadGgufFromMemory(
            std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num())),
            Manifest,
            VersionTag
        );
    }

    /**
     * Unpacks a dense F32 tensor from a parsed `GgufFile` into a proven-finite `TypedTensor<FiniteState>`.
     */
    [[nodiscard]] static synop::Expected<synop::TypedTensor<synop::FiniteState>> ExtractGgufF32Tensor(
        const synop::io::GgufFile& File,
        std::string_view TensorName
    )
    {
        if (!File.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "GgufFile handle is null");
        }
        auto CountRes = File.tensor_count();
        if (!CountRes)
        {
            return CountRes.error();
        }
        auto ConstsRes = synop::io::ggml_constants();
        if (!ConstsRes)
        {
            return ConstsRes.error();
        }

        std::optional<SynopGgufTensorInfo> FoundInfo;
        for (size_t Idx = 0u; Idx < CountRes.value(); ++Idx)
        {
            auto InfoRes = File.tensor_info_at(Idx);
            if (!InfoRes)
            {
                return InfoRes.error();
            }
            if (synop::io::tensor_name_view(InfoRes.value()) == TensorName)
            {
                FoundInfo = InfoRes.value();
                break;
            }
        }
        if (!FoundInfo.has_value())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "tensor not found in gguf file: " + std::string(TensorName)
            );
        }
        if (FoundInfo->ggml_type != ConstsRes.value().f32)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "ExtractGgufF32Tensor requires GGML_TYPE_F32 tensor: " + std::string(TensorName)
            );
        }

        const size_t Rank = static_cast<size_t>(FoundInfo->rank);
        std::vector<int64_t> Dims;
        Dims.reserve(Rank);
        size_t Numel = (Rank > 0u) ? 1u : 0u;
        for (size_t Axis = 0u; Axis < Rank; ++Axis)
        {
            Dims.push_back(static_cast<int64_t>(FoundInfo->dims[Axis]));
            Numel *= static_cast<size_t>(FoundInfo->dims[Axis]);
        }

        auto BytesRes = File.tensor_bytes(TensorName);
        if (!BytesRes)
        {
            return BytesRes.error();
        }
        std::vector<float> Values;
        if (!detail::DecodeLittleEndianF32Buffer(BytesRes.value(), Values) || Values.size() != Numel)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "gguf F32 payload size does not match tensor dimensions"
            );
        }

        return synop::TypedTensor<synop::FiniteState>::from_f32_finite(Values, Dims);
    }

    void Shutdown() noexcept
    {
        ActiveSafetensors_.reset();
        PreviousSafetensors_.reset();
        ActiveGguf_.reset();
        PreviousGguf_.reset();
        HotSwapCoordinator_.reset();
        HotSwapRuntimeBundle_.reset();
        ActiveInfo_ = FSynopArtifactSlotInfo{};
        PreviousInfo_.reset();
        GgufInfo_ = FSynopArtifactSlotInfo{};
    }

    [[nodiscard]] bool HasSafetensors() const noexcept { return ActiveSafetensors_.valid(); }
    [[nodiscard]] const synop::io::SafetensorsBundle& ActiveSafetensors() const noexcept
    {
        return ActiveSafetensors_;
    }
    [[nodiscard]] bool HasGguf() const noexcept { return ActiveGguf_.valid(); }
    [[nodiscard]] const synop::io::GgufFile& ActiveGguf() const noexcept { return ActiveGguf_; }
    [[nodiscard]] uint64_t ActiveGeneration() const noexcept { return ActiveInfo_.Generation; }
    [[nodiscard]] const FSynopArtifactSlotInfo& ActiveInfo() const noexcept { return ActiveInfo_; }
    [[nodiscard]] const FSynopArtifactSlotInfo& ActiveGgufInfo() const noexcept { return GgufInfo_; }
    [[nodiscard]] bool CanRollback() const noexcept
    {
        return PreviousSafetensors_.valid() && PreviousInfo_.has_value() && HotSwapCoordinator_.valid();
    }
    [[nodiscard]] const synop::serve::WeightHotSwapCoordinator& HotSwapCoordinator() const noexcept
    {
        return HotSwapCoordinator_;
    }

private:
    [[nodiscard]] synop::Expected<void> EnsureCoordinatorInitialized()
    {
        if (HotSwapCoordinator_.valid())
        {
            return {};
        }
        return InitializeHotSwapCoordinator();
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> InstallInitialSafetensors(
        synop::io::SafetensorsBundle&& Candidate,
        const FSynopArtifactManifest* Manifest,
        std::string_view VersionTag
    )
    {
        if (Manifest != nullptr)
        {
            auto ValidRes = Manifest->ValidateSafetensors(Candidate);
            if (!ValidRes)
            {
                return ValidRes.error();
            }
        }
        auto CoordInit = EnsureCoordinatorInitialized();
        if (!CoordInit)
        {
            return CoordInit.error();
        }
        auto GenRes = HotSwapCoordinator_.current_weight_gen();
        if (!GenRes)
        {
            return GenRes.error();
        }
        auto CountRes = Candidate.len();
        if (!CountRes)
        {
            return CountRes.error();
        }

        PreviousSafetensors_.reset();
        PreviousInfo_.reset();
        ActiveSafetensors_ = std::move(Candidate);
        ActiveInfo_.Generation = GenRes.value();
        ActiveInfo_.VersionTag = std::string(VersionTag);
        ActiveInfo_.TensorCount = CountRes.value();
        ActiveInfo_.LoadedAtNs = synop::serve::monotonic_now_ns();
        return ActiveInfo_;
    }

    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> ExecuteSafetensorsHotSwap(
        synop::io::SafetensorsBundle&& Candidate,
        const FSynopArtifactManifest* Manifest,
        std::string_view VersionTag
    )
    {
        if (Manifest != nullptr)
        {
            auto ValidRes = Manifest->ValidateSafetensors(Candidate);
            if (!ValidRes)
            {
                return ValidRes.error();
            }
        }
        auto CoordInit = EnsureCoordinatorInitialized();
        if (!CoordInit)
        {
            return CoordInit.error();
        }
        auto CountRes = Candidate.len();
        if (!CountRes)
        {
            return CountRes.error();
        }

        const std::optional<uint64_t> ExpectedPrevGen =
            (ActiveInfo_.Generation > 0u) ? std::optional<uint64_t>(ActiveInfo_.Generation) : std::nullopt;
        auto ReceiptRes = HotSwapCoordinator_.push_cutover(HotSwapRuntimeBundle_, ExpectedPrevGen);
        if (!ReceiptRes)
        {
            return ReceiptRes.error();
        }

        PreviousSafetensors_ = std::move(ActiveSafetensors_);
        PreviousInfo_ = ActiveInfo_;
        ActiveSafetensors_ = std::move(Candidate);
        ActiveInfo_.Generation = ReceiptRes.value().active_gen;
        ActiveInfo_.VersionTag = std::string(VersionTag);
        ActiveInfo_.TensorCount = CountRes.value();
        ActiveInfo_.LoadedAtNs = synop::serve::monotonic_now_ns();
        return ReceiptRes.value();
    }

    [[nodiscard]] synop::Expected<FSynopArtifactSlotInfo> InstallGguf(
        synop::io::GgufFile&& Candidate,
        const FSynopArtifactManifest* Manifest,
        std::string_view VersionTag
    )
    {
        if (Manifest != nullptr)
        {
            auto ValidRes = Manifest->ValidateGguf(Candidate);
            if (!ValidRes)
            {
                return ValidRes.error();
            }
        }
        auto CountRes = Candidate.tensor_count();
        if (!CountRes)
        {
            return CountRes.error();
        }
        PreviousGguf_ = std::move(ActiveGguf_);
        ActiveGguf_ = std::move(Candidate);
        GgufInfo_.Generation += 1u;
        GgufInfo_.VersionTag = std::string(VersionTag);
        GgufInfo_.TensorCount = CountRes.value();
        GgufInfo_.LoadedAtNs = synop::serve::monotonic_now_ns();
        return GgufInfo_;
    }

    synop::serve::ServingRuntimeBundle HotSwapRuntimeBundle_{};
    synop::serve::WeightHotSwapCoordinator HotSwapCoordinator_{};
    synop::io::SafetensorsBundle ActiveSafetensors_{};
    synop::io::SafetensorsBundle PreviousSafetensors_{};
    synop::io::GgufFile ActiveGguf_{};
    synop::io::GgufFile PreviousGguf_{};
    FSynopArtifactSlotInfo ActiveInfo_{};
    std::optional<FSynopArtifactSlotInfo> PreviousInfo_{std::nullopt};
    FSynopArtifactSlotInfo GgufInfo_{};
};

/**
 * Hidden-layer activation applied between linear projections in `FSynopLinearPolicyModel`.
 */
enum class ESynopPolicyActivation : uint32_t
{
    Relu = static_cast<uint32_t>(synop::compute::ActivationOp::Relu),
    Gelu = static_cast<uint32_t>(synop::compute::ActivationOp::Gelu),
    Silu = static_cast<uint32_t>(synop::compute::ActivationOp::Silu),
    Tanh = static_cast<uint32_t>(synop::compute::ActivationOp::Tanh),
};

/**
 * Ready-to-use UE5 inference wrapper for offline-trained 2-layer MLP policies or classifiers
 * exported from Python/Rust as `.safetensors`.
 *
 * Expected tensor layout (PyTorch `nn.Linear` row-major convention):
 * - Required: `w1` `[HiddenDim, ObsDim]`, `b1` `[HiddenDim]`, `w2` `[ActionDim, HiddenDim]`, `b2` `[ActionDim]`
 * - Optional observation normalization: `obs_mean` `[ObsDim]`, `obs_inv_std` `[ObsDim]`
 * - Optional LoRA output adapter: `lora_a` `[LoraRank, HiddenDim]`, `lora_b` `[ActionDim, LoraRank]`,
 *   optional scalar `lora_scale` `[1]` (defaults to `1.0f`)
 */
class FSynopLinearPolicyModel
{
public:
    FSynopLinearPolicyModel() noexcept = default;
    FSynopLinearPolicyModel(FSynopLinearPolicyModel&&) noexcept = default;
    FSynopLinearPolicyModel& operator=(FSynopLinearPolicyModel&&) noexcept = default;
    FSynopLinearPolicyModel(const FSynopLinearPolicyModel&) = delete;
    FSynopLinearPolicyModel& operator=(const FSynopLinearPolicyModel&) = delete;
    ~FSynopLinearPolicyModel() noexcept { Shutdown(); }

    /**
     * Builds a strict `FSynopArtifactManifest` matching this 2-layer MLP weight schema.
     */
    [[nodiscard]] static FSynopArtifactManifest BuildManifest(
        size_t ObsDim,
        size_t HiddenDim,
        size_t ActionDim,
        bool bRequireObsNorm = false,
        bool bRequireLora = false,
        std::string_view ModelName = "synop_linear_policy",
        std::string_view VersionTag = "v1"
    )
    {
        FSynopArtifactManifest Manifest{};
        Manifest.ModelName = std::string(ModelName);
        Manifest.VersionTag = std::string(VersionTag);
        Manifest.AddTensor(FSynopTensorSpec::Exact("w1", {static_cast<int64_t>(HiddenDim), static_cast<int64_t>(ObsDim)}, true));
        Manifest.AddTensor(FSynopTensorSpec::WithNumel("b1", HiddenDim, true));
        Manifest.AddTensor(FSynopTensorSpec::Exact("w2", {static_cast<int64_t>(ActionDim), static_cast<int64_t>(HiddenDim)}, true));
        Manifest.AddTensor(FSynopTensorSpec::WithNumel("b2", ActionDim, true));
        Manifest.AddTensor(FSynopTensorSpec::WithNumel("obs_mean", ObsDim, bRequireObsNorm));
        Manifest.AddTensor(FSynopTensorSpec::WithNumel("obs_inv_std", ObsDim, bRequireObsNorm));
        Manifest.AddTensor(FSynopTensorSpec::WithRank("lora_a", 2u, bRequireLora));
        Manifest.AddTensor(FSynopTensorSpec::WithRank("lora_b", 2u, bRequireLora));
        Manifest.AddTensor(FSynopTensorSpec::WithNumel("lora_scale", 1u, false));
        return Manifest;
    }

    void SetActivation(ESynopPolicyActivation InActivation) noexcept { Activation_ = InActivation; }
    [[nodiscard]] ESynopPolicyActivation Activation() const noexcept { return Activation_; }

    [[nodiscard]] synop::Expected<void> LoadFromBundle(
        const synop::io::SafetensorsBundle& Bundle,
        const FSynopArtifactManifest* Manifest = nullptr
    )
    {
        if (Manifest != nullptr)
        {
            auto ValidRes = Manifest->ValidateSafetensors(Bundle);
            if (!ValidRes)
            {
                return ValidRes.error();
            }
        }
        auto WeightsRes = ParseWeightsFromBundle(Bundle);
        if (!WeightsRes)
        {
            return WeightsRes.error();
        }
        PreviousWeights_.reset();
        ActiveWeights_ = std::move(WeightsRes.value());
        return {};
    }

    [[nodiscard]] synop::Expected<void> LoadFromFile(
        std::string_view Path,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        auto SlotRes = Store_.LoadSafetensorsFromFile(Path, Manifest, VersionTag);
        if (!SlotRes)
        {
            return SlotRes.error();
        }
        auto WeightsRes = ParseWeightsFromBundle(Store_.ActiveSafetensors());
        if (!WeightsRes)
        {
            return WeightsRes.error();
        }
        PreviousWeights_.reset();
        ActiveWeights_ = std::move(WeightsRes.value());
        return {};
    }

    [[nodiscard]] synop::Expected<void> LoadFromMemory(
        std::span<const uint8_t> Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        auto SlotRes = Store_.LoadSafetensorsFromMemory(Bytes, Manifest, VersionTag);
        if (!SlotRes)
        {
            return SlotRes.error();
        }
        auto WeightsRes = ParseWeightsFromBundle(Store_.ActiveSafetensors());
        if (!WeightsRes)
        {
            return WeightsRes.error();
        }
        PreviousWeights_.reset();
        ActiveWeights_ = std::move(WeightsRes.value());
        return {};
    }

    [[nodiscard]] synop::Expected<void> LoadFromMemory(
        const TArrayView<const uint8_t>& Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.Num() <= 0 || Bytes.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "model TArrayView is empty or null");
        }
        return LoadFromMemory(
            std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num())),
            Manifest,
            VersionTag
        );
    }

    /**
     * Atomically hot-swaps policy weights from a new `.safetensors` memory buffer.
     * On manifest, shape, or non-finite error, the previously active weights stay live untouched.
     */
    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapFromMemory(
        std::span<const uint8_t> Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (!ActiveWeights_.has_value() || !Store_.HasSafetensors())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "cannot hot-swap policy before an initial model has been loaded"
            );
        }

        // Pre-validate bundle parsing & tensor shapes before touching live weights or coordinator.
        auto PreviewBundle = synop::io::deserialize_safetensors(Bytes);
        if (!PreviewBundle)
        {
            return PreviewBundle.error();
        }
        if (Manifest != nullptr)
        {
            auto ValidRes = Manifest->ValidateSafetensors(PreviewBundle.value());
            if (!ValidRes)
            {
                return ValidRes.error();
            }
        }
        auto CandidateWeights = ParseWeightsFromBundle(PreviewBundle.value());
        if (!CandidateWeights)
        {
            return CandidateWeights.error();
        }

        auto ReceiptRes = Store_.HotSwapSafetensorsFromMemory(Bytes, Manifest, VersionTag);
        if (!ReceiptRes)
        {
            return ReceiptRes.error();
        }

        PreviousWeights_ = std::move(ActiveWeights_);
        ActiveWeights_ = std::move(CandidateWeights.value());
        return ReceiptRes.value();
    }

    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapFromMemory(
        const TArrayView<const uint8_t>& Bytes,
        const FSynopArtifactManifest* Manifest = nullptr,
        std::string_view VersionTag = {}
    )
    {
        if (Bytes.Num() <= 0 || Bytes.GetData() == nullptr)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "model TArrayView is empty or null");
        }
        return HotSwapFromMemory(
            std::span<const uint8_t>(Bytes.GetData(), static_cast<size_t>(Bytes.Num())),
            Manifest,
            VersionTag
        );
    }

    [[nodiscard]] synop::Expected<void> CommitHotSwap() noexcept
    {
        auto Res = Store_.CommitHotSwap();
        if (!Res)
        {
            return Res.error();
        }
        PreviousWeights_.reset();
        return {};
    }

    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> Rollback() noexcept
    {
        if (!PreviousWeights_.has_value())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "no retained policy weights for rollback");
        }
        auto ReceiptRes = Store_.RollbackHotSwap();
        if (!ReceiptRes)
        {
            return ReceiptRes.error();
        }
        ActiveWeights_ = std::move(PreviousWeights_);
        PreviousWeights_.reset();
        return ReceiptRes.value();
    }

    /**
     * Runs real-time forward inference on a single or batched UE5 observation view (`[ObsDim]` or
     * `[Batch * ObsDim]`) and writes finite raw logits (`[Batch * ActionDim]`) into `OutLogits`.
     */
    [[nodiscard]] synop::Expected<void> InferLogits(
        const TArrayView<const float>& Obs,
        TArray<float>& OutLogits
    ) const noexcept
    {
        auto LogitsRes = ForwardLogitsFromView(Obs);
        if (!LogitsRes)
        {
            return LogitsRes.error();
        }
        return CopyF32ToTArray(LogitsRes.value(), OutLogits);
    }

    /**
     * Runs forward inference and applies SynOP `softmax()` to produce normalized action probabilities.
     */
    [[nodiscard]] synop::Expected<void> InferProbabilities(
        const TArrayView<const float>& Obs,
        TArray<float>& OutProbs
    ) const noexcept
    {
        auto LogitsRes = ForwardLogitsFromView(Obs);
        if (!LogitsRes)
        {
            return LogitsRes.error();
        }
        auto ProbsRes = LogitsRes.value().softmax();
        if (!ProbsRes)
        {
            return ProbsRes.error();
        }
        auto FiniteRes = ProbsRes.value().assert_finite();
        if (!FiniteRes)
        {
            return FiniteRes.error();
        }
        return CopyF32ToTArray(ProbsRes.value(), OutProbs);
    }

    /**
     * Runs probability inference directly from a proven-finite `TypedTensor<FiniteState>` (e.g., an
     * NCHW image tensor produced by `Bgra8PixelsToNchwF32`), flattening to `[1, ObsDim]`.
     */
    [[nodiscard]] synop::Expected<void> InferProbabilitiesTensor(
        const synop::TypedTensor<synop::FiniteState>& InputTensor,
        TArray<float>& OutProbs
    ) const noexcept
    {
        TArray<float> FlatObs;
        auto CopyRes = CopyF32ToTArray(InputTensor, FlatObs);
        if (!CopyRes)
        {
            return CopyRes.error();
        }
        return InferProbabilities(TArrayView<const float>(FlatObs), OutProbs);
    }

    void Shutdown() noexcept
    {
        ActiveWeights_.reset();
        PreviousWeights_.reset();
        Store_.Shutdown();
    }

    [[nodiscard]] bool IsLoaded() const noexcept { return ActiveWeights_.has_value(); }
    [[nodiscard]] size_t ObsDim() const noexcept { return ActiveWeights_ ? ActiveWeights_->ObsDim : 0u; }
    [[nodiscard]] size_t HiddenDim() const noexcept { return ActiveWeights_ ? ActiveWeights_->HiddenDim : 0u; }
    [[nodiscard]] size_t ActionDim() const noexcept { return ActiveWeights_ ? ActiveWeights_->ActionDim : 0u; }
    [[nodiscard]] bool HasObsNorm() const noexcept
    {
        return ActiveWeights_ && ActiveWeights_->ObsMean.has_value() && ActiveWeights_->ObsInvStd.has_value();
    }
    [[nodiscard]] bool HasLora() const noexcept
    {
        return ActiveWeights_ && ActiveWeights_->LoraA.has_value() && ActiveWeights_->LoraB.has_value();
    }
    [[nodiscard]] size_t LoraRank() const noexcept { return ActiveWeights_ ? ActiveWeights_->LoraRank : 0u; }
    [[nodiscard]] float LoraScale() const noexcept { return ActiveWeights_ ? ActiveWeights_->LoraScale : 1.0f; }
    [[nodiscard]] uint64_t ActiveGeneration() const noexcept { return Store_.ActiveGeneration(); }
    [[nodiscard]] bool CanRollback() const noexcept { return PreviousWeights_.has_value() && Store_.CanRollback(); }
    [[nodiscard]] const FSynopTrainedArtifactStore& Store() const noexcept { return Store_; }

private:
    struct FPolicyWeights
    {
        synop::Tensor W1{};
        synop::Tensor B1{};
        synop::Tensor W2{};
        synop::Tensor B2{};
        std::optional<synop::Tensor> ObsMean{std::nullopt};
        std::optional<synop::Tensor> ObsInvStd{std::nullopt};
        std::optional<synop::Tensor> LoraA{std::nullopt};
        std::optional<synop::Tensor> LoraB{std::nullopt};
        std::optional<synop::Tensor> LoraScaleTensor{std::nullopt};
        size_t ObsDim{0u};
        size_t HiddenDim{0u};
        size_t ActionDim{0u};
        size_t LoraRank{0u};
        float LoraScale{1.0f};
    };

    [[nodiscard]] static synop::Expected<FPolicyWeights> ParseWeightsFromBundle(
        const synop::io::SafetensorsBundle& Bundle
    )
    {
        if (!Bundle.valid())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_NULL_POINTER, "SafetensorsBundle handle is null");
        }

        auto W1Res = Bundle.get_tensor("w1");
        if (!W1Res) return W1Res.error();
        auto B1Res = Bundle.get_tensor("b1");
        if (!B1Res) return B1Res.error();
        auto W2Res = Bundle.get_tensor("w2");
        if (!W2Res) return W2Res.error();
        auto B2Res = Bundle.get_tensor("b2");
        if (!B2Res) return B2Res.error();

        // Finite-verify all required weights before activating.
        if (auto F = W1Res.value().assert_finite(); !F) return F.error();
        if (auto F = B1Res.value().assert_finite(); !F) return F.error();
        if (auto F = W2Res.value().assert_finite(); !F) return F.error();
        if (auto F = B2Res.value().assert_finite(); !F) return F.error();

        auto W1ShapeRes = W1Res.value().shape();
        if (!W1ShapeRes) return W1ShapeRes.error();
        auto W2ShapeRes = W2Res.value().shape();
        if (!W2ShapeRes) return W2ShapeRes.error();

        if (W1ShapeRes.value().size() != 2u || W2ShapeRes.value().size() != 2u)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "w1 and w2 must be rank-2 [Out, In] tensors");
        }

        const int64_t HiddenDim = W1ShapeRes.value()[0];
        const int64_t ObsDim = W1ShapeRes.value()[1];
        const int64_t ActionDim = W2ShapeRes.value()[0];
        const int64_t W2InDim = W2ShapeRes.value()[1];

        if (HiddenDim <= 0 || ObsDim <= 0 || ActionDim <= 0 || W2InDim != HiddenDim)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "w1 [Hidden, Obs] and w2 [Action, Hidden] dimensions are incompatible"
            );
        }

        auto B1Numel = B1Res.value().numel();
        if (!B1Numel) return B1Numel.error();
        auto B2Numel = B2Res.value().numel();
        if (!B2Numel) return B2Numel.error();
        if (B1Numel.value() != static_cast<size_t>(HiddenDim) ||
            B2Numel.value() != static_cast<size_t>(ActionDim))
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "b1/b2 element counts do not match w1/w2");
        }

        FPolicyWeights Weights{};
        Weights.W1 = std::move(W1Res.value());
        Weights.B1 = std::move(B1Res.value());
        Weights.W2 = std::move(W2Res.value());
        Weights.B2 = std::move(B2Res.value());
        Weights.ObsDim = static_cast<size_t>(ObsDim);
        Weights.HiddenDim = static_cast<size_t>(HiddenDim);
        Weights.ActionDim = static_cast<size_t>(ActionDim);

        // Optional observation normalization (`obs_mean` + `obs_inv_std`).
        synop::Tensor OptMean{};
        synop::Tensor OptInvStd{};
        auto HasMean = detail::TryGetBundleTensor(Bundle, "obs_mean", OptMean);
        if (!HasMean) return HasMean.error();
        auto HasInvStd = detail::TryGetBundleTensor(Bundle, "obs_inv_std", OptInvStd);
        if (!HasInvStd) return HasInvStd.error();

        if (HasMean.value() != HasInvStd.value())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "obs_mean and obs_inv_std must either both be present or both be omitted"
            );
        }
        if (HasMean.value())
        {
            if (auto F = OptMean.assert_finite(); !F) return F.error();
            if (auto F = OptInvStd.assert_finite(); !F) return F.error();
            auto MeanN = OptMean.numel();
            auto InvN = OptInvStd.numel();
            if (!MeanN) return MeanN.error();
            if (!InvN) return InvN.error();
            if (MeanN.value() != Weights.ObsDim || InvN.value() != Weights.ObsDim)
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG,
                    "obs_mean/obs_inv_std length must match ObsDim"
                );
            }
            Weights.ObsMean = std::move(OptMean);
            Weights.ObsInvStd = std::move(OptInvStd);
        }

        // Optional output-layer LoRA adapter (`lora_a` [Rank, Hidden], `lora_b` [Action, Rank], `lora_scale` [1]).
        synop::Tensor OptLoraA{};
        synop::Tensor OptLoraB{};
        auto HasLoraA = detail::TryGetBundleTensor(Bundle, "lora_a", OptLoraA);
        if (!HasLoraA) return HasLoraA.error();
        auto HasLoraB = detail::TryGetBundleTensor(Bundle, "lora_b", OptLoraB);
        if (!HasLoraB) return HasLoraB.error();

        if (HasLoraA.value() != HasLoraB.value())
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "lora_a and lora_b must either both be present or both be omitted"
            );
        }
        if (HasLoraA.value())
        {
            if (auto F = OptLoraA.assert_finite(); !F) return F.error();
            if (auto F = OptLoraB.assert_finite(); !F) return F.error();
            auto AShape = OptLoraA.shape();
            auto BShape = OptLoraB.shape();
            if (!AShape) return AShape.error();
            if (!BShape) return BShape.error();
            if (AShape.value().size() != 2u || BShape.value().size() != 2u ||
                AShape.value()[1] != HiddenDim || BShape.value()[0] != ActionDim ||
                AShape.value()[0] <= 0 || AShape.value()[0] != BShape.value()[1])
            {
                return synop::ErrorInfo::make(
                    SYNOP_ERR_INVALID_ARG,
                    "lora_a [Rank, Hidden] and lora_b [Action, Rank] shapes do not match w2"
                );
            }
            Weights.LoraRank = static_cast<size_t>(AShape.value()[0]);
            Weights.LoraA = std::move(OptLoraA);
            Weights.LoraB = std::move(OptLoraB);

            synop::Tensor OptScale{};
            auto HasScale = detail::TryGetBundleTensor(Bundle, "lora_scale", OptScale);
            if (!HasScale) return HasScale.error();
            if (HasScale.value())
            {
                if (auto F = OptScale.assert_finite(); !F) return F.error();
                auto ScaleVec = OptScale.to_vec_f32();
                if (!ScaleVec) return ScaleVec.error();
                if (ScaleVec.value().size() != 1u)
                {
                    return synop::ErrorInfo::make(
                        SYNOP_ERR_INVALID_ARG,
                        "lora_scale must be a 1-element scalar tensor"
                    );
                }
                Weights.LoraScale = ScaleVec.value()[0];
                Weights.LoraScaleTensor = std::move(OptScale);
            }
        }

        return Weights;
    }

    [[nodiscard]] synop::Expected<synop::Tensor> ForwardLogitsFromView(
        const TArrayView<const float>& Obs
    ) const noexcept
    {
        if (!ActiveWeights_.has_value())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "FSynopLinearPolicyModel is not loaded");
        }
        const FPolicyWeights& W = ActiveWeights_.value();

        if (Obs.Num() <= 0)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "observation buffer must be non-empty");
        }
        const size_t Count = static_cast<size_t>(Obs.Num());
        if ((Count % W.ObsDim) != 0u)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "observation length must be an exact multiple of ObsDim"
            );
        }
        const int64_t Batch = static_cast<int64_t>(Count / W.ObsDim);
        const std::array<int64_t, 2> InputDims = {Batch, static_cast<int64_t>(W.ObsDim)};

        auto FiniteObsRes = FromTArrayViewFinite(Obs, InputDims);
        if (!FiniteObsRes)
        {
            return FiniteObsRes.error();
        }
        synop::Tensor X = std::move(FiniteObsRes.value()).into_untyped();

        if (W.ObsMean.has_value() && W.ObsInvStd.has_value())
        {
            auto Centered = synop::compute::binary_broadcast(
                X,
                W.ObsMean.value(),
                synop::compute::BinaryOp::Sub
            );
            if (!Centered) return Centered.error();
            auto Normed = synop::compute::binary_broadcast(
                Centered.value(),
                W.ObsInvStd.value(),
                synop::compute::BinaryOp::Mul
            );
            if (!Normed) return Normed.error();
            X = std::move(Normed.value());
        }

        // Layer 1: h = Activation(X @ W1^T + b1)
        auto H1Lin = X.matmul(W.W1, true);
        if (!H1Lin) return H1Lin.error();
        auto H1Biased = synop::compute::binary_broadcast(
            H1Lin.value(),
            W.B1,
            synop::compute::BinaryOp::Add
        );
        if (!H1Biased) return H1Biased.error();
        auto H1Act = synop::compute::activation(
            H1Biased.value(),
            static_cast<synop::compute::ActivationOp>(Activation_)
        );
        if (!H1Act) return H1Act.error();

        // Layer 2: logits = h @ W2^T + b2
        auto OutLin = H1Act.value().matmul(W.W2, true);
        if (!OutLin) return OutLin.error();
        auto LogitsRes = synop::compute::binary_broadcast(
            OutLin.value(),
            W.B2,
            synop::compute::BinaryOp::Add
        );
        if (!LogitsRes) return LogitsRes.error();
        synop::Tensor Logits = std::move(LogitsRes.value());

        // Optional LoRA delta: logits += ((h @ LoraA^T) @ LoraB^T) * LoraScale
        if (W.LoraA.has_value() && W.LoraB.has_value())
        {
            auto LowRank = H1Act.value().matmul(W.LoraA.value(), true);
            if (!LowRank) return LowRank.error();
            auto Delta = LowRank.value().matmul(W.LoraB.value(), true);
            if (!Delta) return Delta.error();
            synop::Tensor ScaledDelta = std::move(Delta.value());
            if (W.LoraScaleTensor.has_value())
            {
                auto Scaled = synop::compute::binary_broadcast(
                    ScaledDelta,
                    W.LoraScaleTensor.value(),
                    synop::compute::BinaryOp::Mul
                );
                if (!Scaled) return Scaled.error();
                ScaledDelta = std::move(Scaled.value());
            }
            auto Merged = Logits.add_finite(ScaledDelta);
            if (!Merged) return Merged.error();
            Logits = std::move(Merged.value());
        }

        auto FiniteOut = Logits.assert_finite();
        if (!FiniteOut)
        {
            return FiniteOut.error();
        }
        return Logits;
    }

    FSynopTrainedArtifactStore Store_{};
    std::optional<FPolicyWeights> ActiveWeights_{std::nullopt};
    std::optional<FPolicyWeights> PreviousWeights_{std::nullopt};
    ESynopPolicyActivation Activation_{ESynopPolicyActivation::Relu};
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
