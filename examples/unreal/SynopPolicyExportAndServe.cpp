/* Standalone Unreal Engine 5 (UE 5.3+) C++20 E2E Example:
 * Offline Policy Export (.safetensors) -> Manifest Verification -> Real-Time Serving ->
 * Zero-Downtime Hot-Swap & Rollback.
 *
 * Compiles and executes under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`
 * against live `libsynop_ffi.so` using minimal UE5 `TArray` / `TArrayView` shims so developers
 * can run and verify the full workflow from CMake without launching the Unreal Editor.
 */

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// ============================================================================
// Minimal UE5 CoreMinimal.h Container Shims (for standalone CMake execution)
// ============================================================================
#ifndef __UNREAL__
struct FVector { double X{0.0}; double Y{0.0}; double Z{0.0}; };
struct FQuat { double X{0.0}; double Y{0.0}; double Z{0.0}; double W{1.0}; };
struct FMatrix { double M[4][4]{}; };
struct FColor { uint8_t B{0}; uint8_t G{0}; uint8_t R{0}; uint8_t A{255}; };

template <typename T>
class TArray
{
public:
    TArray() noexcept = default;
    explicit TArray(int32_t InitialCount) noexcept { SetNumUninitialized(InitialCount); }
    TArray(const T* Src, int32_t InCount) noexcept
    {
        if (InCount > 0 && Src != nullptr)
        {
            SetNumUninitialized(InCount);
            for (int32_t i = 0; i < InCount; ++i) Data_[i] = Src[i];
        }
    }
    ~TArray() noexcept { delete[] Data_; }
    TArray(const TArray&) = delete;
    TArray& operator=(const TArray&) = delete;
    TArray(TArray&& Other) noexcept
        : Data_(Other.Data_), Count_(Other.Count_), Capacity_(Other.Capacity_)
    {
        Other.Data_ = nullptr;
        Other.Count_ = 0;
        Other.Capacity_ = 0;
    }
    TArray& operator=(TArray&& Other) noexcept
    {
        if (this != &Other)
        {
            delete[] Data_;
            Data_ = Other.Data_;
            Count_ = Other.Count_;
            Capacity_ = Other.Capacity_;
            Other.Data_ = nullptr;
            Other.Count_ = 0;
            Other.Capacity_ = 0;
        }
        return *this;
    }
    void SetNumUninitialized(int32_t NewNum) noexcept
    {
        if (NewNum <= 0)
        {
            Count_ = 0;
            return;
        }
        if (NewNum > Capacity_)
        {
            T* NewBuf = new T[static_cast<size_t>(NewNum)];
            const int32_t CopyCount = (Count_ < NewNum) ? Count_ : NewNum;
            for (int32_t i = 0; i < CopyCount; ++i) NewBuf[i] = Data_[i];
            delete[] Data_;
            Data_ = NewBuf;
            Capacity_ = NewNum;
        }
        Count_ = NewNum;
    }
    [[nodiscard]] T* GetData() noexcept { return Data_; }
    [[nodiscard]] const T* GetData() const noexcept { return Data_; }
    [[nodiscard]] int32_t Num() const noexcept { return Count_; }
    [[nodiscard]] T& operator[](int32_t Idx) noexcept { return Data_[Idx]; }
    [[nodiscard]] const T& operator[](int32_t Idx) const noexcept { return Data_[Idx]; }

private:
    T* Data_{nullptr};
    int32_t Count_{0};
    int32_t Capacity_{0};
};

template <typename T>
class TArrayView
{
public:
    constexpr TArrayView() noexcept = default;
    constexpr TArrayView(T* InData, int32_t InNum) noexcept : Data_(InData), Count_(InNum) {}
    template <typename U>
    TArrayView(const TArray<U>& Arr) noexcept : Data_(Arr.GetData()), Count_(Arr.Num()) {}
    template <typename U>
    TArrayView(TArray<U>& Arr) noexcept : Data_(Arr.GetData()), Count_(Arr.Num()) {}
    [[nodiscard]] constexpr T* GetData() const noexcept { return Data_; }
    [[nodiscard]] constexpr int32_t Num() const noexcept { return Count_; }
    [[nodiscard]] constexpr T& operator[](int32_t Idx) const noexcept { return Data_[Idx]; }

private:
    T* Data_{nullptr};
    int32_t Count_{0};
};
#endif

#include "SynopModelDistribution.h"

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

#define REQUIRE_NEAR(a, b, tol)                                                            \
    do {                                                                                   \
        const double _a = static_cast<double>(a);                                          \
        const double _b = static_cast<double>(b);                                          \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {      \
            std::fprintf(                                                                  \
                stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, __LINE__, _a, _b, (tol)  \
            );                                                                             \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

constexpr size_t kObsDim = 4u;
constexpr size_t kHiddenDim = 6u;
constexpr size_t kActionDim = 3u;
constexpr size_t kLoraRank = 2u;

struct FOfflinePolicyParams
{
    std::vector<float> ObsMean;
    std::vector<float> ObsInvStd;
    std::vector<float> W1;        // [kHiddenDim, kObsDim]
    std::vector<float> B1;        // [kHiddenDim]
    std::vector<float> W2;        // [kActionDim, kHiddenDim]
    std::vector<float> B2;        // [kActionDim]
    std::vector<float> LoraA;     // [kLoraRank, kHiddenDim]
    std::vector<float> LoraB;     // [kActionDim, kLoraRank]
    float LoraScale{0.5f};
};

// Exact double-precision reference of the 2-layer ReLU MLP + ObsNorm + LoRA delta.
std::array<double, kActionDim> ReferenceForward(
    const FOfflinePolicyParams& P,
    const std::array<float, kObsDim>& Obs
) noexcept
{
    std::array<double, kObsDim> X{};
    for (size_t i = 0u; i < kObsDim; ++i)
    {
        X[i] = (static_cast<double>(Obs[i]) - static_cast<double>(P.ObsMean[i])) *
               static_cast<double>(P.ObsInvStd[i]);
    }

    std::array<double, kHiddenDim> H{};
    for (size_t h = 0u; h < kHiddenDim; ++h)
    {
        double Acc = static_cast<double>(P.B1[h]);
        for (size_t i = 0u; i < kObsDim; ++i)
        {
            Acc += X[i] * static_cast<double>(P.W1[h * kObsDim + i]);
        }
        H[h] = (Acc > 0.0) ? Acc : 0.0;
    }

    std::array<double, kLoraRank> LowRank{};
    for (size_t r = 0u; r < kLoraRank; ++r)
    {
        double Acc = 0.0;
        for (size_t h = 0u; h < kHiddenDim; ++h)
        {
            Acc += H[h] * static_cast<double>(P.LoraA[r * kHiddenDim + h]);
        }
        LowRank[r] = Acc;
    }

    std::array<double, kActionDim> Logits{};
    for (size_t a = 0u; a < kActionDim; ++a)
    {
        double Acc = static_cast<double>(P.B2[a]);
        for (size_t h = 0u; h < kHiddenDim; ++h)
        {
            Acc += H[h] * static_cast<double>(P.W2[a * kHiddenDim + h]);
        }
        double Delta = 0.0;
        for (size_t r = 0u; r < kLoraRank; ++r)
        {
            Delta += LowRank[r] * static_cast<double>(P.LoraB[a * kLoraRank + r]);
        }
        Logits[a] = Acc + Delta * static_cast<double>(P.LoraScale);
    }
    return Logits;
}

size_t ArgMax(const TArray<float>& Values) noexcept
{
    size_t BestIdx = 0u;
    float BestVal = Values[0];
    for (int32_t i = 1; i < Values.Num(); ++i)
    {
        if (Values[i] > BestVal)
        {
            BestVal = Values[i];
            BestIdx = static_cast<size_t>(i);
        }
    }
    return BestIdx;
}

std::vector<uint8_t> ExportPolicyToSafetensorsBytes(
    const FOfflinePolicyParams& P,
    std::string_view VersionTag,
    const char* OptionalDiskPath = nullptr
)
{
    const std::array<int64_t, 1> ObsDims = {static_cast<int64_t>(kObsDim)};
    const std::array<int64_t, 2> W1Dims = {static_cast<int64_t>(kHiddenDim), static_cast<int64_t>(kObsDim)};
    const std::array<int64_t, 1> B1Dims = {static_cast<int64_t>(kHiddenDim)};
    const std::array<int64_t, 2> W2Dims = {static_cast<int64_t>(kActionDim), static_cast<int64_t>(kHiddenDim)};
    const std::array<int64_t, 1> B2Dims = {static_cast<int64_t>(kActionDim)};
    const std::array<int64_t, 2> LoraADims = {static_cast<int64_t>(kLoraRank), static_cast<int64_t>(kHiddenDim)};
    const std::array<int64_t, 2> LoraBDims = {static_cast<int64_t>(kActionDim), static_cast<int64_t>(kLoraRank)};
    const std::array<int64_t, 1> ScaleDims = {1};
    const std::array<float, 1> ScaleArr = {P.LoraScale};

    auto TMean = synop::Tensor::from_f32_finite(P.ObsMean, ObsDims);
    auto TInv = synop::Tensor::from_f32_finite(P.ObsInvStd, ObsDims);
    auto TW1 = synop::Tensor::from_f32_finite(P.W1, W1Dims);
    auto TB1 = synop::Tensor::from_f32_finite(P.B1, B1Dims);
    auto TW2 = synop::Tensor::from_f32_finite(P.W2, W2Dims);
    auto TB2 = synop::Tensor::from_f32_finite(P.B2, B2Dims);
    auto TLa = synop::Tensor::from_f32_finite(P.LoraA, LoraADims);
    auto TLb = synop::Tensor::from_f32_finite(P.LoraB, LoraBDims);
    auto TLs = synop::Tensor::from_f32_finite(ScaleArr, ScaleDims);
    REQUIRE(TMean && TInv && TW1 && TB1 && TW2 && TB2 && TLa && TLb && TLs);

    const std::array<std::string_view, 9> Names = {
        "obs_mean", "obs_inv_std", "w1", "b1", "w2", "b2", "lora_a", "lora_b", "lora_scale"
    };
    const std::array<const synop::Tensor*, 9> Tensors = {
        &TMean.value(), &TInv.value(), &TW1.value(), &TB1.value(), &TW2.value(),
        &TB2.value(), &TLa.value(), &TLb.value(), &TLs.value()
    };
    const std::array<std::pair<std::string_view, std::string_view>, 2> Meta = {{
        {"exporter", "synop-offline-trainer"},
        {"policy_version", VersionTag},
    }};

    if (OptionalDiskPath != nullptr)
    {
        auto SaveRes = synop::io::save_safetensors(OptionalDiskPath, Names, Tensors, Meta);
        REQUIRE(SaveRes.has_value());
    }

    auto BytesRes = synop::io::serialize_safetensors(Names, Tensors, Meta);
    REQUIRE(BytesRes.has_value() && !BytesRes.value().empty());
    return std::move(BytesRes.value());
}

// ============================================================================
// Cross-Engine Python -> UE5 Verification Helpers (Zero External JSON Deps)
// ============================================================================
constexpr size_t kCrossObsDim = 8u;
constexpr size_t kCrossHiddenDim = 16u;
constexpr size_t kCrossActionDim = 4u;
constexpr size_t kCrossLoraRank = 4u;
constexpr size_t kCrossVisionObsDim = 48u;
constexpr size_t kCrossVisionHiddenDim = 16u;
constexpr size_t kCrossVisionNumClasses = 3u;

struct FCrossEngineEvalCase
{
    std::array<float, kCrossObsDim> Obs{};
    std::array<float, kCrossActionDim> V1Logits{};
    std::array<float, kCrossActionDim> V2Logits{};
    size_t V1Action{0u};
    size_t V2Action{0u};
};

bool ReadFileBytesNoExcept(const std::string& Path, std::vector<uint8_t>& OutBytes) noexcept
{
    std::FILE* File = std::fopen(Path.c_str(), "rb");
    if (File == nullptr)
    {
        return false;
    }
    if (std::fseek(File, 0, SEEK_END) != 0)
    {
        std::fclose(File);
        return false;
    }
    const long FileSize = std::ftell(File);
    if (FileSize <= 0 || std::fseek(File, 0, SEEK_SET) != 0)
    {
        std::fclose(File);
        return false;
    }
    OutBytes.resize(static_cast<size_t>(FileSize));
    const size_t ReadCount = std::fread(OutBytes.data(), 1u, OutBytes.size(), File);
    std::fclose(File);
    return ReadCount == OutBytes.size();
}

bool ParseJsonFloatArrayAfter(
    const std::string& Json,
    size_t SearchStart,
    std::string_view Key,
    float* OutValues,
    size_t ExpectedCount,
    size_t& OutEndPos
) noexcept
{
    const size_t KeyPos = Json.find(Key, SearchStart);
    if (KeyPos == std::string::npos)
    {
        return false;
    }
    const size_t OpenBracket = Json.find('[', KeyPos + Key.size());
    if (OpenBracket == std::string::npos)
    {
        return false;
    }
    const char* Ptr = Json.c_str() + OpenBracket + 1u;
    for (size_t Idx = 0u; Idx < ExpectedCount; ++Idx)
    {
        while (*Ptr != '\0' && (std::isspace(static_cast<unsigned char>(*Ptr)) || *Ptr == ','))
        {
            ++Ptr;
        }
        char* EndPtr = nullptr;
        const double Val = std::strtod(Ptr, &EndPtr);
        if (EndPtr == Ptr || !std::isfinite(Val))
        {
            return false;
        }
        OutValues[Idx] = static_cast<float>(Val);
        Ptr = EndPtr;
    }
    const char* CloseBracket = std::strchr(Ptr, ']');
    if (CloseBracket == nullptr)
    {
        return false;
    }
    OutEndPos = static_cast<size_t>(CloseBracket - Json.c_str()) + 1u;
    return true;
}

bool ParseJsonUnsignedAfter(
    const std::string& Json,
    size_t SearchStart,
    std::string_view Key,
    size_t& OutValue,
    size_t& OutEndPos
) noexcept
{
    const size_t KeyPos = Json.find(Key, SearchStart);
    if (KeyPos == std::string::npos)
    {
        return false;
    }
    const size_t ColonPos = Json.find(':', KeyPos + Key.size());
    if (ColonPos == std::string::npos)
    {
        return false;
    }
    const char* Ptr = Json.c_str() + ColonPos + 1u;
    while (*Ptr != '\0' && std::isspace(static_cast<unsigned char>(*Ptr)))
    {
        ++Ptr;
    }
    char* EndPtr = nullptr;
    const unsigned long Parsed = std::strtoul(Ptr, &EndPtr, 10);
    if (EndPtr == Ptr)
    {
        return false;
    }
    OutValue = static_cast<size_t>(Parsed);
    OutEndPos = static_cast<size_t>(EndPtr - Json.c_str());
    return true;
}

bool ParseReferenceEvalJson(
    const std::string& JsonPath,
    std::vector<FCrossEngineEvalCase>& OutCases
) noexcept
{
    std::vector<uint8_t> RawBytes;
    if (!ReadFileBytesNoExcept(JsonPath, RawBytes))
    {
        return false;
    }
    const std::string Json(reinterpret_cast<const char*>(RawBytes.data()), RawBytes.size());
    const size_t CasesPos = Json.find("\"cases\"");
    if (CasesPos == std::string::npos)
    {
        return false;
    }

    size_t Cursor = CasesPos;
    OutCases.clear();
    while (true)
    {
        FCrossEngineEvalCase EvalCase{};
        size_t NextPos = Cursor;
        if (!ParseJsonFloatArrayAfter(Json, Cursor, "\"obs\"", EvalCase.Obs.data(), kCrossObsDim, NextPos))
        {
            break;
        }
        if (!ParseJsonFloatArrayAfter(Json, NextPos, "\"v1_logits\"", EvalCase.V1Logits.data(), kCrossActionDim, NextPos))
        {
            return false;
        }
        if (!ParseJsonUnsignedAfter(Json, NextPos, "\"v1_action\"", EvalCase.V1Action, NextPos))
        {
            return false;
        }
        if (!ParseJsonFloatArrayAfter(Json, NextPos, "\"v2_logits\"", EvalCase.V2Logits.data(), kCrossActionDim, NextPos))
        {
            return false;
        }
        if (!ParseJsonUnsignedAfter(Json, NextPos, "\"v2_action\"", EvalCase.V2Action, NextPos))
        {
            return false;
        }
        OutCases.push_back(EvalCase);
        Cursor = NextPos;
    }
    return !OutCases.empty();
}

void VerifyCrossEnginePythonExportedModels(std::string_view ModelDir)
{
    namespace ue = synop::unreal;
    namespace cmp = synop::compute;

    std::string BaseDir(ModelDir);
    if (!BaseDir.empty() && BaseDir.back() == '/')
    {
        BaseDir.pop_back();
    }

    const std::string V1Path = BaseDir + "/npc_policy_v1.safetensors";
    const std::string V2Path = BaseDir + "/npc_policy_v2_patch.safetensors";
    const std::string GgufPath = BaseDir + "/npc_policy_v1.gguf";
    const std::string VisionPath = BaseDir + "/vision_classifier_v1.safetensors";
    const std::string RefJsonPath = BaseDir + "/reference_eval.json";

    std::vector<FCrossEngineEvalCase> EvalCases;
    const bool bHasReferenceJson = ParseReferenceEvalJson(RefJsonPath, EvalCases);
    if (!bHasReferenceJson)
    {
        FCrossEngineEvalCase Fallback{};
        Fallback.Obs = {0.8f, 0.1f, -0.2f, 0.0f, 0.5f, -0.1f, 0.2f, 0.9f};
        EvalCases.push_back(Fallback);
    }
    REQUIRE(!EvalCases.empty());

    // 1. Load Python-exported npc_policy_v1.safetensors with strict manifest validation
    const ue::FSynopArtifactManifest V1Manifest = ue::FSynopLinearPolicyModel::BuildManifest(
        kCrossObsDim, kCrossHiddenDim, kCrossActionDim,
        /*bRequireObsNorm=*/true, /*bRequireLora=*/false,
        "npc_policy_v1", "v1"
    );
    ue::FSynopLinearPolicyModel Policy;
    REQUIRE(Policy.LoadFromFile(V1Path, &V1Manifest, "py-v1").has_value());
    REQUIRE(Policy.IsLoaded());
    REQUIRE(Policy.ObsDim() == kCrossObsDim && Policy.HiddenDim() == kCrossHiddenDim && Policy.ActionDim() == kCrossActionDim);
    REQUIRE(Policy.HasObsNorm() && !Policy.HasLora());

    double MaxAbsErrV1 = 0.0;
    std::vector<size_t> ObservedV1Actions;
    std::vector<std::array<float, kCrossActionDim>> ObservedV1Logits;
    for (const FCrossEngineEvalCase& EvalCase : EvalCases)
    {
        const TArray<float> ObsArr(EvalCase.Obs.data(), static_cast<int32_t>(kCrossObsDim));
        TArray<float> LogitsV1;
        TArray<float> ProbsV1;
        REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsV1).has_value());
        REQUIRE(Policy.InferProbabilities(TArrayView<const float>(ObsArr), ProbsV1).has_value());
        REQUIRE(LogitsV1.Num() == static_cast<int32_t>(kCrossActionDim));

        double ProbSum = 0.0;
        std::array<float, kCrossActionDim> Captured{};
        for (size_t a = 0u; a < kCrossActionDim; ++a)
        {
            const float Val = LogitsV1[static_cast<int32_t>(a)];
            REQUIRE(std::isfinite(Val));
            Captured[a] = Val;
            ProbSum += static_cast<double>(ProbsV1[static_cast<int32_t>(a)]);
            if (bHasReferenceJson)
            {
                const double Err = std::fabs(static_cast<double>(Val) - static_cast<double>(EvalCase.V1Logits[a]));
                if (Err > MaxAbsErrV1) MaxAbsErrV1 = Err;
                REQUIRE_NEAR(Val, EvalCase.V1Logits[a], 1e-4);
            }
        }
        REQUIRE_NEAR(ProbSum, 1.0, 1e-5);
        const size_t PredAction = ArgMax(LogitsV1);
        if (bHasReferenceJson)
        {
            REQUIRE(PredAction == EvalCase.V1Action);
        }
        ObservedV1Actions.push_back(PredAction);
        ObservedV1Logits.push_back(Captured);
    }

    // 2. Zero-downtime hot-swap to Python-exported npc_policy_v2_patch.safetensors (with LoRA)
    std::vector<uint8_t> V2Bytes;
    REQUIRE(ReadFileBytesNoExcept(V2Path, V2Bytes));
    const ue::FSynopArtifactManifest V2Manifest = ue::FSynopLinearPolicyModel::BuildManifest(
        kCrossObsDim, kCrossHiddenDim, kCrossActionDim,
        /*bRequireObsNorm=*/true, /*bRequireLora=*/true,
        "npc_policy_v2_patch", "v2-lora"
    );
    auto SwapReceipt = Policy.HotSwapFromMemory(V2Bytes, &V2Manifest, "py-v2-lora");
    REQUIRE(SwapReceipt.has_value());
    REQUIRE(Policy.HasObsNorm() && Policy.HasLora());
    REQUIRE(Policy.LoraRank() == kCrossLoraRank);
    REQUIRE_NEAR(Policy.LoraScale(), 0.5f, 1e-5);
    REQUIRE(Policy.CanRollback());

    double MaxAbsErrV2 = 0.0;
    std::vector<size_t> ObservedV2Actions;
    for (const FCrossEngineEvalCase& EvalCase : EvalCases)
    {
        const TArray<float> ObsArr(EvalCase.Obs.data(), static_cast<int32_t>(kCrossObsDim));
        TArray<float> LogitsV2;
        REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsV2).has_value());
        REQUIRE(LogitsV2.Num() == static_cast<int32_t>(kCrossActionDim));
        for (size_t a = 0u; a < kCrossActionDim; ++a)
        {
            const float Val = LogitsV2[static_cast<int32_t>(a)];
            REQUIRE(std::isfinite(Val));
            if (bHasReferenceJson)
            {
                const double Err = std::fabs(static_cast<double>(Val) - static_cast<double>(EvalCase.V2Logits[a]));
                if (Err > MaxAbsErrV2) MaxAbsErrV2 = Err;
                REQUIRE_NEAR(Val, EvalCase.V2Logits[a], 1e-4);
            }
        }
        const size_t PredAction = ArgMax(LogitsV2);
        if (bHasReferenceJson)
        {
            REQUIRE(PredAction == EvalCase.V2Action);
        }
        ObservedV2Actions.push_back(PredAction);
    }

    // 3. Rollback restores exact v1 logits & action predictions
    auto RollbackReceipt = Policy.Rollback();
    REQUIRE(RollbackReceipt.has_value());
    REQUIRE(!Policy.CanRollback());
    REQUIRE(!Policy.HasLora());

    for (size_t c = 0u; c < EvalCases.size(); ++c)
    {
        const TArray<float> ObsArr(EvalCases[c].Obs.data(), static_cast<int32_t>(kCrossObsDim));
        TArray<float> LogitsRb;
        REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsRb).has_value());
        for (size_t a = 0u; a < kCrossActionDim; ++a)
        {
            REQUIRE_NEAR(LogitsRb[static_cast<int32_t>(a)], ObservedV1Logits[c][a], 1e-5);
        }
        REQUIRE(ArgMax(LogitsRb) == ObservedV1Actions[c]);
    }

    // 4. Load & validate Python-exported npc_policy_v1.gguf via FSynopTrainedArtifactStore
    ue::FSynopArtifactManifest GgufManifest{};
    GgufManifest.ModelName = "npc_policy_v1_gguf";
    GgufManifest.VersionTag = "v1-gguf";
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact("w1", {static_cast<int64_t>(kCrossHiddenDim), static_cast<int64_t>(kCrossObsDim)}, true));
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact("b1", {static_cast<int64_t>(kCrossHiddenDim)}, true));
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact("w2", {static_cast<int64_t>(kCrossActionDim), static_cast<int64_t>(kCrossHiddenDim)}, true));
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact("b2", {static_cast<int64_t>(kCrossActionDim)}, true));

    ue::FSynopTrainedArtifactStore GgufStore;
    auto GgufSlot = GgufStore.LoadGgufFromFile(GgufPath, &GgufManifest, "py-v1-gguf");
    REQUIRE(GgufSlot.has_value());
    REQUIRE(GgufStore.HasGguf());
    REQUIRE(GgufStore.ActiveGguf().version().value() == 3u);
    REQUIRE(GgufStore.ActiveGguf().tensor_count().value() == 4u);

    auto GgufW1 = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(GgufStore.ActiveGguf(), "w1");
    auto GgufB1 = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(GgufStore.ActiveGguf(), "b1");
    auto GgufW2 = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(GgufStore.ActiveGguf(), "w2");
    auto GgufB2 = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(GgufStore.ActiveGguf(), "b2");
    REQUIRE(GgufW1 && GgufB1 && GgufW2 && GgufB2);

    // Run live inference from GGUF-extracted F32 tensors on case 0 and verify parity with v1 safetensors
    auto ObsMeanRes = Policy.Store().ActiveSafetensors().get_tensor("obs_mean");
    auto ObsInvRes = Policy.Store().ActiveSafetensors().get_tensor("obs_inv_std");
    REQUIRE(ObsMeanRes && ObsInvRes);
    const std::array<int64_t, 2> SingleObsDims = {1, static_cast<int64_t>(kCrossObsDim)};
    auto RawObsTensor = synop::Tensor::from_f32_finite(EvalCases[0].Obs, SingleObsDims);
    REQUIRE(RawObsTensor.has_value());
    auto Centered = cmp::binary_broadcast(RawObsTensor.value(), ObsMeanRes.value(), cmp::BinaryOp::Sub);
    REQUIRE(Centered.has_value());
    auto Normed = cmp::binary_broadcast(Centered.value(), ObsInvRes.value(), cmp::BinaryOp::Mul);
    REQUIRE(Normed.has_value());
    auto H1 = Normed.value().matmul(GgufW1.value().as_tensor(), true);
    REQUIRE(H1.has_value());
    auto H1b = cmp::binary_broadcast(H1.value(), GgufB1.value().as_tensor(), cmp::BinaryOp::Add);
    REQUIRE(H1b.has_value());
    auto H1Act = cmp::activation(H1b.value(), cmp::ActivationOp::Relu);
    REQUIRE(H1Act.has_value());
    auto OutLin = H1Act.value().matmul(GgufW2.value().as_tensor(), true);
    REQUIRE(OutLin.has_value());
    auto GgufLogitsRes = cmp::binary_broadcast(OutLin.value(), GgufB2.value().as_tensor(), cmp::BinaryOp::Add);
    REQUIRE(GgufLogitsRes.has_value());
    auto GgufLogitsVec = GgufLogitsRes.value().to_vec_f32();
    REQUIRE(GgufLogitsVec.has_value() && GgufLogitsVec.value().size() == kCrossActionDim);

    double MaxAbsErrGguf = 0.0;
    for (size_t a = 0u; a < kCrossActionDim; ++a)
    {
        const double Err = std::fabs(static_cast<double>(GgufLogitsVec.value()[a]) - static_cast<double>(ObservedV1Logits[0][a]));
        if (Err > MaxAbsErrGguf) MaxAbsErrGguf = Err;
        REQUIRE_NEAR(GgufLogitsVec.value()[a], ObservedV1Logits[0][a], 1e-4);
    }

    // 5. Load & verify vision_classifier_v1.safetensors if present in the same directory
    std::vector<uint8_t> VisionBytes;
    if (ReadFileBytesNoExcept(VisionPath, VisionBytes))
    {
        const ue::FSynopArtifactManifest VisionManifest = ue::FSynopLinearPolicyModel::BuildManifest(
            kCrossVisionObsDim, kCrossVisionHiddenDim, kCrossVisionNumClasses,
            /*bRequireObsNorm=*/false, /*bRequireLora=*/false,
            "vision_classifier_v1", "v1"
        );
        ue::FSynopLinearPolicyModel VisionModel;
        REQUIRE(VisionModel.LoadFromMemory(VisionBytes, &VisionManifest, "py-vision-v1").has_value());
        for (size_t c = 0u; c < kCrossVisionNumClasses; ++c)
        {
            std::array<float, kCrossVisionObsDim> Nchw{};
            for (size_t p = 0u; p < 16u; ++p)
            {
                Nchw[c * 16u + p] = 1.0f;
            }
            const TArray<float> ImgArr(Nchw.data(), static_cast<int32_t>(kCrossVisionObsDim));
            TArray<float> Probs;
            REQUIRE(VisionModel.InferProbabilities(TArrayView<const float>(ImgArr), Probs).has_value());
            REQUIRE(Probs.Num() == static_cast<int32_t>(kCrossVisionNumClasses));
            REQUIRE(ArgMax(Probs) == c);
        }
    }

    std::printf(
        "[PASS] UE5 Cross-Engine Python Export Parity (%zu cases, ref_json=%s): "
        "case0 v1(action=%zu) -> v2_lora(action=%zu) -> rollback(action=%zu), "
        "max_abs_err(v1=%.2e, v2=%.2e, gguf=%.2e)\n",
        EvalCases.size(),
        bHasReferenceJson ? "yes" : "fallback",
        ObservedV1Actions[0],
        ObservedV2Actions[0],
        ObservedV1Actions[0],
        MaxAbsErrV1,
        MaxAbsErrV2,
        MaxAbsErrGguf
    );
}

} // namespace

int main(int argc, char** argv)
{
    namespace ue = synop::unreal;

    // ------------------------------------------------------------------------
    // Stage A: Offline Python/Rust training exports v1 & v2 policy artifacts
    // ------------------------------------------------------------------------
    const FOfflinePolicyParams PolicyV1{
        /*ObsMean=*/{0.1f, -0.2f, 0.0f, 0.5f},
        /*ObsInvStd=*/{1.0f, 0.5f, 2.0f, 1.0f},
        /*W1=*/{
             0.5f, -0.2f,  0.3f,  0.1f,
            -0.1f,  0.6f,  0.2f, -0.4f,
             0.4f,  0.3f, -0.5f,  0.2f,
             0.2f, -0.1f,  0.7f,  0.3f,
            -0.3f,  0.2f,  0.1f,  0.8f,
             0.6f,  0.1f, -0.2f, -0.3f,
        },
        /*B1=*/{0.1f, 0.05f, -0.1f, 0.2f, 0.0f, 0.15f},
        /*W2=*/{
             0.8f,  0.4f,  0.2f,  0.5f,  0.1f,  0.3f, // Action 0 strongly favored in v1
            -0.3f,  0.1f,  0.2f, -0.2f,  0.1f, -0.1f, // Action 1
            -0.2f, -0.4f,  0.1f,  0.0f, -0.3f,  0.2f, // Action 2
        },
        /*B2=*/{0.5f, -0.1f, -0.2f},
        /*LoraA=*/{
            0.2f, -0.1f, 0.3f, 0.0f, 0.1f, 0.2f,
            0.0f,  0.2f, 0.1f, 0.3f, -0.1f, 0.1f,
        },
        /*LoraB=*/{
             0.4f,  0.1f,
            -0.1f,  0.2f,
             0.0f, -0.2f,
        },
        /*LoraScale=*/0.5f,
    };

    FOfflinePolicyParams PolicyV2 = PolicyV1;
    // v2 shifts combat/navigation preference decisively to Action 2.
    PolicyV2.W2 = {
        -0.5f, -0.2f, -0.1f, -0.3f,  0.0f, -0.2f,
        -0.1f,  0.0f,  0.1f,  0.1f, -0.1f,  0.0f,
         0.9f,  0.6f,  0.4f,  0.7f,  0.5f,  0.8f,
    };
    PolicyV2.B2 = {-0.4f, -0.2f, 1.2f};
    PolicyV2.LoraScale = 0.75f;

    const char* DiskPath = "/tmp/synop_ue5_policy_export_demo_v1.safetensors";
    const std::vector<uint8_t> V1Bytes = ExportPolicyToSafetensorsBytes(PolicyV1, "policy-v1", DiskPath);
    const std::vector<uint8_t> V2Bytes = ExportPolicyToSafetensorsBytes(PolicyV2, "policy-v2");

    // ------------------------------------------------------------------------
    // Stage B: UE5 Manifest Validation + Real-Time Serving (Disk & Pak Bytes)
    // ------------------------------------------------------------------------
    const ue::FSynopArtifactManifest Manifest = ue::FSynopLinearPolicyModel::BuildManifest(
        kObsDim, kHiddenDim, kActionDim, /*bRequireObsNorm=*/true, /*bRequireLora=*/true,
        "npc_tactical_policy", "v1"
    );

    // Load from disk first to verify disk distribution path.
    ue::FSynopLinearPolicyModel DiskPolicy;
    REQUIRE(DiskPolicy.LoadFromFile(DiskPath, &Manifest, "policy-v1-disk").has_value());
    REQUIRE(DiskPolicy.IsLoaded());
    REQUIRE(DiskPolicy.ObsDim() == kObsDim && DiskPolicy.HiddenDim() == kHiddenDim && DiskPolicy.ActionDim() == kActionDim);
    REQUIRE(DiskPolicy.HasObsNorm() && DiskPolicy.HasLora() && DiskPolicy.LoraRank() == kLoraRank);
    DiskPolicy.Shutdown();
    std::remove(DiskPath);

    // Load from UE5 TArray<uint8_t> (simulating Pak / UDataAsset memory bytes).
    TArray<uint8_t> PakBytesV1(V1Bytes.data(), static_cast<int32_t>(V1Bytes.size()));
    ue::FSynopLinearPolicyModel Policy;
    REQUIRE(Policy.LoadFromMemory(TArrayView<const uint8_t>(PakBytesV1), &Manifest, "policy-v1").has_value());
    const uint64_t GenV1 = Policy.ActiveGeneration();
    REQUIRE(GenV1 >= 1u);

    const std::array<float, kObsDim> SensorObs = {1.2f, 0.8f, 0.4f, 0.9f};
    const TArray<float> ObsArr(SensorObs.data(), static_cast<int32_t>(kObsDim));

    TArray<float> LogitsV1;
    TArray<float> ProbsV1;
    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsV1).has_value());
    REQUIRE(Policy.InferProbabilities(TArrayView<const float>(ObsArr), ProbsV1).has_value());
    REQUIRE(LogitsV1.Num() == static_cast<int32_t>(kActionDim));
    REQUIRE(ProbsV1.Num() == static_cast<int32_t>(kActionDim));

    const auto RefV1 = ReferenceForward(PolicyV1, SensorObs);
    double ProbSumV1 = 0.0;
    for (size_t a = 0u; a < kActionDim; ++a)
    {
        REQUIRE_NEAR(LogitsV1[static_cast<int32_t>(a)], RefV1[a], 1e-4);
        ProbSumV1 += static_cast<double>(ProbsV1[static_cast<int32_t>(a)]);
    }
    REQUIRE_NEAR(ProbSumV1, 1.0, 1e-5);
    REQUIRE(ArgMax(ProbsV1) == 0u);

    // Verify NaN sensor telemetry is rejected before inference.
    const float BadSensor[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.2f, 0.3f};
    TArray<float> BadOut;
    auto NanInfer = Policy.InferLogits(TArrayView<const float>(BadSensor, 4), BadOut);
    REQUIRE(!NanInfer.has_value() && NanInfer.error().code == SYNOP_ERR_NON_FINITE);

    // ------------------------------------------------------------------------
    // Stage C: Reject Corrupt Hot-Swap Payload, Then Execute v2 Hot-Swap + Rollback
    // ------------------------------------------------------------------------
    {
        const std::array<float, 2> BadW1 = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        const std::array<int64_t, 2> BadDims = {1, 2};
        auto BadTensor = synop::Tensor::from_f32(BadW1, BadDims);
        REQUIRE(BadTensor.has_value());
        const std::array<std::string_view, 1> BadNames = {"w1"};
        const std::array<const synop::Tensor*, 1> BadPtrs = {&BadTensor.value()};
        auto CorruptBytes = synop::io::serialize_safetensors(BadNames, BadPtrs);
        REQUIRE(CorruptBytes.has_value());

        auto RejectedSwap = Policy.HotSwapFromMemory(CorruptBytes.value(), &Manifest, "corrupt");
        REQUIRE(!RejectedSwap.has_value());
        // Live v1 weights must remain completely untouched after rejected hot-swap.
        REQUIRE(Policy.ActiveGeneration() == GenV1);
    }

    TArray<uint8_t> PakBytesV2(V2Bytes.data(), static_cast<int32_t>(V2Bytes.size()));
    auto SwapReceipt = Policy.HotSwapFromMemory(TArrayView<const uint8_t>(PakBytesV2), &Manifest, "policy-v2");
    REQUIRE(SwapReceipt.has_value());
    REQUIRE(SwapReceipt.value().previous_gen == GenV1);
    REQUIRE(SwapReceipt.value().active_gen > GenV1);
    REQUIRE(SwapReceipt.value().rollback_retained == 1u);
    REQUIRE(Policy.ActiveGeneration() == SwapReceipt.value().active_gen);
    REQUIRE(Policy.CanRollback());

    TArray<float> LogitsV2;
    TArray<float> ProbsV2;
    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsV2).has_value());
    REQUIRE(Policy.InferProbabilities(TArrayView<const float>(ObsArr), ProbsV2).has_value());
    const auto RefV2 = ReferenceForward(PolicyV2, SensorObs);
    for (size_t a = 0u; a < kActionDim; ++a)
    {
        REQUIRE_NEAR(LogitsV2[static_cast<int32_t>(a)], RefV2[a], 1e-4);
    }
    REQUIRE(ArgMax(ProbsV2) == 2u);

    // Instant zero-downtime rollback restores v1 action preference.
    auto RollbackReceipt = Policy.Rollback();
    REQUIRE(RollbackReceipt.has_value());
    REQUIRE(RollbackReceipt.value().rollback_retained == 0u);
    REQUIRE(!Policy.CanRollback());

    TArray<float> LogitsAfterRollback;
    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), LogitsAfterRollback).has_value());
    for (size_t a = 0u; a < kActionDim; ++a)
    {
        REQUIRE_NEAR(LogitsAfterRollback[static_cast<int32_t>(a)], RefV1[a], 1e-4);
    }
    REQUIRE(ArgMax(LogitsAfterRollback) == 0u);

    std::printf(
        "[PASS] UE5 Policy Export & Serve Example: v1(action=0, gen=%llu) -> v2(action=2, gen=%llu) -> rollback(action=0, gen=%llu)\n",
        static_cast<unsigned long long>(GenV1),
        static_cast<unsigned long long>(SwapReceipt.value().active_gen),
        static_cast<unsigned long long>(RollbackReceipt.value().active_gen)
    );

    const char* CrossModelDir = nullptr;
    if (argc >= 2 && argv != nullptr && argv[1] != nullptr && argv[1][0] != '\0')
    {
        CrossModelDir = argv[1];
    }
    else
    {
        const char* EnvDir = std::getenv("SYNOP_CROSS_ENGINE_MODEL_DIR");
        if (EnvDir != nullptr && EnvDir[0] != '\0')
        {
            CrossModelDir = EnvDir;
        }
    }
    if (CrossModelDir != nullptr)
    {
        VerifyCrossEnginePythonExportedModels(CrossModelDir);
    }
    return 0;
}
