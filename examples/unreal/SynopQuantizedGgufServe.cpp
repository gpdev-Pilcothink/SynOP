/* Standalone Unreal Engine 5 (UE 5.3+) C++20 E2E Example:
 * GGUF v3 Weight Distribution, Manifest Inspection, and Quantized Linear Serving
 * (FP8 E4M3 `fp8_scaled_linear`, GGUF `Q8_0` & `Q4_K` `gguf_linear`).
 *
 * Compiles and executes under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror`
 * against live `libsynop_ffi.so`.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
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

int main()
{
    namespace ue = synop::unreal;
    namespace cmp = synop::compute;
    namespace io = synop::io;

    // Dimensions aligned with GGUF Q4_K super-block size (256) and Q8_0 block size (32).
    constexpr size_t kBatch = 2u;
    constexpr size_t kOutFeatures = 4u;
    constexpr size_t kInFeatures = 256u;

    // ------------------------------------------------------------------------
    // Stage A: Offline export of trained projection layer into GGUF v3 bytes
    // ------------------------------------------------------------------------
    std::vector<float> WeightVals(kOutFeatures * kInFeatures, 0.0f);
    for (size_t o = 0u; o < kOutFeatures; ++o)
    {
        for (size_t k = 0u; k < kInFeatures; ++k)
        {
            WeightVals[o * kInFeatures + k] =
                0.08f * std::sin(static_cast<float>(o * 17u + k) * 0.13f);
        }
    }
    const std::array<float, kOutFeatures> BiasVals = {0.25f, -0.15f, 0.40f, -0.05f};

    const std::array<int64_t, 2> WDims = {
        static_cast<int64_t>(kOutFeatures),
        static_cast<int64_t>(kInFeatures),
    };
    const std::array<int64_t, 1> BDims = {static_cast<int64_t>(kOutFeatures)};

    auto DenseW = synop::Tensor::from_f32_finite(WeightVals, WDims);
    auto DenseB = synop::Tensor::from_f32_finite(BiasVals, BDims);
    REQUIRE(DenseW && DenseB);

    auto WriterRes = io::GgufWriter::create();
    REQUIRE(WriterRes.has_value());
    REQUIRE(WriterRes.value().add_meta_str("general.architecture", "synop-npc-head").has_value());
    REQUIRE(WriterRes.value().add_meta_str("general.name", "npc-intent-classifier").has_value());
    REQUIRE(WriterRes.value().add_meta_u32("synop.in_features", static_cast<uint32_t>(kInFeatures)).has_value());
    REQUIRE(WriterRes.value().add_meta_u32("synop.out_features", static_cast<uint32_t>(kOutFeatures)).has_value());
    REQUIRE(WriterRes.value().add_meta_bool("synop.finite_verified", true).has_value());
    REQUIRE(WriterRes.value().add_dense_tensor("head.proj.weight", DenseW.value()).has_value());
    REQUIRE(WriterRes.value().add_dense_tensor("head.proj.bias", DenseB.value()).has_value());

    auto GgufBytesRes = WriterRes.value().finish_bytes();
    REQUIRE(GgufBytesRes.has_value() && !GgufBytesRes.value().empty());
    const TArray<uint8_t> PakGgufBytes(
        GgufBytesRes.value().data(),
        static_cast<int32_t>(GgufBytesRes.value().size())
    );

    // ------------------------------------------------------------------------
    // Stage B: UE5 FSynopTrainedArtifactStore Load, Manifest Validation & Inspection
    // ------------------------------------------------------------------------
    ue::FSynopArtifactManifest GgufManifest{};
    GgufManifest.ModelName = "npc-intent-classifier";
    GgufManifest.VersionTag = "gguf-v3";
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact(
        "head.proj.weight",
        {static_cast<int64_t>(kOutFeatures), static_cast<int64_t>(kInFeatures)},
        true
    ));
    GgufManifest.AddTensor(ue::FSynopTensorSpec::Exact(
        "head.proj.bias",
        {static_cast<int64_t>(kOutFeatures)},
        true
    ));

    ue::FSynopTrainedArtifactStore Store;
    auto SlotRes = Store.LoadGgufFromMemory(
        TArrayView<const uint8_t>(PakGgufBytes),
        &GgufManifest,
        "gguf-v3"
    );
    REQUIRE(SlotRes.has_value());
    REQUIRE(Store.HasGguf());
    REQUIRE(SlotRes.value().TensorCount == 2u);

    const io::GgufFile& Gguf = Store.ActiveGguf();
    REQUIRE(Gguf.version().value() == 3u);
    REQUIRE(Gguf.tensor_count().value() == 2u);
    REQUIRE(Gguf.data_section_offset().value() > 0u);

    auto Consts = io::ggml_constants();
    REQUIRE(Consts.has_value());
    const uint64_t NumelW = static_cast<uint64_t>(kOutFeatures * kInFeatures);
    auto F32Bytes = io::ggml_tensor_byte_len(Consts.value().f32, NumelW);
    auto Q8Bytes = io::ggml_tensor_byte_len(Consts.value().q8_0, NumelW);
    auto Q4KBytes = io::ggml_tensor_byte_len(Consts.value().q4_k, NumelW);
    REQUIRE(F32Bytes && F32Bytes.value().has_value());
    REQUIRE(Q8Bytes && Q8Bytes.value().has_value());
    REQUIRE(Q4KBytes && Q4KBytes.value().has_value());
    REQUIRE(Q4KBytes.value().value() < Q8Bytes.value().value());
    REQUIRE(Q8Bytes.value().value() < F32Bytes.value().value());

    // ------------------------------------------------------------------------
    // Stage C: Unpack GGUF Tensors & Serve Quantized Linear (FP8, Q8_0, Q4_K)
    // ------------------------------------------------------------------------
    auto LoadedW = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(Gguf, "head.proj.weight");
    auto LoadedB = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(Gguf, "head.proj.bias");
    REQUIRE(LoadedW.has_value() && LoadedB.has_value());

    // Prepare UE5 batched input activations [2, 256] and exact reference output.
    TArray<float> UeInput(static_cast<int32_t>(kBatch * kInFeatures));
    for (size_t b = 0u; b < kBatch; ++b)
    {
        for (size_t k = 0u; k < kInFeatures; ++k)
        {
            UeInput[static_cast<int32_t>(b * kInFeatures + k)] =
                0.5f * std::cos(static_cast<float>(b * 31u + k) * 0.09f);
        }
    }
    const std::array<int64_t, 2> XDims = {
        static_cast<int64_t>(kBatch),
        static_cast<int64_t>(kInFeatures),
    };
    auto InputTensor = ue::FromTArrayViewFinite(TArrayView<const float>(UeInput), XDims);
    REQUIRE(InputTensor.has_value());

    std::vector<double> RefOut(kBatch * kOutFeatures, 0.0);
    for (size_t b = 0u; b < kBatch; ++b)
    {
        for (size_t o = 0u; o < kOutFeatures; ++o)
        {
            double Acc = static_cast<double>(BiasVals[o]);
            for (size_t k = 0u; k < kInFeatures; ++k)
            {
                Acc += static_cast<double>(UeInput[static_cast<int32_t>(b * kInFeatures + k)]) *
                       static_cast<double>(WeightVals[o * kInFeatures + k]);
            }
            RefOut[b * kOutFeatures + o] = Acc;
        }
    }

    // 1) FP8 E4M3 quantized linear serving
    auto Fp8W = cmp::quantize_fp8_e4m3(LoadedW.value().as_tensor(), /*per_channel=*/true);
    REQUIRE(Fp8W.has_value());
    auto YFp8 = cmp::fp8_scaled_linear(
        InputTensor.value().as_tensor(),
        Fp8W.value().w_fp8,
        Fp8W.value().scale,
        /*is_e5m2=*/false,
        &LoadedB.value().as_tensor()
    );
    REQUIRE(YFp8.has_value() && YFp8.value().assert_finite().has_value());
    TArray<float> OutFp8;
    REQUIRE(ue::CopyF32ToTArray(YFp8.value(), OutFp8).has_value());
    REQUIRE(OutFp8.Num() == static_cast<int32_t>(kBatch * kOutFeatures));

    // 2) GGUF Q8_0 packed quantized linear serving
    auto PackedQ8 = cmp::gguf_pack_q8_0(LoadedW.value().as_tensor());
    REQUIRE(PackedQ8.has_value());
    auto YQ8 = cmp::gguf_linear(
        InputTensor.value().as_tensor(),
        PackedQ8.value(),
        kOutFeatures,
        kInFeatures,
        cmp::GgufScheme::Q8_0,
        &LoadedB.value().as_tensor()
    );
    REQUIRE(YQ8.has_value() && YQ8.value().assert_finite().has_value());
    TArray<float> OutQ8;
    REQUIRE(ue::CopyF32ToTArray(YQ8.value(), OutQ8).has_value());

    // 3) GGUF Q4_K packed quantized linear serving
    auto PackedQ4K = cmp::gguf_pack_q4_k(LoadedW.value().as_tensor());
    REQUIRE(PackedQ4K.has_value());
    auto YQ4K = cmp::gguf_linear(
        InputTensor.value().as_tensor(),
        PackedQ4K.value(),
        kOutFeatures,
        kInFeatures,
        cmp::GgufScheme::Q4_K,
        &LoadedB.value().as_tensor()
    );
    REQUIRE(YQ4K.has_value() && YQ4K.value().assert_finite().has_value());
    TArray<float> OutQ4K;
    REQUIRE(ue::CopyF32ToTArray(YQ4K.value(), OutQ4K).has_value());

    for (size_t i = 0u; i < RefOut.size(); ++i)
    {
        const int32_t Idx = static_cast<int32_t>(i);
        REQUIRE_NEAR(OutFp8[Idx], RefOut[i], 0.25);
        REQUIRE_NEAR(OutQ8[Idx], RefOut[i], 0.05);
        REQUIRE_NEAR(OutQ4K[Idx], RefOut[i], 0.30);
    }

    std::printf(
        "[PASS] UE5 GGUF Quantized Serve Example: F32=%lluB -> Q8_0=%lluB -> Q4_K=%lluB (FP8/Q8_0/Q4_K verified)\n",
        static_cast<unsigned long long>(F32Bytes.value().value()),
        static_cast<unsigned long long>(Q8Bytes.value().value()),
        static_cast<unsigned long long>(Q4KBytes.value().value())
    );
    return 0;
}
