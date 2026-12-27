/* Live Unreal Engine 5 (UE 5.3+) Native C++20 Adapter Test
 *
 * Compiles and executes ALL 4 UE5 plugin headers directly against live `libsynop_ffi.so`
 * under `-std=c++20 -fno-exceptions -fno-rtti -Wall -Wextra -Werror` with ALL 15 toxic
 * UE5 `CoreMinimal.h` + `Windows.h` macros defined BEFORE including any plugin header!
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ============================================================================
// 1. Pollute the translation unit with ALL 15 UE5 CoreMinimal.h + Windows.h macros
// ============================================================================
#define check(expr) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define verify(expr) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define ensure(expr) (!!(expr))
#define checkf(expr, ...) do { if (!(expr)) { __builtin_trap(); } } while (0)
#define TEXT(x) u"" x
#define PI (3.1415926535897932f)
#define TRUE 1
#define FALSE 0
#define ERROR 0
#define near
#define far
#define small char
#define interface struct
#define min(a, b) (((a) < (b)) ? (a) : (b))
#define max(a, b) (((a) > (b)) ? (a) : (b))

// ============================================================================
// 2. Test-only UE5 CoreMinimal.h shim types (UE 5.3+ LWC double precision)
//    Mirrors `csharp/tests/SynOP.UnityAdapterTests/UnityShims.cs`.
// ============================================================================
#define THIRD_PARTY_INCLUDES_START
#define THIRD_PARTY_INCLUDES_END

struct FVector
{
    double X{0.0};
    double Y{0.0};
    double Z{0.0};

    constexpr FVector() noexcept = default;
    constexpr FVector(double InX, double InY, double InZ) noexcept : X(InX), Y(InY), Z(InZ) {}
};

struct FQuat
{
    double X{0.0};
    double Y{0.0};
    double Z{0.0};
    double W{1.0};

    constexpr FQuat() noexcept = default;
    constexpr FQuat(double InX, double InY, double InZ, double InW) noexcept
        : X(InX), Y(InY), Z(InZ), W(InW) {}
};

struct FMatrix
{
    double M[4][4]{{1.0, 0.0, 0.0, 0.0},
                   {0.0, 1.0, 0.0, 0.0},
                   {0.0, 0.0, 1.0, 0.0},
                   {0.0, 0.0, 0.0, 1.0}};
};

// UE5 PF_B8G8R8A8 little-endian memory layout (`{ B, G, R, A }`)
struct FColor
{
    uint8_t B{0};
    uint8_t G{0};
    uint8_t R{0};
    uint8_t A{255};

    constexpr FColor() noexcept = default;
    constexpr FColor(uint8_t InR, uint8_t InG, uint8_t InB, uint8_t InA = 255) noexcept
        : B(InB), G(InG), R(InR), A(InA) {}
};
static_assert(sizeof(FColor) == 4, "UE5 FColor must be 4-byte BGRA8");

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
            for (int32_t i = 0; i < InCount; ++i)
            {
                Data_[i] = Src[i];
            }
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
            for (int32_t i = 0; i < CopyCount; ++i)
            {
                NewBuf[i] = Data_[i];
            }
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

// ============================================================================
// 3. Include ALL 6 ACTUAL UE5 plugin headers under full macro pollution
// ============================================================================
#include "SynopUnrealTypes.h"
#include "SynopUnrealSpatial.h"
#include "SynopUnrealMedia.h"
#include "SynopVecEnvBridge.h"
#include "SynopModelDistribution.h"
#include "SynopServingRuntime.h"

// Verify ALL 15 UE5/Windows macros were cleanly preserved (popped) after plugin headers!
#if !defined(check) || !defined(verify) || !defined(ensure) || !defined(checkf) || \
    !defined(TEXT) || !defined(PI) || !defined(TRUE) || !defined(FALSE) || \
    !defined(ERROR) || !defined(near) || !defined(far) || !defined(small) || \
    !defined(interface) || !defined(min) || !defined(max)
#error "Plugin headers failed to preserve UE5/Windows macro definitions!"
#endif

// ============================================================================
// 4. Test Assertions & Helpers (no exceptions, no RTTI)
// ============================================================================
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

std::array<double, 3> RotateByQuatWxyz(
    const std::array<float, 4>& Qwxyz,
    const std::array<double, 3>& V
) noexcept
{
    const double W = static_cast<double>(Qwxyz[0]);
    const double X = static_cast<double>(Qwxyz[1]);
    const double Y = static_cast<double>(Qwxyz[2]);
    const double Z = static_cast<double>(Qwxyz[3]);

    // Hamilton product q * (0, v) * q^-1
    const double Tx = 2.0 * (Y * V[2] - Z * V[1]);
    const double Ty = 2.0 * (Z * V[0] - X * V[2]);
    const double Tz = 2.0 * (X * V[1] - Y * V[0]);

    return {
        V[0] + W * Tx + (Y * Tz - Z * Ty),
        V[1] + W * Ty + (Z * Tx - X * Tz),
        V[2] + W * Tz + (X * Ty - Y * Tx),
    };
}

// ============================================================================
// Test 1: SynopUnrealTypes — FromTArrayViewFinite + CopyF32ToTArray + NaN/Inf guard
// ============================================================================
void TestUnrealTypes()
{
    namespace ue = synop::unreal;

    const float RawValues[6] = {1.5f, -2.25f, 3.0f, 0.0f, 4.75f, -0.5f};
    const TArray<float> InputArr(RawValues, 6);
    const std::array<int64_t, 2> Dims = {2, 3};

    auto TensorRes = ue::FromTArrayViewFinite(TArrayView<const float>(InputArr), Dims);
    REQUIRE(TensorRes.has_value());
    REQUIRE(TensorRes.value().valid());

    TArray<float> RoundTrip;
    auto CopyRes = ue::CopyF32ToTArray(TensorRes.value().as_tensor(), RoundTrip);
    REQUIRE(CopyRes.has_value());
    REQUIRE(RoundTrip.Num() == 6);
    for (int32_t i = 0; i < 6; ++i)
    {
        REQUIRE_NEAR(RoundTrip[i], RawValues[i], 1e-6);
    }

    // NaN rejection via Rust finite ingress
    const float NanValues[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
    const std::array<int64_t, 1> Dims4 = {4};
    auto NanRes = ue::FromTArrayViewFinite(TArrayView<const float>(NanValues, 4), Dims4);
    REQUIRE(!NanRes.has_value());
    REQUIRE(NanRes.error().code == SYNOP_ERR_NON_FINITE);

    // +Inf rejection via Rust finite ingress
    const float InfValues[4] = {1.0f, std::numeric_limits<float>::infinity(), 2.0f, 3.0f};
    auto InfRes = ue::FromTArrayViewFinite(TArrayView<const float>(InfValues, 4), Dims4);
    REQUIRE(!InfRes.has_value());
    REQUIRE(InfRes.error().code == SYNOP_ERR_NON_FINITE);

    std::printf("[PASS] UE5 SynopUnrealTypes (FromTArrayViewFinite + CopyF32ToTArray + NaN/Inf guard)\n");
}

// ============================================================================
// Test 2: SynopUnrealSpatial — LH Z-Up cm <-> OpenCV RH Y-Down m + LIVE 3DGS render
// ============================================================================
void TestUnrealSpatialAnd3dgs()
{
    namespace ue = synop::unreal;
    namespace d3 = synop::three_d;

    // 2a. Position conversion exact round-trip (UE cm -> OpenCV m -> UE cm)
    // UE: X=Forward(250cm), Y=Right(-125cm), Z=Up(400cm)
    // OpenCV: X_cv = Y_ue/100 = -1.25m, Y_cv = -Z_ue/100 = -4.0m, Z_cv = X_ue/100 = 2.5m
    const FVector UePos(250.0, -125.0, 400.0);
    const std::array<float, 3> CvPos = ue::UePositionCmToOpenCvMeters(UePos);
    REQUIRE_NEAR(CvPos[0], -1.25f, 1e-5);
    REQUIRE_NEAR(CvPos[1], -4.00f, 1e-5);
    REQUIRE_NEAR(CvPos[2],  2.50f, 1e-5);

    const FVector UeBack = ue::OpenCvMetersToUePositionCm(CvPos);
    REQUIRE_NEAR(UeBack.X, UePos.X, 1e-3);
    REQUIRE_NEAR(UeBack.Y, UePos.Y, 1e-3);
    REQUIRE_NEAR(UeBack.Z, UePos.Z, 1e-3);

    // 2b. Pose7 similarity transform verification:
    // Case 1: Identity
    const std::array<float, 7> PoseId = ue::UeTransformToOpenCvPose7(UePos, FQuat(0.0, 0.0, 0.0, 1.0));
    REQUIRE_NEAR(PoseId[0], -1.25f, 1e-5);
    REQUIRE_NEAR(PoseId[1], -4.00f, 1e-5);
    REQUIRE_NEAR(PoseId[2],  2.50f, 1e-5);
    REQUIRE_NEAR(PoseId[3],  1.00f, 1e-5);
    REQUIRE_NEAR(PoseId[4],  0.00f, 1e-5);
    REQUIRE_NEAR(PoseId[5],  0.00f, 1e-5);
    REQUIRE_NEAR(PoseId[6],  0.00f, 1e-5);

    // Case 2: +90 deg yaw about +Z_ue maps Forward (+X_ue) -> Right (+Y_ue).
    // In OpenCV, Forward (+Z_cv) must map to Right (+X_cv), i.e., +90 deg about +Y_cv!
    const double HalfAngle90 = 0.25 * 3.14159265358979323846;
    const FQuat Yaw90Ue(0.0, 0.0, std::sin(HalfAngle90), std::cos(HalfAngle90));
    const std::array<float, 7> PoseYaw = ue::UeTransformToOpenCvPose7(FVector(0.0, 0.0, 0.0), Yaw90Ue);
    const std::array<float, 4> QYawCv = {PoseYaw[3], PoseYaw[4], PoseYaw[5], PoseYaw[6]};
    const std::array<double, 3> ForwardRot = RotateByQuatWxyz(QYawCv, {0.0, 0.0, 1.0});
    REQUIRE_NEAR(ForwardRot[0], 1.0, 1e-5);
    REQUIRE_NEAR(ForwardRot[1], 0.0, 1e-5);
    REQUIRE_NEAR(ForwardRot[2], 0.0, 1e-5);

    // Case 3: Arbitrary 3D rotation invariance: R_cv * (P * v_ue) == P * (R_ue * v_ue)
    const double AxisNorm = std::sqrt(1.0 + 4.0 + 9.0);
    const double HalfTheta = 0.65;
    const double SinH = std::sin(HalfTheta);
    const FQuat ArbitraryUe(
        (1.0 / AxisNorm) * SinH,
        (-2.0 / AxisNorm) * SinH,
        (3.0 / AxisNorm) * SinH,
        std::cos(HalfTheta)
    );
    const std::array<float, 7> PoseArb = ue::UeTransformToOpenCvPose7(UePos, ArbitraryUe);
    const std::array<float, 4> QArbCv = {PoseArb[3], PoseArb[4], PoseArb[5], PoseArb[6]};
    const double QNorm = std::sqrt(
        static_cast<double>(QArbCv[0]) * QArbCv[0] +
        static_cast<double>(QArbCv[1]) * QArbCv[1] +
        static_cast<double>(QArbCv[2]) * QArbCv[2] +
        static_cast<double>(QArbCv[3]) * QArbCv[3]
    );
    REQUIRE_NEAR(QNorm, 1.0, 1e-5);

    const std::array<double, 3> TestVecUe = {0.7, -1.3, 2.1};
    const std::array<float, 4> QUeWxyz = {
        static_cast<float>(ArbitraryUe.W),
        static_cast<float>(ArbitraryUe.X),
        static_cast<float>(ArbitraryUe.Y),
        static_cast<float>(ArbitraryUe.Z),
    };
    const std::array<double, 3> RotUe = RotateByQuatWxyz(QUeWxyz, TestVecUe);
    // P * (R_ue * v_ue)
    const std::array<double, 3> ExpectedCv = {RotUe[1], -RotUe[2], RotUe[0]};
    // R_cv * (P * v_ue)
    const std::array<double, 3> TestVecCv = {TestVecUe[1], -TestVecUe[2], TestVecUe[0]};
    const std::array<double, 3> ActualCv = RotateByQuatWxyz(QArbCv, TestVecCv);
    REQUIRE_NEAR(ActualCv[0], ExpectedCv[0], 1e-4);
    REQUIRE_NEAR(ActualCv[1], ExpectedCv[1], 1e-4);
    REQUIRE_NEAR(ActualCv[2], ExpectedCv[2], 1e-4);

    // 2c. Camera intrinsics validation + LIVE GaussianSplat3dScene render
    auto BadFov = ue::UeCameraToIntrinsics(180.0f, 16u, 16u, 10.0f, 10000.0f);
    REQUIRE(!BadFov.has_value());
    auto BadClip = ue::UeCameraToIntrinsics(90.0f, 16u, 16u, 500.0f, 100.0f);
    REQUIRE(!BadClip.has_value());
    auto NanFov = ue::UeCameraToIntrinsics(std::numeric_limits<float>::quiet_NaN(), 16u, 16u, 10.0f, 1000.0f);
    REQUIRE(!NanFov.has_value() && NanFov.error().code == SYNOP_ERR_NON_FINITE);

    // 90 deg horizontal FOV at Width=16 -> fx = 16 / (2 * tan(45 deg)) = 8.0 px
    auto CamRes = ue::UeCameraToIntrinsics(90.0f, 16u, 12u, 10.0f, 10000.0f);
    REQUIRE(CamRes.has_value());
    REQUIRE(CamRes.value().width == 16u);
    REQUIRE(CamRes.value().height == 12u);
    REQUIRE_NEAR(CamRes.value().fx, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().fy, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().cx, 8.0f, 1e-4);
    REQUIRE_NEAR(CamRes.value().cy, 6.0f, 1e-4);

    auto SceneRes = d3::GaussianSplat3dScene::create(16u, 42u);
    REQUIRE(SceneRes.has_value());
    auto RenderRes = SceneRes.value().render_camera(CamRes.value(), {0.0f, 0.0f, 0.0f});
    REQUIRE(RenderRes.has_value());
    REQUIRE(RenderRes.value().image.numel().value() == 16u * 12u * 3u);
    REQUIRE(RenderRes.value().image.assert_finite().has_value());

    TArray<float> RenderedPixels;
    REQUIRE(ue::CopyF32ToTArray(RenderRes.value().image, RenderedPixels).has_value());
    REQUIRE(RenderedPixels.Num() == 16 * 12 * 3);

    std::printf("[PASS] UE5 SynopUnrealSpatial (LH Z-Up cm <-> OpenCV RH Y-Down m + live 3DGS render)\n");
}

// ============================================================================
// Test 3: SynopUnrealMedia — BGRA8 -> NCHW RGB + Interleaved PCM -> Mono + LIVE Log-Mel
// ============================================================================
void TestUnrealMediaAndAudio()
{
    namespace ue = synop::unreal;
    namespace aud = synop::audio;

    // 3a. PF_B8G8R8A8 FColor{B,G,R,A} -> NCHW [1, 3, H=2, W=2] RGB normalized planes
    TArray<FColor> Pixels(4);
    Pixels[0] = FColor(255,   0,   0, 255); // Red
    Pixels[1] = FColor(  0, 255,   0, 128); // Green
    Pixels[2] = FColor(  0,   0, 255,  64); // Blue
    Pixels[3] = FColor( 51, 102, 153, 255); // (0.2, 0.4, 0.6)

    // Verify FColor struct actually has B first in memory (PF_B8G8R8A8)
    const uint8_t* RawBytes = reinterpret_cast<const uint8_t*>(&Pixels[0]);
    REQUIRE(RawBytes[0] == 0 && RawBytes[1] == 0 && RawBytes[2] == 255 && RawBytes[3] == 255);

    auto ImgRes = ue::Bgra8PixelsToNchwF32(TArrayView<const FColor>(Pixels), 2u, 2u);
    REQUIRE(ImgRes.has_value());
    auto ShapeRes = ImgRes.value().as_tensor().shape();
    REQUIRE(ShapeRes.has_value() && ShapeRes.value().size() == 4u);
    REQUIRE(ShapeRes.value()[0] == 1 && ShapeRes.value()[1] == 3 &&
            ShapeRes.value()[2] == 2 && ShapeRes.value()[3] == 2);

    TArray<float> NchwOut;
    REQUIRE(ue::CopyF32ToTArray(ImgRes.value(), NchwOut).has_value());
    REQUIRE(NchwOut.Num() == 12);
    // R plane [0..3]
    REQUIRE_NEAR(NchwOut[0], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[1], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[2], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[3], 51.0f / 255.0f, 1e-5);
    // G plane [4..7]
    REQUIRE_NEAR(NchwOut[4], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[5], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[6], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[7], 102.0f / 255.0f, 1e-5);
    // B plane [8..11]
    REQUIRE_NEAR(NchwOut[8], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[9], 0.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[10], 1.0f, 1e-5);
    REQUIRE_NEAR(NchwOut[11], 153.0f / 255.0f, 1e-5);

    // Undersized pixel buffer rejection
    auto TooSmall = ue::Bgra8PixelsToNchwF32(TArrayView<const FColor>(Pixels), 4u, 4u);
    REQUIRE(!TooSmall.has_value());

    // 3b. Interleaved stereo PCM -> Mono finite tensor + NaN rejection + LIVE log-mel spectrogram
    const int32_t NumFrames = 1600; // 0.1s at 16 kHz
    TArray<float> StereoPcm(NumFrames * 2);
    for (int32_t f = 0; f < NumFrames; ++f)
    {
        const float Tone = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f) / 16000.0f);
        StereoPcm[f * 2 + 0] = Tone + 0.25f;
        StereoPcm[f * 2 + 1] = Tone - 0.25f;
    }

    auto MonoRes = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(StereoPcm), 2u);
    REQUIRE(MonoRes.has_value());
    REQUIRE(MonoRes.value().as_tensor().numel().value() == static_cast<size_t>(NumFrames));

    TArray<float> MonoSamples;
    REQUIRE(ue::CopyF32ToTArray(MonoRes.value(), MonoSamples).has_value());
    REQUIRE(MonoSamples.Num() == NumFrames);
    for (int32_t f = 0; f < 16; ++f)
    {
        const float Expected = std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f) / 16000.0f);
        REQUIRE_NEAR(MonoSamples[f], Expected, 1e-5);
    }

    // Feed downmixed mono PCM directly into LIVE Rust `synop::audio::log_mel_spectrogram`
    auto MelRes = aud::log_mel_spectrogram(
        std::span<const float>(MonoSamples.GetData(), static_cast<size_t>(MonoSamples.Num())),
        16000.0,
        256u,
        128u,
        32u,
        1e-10f
    );
    REQUIRE(MelRes.has_value());
    REQUIRE(MelRes.value().numel().value() > 0u);
    REQUIRE(MelRes.value().assert_finite().has_value());

    // Reject NaN in stereo PCM
    StereoPcm[17] = std::numeric_limits<float>::quiet_NaN();
    auto BadPcm = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(StereoPcm), 2u);
    REQUIRE(!BadPcm.has_value());
    REQUIRE(BadPcm.error().code == SYNOP_ERR_NON_FINITE);

    // Reject misaligned channel count
    const float Misaligned[3] = {0.1f, 0.2f, 0.3f};
    auto BadAlign = ue::InterleavedPcmToMonoTensorF32(TArrayView<const float>(Misaligned, 3), 2u);
    REQUIRE(!BadAlign.has_value());
    REQUIRE(BadAlign.error().code == SYNOP_ERR_INVALID_ARG);

    std::printf("[PASS] UE5 SynopUnrealMedia (BGRA8->NCHW RGB + Stereo PCM->Mono + live Log-Mel)\n");
}

// ============================================================================
// Test 4: SynopVecEnvComponent — FSynopVecEnvBridge + LIVE SyncVecEnv + LIVE EnvPpoTrainer
// ============================================================================
class FCartSimHandler final : public synop::unreal::ISynopVecEnvHandler
{
public:
    size_t ResetCalls{0u};
    size_t StepCalls{0u};

    synop::Expected<void> OnResetEnv(
        size_t EnvIndex,
        std::optional<uint64_t> Seed,
        std::span<float> OutObs
    ) noexcept override
    {
        ++ResetCalls;
        const float Base = 0.1f * static_cast<float>(EnvIndex + 1u) +
                           (Seed.has_value() ? static_cast<float>(Seed.value() % 7u) * 0.01f : 0.0f);
        for (size_t i = 0; i < OutObs.size(); ++i)
        {
            OutObs[i] = Base + 0.25f * static_cast<float>(i);
        }
        return {};
    }

    synop::Expected<synop::rl::EnvStepOutput> OnStepEnv(
        size_t EnvIndex,
        std::span<const float> Action,
        std::span<float> OutObs
    ) noexcept override
    {
        ++StepCalls;
        float ActionSum = 0.0f;
        for (float A : Action)
        {
            ActionSum += A;
        }
        for (size_t i = 0; i < OutObs.size(); ++i)
        {
            OutObs[i] = 0.5f * ActionSum + 0.1f * static_cast<float>(EnvIndex + i);
        }
        const float Reward = 1.0f - 0.1f * std::fabs(ActionSum);
        return synop::rl::EnvStepOutput{Reward, false, false};
    }
};

void TestUnrealVecEnvAndPpoTrainer()
{
    namespace ue = synop::unreal;
    namespace rl = synop::rl;

    FCartSimHandler Handler;
    {
        ue::FSynopVecEnvBridge Bridge;
        REQUIRE(!Bridge.IsInitialized());

        // Initialize LIVE Rust SyncVecEnv (2 envs, obs_dim=4, action_dim=2)
        auto InitRes = Bridge.Initialize(2u, 4u, 2u, &Handler);
        REQUIRE(InitRes.has_value());
        REQUIRE(Bridge.IsInitialized());
        REQUIRE(Bridge.NumEnvs() == 2u && Bridge.ObsDim() == 4u && Bridge.ActionDim() == 2u);

        // Test move stability (handler pointer remains valid after move!)
        ue::FSynopVecEnvBridge MovedBridge = std::move(Bridge);
        REQUIRE(!Bridge.IsInitialized());
        REQUIRE(MovedBridge.IsInitialized());

        // ResetAll directly into UE5 TArray<float>
        TArray<float> InitialObs;
        REQUIRE(MovedBridge.ResetAllToTArray(InitialObs, 42u).has_value());
        REQUIRE(InitialObs.Num() == 8);
        REQUIRE(Handler.ResetCalls == 2u);

        // StepAll from UE5 TArrayView<const float>
        const float ActionsRaw[4] = {0.25f, -0.10f, -0.50f, 0.75f};
        const TArray<float> ActionsArr(ActionsRaw, 4);
        auto StepRes = MovedBridge.StepAll(TArrayView<const float>(ActionsArr));
        REQUIRE(StepRes.has_value());
        REQUIRE(StepRes.value().obs_flat.size() == 8u);
        REQUIRE(StepRes.value().steps.size() == 2u);
        REQUIRE(Handler.StepCalls == 2u);
        REQUIRE_NEAR(StepRes.value().steps[0].reward, 1.0f - 0.1f * std::fabs(0.15f), 1e-5);
        REQUIRE_NEAR(StepRes.value().steps[1].reward, 1.0f - 0.1f * std::fabs(0.25f), 1e-5);

        // Deterministic Shutdown() + post-shutdown guard
        MovedBridge.Shutdown();
        REQUIRE(!MovedBridge.IsInitialized());
        auto AfterShutdown = MovedBridge.ResetAll();
        REQUIRE(!AfterShutdown.has_value());
    }

    // Drive LIVE Rust `synop::rl::EnvPpoTrainer` using the SAME UE5 `ISynopVecEnvHandler`
    auto PpoCfg = rl::default_env_ppo_config();
    PpoCfg.num_envs = 2u;
    PpoCfg.obs_dim = 4u;
    PpoCfg.action_dim = 2u;
    PpoCfg.rollout_steps = 4u;
    PpoCfg.ppo_epochs = 2u;

    uint64_t WeightGen = 0u;
    const size_t ResetsBeforePpo = Handler.ResetCalls;
    const size_t StepsBeforePpo = Handler.StepCalls;

    auto TrainerRes = rl::EnvPpoTrainer::create(
        PpoCfg,
        [](std::span<const float>, std::span<float> OutAct) noexcept -> synop::Expected<rl::ControlActResult> {
            for (float& A : OutAct)
            {
                A = 0.15f;
            }
            return rl::ControlActResult{-0.5f, 0.4f};
        },
        [](std::span<const float>) noexcept -> synop::Expected<float> {
            return 0.4f;
        },
        [](std::span<const float>, std::span<const float>) noexcept -> synop::Expected<rl::ControlEvalResult> {
            return rl::ControlEvalResult{-0.45f, 0.5f, 0.2f};
        },
        [&WeightGen](const rl::ControlUpdateInput&) noexcept -> synop::Expected<rl::ApplyStepResult> {
            ++WeightGen;
            return rl::ApplyStepResult{0.25, WeightGen};
        },
        [&Handler](size_t EnvIdx, std::optional<uint64_t> Seed, std::span<float> OutObs) noexcept -> synop::Expected<void> {
            return Handler.OnResetEnv(EnvIdx, Seed, OutObs);
        },
        [&Handler](size_t EnvIdx, std::span<const float> Act, std::span<float> OutObs) noexcept -> synop::Expected<rl::EnvStepOutput> {
            return Handler.OnStepEnv(EnvIdx, Act, OutObs);
        }
    );
    REQUIRE(TrainerRes.has_value() && TrainerRes.value().valid());

    auto StepSummary = TrainerRes.value().step();
    REQUIRE(StepSummary.has_value());
    REQUIRE(StepSummary.value().step == 1u);
    REQUIRE(std::isfinite(StepSummary.value().loss));
    REQUIRE(StepSummary.value().weight_generation >= 1u);
    REQUIRE(Handler.ResetCalls > ResetsBeforePpo);
    REQUIRE(Handler.StepCalls >= StepsBeforePpo + 8u);

    // Deterministic RAII teardown
    TrainerRes.value().reset();
    REQUIRE(!TrainerRes.value().valid());

    std::printf("[PASS] UE5 SynopVecEnvComponent (FSynopVecEnvBridge + live SyncVecEnv + live EnvPpoTrainer)\n");
}

// ============================================================================
// Test 5: SynopModelDistribution — Safetensors Manifest, MLP+LoRA Inference, Hot-Swap & Rollback
// ============================================================================
void TestUnrealModelDistributionSafetensors()
{
    namespace ue = synop::unreal;
    namespace io = synop::io;

    constexpr size_t kObs = 3u;
    constexpr size_t kHid = 4u;
    constexpr size_t kAct = 2u;
    constexpr size_t kRank = 2u;

    const std::array<float, kObs> ObsMean = {0.2f, -0.1f, 0.5f};
    const std::array<float, kObs> ObsInvStd = {1.0f, 2.0f, 0.5f};
    const std::array<float, kHid * kObs> W1 = {
         0.5f, -0.2f,  0.4f,
        -0.3f,  0.7f,  0.1f,
         0.6f,  0.2f, -0.5f,
         0.1f,  0.4f,  0.8f,
    };
    const std::array<float, kHid> B1 = {0.1f, -0.05f, 0.2f, 0.0f};
    const std::array<float, kAct * kHid> W2V1 = {
         0.9f,  0.3f,  0.5f,  0.2f,
        -0.4f, -0.1f,  0.1f, -0.2f,
    };
    const std::array<float, kAct> B2V1 = {0.3f, -0.2f};
    const std::array<float, kRank * kHid> LoraA = {
        0.25f, -0.10f, 0.15f, 0.20f,
       -0.05f,  0.30f, 0.10f, 0.05f,
    };
    const std::array<float, kAct * kRank> LoraB = {
         0.40f,  0.20f,
        -0.15f,  0.10f,
    };
    const std::array<float, 1> LoraScaleV1 = {0.5f};

    // v2 shifts logits decisively to Action 1.
    const std::array<float, kAct * kHid> W2V2 = {
        -0.6f, -0.2f, -0.3f, -0.1f,
         0.8f,  0.5f,  0.4f,  0.7f,
    };
    const std::array<float, kAct> B2V2 = {-0.5f, 0.9f};
    const std::array<float, 1> LoraScaleV2 = {0.25f};

    auto BuildSafetensors = [&](
        const std::array<float, kAct * kHid>& W2Data,
        const std::array<float, kAct>& B2Data,
        const std::array<float, 1>& ScaleData
    ) -> std::vector<uint8_t> {
        const std::array<int64_t, 1> D3 = {3};
        const std::array<int64_t, 2> D43 = {4, 3};
        const std::array<int64_t, 1> D4 = {4};
        const std::array<int64_t, 2> D24 = {2, 4};
        const std::array<int64_t, 1> D2 = {2};
        const std::array<int64_t, 2> D22 = {2, 2};
        const std::array<int64_t, 1> D1 = {1};

        auto Tm = synop::Tensor::from_f32_finite(ObsMean, D3);
        auto Ti = synop::Tensor::from_f32_finite(ObsInvStd, D3);
        auto Tw1 = synop::Tensor::from_f32_finite(W1, D43);
        auto Tb1 = synop::Tensor::from_f32_finite(B1, D4);
        auto Tw2 = synop::Tensor::from_f32_finite(W2Data, D24);
        auto Tb2 = synop::Tensor::from_f32_finite(B2Data, D2);
        auto Tla = synop::Tensor::from_f32_finite(LoraA, D24);
        auto Tlb = synop::Tensor::from_f32_finite(LoraB, D22);
        auto Tls = synop::Tensor::from_f32_finite(ScaleData, D1);
        REQUIRE(Tm && Ti && Tw1 && Tb1 && Tw2 && Tb2 && Tla && Tlb && Tls);

        const std::array<std::string_view, 9> Names = {
            "obs_mean", "obs_inv_std", "w1", "b1", "w2", "b2", "lora_a", "lora_b", "lora_scale"
        };
        const std::array<const synop::Tensor*, 9> Ptrs = {
            &Tm.value(), &Ti.value(), &Tw1.value(), &Tb1.value(), &Tw2.value(),
            &Tb2.value(), &Tla.value(), &Tlb.value(), &Tls.value()
        };
        auto Bytes = io::serialize_safetensors(Names, Ptrs);
        REQUIRE(Bytes.has_value() && !Bytes.value().empty());
        return std::move(Bytes.value());
    };

    auto RefLogits = [&](
        const std::array<float, kAct * kHid>& W2Data,
        const std::array<float, kAct>& B2Data,
        float Scale,
        const std::array<float, kObs>& Obs
    ) -> std::array<double, kAct> {
        std::array<double, kObs> X{};
        for (size_t i = 0u; i < kObs; ++i)
        {
            X[i] = (static_cast<double>(Obs[i]) - static_cast<double>(ObsMean[i])) *
                   static_cast<double>(ObsInvStd[i]);
        }
        std::array<double, kHid> H{};
        for (size_t h = 0u; h < kHid; ++h)
        {
            double Acc = static_cast<double>(B1[h]);
            for (size_t i = 0u; i < kObs; ++i) Acc += X[i] * static_cast<double>(W1[h * kObs + i]);
            H[h] = (Acc > 0.0) ? Acc : 0.0;
        }
        std::array<double, kRank> Low{};
        for (size_t r = 0u; r < kRank; ++r)
        {
            double Acc = 0.0;
            for (size_t h = 0u; h < kHid; ++h) Acc += H[h] * static_cast<double>(LoraA[r * kHid + h]);
            Low[r] = Acc;
        }
        std::array<double, kAct> Out{};
        for (size_t a = 0u; a < kAct; ++a)
        {
            double Acc = static_cast<double>(B2Data[a]);
            for (size_t h = 0u; h < kHid; ++h) Acc += H[h] * static_cast<double>(W2Data[a * kHid + h]);
            double Delta = 0.0;
            for (size_t r = 0u; r < kRank; ++r) Delta += Low[r] * static_cast<double>(LoraB[a * kRank + r]);
            Out[a] = Acc + Delta * static_cast<double>(Scale);
        }
        return Out;
    };

    const std::vector<uint8_t> V1Bytes = BuildSafetensors(W2V1, B2V1, LoraScaleV1);
    const std::vector<uint8_t> V2Bytes = BuildSafetensors(W2V2, B2V2, LoraScaleV2);

    const ue::FSynopArtifactManifest Manifest =
        ue::FSynopLinearPolicyModel::BuildManifest(kObs, kHid, kAct, true, true);

    // Reject wrong-shape manifest
    const ue::FSynopArtifactManifest WrongManifest =
        ue::FSynopLinearPolicyModel::BuildManifest(kObs + 1u, kHid, kAct, true, true);
    {
        auto BundleV1 = io::deserialize_safetensors(V1Bytes);
        REQUIRE(BundleV1.has_value());
        REQUIRE(Manifest.ValidateSafetensors(BundleV1.value()).has_value());
        REQUIRE(!WrongManifest.ValidateSafetensors(BundleV1.value()).has_value());
    }

    // Reject missing key & NaN tensor in manifest validation
    {
        const float NanData[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        const std::array<int64_t, 1> D2 = {2};
        auto NanTensor = synop::Tensor::from_f32(NanData, D2);
        REQUIRE(NanTensor.has_value());
        const std::array<std::string_view, 1> Names = {"b2"};
        const std::array<const synop::Tensor*, 1> Ptrs = {&NanTensor.value()};
        auto NanBytes = io::serialize_safetensors(Names, Ptrs);
        REQUIRE(NanBytes.has_value());
        auto NanBundle = io::deserialize_safetensors(NanBytes.value());
        REQUIRE(NanBundle.has_value());

        ue::FSynopArtifactManifest NanManifest{};
        NanManifest.AddTensor(ue::FSynopTensorSpec::Exact("b2", {2}, true, true));
        auto NanCheck = NanManifest.ValidateSafetensors(NanBundle.value());
        REQUIRE(!NanCheck.has_value() && NanCheck.error().code == SYNOP_ERR_NON_FINITE);

        auto MissingCheck = Manifest.ValidateSafetensors(NanBundle.value());
        REQUIRE(!MissingCheck.has_value() && MissingCheck.error().code == SYNOP_ERR_INVALID_ARG);
    }

    // Load v1 from UE5 TArray<uint8_t> and verify exact inference + softmax
    TArray<uint8_t> ArrV1(V1Bytes.data(), static_cast<int32_t>(V1Bytes.size()));
    ue::FSynopLinearPolicyModel Policy;
    REQUIRE(Policy.LoadFromMemory(TArrayView<const uint8_t>(ArrV1), &Manifest, "v1").has_value());
    REQUIRE(Policy.IsLoaded() && Policy.HasObsNorm() && Policy.HasLora());
    REQUIRE(Policy.ObsDim() == kObs && Policy.HiddenDim() == kHid && Policy.ActionDim() == kAct);
    const uint64_t GenV1 = Policy.ActiveGeneration();
    REQUIRE(GenV1 >= 1u);

    const std::array<float, kObs> SampleObs = {0.9f, 0.4f, 1.3f};
    const TArray<float> ObsArr(SampleObs.data(), static_cast<int32_t>(kObs));
    TArray<float> Logits;
    TArray<float> Probs;
    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), Logits).has_value());
    REQUIRE(Policy.InferProbabilities(TArrayView<const float>(ObsArr), Probs).has_value());
    REQUIRE(Logits.Num() == static_cast<int32_t>(kAct));
    REQUIRE(Probs.Num() == static_cast<int32_t>(kAct));

    const auto RefV1 = RefLogits(W2V1, B2V1, LoraScaleV1[0], SampleObs);
    REQUIRE_NEAR(Logits[0], RefV1[0], 1e-4);
    REQUIRE_NEAR(Logits[1], RefV1[1], 1e-4);
    REQUIRE_NEAR(Probs[0] + Probs[1], 1.0, 1e-5);
    REQUIRE(Logits[0] > Logits[1]);

    // Reject NaN observation at inference time
    const float NanObs[3] = {0.1f, std::numeric_limits<float>::quiet_NaN(), 0.2f};
    auto NanInfer = Policy.InferLogits(TArrayView<const float>(NanObs, 3), Logits);
    REQUIRE(!NanInfer.has_value() && NanInfer.error().code == SYNOP_ERR_NON_FINITE);

    // Hot-swap v1 -> v2 and verify live cutover + rollback
    TArray<uint8_t> ArrV2(V2Bytes.data(), static_cast<int32_t>(V2Bytes.size()));
    auto SwapRes = Policy.HotSwapFromMemory(TArrayView<const uint8_t>(ArrV2), &Manifest, "v2");
    REQUIRE(SwapRes.has_value());
    REQUIRE(SwapRes.value().previous_gen == GenV1);
    REQUIRE(SwapRes.value().active_gen > GenV1);
    REQUIRE(SwapRes.value().rollback_retained == 1u);
    REQUIRE(Policy.CanRollback());

    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), Logits).has_value());
    const auto RefV2 = RefLogits(W2V2, B2V2, LoraScaleV2[0], SampleObs);
    REQUIRE_NEAR(Logits[0], RefV2[0], 1e-4);
    REQUIRE_NEAR(Logits[1], RefV2[1], 1e-4);
    REQUIRE(Logits[1] > Logits[0]);

    // Rollback v2 -> v1
    auto RollbackRes = Policy.Rollback();
    REQUIRE(RollbackRes.has_value());
    REQUIRE(RollbackRes.value().rollback_retained == 0u);
    REQUIRE(!Policy.CanRollback());

    REQUIRE(Policy.InferLogits(TArrayView<const float>(ObsArr), Logits).has_value());
    REQUIRE_NEAR(Logits[0], RefV1[0], 1e-4);
    REQUIRE_NEAR(Logits[1], RefV1[1], 1e-4);

    // Second hot-swap + explicit commit drops rollback state
    auto Swap2Res = Policy.HotSwapFromMemory(TArrayView<const uint8_t>(ArrV2), &Manifest, "v2-final");
    REQUIRE(Swap2Res.has_value() && Policy.CanRollback());
    REQUIRE(Policy.CommitHotSwap().has_value());
    REQUIRE(!Policy.CanRollback());
    REQUIRE(!Policy.Rollback().has_value());

    std::printf("[PASS] UE5 SynopModelDistribution (Safetensors manifest + MLP/LoRA inference + hot-swap + rollback)\n");
}

// ============================================================================
// Test 6: SynopModelDistribution — GGUF v3 Distribution, Manifest & Quantized Linear
// ============================================================================
void TestUnrealModelDistributionGguf()
{
    namespace ue = synop::unreal;
    namespace io = synop::io;
    namespace cmp = synop::compute;

    constexpr size_t kOut = 2u;
    constexpr size_t kIn = 256u;

    std::vector<float> WVals(kOut * kIn, 0.0f);
    for (size_t o = 0u; o < kOut; ++o)
    {
        for (size_t k = 0u; k < kIn; ++k)
        {
            WVals[o * kIn + k] = 0.05f * std::sin(static_cast<float>(o * 11u + k) * 0.17f);
        }
    }
    const std::array<float, kOut> BVals = {0.2f, -0.3f};
    const std::array<int64_t, 2> WDims = {static_cast<int64_t>(kOut), static_cast<int64_t>(kIn)};
    const std::array<int64_t, 1> BDims = {static_cast<int64_t>(kOut)};

    auto TW = synop::Tensor::from_f32_finite(WVals, WDims);
    auto TB = synop::Tensor::from_f32_finite(BVals, BDims);
    REQUIRE(TW && TB);

    auto Writer = io::GgufWriter::create();
    REQUIRE(Writer.has_value());
    REQUIRE(Writer.value().add_meta_str("general.architecture", "synop-ue5-test").has_value());
    REQUIRE(Writer.value().add_dense_tensor("proj.weight", TW.value()).has_value());
    REQUIRE(Writer.value().add_dense_tensor("proj.bias", TB.value()).has_value());
    auto GBytes = Writer.value().finish_bytes();
    REQUIRE(GBytes.has_value() && !GBytes.value().empty());

    ue::FSynopArtifactManifest Manifest{};
    Manifest.AddTensor(ue::FSynopTensorSpec::Exact("proj.weight", {2, 256}, true));
    Manifest.AddTensor(ue::FSynopTensorSpec::Exact("proj.bias", {2}, true));

    ue::FSynopArtifactManifest BadManifest{};
    BadManifest.AddTensor(ue::FSynopTensorSpec::Exact("proj.weight", {4, 256}, true));

    ue::FSynopTrainedArtifactStore Store;
    REQUIRE(!Store.LoadGgufFromMemory(GBytes.value(), &BadManifest, "bad").has_value());
    auto Slot = Store.LoadGgufFromMemory(GBytes.value(), &Manifest, "gguf-v3");
    REQUIRE(Slot.has_value() && Store.HasGguf() && Slot.value().TensorCount == 2u);
    REQUIRE(Store.ActiveGguf().version().value() == 3u);

    auto UnpackedW = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(Store.ActiveGguf(), "proj.weight");
    auto UnpackedB = ue::FSynopTrainedArtifactStore::ExtractGgufF32Tensor(Store.ActiveGguf(), "proj.bias");
    REQUIRE(UnpackedW.has_value() && UnpackedB.has_value());

    TArray<float> XArr(static_cast<int32_t>(kIn));
    for (size_t k = 0u; k < kIn; ++k) XArr[static_cast<int32_t>(k)] = 0.4f * std::cos(static_cast<float>(k) * 0.11f);
    const std::array<int64_t, 2> XDims = {1, static_cast<int64_t>(kIn)};
    auto XT = ue::FromTArrayViewFinite(TArrayView<const float>(XArr), XDims);
    REQUIRE(XT.has_value());

    std::array<double, kOut> Ref{};
    for (size_t o = 0u; o < kOut; ++o)
    {
        double Acc = static_cast<double>(BVals[o]);
        for (size_t k = 0u; k < kIn; ++k)
        {
            Acc += static_cast<double>(XArr[static_cast<int32_t>(k)]) * static_cast<double>(WVals[o * kIn + k]);
        }
        Ref[o] = Acc;
    }

    auto PackedQ8 = cmp::gguf_pack_q8_0(UnpackedW.value().as_tensor());
    REQUIRE(PackedQ8.has_value());
    auto YQ8 = cmp::gguf_linear(
        XT.value().as_tensor(),
        PackedQ8.value(),
        kOut,
        kIn,
        cmp::GgufScheme::Q8_0,
        &UnpackedB.value().as_tensor()
    );
    REQUIRE(YQ8.has_value() && YQ8.value().assert_finite().has_value());
    TArray<float> OutQ8;
    REQUIRE(ue::CopyF32ToTArray(YQ8.value(), OutQ8).has_value());
    REQUIRE(OutQ8.Num() == static_cast<int32_t>(kOut));
    REQUIRE_NEAR(OutQ8[0], Ref[0], 0.05);
    REQUIRE_NEAR(OutQ8[1], Ref[1], 0.05);

    auto Fp8W = cmp::quantize_fp8_e4m3(UnpackedW.value().as_tensor(), true);
    REQUIRE(Fp8W.has_value());
    auto YFp8 = cmp::fp8_scaled_linear(
        XT.value().as_tensor(),
        Fp8W.value().w_fp8,
        Fp8W.value().scale,
        false,
        &UnpackedB.value().as_tensor()
    );
    REQUIRE(YFp8.has_value() && YFp8.value().assert_finite().has_value());
    TArray<float> OutFp8;
    REQUIRE(ue::CopyF32ToTArray(YFp8.value(), OutFp8).has_value());
    REQUIRE_NEAR(OutFp8[0], Ref[0], 0.25);
    REQUIRE_NEAR(OutFp8[1], Ref[1], 0.25);

    std::printf("[PASS] UE5 SynopModelDistribution GGUF (parse + manifest + Q8_0 & FP8 quantized linear)\n");
}

// ============================================================================
// Test 7: SynopServingRuntime — FSynopNpcDialogueSession (Prefix Cache + Grammar + LoRA)
// ============================================================================
void TestUnrealServingNpcDialogue()
{
    namespace ue = synop::unreal;

    ue::FSynopNpcDialogueConfig Cfg{};
    Cfg.VocabSize = 8u;
    Cfg.PageSizeTokens = 4u;
    Cfg.MaxNewTokens = 8u;
    Cfg.PersonaLoraId = 7u;
    Cfg.bGreedy = true;
    Cfg.VocabEntries = {
        "<eos>",
        "{\"cmd\":\"",
        "trade",
        "patrol",
        "attack",
        "\"}",
        "FORBIDDEN_TOKEN",
        "extra",
    };
    Cfg.SpecialTokenIds = {0u};
    Cfg.EosTokenIds = {0u};
    // Strictly allow JSON command grammar tokens only (token 6 is forbidden!).
    Cfg.AllowedGrammarTokens = {0u, 1u, 2u, 5u};

    ue::FSynopNpcDialogueSession Session;
    REQUIRE(Session.Initialize(Cfg).has_value());
    REQUIRE(Session.IsInitialized());
    REQUIRE(Session.ActivePersonaLoraId() == 7u);
    REQUIRE(Session.HasGrammarConstraint());
    REQUIRE(Session.ResidentLoraAdapterCount().has_value());

    // Prefix cache: 8 tokens = 2 pages of 4 tokens
    const std::array<uint32_t, 8> SystemPrompt = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 1u};
    auto FirstPrime = Session.PrimeSystemPromptPrefix(SystemPrompt);
    REQUIRE(FirstPrime.has_value());
    REQUIRE(FirstPrime.value().matched_tokens == 0u);

    auto SecondPrime = Session.PrimeSystemPromptPrefix(SystemPrompt);
    REQUIRE(SecondPrime.has_value());
    REQUIRE(SecondPrime.value().matched_pages == 2u);
    REQUIRE(SecondPrime.value().matched_tokens == 8u);
    REQUIRE(SecondPrime.value().recompute_saved_tokens == 8u);

    // Different NPC persona LoRA ID must NOT falsely collide with persona 7's cached pages
    Session.SetPersonaLoraId(99u);
    auto OtherPersonaPrime = Session.PrimeSystemPromptPrefix(SystemPrompt);
    REQUIRE(OtherPersonaPrime.has_value());
    REQUIRE(OtherPersonaPrime.value().matched_tokens == 0u);

    // Switching back to persona 7 hits the original cached prefix pages again
    Session.SetPersonaLoraId(7u);
    auto ThirdPrime = Session.PrimeSystemPromptPrefix(SystemPrompt);
    REQUIRE(ThirdPrime.has_value() && ThirdPrime.value().matched_tokens == 8u);
    REQUIRE(Session.TotalPrefixHitTokens() == 16u);
    auto Metrics = Session.PrefixCacheMetrics();
    REQUIRE(Metrics.has_value() && Metrics.value().hit_tokens_total >= 16u);

    // Stream tokens within a 2-token-per-tick UE5 frame budget while testing grammar masking
    REQUIRE(Session.ResetTurn(SystemPrompt).has_value());
    std::string FullOutput;

    // Tick 1 (budget = 2): raw logits heavily prefer FORBIDDEN token 6 (+20.0), but grammar FSM
    // must mask token 6 out and emit allowed tokens 1 ("{\"cmd\":\"") and 2 ("trade")!
    auto Tick1 = Session.StepTokens(
        2u,
        [](uint32_t LocalStep, std::span<const uint32_t>, std::span<float> OutLogits) noexcept -> synop::Expected<void> {
            for (float& V : OutLogits) V = -5.0f;
            OutLogits[6] = 20.0f; // Disallowed by grammar bitmask!
            OutLogits[LocalStep == 0u ? 1u : 2u] = 4.0f;
            return {};
        }
    );
    REQUIRE(Tick1.has_value());
    REQUIRE(Tick1.value().TokensEmittedThisTick == 2u);
    REQUIRE(!Tick1.value().bFinished);
    REQUIRE(Tick1.value().EmittedTokenIds.size() == 2u);
    REQUIRE(Tick1.value().EmittedTokenIds[0] == 1u && Tick1.value().EmittedTokenIds[1] == 2u);
    REQUIRE(Tick1.value().ActivePersonaLoraId == 7u);
    FullOutput += Tick1.value().DeltaText;

    // Tick 2 (budget = 4): emits token 5 ("\"}") then EOS token 0 -> stops early at 2 tokens!
    auto Tick2 = Session.StepTokens(
        4u,
        [](uint32_t LocalStep, std::span<const uint32_t>, std::span<float> OutLogits) noexcept -> synop::Expected<void> {
            for (float& V : OutLogits) V = -5.0f;
            OutLogits[6] = 20.0f; // Still disallowed
            OutLogits[LocalStep == 0u ? 5u : 0u] = 4.0f;
            return {};
        }
    );
    REQUIRE(Tick2.has_value());
    REQUIRE(Tick2.value().TokensEmittedThisTick == 2u);
    REQUIRE(Tick2.value().bFinished);
    REQUIRE(Tick2.value().StopReason == synop::serve::StopReason::EosToken);
    FullOutput += Tick2.value().DeltaText;
    REQUIRE(FullOutput == "{\"cmd\":\"trade\"}");

    Session.Shutdown();
    REQUIRE(!Session.IsInitialized());
    std::printf("[PASS] UE5 SynopServingRuntime Dialogue (PrefixRadixCache + GrammarBitmaskFsm + MultiLoRA + streaming)\n");
}

// ============================================================================
// Test 8: SynopServingRuntime — FSynopPipelineServeBridge (4 Paradigms + Finite Guard)
// ============================================================================
void TestUnrealServingPipelineBridge()
{
    namespace ue = synop::unreal;
    namespace srv = synop::serve;

    static constexpr std::string_view kTinyLlamaJson =
        R"({"model_type":"llama","vocab_size":32,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"max_position_embeddings":32})";

    auto Bundle = srv::ServingRuntimeBundle::from_hf_json(kTinyLlamaJson, 42u, 8u);
    REQUIRE(Bundle.has_value());

    auto Greedy = srv::sampling_params_greedy(4u);
    REQUIRE(Greedy.has_value());
    const std::array<uint32_t, 1> Eos = {0u};
    auto StopEval = srv::StopCriteriaEvaluator::create(Eos, 4u, 0u);
    REQUIRE(StopEval.has_value());

    ue::FSynopPipelineServeBridge Bridge;
    REQUIRE(Bridge.Initialize().has_value());
    REQUIRE(Bridge.IsInitialized());

    // Register all 4 serving pipeline paradigms
    REQUIRE(Bridge.RegisterAutoregressive("npc_chat", Bundle.value(), Greedy.value(), StopEval.value(), 42u).has_value());
    REQUIRE(Bridge.RegisterEncoder("scene_embed", Bundle.value(), srv::EncoderPoolingMode::MeanPool, true).has_value());

    TArray<float> Lower(16);
    TArray<float> Upper(16);
    for (int32_t i = 0; i < 16; ++i)
    {
        Lower[i] = -1.0f;
        Upper[i] = 1.0f;
    }
    REQUIRE(Bridge.RegisterRealtimeControl(
        "locomotion_ctrl",
        Bundle.value(),
        TArrayView<const float>(Lower),
        TArrayView<const float>(Upper),
        60.0f,
        4u
    ).has_value());
    REQUIRE(Bridge.RegisterWorldRollout("world_sim", Bundle.value()).has_value());

    REQUIRE(Bridge.RouteCount().value() == 4u);
    REQUIRE(Bridge.RouteKind("npc_chat").value() == srv::PipelineKind::Autoregressive);
    REQUIRE(Bridge.RouteKind("scene_embed").value() == srv::PipelineKind::Encoder);
    REQUIRE(Bridge.RouteKind("locomotion_ctrl").value() == srv::PipelineKind::RealtimeControl);
    REQUIRE(Bridge.RouteKind("world_sim").value() == srv::PipelineKind::WorldRollout);

    // Execute live routes on UE5 TArray<float> [1, 2, 16] hidden states
    TArray<float> InputArr(32);
    for (int32_t i = 0; i < 32; ++i)
    {
        InputArr[i] = 0.05f * static_cast<float>((i % 7) - 3);
    }
    const std::array<int64_t, 3> InDims = {1, 2, 16};

    TArray<float> OutAr;
    auto ArRes = Bridge.ExecuteRoute("npc_chat", TArrayView<const float>(InputArr), InDims, OutAr, 2u, 16u);
    REQUIRE(ArRes.has_value());
    REQUIRE(ArRes.value().info.steps_executed >= 1u);
    REQUIRE(!ArRes.value().generated_tokens.empty());
    REQUIRE(OutAr.Num() == static_cast<int32_t>(ArRes.value().generated_tokens.size()));

    TArray<float> OutEnc;
    auto EncRes = Bridge.ExecuteRoute("scene_embed", TArrayView<const float>(InputArr), InDims, OutEnc, 1u, 0u);
    REQUIRE(EncRes.has_value());
    REQUIRE(EncRes.value().info.steps_executed >= 1u);
    REQUIRE(OutEnc.Num() == 4);

    TArray<float> OutCtrl;
    auto CtrlRes = Bridge.ExecuteRoute("locomotion_ctrl", TArrayView<const float>(InputArr), InDims, OutCtrl, 1u, 0u);
    REQUIRE(CtrlRes.has_value());
    REQUIRE(CtrlRes.value().info.steps_executed == 1u);
    REQUIRE(CtrlRes.value().info.safety_clamped == 1u);
    REQUIRE(OutCtrl.Num() == 4);

    // NaN input must be rejected across the finite ingress boundary
    InputArr[5] = std::numeric_limits<float>::quiet_NaN();
    auto NanExec = Bridge.ExecuteRoute("scene_embed", TArrayView<const float>(InputArr), InDims, OutEnc, 1u, 0u);
    REQUIRE(!NanExec.has_value() && NanExec.error().code == SYNOP_ERR_NON_FINITE);

    Bridge.Shutdown();
    REQUIRE(!Bridge.IsInitialized());
    std::printf("[PASS] UE5 SynopServingRuntime PipelineBridge (Autoregressive + Encoder + RealtimeControl + WorldRollout)\n");
}

} // namespace

int main()
{
    // Confirm the toxic macros remain active in caller scope
    check(TRUE == 1);
    verify(FALSE == 0);
    REQUIRE(ensure(min(2, 5) == 2 && max(2, 5) == 5));
    REQUIRE(PI > 3.14f);

    TestUnrealTypes();
    TestUnrealSpatialAnd3dgs();
    TestUnrealMediaAndAudio();
    TestUnrealVecEnvAndPpoTrainer();
    TestUnrealModelDistributionSafetensors();
    TestUnrealModelDistributionGguf();
    TestUnrealServingNpcDialogue();
    TestUnrealServingPipelineBridge();

    std::printf("[PASS] ALL UE5 native C++20 adapter tests passed under macro-polluted -fno-exceptions -fno-rtti!\n");
    return 0;
}
