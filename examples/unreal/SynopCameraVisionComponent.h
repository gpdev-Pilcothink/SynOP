#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Containers/StringConv.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "SynopModelDistribution.h"
#include "SynopUnrealMedia.h"
#include "SynopCameraVisionComponent.generated.h"

/**
 * Drop-in Unreal Engine 5 `UActorComponent` example converting UE5 `PF_B8G8R8A8` (`TArray<FColor>`)
 * render-target frames into finite-verified NCHW `[1, 3, H, W]` RGB tensors via `SynopUnrealMedia.h`
 * and classifying them in real time with an offline-trained `.safetensors` classifier loaded into
 * `synop::unreal::FSynopLinearPolicyModel`.
 */
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class USynopCameraVisionComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Vision")
    FString ClassifierSafetensorsPath;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Vision", meta = (ClampMin = "1"))
    int32 CaptureWidth = 16;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Vision", meta = (ClampMin = "1"))
    int32 CaptureHeight = 16;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Vision", meta = (ClampMin = "2"))
    int32 NumClasses = 4;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SynOP|Vision")
    int32 LastPredictedClass = -1;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SynOP|Vision")
    float LastConfidence = 0.0f;

    USynopCameraVisionComponent()
    {
        PrimaryComponentTick.bCanEverTick = false;
    }

    virtual void BeginPlay() override
    {
        Super::BeginPlay();

        if (ClassifierSafetensorsPath.IsEmpty())
        {
            return;
        }

        const FString ResolvedPath = FPaths::IsRelative(ClassifierSafetensorsPath)
            ? FPaths::ConvertRelativePathToFull(FPaths::ProjectContentDir(), ClassifierSafetensorsPath)
            : ClassifierSafetensorsPath;

        TArray<uint8> ModelBytes;
        if (FFileHelper::LoadFileToArray(ModelBytes, *ResolvedPath) && ModelBytes.Num() > 0)
        {
            (void)LoadClassifierFromMemory(TArrayView<const uint8>(ModelBytes));
        }
    }

    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override
    {
        Classifier.Shutdown();
        Super::EndPlay(EndPlayReason);
    }

    /**
     * Loads and validates an offline-trained `.safetensors` image classifier whose input dimension
     * matches `3 * CaptureWidth * CaptureHeight` (RGB NCHW).
     */
    [[nodiscard]] synop::Expected<void> LoadClassifierFromMemory(
        const TArrayView<const uint8>& ModelBytes,
        std::string_view VersionTag = "vision-v1"
    )
    {
        const int64_t ExpectedInputDim =
            static_cast<int64_t>(3) * static_cast<int64_t>(CaptureWidth) * static_cast<int64_t>(CaptureHeight);

        synop::unreal::FSynopArtifactManifest Manifest{};
        Manifest.ModelName = "ue5_camera_vision_classifier";
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::Exact("w1", {-1, ExpectedInputDim}, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::WithRank("b1", 1u, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::Exact("w2", {static_cast<int64_t>(NumClasses), -1}, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::WithNumel("b2", static_cast<size_t>(NumClasses), true));

        return Classifier.LoadFromMemory(ModelBytes, &Manifest, VersionTag);
    }

    /**
     * Classifies a `PF_B8G8R8A8` pixel buffer captured from a `UTextureRenderTarget2D` or
     * `USceneCaptureComponent2D`, outputting the winning class index and softmax confidence.
     */
    [[nodiscard]] synop::Expected<void> ClassifyFrameBgra8(
        const TArray<FColor>& Pixels,
        int32& OutBestClass,
        float& OutConfidence
    )
    {
        if (!Classifier.IsLoaded())
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "vision classifier model is not loaded");
        }

        // Convert UE5 BGRA8 -> proven-finite NCHW [1, 3, H, W] RGB normalized to [0.0f, 1.0f].
        auto ImageTensorRes = synop::unreal::Bgra8PixelsToNchwF32(
            TArrayView<const FColor>(Pixels),
            static_cast<uint32_t>(CaptureWidth),
            static_cast<uint32_t>(CaptureHeight)
        );
        if (!ImageTensorRes)
        {
            return ImageTensorRes.error();
        }

        TArray<float> ClassProbs;
        auto InferRes = Classifier.InferProbabilitiesTensor(ImageTensorRes.value(), ClassProbs);
        if (!InferRes)
        {
            return InferRes.error();
        }
        if (ClassProbs.Num() <= 0)
        {
            return synop::ErrorInfo::make(SYNOP_ERR_INVALID_ARG, "classifier produced empty probability vector");
        }

        int32 BestIdx = 0;
        float BestProb = ClassProbs[0];
        for (int32 Idx = 1; Idx < ClassProbs.Num(); ++Idx)
        {
            if (ClassProbs[Idx] > BestProb)
            {
                BestProb = ClassProbs[Idx];
                BestIdx = Idx;
            }
        }

        LastPredictedClass = BestIdx;
        LastConfidence = BestProb;
        OutBestClass = BestIdx;
        OutConfidence = BestProb;
        return {};
    }

    /**
     * Convenience helper that reads pixels from a UE5 `UTextureRenderTarget2D` on the game thread
     * and runs `ClassifyFrameBgra8`.
     */
    bool ClassifyRenderTarget(UTextureRenderTarget2D* RenderTarget, int32& OutBestClass, float& OutConfidence)
    {
        if (RenderTarget == nullptr)
        {
            return false;
        }
        FTextureRenderTargetResource* Resource = RenderTarget->GameThread_GetRenderTargetResource();
        if (Resource == nullptr)
        {
            return false;
        }

        TArray<FColor> Pixels;
        if (!Resource->ReadPixels(Pixels))
        {
            return false;
        }

        return ClassifyFrameBgra8(Pixels, OutBestClass, OutConfidence).has_value();
    }

private:
    synop::unreal::FSynopLinearPolicyModel Classifier;
};
