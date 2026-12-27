#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "Containers/StringConv.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "SynopModelDistribution.h"
#include "SynopModelServingComponent.generated.h"

/**
 * Unreal Engine 5 UHT-compliant `UActorComponent` for real-time model serving and zero-downtime
 * `.safetensors` weight distribution.
 *
 * Weights are trained offline in Python/Rust, packaged in UE5 Content/Pak assets or streamed from
 * memory, manifest-verified on load, and executed synchronously inside gameplay frame budgets.
 *
 * Note: Pure C++20 artifact/serving types live in `SynopModelDistribution.h` so `UCLASS()` and
 * `SynopModelServingComponent.generated.h` remain unconditionally top-level for UnrealHeaderTool.
 */
UCLASS(ClassGroup = (SynOP), meta = (BlueprintSpawnableComponent))
class SYNOPRUNTIME_API USynopModelServingComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Serving")
    FString ModelAssetPath;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Serving")
    int32 ObsDim = 4;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Serving")
    int32 ActionDim = 2;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Serving")
    bool bAutoLoadOnBeginPlay = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|Serving")
    bool bEnableHotSwap = true;

    USynopModelServingComponent()
    {
        PrimaryComponentTick.bCanEverTick = false;
    }

    virtual void BeginPlay() override
    {
        Super::BeginPlay();

        if (!bAutoLoadOnBeginPlay || ModelAssetPath.IsEmpty() || ObsDim <= 0 || ActionDim <= 0)
        {
            return;
        }

        const FString ResolvedPath = FPaths::IsRelative(ModelAssetPath)
            ? FPaths::ConvertRelativePathToFull(FPaths::ProjectContentDir(), ModelAssetPath)
            : ModelAssetPath;

        TArray<uint8> FileBytes;
        if (FFileHelper::LoadFileToArray(FileBytes, *ResolvedPath) && FileBytes.Num() > 0)
        {
            (void)LoadModelFromMemory(TArrayView<const uint8>(FileBytes));
            return;
        }

        const FTCHARToUTF8 PathUtf8(*ResolvedPath);
        const synop::unreal::FSynopArtifactManifest Manifest = BuildShapeManifest();
        (void)PolicyModel.LoadFromFile(
            std::string_view(PathUtf8.Get(), static_cast<size_t>(PathUtf8.Length())),
            &Manifest,
            "beginplay"
        );
    }

    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override
    {
        PolicyModel.Shutdown();
        Super::EndPlay(EndPlayReason);
    }

    /**
     * Loads and validates a `.safetensors` policy artifact from UE5 Pak/Asset memory bytes.
     */
    [[nodiscard]] synop::Expected<void> LoadModelFromMemory(
        const TArrayView<const uint8>& ModelBytes,
        std::string_view VersionTag = "v1"
    )
    {
        if (ObsDim <= 0 || ActionDim <= 0)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "ObsDim and ActionDim must both be > 0 before loading a model"
            );
        }
        const synop::unreal::FSynopArtifactManifest Manifest = BuildShapeManifest();
        return PolicyModel.LoadFromMemory(ModelBytes, &Manifest, VersionTag);
    }

    /**
     * Atomically hot-swaps the active policy weights from a new `.safetensors` memory buffer.
     * Previous weights remain retained for zero-downtime rollback until `CommitHotSwap()`.
     */
    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> HotSwapModelFromMemory(
        const TArrayView<const uint8>& ModelBytes,
        std::string_view VersionTag = "v2"
    )
    {
        if (!bEnableHotSwap)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "hot-swap is disabled on this USynopModelServingComponent"
            );
        }
        const synop::unreal::FSynopArtifactManifest Manifest = BuildShapeManifest();
        return PolicyModel.HotSwapFromMemory(ModelBytes, &Manifest, VersionTag);
    }

    /**
     * Rolls back immediately to the previously retained weight generation.
     */
    [[nodiscard]] synop::Expected<SynopServeWeightSwapReceipt> RollbackLastModel() noexcept
    {
        if (!bEnableHotSwap)
        {
            return synop::ErrorInfo::make(
                SYNOP_ERR_INVALID_ARG,
                "hot-swap rollback is disabled on this USynopModelServingComponent"
            );
        }
        return PolicyModel.Rollback();
    }

    /**
     * Runs real-time finite-verified inference from a UE5 sensor/observation array into `OutAction`.
     */
    [[nodiscard]] synop::Expected<void> InferAction(
        const TArrayView<const float>& Observation,
        TArray<float>& OutAction
    ) const noexcept
    {
        return PolicyModel.InferLogits(Observation, OutAction);
    }

    [[nodiscard]] synop::Expected<void> InferActionProbabilities(
        const TArrayView<const float>& Observation,
        TArray<float>& OutProbabilities
    ) const noexcept
    {
        return PolicyModel.InferProbabilities(Observation, OutProbabilities);
    }

    [[nodiscard]] bool IsModelLoaded() const noexcept { return PolicyModel.IsLoaded(); }
    [[nodiscard]] uint64 GetActiveWeightGeneration() const noexcept
    {
        return static_cast<uint64>(PolicyModel.ActiveGeneration());
    }
    [[nodiscard]] synop::unreal::FSynopLinearPolicyModel& GetPolicyModel() noexcept
    {
        return PolicyModel;
    }
    [[nodiscard]] const synop::unreal::FSynopLinearPolicyModel& GetPolicyModel() const noexcept
    {
        return PolicyModel;
    }

protected:
    [[nodiscard]] synop::unreal::FSynopArtifactManifest BuildShapeManifest() const
    {
        synop::unreal::FSynopArtifactManifest Manifest{};
        Manifest.ModelName = "ue5_serving_policy";
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::Exact("w1", {-1, static_cast<int64_t>(ObsDim)}, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::WithRank("b1", 1u, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::Exact("w2", {static_cast<int64_t>(ActionDim), -1}, true));
        Manifest.AddTensor(synop::unreal::FSynopTensorSpec::WithNumel("b2", static_cast<size_t>(ActionDim), true));
        return Manifest;
    }

    synop::unreal::FSynopLinearPolicyModel PolicyModel;
};
