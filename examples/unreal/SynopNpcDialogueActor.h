#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "SynopServingRuntime.h"
#include "SynopNpcDialogueActor.generated.h"

/**
 * Drop-in Unreal Engine 5 `AActor` example demonstrating frame-budgeted NPC dialogue and
 * structured command generation using `synop::unreal::FSynopNpcDialogueSession`.
 *
 * Key serving patterns illustrated:
 * 1. Per-NPC persona routing via `PersonaLoraId` (`MultiLoraBatchDispatcher`).
 * 2. Shared world-lore / tavern system-prompt KV reuse via `PrefixRadixCache`.
 * 3. Optional grammar-bitmask constrained JSON command decoding (`GrammarBitmaskFsm`).
 * 4. Strict per-frame token budget (`TokensPerTickBudget`) inside `Tick()` to stay under 16.6 ms.
 */
UCLASS(Blueprintable)
class ASynopNpcDialogueActor : public AActor
{
    GENERATED_BODY()

public:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|NPC")
    int64 PersonaLoraId = 1;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|NPC", meta = (ClampMin = "1", ClampMax = "16"))
    int32 TokensPerTickBudget = 2;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|NPC", meta = (ClampMin = "1", ClampMax = "256"))
    int32 MaxResponseTokens = 24;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "SynOP|NPC")
    bool bConstrainToJsonCommands = true;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SynOP|NPC")
    FString AccumulatedDialogue;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "SynOP|NPC")
    bool bIsStreamingTurn = false;

    ASynopNpcDialogueActor()
    {
        PrimaryActorTick.bCanEverTick = true;
    }

    virtual void BeginPlay() override
    {
        Super::BeginPlay();

        synop::unreal::FSynopNpcDialogueConfig Config{};
        Config.VocabSize = 8u;
        Config.PageSizeTokens = 4u;
        Config.MaxNewTokens = static_cast<uint32_t>(FMath::Max(1, MaxResponseTokens));
        Config.PersonaLoraId = static_cast<uint64_t>(FMath::Max<int64>(0, PersonaLoraId));
        Config.bGreedy = true;
        Config.VocabEntries = {
            "<eos>",
            "{\"cmd\":\"",
            "trade",
            "patrol",
            "greet",
            "\"}",
            "Hello traveler! ",
            "Stay safe on the road.",
        };
        Config.SpecialTokenIds = {0u};
        Config.EosTokenIds = {0u};

        // Constrain output strictly to valid JSON gameplay command tokens when enabled.
        if (bConstrainToJsonCommands)
        {
            Config.AllowedGrammarTokens = {0u, 1u, 2u, 3u, 4u, 5u};
        }

        if (auto InitRes = DialogueSession.Initialize(Config); !InitRes)
        {
            UE_LOG(LogTemp, Error, TEXT("SynOP NPC dialogue session init failed: %s"),
                UTF8_TO_TCHAR(InitRes.error().message.c_str()));
            return;
        }

        // Prime shared world-lore system prompt into the 4-tuple PrefixRadixCache once on spawn.
        static constexpr uint32_t WorldLorePrefix[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 1u};
        (void)DialogueSession.PrimeSystemPromptPrefix(WorldLorePrefix);
    }

    /**
     * Begins a new NPC response turn, reusing cached world-lore KV prefix pages for this persona.
     */
    void StartNpcDialogueTurn(const TArray<uint32>& PromptTokens, int64 OverridePersonaLoraId = -1)
    {
        if (!DialogueSession.IsInitialized())
        {
            return;
        }

        if (OverridePersonaLoraId >= 0)
        {
            PersonaLoraId = OverridePersonaLoraId;
            DialogueSession.SetPersonaLoraId(static_cast<uint64_t>(OverridePersonaLoraId));
        }

        const std::span<const uint32_t> PromptSpan(
            PromptTokens.GetData(),
            static_cast<size_t>(PromptTokens.Num())
        );

        auto PrefixMatch = DialogueSession.PrimeSystemPromptPrefix(PromptSpan);
        if (PrefixMatch)
        {
            UE_LOG(LogTemp, Verbose, TEXT("SynOP NPC prefix cache hit: %u tokens (%u pages saved)"),
                PrefixMatch.value().matched_tokens,
                PrefixMatch.value().matched_pages);
        }

        if (DialogueSession.ResetTurn(PromptSpan).has_value())
        {
            AccumulatedDialogue.Reset();
            bIsStreamingTurn = true;
        }
    }

    virtual void Tick(float DeltaTime) override
    {
        Super::Tick(DeltaTime);

        if (!bIsStreamingTurn || !DialogueSession.IsInitialized())
        {
            return;
        }

        const uint32_t Budget = static_cast<uint32_t>(FMath::Max(1, TokensPerTickBudget));

        // Replace this stub logits provider with your loaded SynOP LM / GGUF head logits.
        auto StepRes = DialogueSession.StepTokens(
            Budget,
            [this](
                uint32_t /*LocalStep*/,
                std::span<const uint32_t> /*History*/,
                std::span<float> OutLogits
            ) noexcept -> synop::Expected<void>
            {
                for (float& Value : OutLogits)
                {
                    Value = -2.0f;
                }
                const size_t GenCount = DialogueSession.GeneratedTokens().size();
                if (bConstrainToJsonCommands)
                {
                    // Deterministic demo command sequence: {"cmd":"trade"}<eos>
                    static constexpr uint32_t CommandSeq[4] = {1u, 2u, 5u, 0u};
                    const uint32_t NextId = CommandSeq[GenCount < 4u ? GenCount : 3u];
                    OutLogits[NextId] = 6.0f;
                }
                else
                {
                    static constexpr uint32_t SpeechSeq[3] = {6u, 7u, 0u};
                    const uint32_t NextId = SpeechSeq[GenCount < 3u ? GenCount : 2u];
                    OutLogits[NextId] = 6.0f;
                }
                return {};
            }
        );

        if (!StepRes)
        {
            bIsStreamingTurn = false;
            UE_LOG(LogTemp, Warning, TEXT("SynOP NPC decode step failed: %s"),
                UTF8_TO_TCHAR(StepRes.error().message.c_str()));
            return;
        }

        if (!StepRes.value().DeltaText.empty())
        {
            AccumulatedDialogue += UTF8_TO_TCHAR(StepRes.value().DeltaText.c_str());
        }

        if (StepRes.value().bFinished)
        {
            bIsStreamingTurn = false;
            UE_LOG(LogTemp, Log, TEXT("SynOP NPC [LoRA=%llu] finished: %s"),
                static_cast<unsigned long long>(StepRes.value().ActivePersonaLoraId),
                *AccumulatedDialogue);
        }
    }

    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override
    {
        DialogueSession.Shutdown();
        bIsStreamingTurn = false;
        Super::EndPlay(EndPlayReason);
    }

private:
    synop::unreal::FSynopNpcDialogueSession DialogueSession;
};
