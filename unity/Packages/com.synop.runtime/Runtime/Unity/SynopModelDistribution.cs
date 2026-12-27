#if UNITY_5_3_OR_NEWER
using System;
using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Io;
using SynOP.Safety;
using SynOP.Serve;

namespace SynOP.Unity
{
    /// <summary>Supported offline-trained weight archive formats for Unity distribution.</summary>
    public enum SynopArtifactFormat : uint
    {
        Safetensors = 0u,
        Gguf = 1u,
    }

    /// <summary>
    /// Contract specification for a single tensor inside a distributed `.safetensors` or `.gguf` artifact.
    /// A negative value (`-1`) in `ExpectedShape` acts as a wildcard dimension.
    /// </summary>
    public readonly struct SynopTensorSpec
    {
        public readonly string Name;
        public readonly long[]? ExpectedShape;
        public readonly bool Required;
        public readonly bool CheckFinite;

        public SynopTensorSpec(
            string name,
            long[]? expectedShape = null,
            bool required = true,
            bool checkFinite = true)
        {
            Name = name ?? string.Empty;
            ExpectedShape = expectedShape;
            Required = required;
            CheckFinite = checkFinite;
        }
    }

    /// <summary>
    /// Declarative schema validator for offline-trained model weights shipped via
    /// Unity `TextAsset`, `StreamingAssets`, or `Addressables`.
    /// </summary>
    public sealed class SynopArtifactManifest
    {
        private readonly SynopTensorSpec[] _specs;

        public string ModelId { get; }
        public string VersionTag { get; }
        public IReadOnlyList<SynopTensorSpec> Specs => _specs;

        public SynopArtifactManifest(string modelId, string versionTag, params SynopTensorSpec[] specs)
        {
            ModelId = string.IsNullOrEmpty(modelId) ? "unnamed_model" : modelId;
            VersionTag = string.IsNullOrEmpty(versionTag) ? "v1" : versionTag;
            _specs = specs ?? Array.Empty<SynopTensorSpec>();
        }

        /// <summary>
        /// Creates a standard manifest for a 2-layer MLP / classifier policy stored as `.safetensors`
        /// in standard PyTorch / Rust / UE5 `[Out, In]` Linear weight layout:
        /// `w1: [hiddenDim, obsDim]`, `b1: [hiddenDim]`, `w2: [actionDim, hiddenDim]`, `b2: [actionDim]`,
        /// plus optional `obs_mean` / `obs_inv_std` (`[obsDim]`) and optional LoRA
        /// `lora_a: [loraRank, hiddenDim|obsDim]`, `lora_b: [actionDim, loraRank]`, `lora_scale: [1]`.
        /// Pass `-1` for `hiddenDim` or `loraRank` to accept any width.
        /// </summary>
        public static SynopArtifactManifest ForLinearPolicy(
            string modelId,
            int obsDim,
            int hiddenDim,
            int actionDim,
            string versionTag = "1.0.0",
            bool requireObsNorm = false,
            bool requireLora = false,
            int loraRank = -1)
        {
            long o = obsDim > 0 ? obsDim : -1L;
            long h = hiddenDim > 0 ? hiddenDim : -1L;
            long a = actionDim > 0 ? actionDim : -1L;
            long r = loraRank > 0 ? loraRank : -1L;

            List<SynopTensorSpec> list = new List<SynopTensorSpec>(9)
            {
                new SynopTensorSpec("w1", new long[] { h, o }, required: true, checkFinite: true),
                new SynopTensorSpec("b1", null, required: true, checkFinite: true),
                new SynopTensorSpec("w2", new long[] { a, h }, required: true, checkFinite: true),
                new SynopTensorSpec("b2", null, required: true, checkFinite: true),
                new SynopTensorSpec("obs_mean", new long[] { o }, required: requireObsNorm, checkFinite: true),
                new SynopTensorSpec("obs_inv_std", new long[] { o }, required: requireObsNorm, checkFinite: true),
                new SynopTensorSpec("lora_a", new long[] { r, -1L }, required: requireLora, checkFinite: true),
                new SynopTensorSpec("lora_b", new long[] { a, r }, required: requireLora, checkFinite: true),
                new SynopTensorSpec("lora_scale", null, required: false, checkFinite: true),
            };
            return new SynopArtifactManifest(modelId, versionTag, list.ToArray());
        }

        /// <summary>Validates required keys, tensor shapes, and IEEE-754 finiteness on a `SafetensorsBundle`.</summary>
        public SynopUnitResult ValidateSafetensors(SafetensorsBundle bundle)
        {
            if (bundle == null || !bundle.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrNullPointer,
                    "SafetensorsBundle is null or disposed"));
            }

            SynopResult<string[]> keysRes = bundle.Keys();
            if (keysRes.IsErr)
            {
                return SynopUnitResult.Err(keysRes.Error);
            }

            HashSet<string> keySet = new HashSet<string>(keysRes.Value, StringComparer.Ordinal);
            for (int i = 0; i < _specs.Length; i++)
            {
                SynopTensorSpec spec = _specs[i];
                if (string.IsNullOrEmpty(spec.Name))
                {
                    return SynopUnitResult.Err(new SynopError(
                        SynopStatus.ErrInvalidArg,
                        "Manifest contains a tensor spec with an empty name"));
                }

                if (!keySet.Contains(spec.Name))
                {
                    if (spec.Required)
                    {
                        return SynopUnitResult.Err(new SynopError(
                            SynopStatus.ErrInvalidArg,
                            "Missing required tensor '" + spec.Name + "' in Safetensors artifact '" + ModelId + "'"));
                    }
                    continue;
                }

                SynopResult<Tensor> tensorRes = bundle.GetTensor(spec.Name);
                if (tensorRes.IsErr)
                {
                    return SynopUnitResult.Err(tensorRes.Error);
                }

                using Tensor tensor = tensorRes.Value;
                if (spec.ExpectedShape != null && spec.ExpectedShape.Length > 0)
                {
                    SynopResult<long[]> shapeRes = tensor.Shape();
                    if (shapeRes.IsErr)
                    {
                        return SynopUnitResult.Err(shapeRes.Error);
                    }
                    SynopUnitResult shapeCheck = VerifyShape(spec.Name, shapeRes.Value, spec.ExpectedShape);
                    if (shapeCheck.IsErr)
                    {
                        return shapeCheck;
                    }
                }

                if (spec.CheckFinite)
                {
                    SynopUnitResult finiteRes = tensor.AssertFinite();
                    if (finiteRes.IsErr)
                    {
                        return finiteRes;
                    }
                }
            }

            return SynopUnitResult.Ok();
        }

        /// <summary>Validates required keys, tensor shapes, and F32 finiteness on a parsed `GgufFile`.</summary>
        public SynopUnitResult ValidateGguf(GgufFile gguf)
        {
            if (gguf == null || !gguf.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrNullPointer,
                    "GgufFile is null or disposed"));
            }

            SynopResult<nuint> countRes = gguf.TensorCount();
            if (countRes.IsErr)
            {
                return SynopUnitResult.Err(countRes.Error);
            }

            SynopResult<GgmlConstants> ggmlRes = SynopIo.GetGgmlConstants();
            if (ggmlRes.IsErr)
            {
                return SynopUnitResult.Err(ggmlRes.Error);
            }
            uint f32Type = ggmlRes.Value.F32;

            int count = checked((int)countRes.Value);
            Dictionary<string, GgufTensorInfo> infoByName = new Dictionary<string, GgufTensorInfo>(count, StringComparer.Ordinal);
            for (int i = 0; i < count; i++)
            {
                SynopResult<GgufTensorInfo> infoRes = gguf.TensorInfoAt((nuint)i);
                if (infoRes.IsErr)
                {
                    return SynopUnitResult.Err(infoRes.Error);
                }
                GgufTensorInfo info = infoRes.Value;
                infoByName[info.Name] = info;
            }

            for (int i = 0; i < _specs.Length; i++)
            {
                SynopTensorSpec spec = _specs[i];
                if (string.IsNullOrEmpty(spec.Name))
                {
                    return SynopUnitResult.Err(new SynopError(
                        SynopStatus.ErrInvalidArg,
                        "Manifest contains a tensor spec with an empty name"));
                }

                if (!infoByName.TryGetValue(spec.Name, out GgufTensorInfo info))
                {
                    if (spec.Required)
                    {
                        return SynopUnitResult.Err(new SynopError(
                            SynopStatus.ErrInvalidArg,
                            "Missing required tensor '" + spec.Name + "' in GGUF artifact '" + ModelId + "'"));
                    }
                    continue;
                }

                if (spec.ExpectedShape != null && spec.ExpectedShape.Length > 0)
                {
                    long[] actualDims = new long[info.Dims.Length];
                    for (int d = 0; d < info.Dims.Length; d++)
                    {
                        actualDims[d] = checked((long)info.Dims[d]);
                    }
                    SynopUnitResult shapeCheck = VerifyShape(spec.Name, actualDims, spec.ExpectedShape);
                    if (shapeCheck.IsErr)
                    {
                        return shapeCheck;
                    }
                }

                if (spec.CheckFinite && info.GgmlType == f32Type)
                {
                    SynopResult<byte[]> rawRes = gguf.TensorBytes(spec.Name);
                    if (rawRes.IsErr)
                    {
                        return SynopUnitResult.Err(rawRes.Error);
                    }
                    SynopUnitResult finCheck = VerifyLittleEndianF32BytesFinite(spec.Name, rawRes.Value);
                    if (finCheck.IsErr)
                    {
                        return finCheck;
                    }
                }
                else if (info.ByteLen == 0UL)
                {
                    return SynopUnitResult.Err(new SynopError(
                        SynopStatus.ErrInvalidArg,
                        "GGUF tensor '" + spec.Name + "' has zero byte length"));
                }
            }

            return SynopUnitResult.Ok();
        }

        private static SynopUnitResult VerifyShape(string name, long[] actual, long[] expected)
        {
            if (actual.Length != expected.Length)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "Tensor '" + name + "' rank mismatch: expected " + expected.Length + ", got " + actual.Length));
            }
            for (int d = 0; d < expected.Length; d++)
            {
                if (expected[d] >= 0L && actual[d] != expected[d])
                {
                    return SynopUnitResult.Err(new SynopError(
                        SynopStatus.ErrInvalidArg,
                        "Tensor '" + name + "' dim[" + d + "] mismatch: expected " + expected[d] + ", got " + actual[d]));
                }
            }
            return SynopUnitResult.Ok();
        }

        internal static unsafe SynopUnitResult VerifyLittleEndianF32BytesFinite(string name, byte[] bytes)
        {
            if (bytes == null || (bytes.Length & 3) != 0)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "Tensor '" + name + "' F32 byte buffer length is not a multiple of 4"));
            }

            int elemCount = bytes.Length / 4;
            for (int i = 0; i < elemCount; i++)
            {
                int o = i * 4;
                uint bits = (uint)bytes[o]
                    | ((uint)bytes[o + 1] << 8)
                    | ((uint)bytes[o + 2] << 16)
                    | ((uint)bytes[o + 3] << 24);
                float val = *(float*)&bits;
                if (float.IsNaN(val) || float.IsInfinity(val))
                {
                    return SynopUnitResult.Err(new SynopError(
                        SynopStatus.ErrNonFinite,
                        "Non-finite F32 weight detected in GGUF tensor '" + name + "' at index " + i));
                }
            }
            return SynopUnitResult.Ok();
        }
    }

    /// <summary>Snapshot metadata describing a loaded artifact generation inside `SynopTrainedArtifactStore`.</summary>
    public readonly struct SynopArtifactVersionInfo
    {
        public readonly ulong Generation;
        public readonly string VersionTag;
        public readonly SynopArtifactFormat Format;
        public readonly string SourceLabel;
        public readonly int TensorCount;

        public SynopArtifactVersionInfo(
            ulong generation,
            string versionTag,
            SynopArtifactFormat format,
            string sourceLabel,
            int tensorCount)
        {
            Generation = generation;
            VersionTag = versionTag ?? string.Empty;
            Format = format;
            SourceLabel = sourceLabel ?? string.Empty;
            TensorCount = tensorCount;
        }
    }

    /// <summary>
    /// Zero-downtime offline-trained model distribution store for Unity (`StreamingAssets`, `TextAsset`,
    /// and `Addressables`). Loads &amp; validates `.safetensors` and `.gguf` artifacts and coordinates
    /// atomic cutover generations, commit, and rollback via Rust's `WeightHotSwapCoordinator`.
    /// </summary>
    public sealed class SynopTrainedArtifactStore : IDisposable
    {
        internal const string DefaultCoordinatorHfJson =
            "{\"model_type\":\"llama\",\"vocab_size\":32,\"hidden_size\":16,\"intermediate_size\":32,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"max_position_embeddings\":32}";

        private ServingRuntimeBundle? _runtimeBundle;
        private WeightHotSwapCoordinator? _coordinator;

        private SafetensorsBundle? _activeSafetensors;
        private GgufFile? _activeGguf;
        private SynopArtifactVersionInfo _activeInfo;
        private bool _hasActive;

        private SafetensorsBundle? _previousSafetensors;
        private GgufFile? _previousGguf;
        private SynopArtifactVersionInfo _previousInfo;
        private bool _hasPrevious;

        private WeightSwapReceipt? _lastSwapReceipt;
        private bool _disposed;

        private SynopTrainedArtifactStore(
            ServingRuntimeBundle runtimeBundle,
            WeightHotSwapCoordinator coordinator)
        {
            _runtimeBundle = runtimeBundle;
            _coordinator = coordinator;
        }

        public bool IsValid => !_disposed && _coordinator != null && _coordinator.IsValid;
        public bool HasActiveArtifact => _hasActive;
        public bool CanRollback => _hasPrevious && IsValid;
        public SynopArtifactVersionInfo ActiveVersion => _activeInfo;
        public SafetensorsBundle? ActiveSafetensors => _activeSafetensors;
        public GgufFile? ActiveGguf => _activeGguf;
        public WeightSwapReceipt? LastSwapReceipt => _lastSwapReceipt;

        public ulong ActiveGeneration
        {
            get
            {
                if (!IsValid)
                {
                    return 0UL;
                }
                SynopResult<ulong> genRes = _coordinator!.CurrentWeightGen();
                return genRes.IsOk ? genRes.Value : _activeInfo.Generation;
            }
        }

        public static SynopResult<SynopTrainedArtifactStore> Create(
            string? coordinatorConfigJson = null,
            ulong seed = 42UL,
            uint maxResidentAdapters = 16u)
        {
            string json = string.IsNullOrEmpty(coordinatorConfigJson)
                ? DefaultCoordinatorHfJson
                : coordinatorConfigJson!;

            SynopResult<ServingRuntimeBundle> rbRes = ServingRuntimeBundle.FromHfJson(json, seed, maxResidentAdapters);
            if (rbRes.IsErr)
            {
                return SynopResult<SynopTrainedArtifactStore>.Err(rbRes.Error);
            }

            ServingRuntimeBundle rb = rbRes.Value;
            SynopResult<WeightHotSwapCoordinator> coordRes = WeightHotSwapCoordinator.Create(rb);
            if (coordRes.IsErr)
            {
                rb.Dispose();
                return SynopResult<SynopTrainedArtifactStore>.Err(coordRes.Error);
            }

            return SynopResult<SynopTrainedArtifactStore>.Ok(new SynopTrainedArtifactStore(rb, coordRes.Value));
        }

        /// <summary>Loads, validates, and atomically activates a `.safetensors` archive from memory (e.g., `TextAsset.bytes` or Addressables).</summary>
        public SynopResult<WeightSwapReceipt> LoadSafetensorsFromBytes(
            ReadOnlySpan<byte> bytes,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null,
            string sourceLabel = "memory")
        {
            if (!IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "ArtifactStore is disposed");
            }
            if (bytes.IsEmpty)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "safetensors byte buffer is empty");
            }

            SynopResult<SafetensorsBundle> bundleRes = SynopIo.DeserializeSafetensors(bytes);
            if (bundleRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(bundleRes.Error);
            }

            return ActivateSafetensorsCandidate(bundleRes.Value, versionTag, manifest, sourceLabel);
        }

        /// <summary>Loads, validates, and atomically activates a `.safetensors` file from disk.</summary>
        public SynopResult<WeightSwapReceipt> LoadSafetensorsFromFile(
            string fullPath,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            if (!IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "ArtifactStore is disposed");
            }
            if (string.IsNullOrEmpty(fullPath))
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "fullPath is null or empty");
            }

            SynopResult<SafetensorsBundle> bundleRes = SynopIo.LoadSafetensors(fullPath);
            if (bundleRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(bundleRes.Error);
            }

            return ActivateSafetensorsCandidate(bundleRes.Value, versionTag, manifest, fullPath);
        }

        /// <summary>Loads, validates, and activates a `.safetensors` file relative to `Application.streamingAssetsPath`.</summary>
        public SynopResult<WeightSwapReceipt> LoadSafetensorsFromStreamingAssets(
            string relativePath,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            if (string.IsNullOrEmpty(relativePath))
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "relativePath is null or empty");
            }
            string fullPath = Path.Combine(Application.streamingAssetsPath ?? string.Empty, relativePath);
            return LoadSafetensorsFromFile(fullPath, versionTag, manifest);
        }

        /// <summary>Parses, validates, and atomically activates a `.gguf` archive from memory.</summary>
        public SynopResult<WeightSwapReceipt> LoadGgufFromBytes(
            ReadOnlySpan<byte> bytes,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null,
            string sourceLabel = "memory")
        {
            if (!IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "ArtifactStore is disposed");
            }
            if (bytes.IsEmpty)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "gguf byte buffer is empty");
            }

            SynopResult<GgufFile> ggufRes = GgufFile.Parse(bytes);
            if (ggufRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(ggufRes.Error);
            }

            return ActivateGgufCandidate(ggufRes.Value, versionTag, manifest, sourceLabel);
        }

        /// <summary>Loads, validates, and atomically activates a `.gguf` file from disk.</summary>
        public SynopResult<WeightSwapReceipt> LoadGgufFromFile(
            string fullPath,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            if (!IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "ArtifactStore is disposed");
            }
            if (string.IsNullOrEmpty(fullPath))
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "fullPath is null or empty");
            }

            SynopResult<GgufFile> ggufRes = GgufFile.Load(fullPath);
            if (ggufRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(ggufRes.Error);
            }

            return ActivateGgufCandidate(ggufRes.Value, versionTag, manifest, fullPath);
        }

        /// <summary>Loads, validates, and activates a `.gguf` file relative to `Application.streamingAssetsPath`.</summary>
        public SynopResult<WeightSwapReceipt> LoadGgufFromStreamingAssets(
            string relativePath,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            if (string.IsNullOrEmpty(relativePath))
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "relativePath is null or empty");
            }
            string fullPath = Path.Combine(Application.streamingAssetsPath ?? string.Empty, relativePath);
            return LoadGgufFromFile(fullPath, versionTag, manifest);
        }

        /// <summary>Commits the active weight generation and frees any retained previous rollback artifact.</summary>
        public SynopUnitResult CommitActive()
        {
            if (!IsValid || !_hasActive)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "No active artifact to commit"));
            }

            SynopResult<ulong> genRes = _coordinator!.CurrentWeightGen();
            if (genRes.IsErr)
            {
                return SynopUnitResult.Err(genRes.Error);
            }

            SynopUnitResult commitRes = _coordinator.CommitCutover(genRes.Value);
            if (commitRes.IsErr)
            {
                return commitRes;
            }

            DisposePreviousArtifact();
            return SynopUnitResult.Ok();
        }

        /// <summary>Atomically rolls back to the retained previous artifact generation via `WeightHotSwapCoordinator`.</summary>
        public SynopResult<WeightSwapReceipt> Rollback()
        {
            if (!IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(SynopStatus.ErrInvalidArg, "ArtifactStore is disposed");
            }
            if (!_hasPrevious)
            {
                return SynopResult<WeightSwapReceipt>.Err(
                    SynopStatus.ErrInvalidArg,
                    "No previous artifact retained for rollback");
            }

            SynopResult<WeightSwapReceipt> rbRes = _coordinator!.RollbackCutover();
            if (rbRes.IsErr)
            {
                return rbRes;
            }

            WeightSwapReceipt receipt = rbRes.Value;
            DisposeActiveArtifact();

            _activeSafetensors = _previousSafetensors;
            _activeGguf = _previousGguf;
            _activeInfo = new SynopArtifactVersionInfo(
                receipt.ActiveGen,
                _previousInfo.VersionTag,
                _previousInfo.Format,
                _previousInfo.SourceLabel,
                _previousInfo.TensorCount);
            _hasActive = true;

            _previousSafetensors = null;
            _previousGguf = null;
            _previousInfo = default;
            _hasPrevious = false;
            _lastSwapReceipt = receipt;

            return SynopResult<WeightSwapReceipt>.Ok(receipt);
        }

        private SynopResult<WeightSwapReceipt> ActivateSafetensorsCandidate(
            SafetensorsBundle candidate,
            string versionTag,
            SynopArtifactManifest? manifest,
            string sourceLabel)
        {
            if (manifest != null)
            {
                SynopUnitResult val = manifest.ValidateSafetensors(candidate);
                if (val.IsErr)
                {
                    candidate.Dispose();
                    return SynopResult<WeightSwapReceipt>.Err(val.Error);
                }
            }

            SynopResult<nuint> lenRes = candidate.Len();
            if (lenRes.IsErr)
            {
                candidate.Dispose();
                return SynopResult<WeightSwapReceipt>.Err(lenRes.Error);
            }

            SynopResult<WeightSwapReceipt> swapRes = PushCoordinatorCutover();
            if (swapRes.IsErr)
            {
                candidate.Dispose();
                return swapRes;
            }

            WeightSwapReceipt receipt = swapRes.Value;
            bool hadPreviousActive = _hasActive;

            if (hadPreviousActive)
            {
                DisposePreviousArtifact();
                _previousSafetensors = _activeSafetensors;
                _previousGguf = _activeGguf;
                _previousInfo = _activeInfo;
                _hasPrevious = true;
            }
            else
            {
                // Baseline load has no prior user artifact to roll back to; commit coordinator baseline.
                _coordinator!.CommitCutover(receipt.ActiveGen);
            }

            _activeSafetensors = candidate;
            _activeGguf = null;
            _activeInfo = new SynopArtifactVersionInfo(
                receipt.ActiveGen,
                string.IsNullOrEmpty(versionTag) ? "v1" : versionTag,
                SynopArtifactFormat.Safetensors,
                sourceLabel ?? string.Empty,
                checked((int)lenRes.Value));
            _hasActive = true;
            _lastSwapReceipt = receipt;

            return SynopResult<WeightSwapReceipt>.Ok(receipt);
        }

        private SynopResult<WeightSwapReceipt> ActivateGgufCandidate(
            GgufFile candidate,
            string versionTag,
            SynopArtifactManifest? manifest,
            string sourceLabel)
        {
            if (manifest != null)
            {
                SynopUnitResult val = manifest.ValidateGguf(candidate);
                if (val.IsErr)
                {
                    candidate.Dispose();
                    return SynopResult<WeightSwapReceipt>.Err(val.Error);
                }
            }

            SynopResult<nuint> countRes = candidate.TensorCount();
            if (countRes.IsErr)
            {
                candidate.Dispose();
                return SynopResult<WeightSwapReceipt>.Err(countRes.Error);
            }

            SynopResult<WeightSwapReceipt> swapRes = PushCoordinatorCutover();
            if (swapRes.IsErr)
            {
                candidate.Dispose();
                return swapRes;
            }

            WeightSwapReceipt receipt = swapRes.Value;
            bool hadPreviousActive = _hasActive;

            if (hadPreviousActive)
            {
                DisposePreviousArtifact();
                _previousSafetensors = _activeSafetensors;
                _previousGguf = _activeGguf;
                _previousInfo = _activeInfo;
                _hasPrevious = true;
            }
            else
            {
                _coordinator!.CommitCutover(receipt.ActiveGen);
            }

            _activeSafetensors = null;
            _activeGguf = candidate;
            _activeInfo = new SynopArtifactVersionInfo(
                receipt.ActiveGen,
                string.IsNullOrEmpty(versionTag) ? "v1" : versionTag,
                SynopArtifactFormat.Gguf,
                sourceLabel ?? string.Empty,
                checked((int)countRes.Value));
            _hasActive = true;
            _lastSwapReceipt = receipt;

            return SynopResult<WeightSwapReceipt>.Ok(receipt);
        }

        private SynopResult<WeightSwapReceipt> PushCoordinatorCutover()
        {
            SynopResult<ulong> curGenRes = _coordinator!.CurrentWeightGen();
            if (curGenRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(curGenRes.Error);
            }
            return _coordinator.PushCutover(_runtimeBundle!, curGenRes.Value);
        }

        private void DisposeActiveArtifact()
        {
            _activeSafetensors?.Dispose();
            _activeSafetensors = null;
            _activeGguf?.Dispose();
            _activeGguf = null;
            _activeInfo = default;
            _hasActive = false;
        }

        private void DisposePreviousArtifact()
        {
            _previousSafetensors?.Dispose();
            _previousSafetensors = null;
            _previousGguf?.Dispose();
            _previousGguf = null;
            _previousInfo = default;
            _hasPrevious = false;
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            DisposeActiveArtifact();
            DisposePreviousArtifact();
            _coordinator?.Dispose();
            _coordinator = null;
            _runtimeBundle?.Dispose();
            _runtimeBundle = null;
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Ready-to-use, IL2CPP-safe real-time inference model for offline-trained 2-layer MLP / classifier
    /// policies distributed as `.safetensors` (`w1`, `b1`, `w2`, `b2`, optional `obs_mean`/`obs_inv_std`,
    /// optional `lora_a`/`lora_b`/`lora_scale`). Executes all matrix algebra, activations, and softmax
    /// inside live Rust `Tensor` ops with zero-GC `Span&lt;float&gt;` and `NativeArray&lt;float&gt;` overloads.
    /// </summary>
    public sealed class SynopLinearPolicyModel : IDisposable
    {
        private Tensor? _w1;
        private Tensor? _b1;
        private Tensor? _w2;
        private Tensor? _b2;

        private float[]? _obsMean;
        private float[]? _obsInvStd;
        private readonly float[] _obsScratch;

        private Tensor? _loraA;
        private Tensor? _loraB;
        private Tensor? _loraScaleTensor;
        private bool _loraUsesInput;
        private float _loraScale;

        private readonly ActivationOp _hiddenActivation;
        private bool _disposed;

        public int ObsDim { get; }
        public int HiddenDim { get; }
        public int ActionDim { get; }
        public bool HasObsNormalization => _obsMean != null && _obsInvStd != null;
        public bool HasLora => _loraA != null && _loraB != null;
        public float LoraScale => _loraScale;
        public ActivationOp HiddenActivation => _hiddenActivation;
        public bool IsValid => !_disposed && _w1 != null && _w1.IsValid && _w2 != null && _w2.IsValid;

        private SynopLinearPolicyModel(
            int obsDim,
            int hiddenDim,
            int actionDim,
            Tensor w1,
            Tensor b1,
            Tensor w2,
            Tensor b2,
            float[]? obsMean,
            float[]? obsInvStd,
            Tensor? loraA,
            Tensor? loraB,
            Tensor? loraScaleTensor,
            bool loraUsesInput,
            float loraScale,
            ActivationOp hiddenActivation)
        {
            ObsDim = obsDim;
            HiddenDim = hiddenDim;
            ActionDim = actionDim;
            _w1 = w1;
            _b1 = b1;
            _w2 = w2;
            _b2 = b2;
            _obsMean = obsMean;
            _obsInvStd = obsInvStd;
            _obsScratch = new float[obsDim];
            _loraA = loraA;
            _loraB = loraB;
            _loraScaleTensor = loraScaleTensor;
            _loraUsesInput = loraUsesInput;
            _loraScale = loraScale;
            _hiddenActivation = hiddenActivation;
        }

        /// <summary>Loads a 2-layer policy directly from `.safetensors` bytes (`TextAsset.bytes` / Addressables).</summary>
        public static SynopResult<SynopLinearPolicyModel> FromSafetensorsBytes(
            ReadOnlySpan<byte> bytes,
            ActivationOp hiddenActivation = ActivationOp.Relu,
            float defaultLoraScale = 1.0f)
        {
            if (bytes.IsEmpty)
            {
                return SynopResult<SynopLinearPolicyModel>.Err(SynopStatus.ErrInvalidArg, "safetensors bytes are empty");
            }
            SynopResult<SafetensorsBundle> bundleRes = SynopIo.DeserializeSafetensors(bytes);
            if (bundleRes.IsErr)
            {
                return SynopResult<SynopLinearPolicyModel>.Err(bundleRes.Error);
            }
            using SafetensorsBundle bundle = bundleRes.Value;
            return FromBundle(bundle, hiddenActivation, defaultLoraScale);
        }

        /// <summary>Loads a 2-layer policy directly from a `.safetensors` file path.</summary>
        public static SynopResult<SynopLinearPolicyModel> FromSafetensorsFile(
            string path,
            ActivationOp hiddenActivation = ActivationOp.Relu,
            float defaultLoraScale = 1.0f)
        {
            SynopResult<SafetensorsBundle> bundleRes = SynopIo.LoadSafetensors(path);
            if (bundleRes.IsErr)
            {
                return SynopResult<SynopLinearPolicyModel>.Err(bundleRes.Error);
            }
            using SafetensorsBundle bundle = bundleRes.Value;
            return FromBundle(bundle, hiddenActivation, defaultLoraScale);
        }

        /// <summary>Extracts and validates owned `Tensor` weights from an already-loaded `SafetensorsBundle`.</summary>
        public static SynopResult<SynopLinearPolicyModel> FromBundle(
            SafetensorsBundle bundle,
            ActivationOp hiddenActivation = ActivationOp.Relu,
            float defaultLoraScale = 1.0f)
        {
            if (bundle == null || !bundle.IsValid)
            {
                return SynopResult<SynopLinearPolicyModel>.Err(
                    SynopStatus.ErrNullPointer,
                    "SafetensorsBundle is null or disposed");
            }
            if (float.IsNaN(defaultLoraScale) || float.IsInfinity(defaultLoraScale))
            {
                return SynopResult<SynopLinearPolicyModel>.Err(
                    SynopStatus.ErrNonFinite,
                    "defaultLoraScale must be finite");
            }

            SynopResult<string[]> keysRes = bundle.Keys();
            if (keysRes.IsErr)
            {
                return SynopResult<SynopLinearPolicyModel>.Err(keysRes.Error);
            }
            HashSet<string> keys = new HashSet<string>(keysRes.Value, StringComparer.Ordinal);

            Tensor? w1 = null;
            Tensor? b1 = null;
            Tensor? w2 = null;
            Tensor? b2 = null;
            Tensor? loraA = null;
            Tensor? loraB = null;
            Tensor? loraScaleTensor = null;

            try
            {
                SynopResult<Tensor> w1Res = LoadRequiredFiniteTensor(bundle, keys, "w1");
                if (w1Res.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(w1Res.Error);
                w1 = w1Res.Value;

                SynopResult<long[]> w1ShapeRes = w1.Shape();
                if (w1ShapeRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(w1ShapeRes.Error);
                long[] w1Shape = w1ShapeRes.Value;
                if (w1Shape.Length != 2 || w1Shape[0] <= 0L || w1Shape[1] <= 0L)
                {
                    return SynopResult<SynopLinearPolicyModel>.Err(
                        SynopStatus.ErrInvalidArg,
                        "w1 must be a 2D [hiddenDim, obsDim] tensor");
                }
                int hiddenDim = checked((int)w1Shape[0]);
                int obsDim = checked((int)w1Shape[1]);

                SynopResult<Tensor> w2Res = LoadRequiredFiniteTensor(bundle, keys, "w2");
                if (w2Res.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(w2Res.Error);
                w2 = w2Res.Value;

                SynopResult<long[]> w2ShapeRes = w2.Shape();
                if (w2ShapeRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(w2ShapeRes.Error);
                long[] w2Shape = w2ShapeRes.Value;
                if (w2Shape.Length != 2 || w2Shape[0] <= 0L || w2Shape[1] != hiddenDim)
                {
                    return SynopResult<SynopLinearPolicyModel>.Err(
                        SynopStatus.ErrInvalidArg,
                        "w2 must be a 2D [actionDim, hiddenDim] tensor matching w1 hiddenDim");
                }
                int actionDim = checked((int)w2Shape[0]);

                SynopResult<Tensor> b1Res = LoadBiasAsRow(bundle, keys, "b1", hiddenDim);
                if (b1Res.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(b1Res.Error);
                b1 = b1Res.Value;

                SynopResult<Tensor> b2Res = LoadBiasAsRow(bundle, keys, "b2", actionDim);
                if (b2Res.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(b2Res.Error);
                b2 = b2Res.Value;

                float[]? obsMean = null;
                float[]? obsInvStd = null;
                bool hasMean = keys.Contains("obs_mean");
                bool hasInvStd = keys.Contains("obs_inv_std");
                if (hasMean || hasInvStd)
                {
                    if (!hasMean || !hasInvStd)
                    {
                        return SynopResult<SynopLinearPolicyModel>.Err(
                            SynopStatus.ErrInvalidArg,
                            "Both 'obs_mean' and 'obs_inv_std' must be present when observation normalization is enabled");
                    }

                    SynopResult<float[]> meanRes = LoadFiniteVector(bundle, "obs_mean", obsDim);
                    if (meanRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(meanRes.Error);
                    obsMean = meanRes.Value;

                    SynopResult<float[]> invStdRes = LoadFiniteVector(bundle, "obs_inv_std", obsDim);
                    if (invStdRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(invStdRes.Error);
                    obsInvStd = invStdRes.Value;
                }

                bool hasLoraA = keys.Contains("lora_a");
                bool hasLoraB = keys.Contains("lora_b");
                bool loraUsesInput = false;
                float loraScale = defaultLoraScale;

                if (hasLoraA || hasLoraB)
                {
                    if (!hasLoraA || !hasLoraB)
                    {
                        return SynopResult<SynopLinearPolicyModel>.Err(
                            SynopStatus.ErrInvalidArg,
                            "Both 'lora_a' and 'lora_b' must be present to enable LoRA delta adaptation");
                    }

                    SynopResult<Tensor> laRes = LoadRequiredFiniteTensor(bundle, keys, "lora_a");
                    if (laRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(laRes.Error);
                    loraA = laRes.Value;

                    SynopResult<Tensor> lbRes = LoadRequiredFiniteTensor(bundle, keys, "lora_b");
                    if (lbRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(lbRes.Error);
                    loraB = lbRes.Value;

                    SynopResult<long[]> laShapeRes = loraA.Shape();
                    if (laShapeRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(laShapeRes.Error);
                    SynopResult<long[]> lbShapeRes = loraB.Shape();
                    if (lbShapeRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(lbShapeRes.Error);

                    long[] laShape = laShapeRes.Value;
                    long[] lbShape = lbShapeRes.Value;
                    if (laShape.Length != 2 || lbShape.Length != 2 || laShape[0] <= 0L || laShape[0] != lbShape[1] || lbShape[0] != actionDim)
                    {
                        return SynopResult<SynopLinearPolicyModel>.Err(
                            SynopStatus.ErrInvalidArg,
                            "LoRA tensors must have standard [Out, In] shapes [rank, hiddenDim|obsDim] and [actionDim, rank]");
                    }

                    if (laShape[1] == hiddenDim)
                    {
                        loraUsesInput = false;
                    }
                    else if (laShape[1] == obsDim)
                    {
                        loraUsesInput = true;
                    }
                    else
                    {
                        return SynopResult<SynopLinearPolicyModel>.Err(
                            SynopStatus.ErrInvalidArg,
                            "lora_a dim[1] must match hiddenDim or obsDim");
                    }

                    if (keys.Contains("lora_scale"))
                    {
                        SynopResult<float[]> scRes = LoadFiniteVector(bundle, "lora_scale", 1);
                        if (scRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(scRes.Error);
                        loraScale = scRes.Value[0];
                    }

                    SynopResult<Tensor> scaleTensorRes = BuildScaleRowTensor(actionDim, loraScale);
                    if (scaleTensorRes.IsErr) return SynopResult<SynopLinearPolicyModel>.Err(scaleTensorRes.Error);
                    loraScaleTensor = scaleTensorRes.Value;
                }

                SynopLinearPolicyModel model = new SynopLinearPolicyModel(
                    obsDim,
                    hiddenDim,
                    actionDim,
                    w1,
                    b1,
                    w2,
                    b2,
                    obsMean,
                    obsInvStd,
                    loraA,
                    loraB,
                    loraScaleTensor,
                    loraUsesInput,
                    loraScale,
                    hiddenActivation);

                // Ownership transferred to `model`
                w1 = null;
                b1 = null;
                w2 = null;
                b2 = null;
                loraA = null;
                loraB = null;
                loraScaleTensor = null;

                return SynopResult<SynopLinearPolicyModel>.Ok(model);
            }
            finally
            {
                w1?.Dispose();
                b1?.Dispose();
                w2?.Dispose();
                b2?.Dispose();
                loraA?.Dispose();
                loraB?.Dispose();
                loraScaleTensor?.Dispose();
            }
        }

        /// <summary>Updates the active LoRA scaling factor at runtime (0 disables the adapter contribution).</summary>
        public SynopUnitResult SetLoraScale(float scale)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Policy model is disposed"));
            }
            if (float.IsNaN(scale) || float.IsInfinity(scale))
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNonFinite, "LoRA scale must be finite"));
            }
            if (!HasLora)
            {
                _loraScale = scale;
                return SynopUnitResult.Ok();
            }

            SynopResult<Tensor> nextScaleRes = BuildScaleRowTensor(ActionDim, scale);
            if (nextScaleRes.IsErr)
            {
                return SynopUnitResult.Err(nextScaleRes.Error);
            }

            _loraScaleTensor?.Dispose();
            _loraScaleTensor = nextScaleRes.Value;
            _loraScale = scale;
            return SynopUnitResult.Ok();
        }

        /// <summary>Zero-GC forward pass writing raw output logits into `logitsOut` (`length >= ActionDim`).</summary>
        public SynopUnitResult InferLogitsInto(ReadOnlySpan<float> observation, Span<float> logitsOut)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Policy model is disposed"));
            }
            if (observation.Length != ObsDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "observation length mismatch: expected " + ObsDim + ", got " + observation.Length));
            }
            if (logitsOut.Length < ActionDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "logitsOut span is smaller than ActionDim (" + ActionDim + ")"));
            }

            SynopResult<Tensor> logitsRes = ForwardLogitsTensor(observation);
            if (logitsRes.IsErr)
            {
                return SynopUnitResult.Err(logitsRes.Error);
            }

            using Tensor logits = logitsRes.Value;
            return logits.CopyF32To(logitsOut.Slice(0, ActionDim));
        }

        /// <summary>Zero-GC forward pass + Rust `Softmax` writing class/action probabilities into `probabilitiesOut`.</summary>
        public SynopUnitResult InferProbabilitiesInto(ReadOnlySpan<float> observation, Span<float> probabilitiesOut)
        {
            if (!IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Policy model is disposed"));
            }
            if (observation.Length != ObsDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "observation length mismatch: expected " + ObsDim + ", got " + observation.Length));
            }
            if (probabilitiesOut.Length < ActionDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "probabilitiesOut span is smaller than ActionDim (" + ActionDim + ")"));
            }

            SynopResult<Tensor> logitsRes = ForwardLogitsTensor(observation);
            if (logitsRes.IsErr)
            {
                return SynopUnitResult.Err(logitsRes.Error);
            }

            using Tensor logits = logitsRes.Value;
            SynopResult<Tensor> probsRes = logits.Softmax();
            if (probsRes.IsErr)
            {
                return SynopUnitResult.Err(probsRes.Error);
            }

            using Tensor probs = probsRes.Value;
            SynopUnitResult fin = probs.AssertFinite();
            if (fin.IsErr)
            {
                return fin;
            }
            return probs.CopyF32To(probabilitiesOut.Slice(0, ActionDim));
        }

        /// <summary>Zero-GC `NativeArray&lt;float&gt;` overload for raw logits inference.</summary>
        public unsafe SynopUnitResult InferLogitsInto(NativeArray<float> observation, NativeArray<float> logitsOut)
        {
            if (!observation.IsCreated)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "observation NativeArray is not created"));
            }
            if (!logitsOut.IsCreated)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "logitsOut NativeArray is not created"));
            }

            ReadOnlySpan<float> obsSpan = new ReadOnlySpan<float>(
                NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(observation),
                observation.Length);
            Span<float> outSpan = new Span<float>(
                NativeArrayUnsafeUtility.GetUnsafePtr(logitsOut),
                logitsOut.Length);
            return InferLogitsInto(obsSpan, outSpan);
        }

        /// <summary>Zero-GC `NativeArray&lt;float&gt;` overload for softmax probabilities inference.</summary>
        public unsafe SynopUnitResult InferProbabilitiesInto(NativeArray<float> observation, NativeArray<float> probabilitiesOut)
        {
            if (!observation.IsCreated)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "observation NativeArray is not created"));
            }
            if (!probabilitiesOut.IsCreated)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "probabilitiesOut NativeArray is not created"));
            }

            ReadOnlySpan<float> obsSpan = new ReadOnlySpan<float>(
                NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(observation),
                observation.Length);
            Span<float> outSpan = new Span<float>(
                NativeArrayUnsafeUtility.GetUnsafePtr(probabilitiesOut),
                probabilitiesOut.Length);
            return InferProbabilitiesInto(obsSpan, outSpan);
        }

        /// <summary>
        /// Zero-GC convenience overload taking an already-converted `Tensor` (for example from
        /// `MediaInterop.Texture2DToNchwF32` or `MediaInterop.AudioClipToMonoTensorF32`) whose total
        /// element count equals `ObsDim`.
        /// </summary>
        public SynopUnitResult InferProbabilitiesFromTensorInto(Tensor inputTensor, Span<float> probabilitiesOut)
        {
            if (inputTensor == null || !inputTensor.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrNullPointer, "inputTensor is null or disposed"));
            }
            SynopResult<nuint> numelRes = inputTensor.Numel();
            if (numelRes.IsErr)
            {
                return SynopUnitResult.Err(numelRes.Error);
            }
            if (checked((int)numelRes.Value) != ObsDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "inputTensor numel (" + numelRes.Value + ") does not match ObsDim (" + ObsDim + ")"));
            }

            SynopUnitResult copyRes = inputTensor.CopyF32To(_obsScratch);
            if (copyRes.IsErr)
            {
                return copyRes;
            }
            return InferProbabilitiesInto(_obsScratch, probabilitiesOut);
        }

        /// <summary>Runs softmax inference and returns the top-1 class index and confidence probability.</summary>
        public SynopResult<int> InferArgmax(
            ReadOnlySpan<float> observation,
            Span<float> probabilitiesScratch,
            out float confidence)
        {
            confidence = 0f;
            SynopUnitResult probRes = InferProbabilitiesInto(observation, probabilitiesScratch);
            if (probRes.IsErr)
            {
                return SynopResult<int>.Err(probRes.Error);
            }

            int bestIdx = 0;
            float bestProb = probabilitiesScratch[0];
            for (int i = 1; i < ActionDim; i++)
            {
                if (probabilitiesScratch[i] > bestProb)
                {
                    bestProb = probabilitiesScratch[i];
                    bestIdx = i;
                }
            }
            confidence = bestProb;
            return SynopResult<int>.Ok(bestIdx);
        }

        private SynopResult<Tensor> ForwardLogitsTensor(ReadOnlySpan<float> observation)
        {
            ReadOnlySpan<float> effectiveObs;
            if (_obsMean != null && _obsInvStd != null)
            {
                for (int i = 0; i < ObsDim; i++)
                {
                    float v = observation[i];
                    if (float.IsNaN(v) || float.IsInfinity(v))
                    {
                        return SynopResult<Tensor>.Err(
                            SynopStatus.ErrNonFinite,
                            "Non-finite observation element at index " + i);
                    }
                    _obsScratch[i] = (v - _obsMean[i]) * _obsInvStd[i];
                }
                effectiveObs = _obsScratch;
            }
            else
            {
                effectiveObs = observation;
            }

            ReadOnlySpan<long> inDims = stackalloc long[] { 1L, ObsDim };
            SynopResult<Tensor> xRes = Tensor.FromF32Finite(effectiveObs, inDims);
            if (xRes.IsErr)
            {
                return SynopResult<Tensor>.Err(xRes.Error);
            }

            using Tensor x = xRes.Value;
            SynopResult<Tensor> z1Res = x.MatMul(_w1!, transposeB: true);
            if (z1Res.IsErr) return SynopResult<Tensor>.Err(z1Res.Error);

            using Tensor z1 = z1Res.Value;
            SynopResult<Tensor> z1bRes = z1.Add(_b1!);
            if (z1bRes.IsErr) return SynopResult<Tensor>.Err(z1bRes.Error);

            using Tensor z1b = z1bRes.Value;
            SynopResult<Tensor> hRes = SynopCompute.Activation(z1b, _hiddenActivation);
            if (hRes.IsErr) return SynopResult<Tensor>.Err(hRes.Error);

            using Tensor h = hRes.Value;
            SynopResult<Tensor> z2Res = h.MatMul(_w2!, transposeB: true);
            if (z2Res.IsErr) return SynopResult<Tensor>.Err(z2Res.Error);

            using Tensor z2 = z2Res.Value;
            SynopResult<Tensor> baseLogitsRes = z2.Add(_b2!);
            if (baseLogitsRes.IsErr) return SynopResult<Tensor>.Err(baseLogitsRes.Error);

            Tensor logits = baseLogitsRes.Value;
            if (_loraA != null && _loraB != null && _loraScaleTensor != null && _loraScale != 0.0f)
            {
                try
                {
                    Tensor loraInput = _loraUsesInput ? x : h;
                    SynopResult<Tensor> laRes = loraInput.MatMul(_loraA, transposeB: true);
                    if (laRes.IsErr)
                    {
                        logits.Dispose();
                        return SynopResult<Tensor>.Err(laRes.Error);
                    }
                    using Tensor la = laRes.Value;

                    SynopResult<Tensor> lbRes = la.MatMul(_loraB, transposeB: true);
                    if (lbRes.IsErr)
                    {
                        logits.Dispose();
                        return SynopResult<Tensor>.Err(lbRes.Error);
                    }
                    using Tensor lb = lbRes.Value;

                    SynopResult<Tensor> scaledRes = lb.Mul(_loraScaleTensor);
                    if (scaledRes.IsErr)
                    {
                        logits.Dispose();
                        return SynopResult<Tensor>.Err(scaledRes.Error);
                    }
                    using Tensor scaled = scaledRes.Value;

                    SynopResult<Tensor> adaptedRes = logits.Add(scaled);
                    logits.Dispose();
                    if (adaptedRes.IsErr)
                    {
                        return SynopResult<Tensor>.Err(adaptedRes.Error);
                    }
                    logits = adaptedRes.Value;
                }
                catch
                {
                    logits.Dispose();
                    throw;
                }
            }

            SynopUnitResult finRes = logits.AssertFinite();
            if (finRes.IsErr)
            {
                logits.Dispose();
                return SynopResult<Tensor>.Err(finRes.Error);
            }

            return SynopResult<Tensor>.Ok(logits);
        }

        private static SynopResult<Tensor> LoadRequiredFiniteTensor(
            SafetensorsBundle bundle,
            HashSet<string> keys,
            string name)
        {
            if (!keys.Contains(name))
            {
                return SynopResult<Tensor>.Err(
                    SynopStatus.ErrInvalidArg,
                    "Missing required policy tensor '" + name + "'");
            }
            SynopResult<Tensor> tRes = bundle.GetTensor(name);
            if (tRes.IsErr) return tRes;
            Tensor t = tRes.Value;
            SynopUnitResult fin = t.AssertFinite();
            if (fin.IsErr)
            {
                t.Dispose();
                return SynopResult<Tensor>.Err(fin.Error);
            }
            return SynopResult<Tensor>.Ok(t);
        }

        private static SynopResult<Tensor> LoadBiasAsRow(
            SafetensorsBundle bundle,
            HashSet<string> keys,
            string name,
            int expectedWidth)
        {
            SynopResult<Tensor> rawRes = LoadRequiredFiniteTensor(bundle, keys, name);
            if (rawRes.IsErr) return rawRes;

            using Tensor raw = rawRes.Value;
            SynopResult<long[]> shapeRes = raw.Shape();
            if (shapeRes.IsErr) return SynopResult<Tensor>.Err(shapeRes.Error);
            long[] shape = shapeRes.Value;

            bool is1d = shape.Length == 1 && shape[0] == expectedWidth;
            bool is2dRow = shape.Length == 2 && shape[0] == 1L && shape[1] == expectedWidth;
            if (!is1d && !is2dRow)
            {
                return SynopResult<Tensor>.Err(
                    SynopStatus.ErrInvalidArg,
                    "Bias tensor '" + name + "' must have shape [" + expectedWidth + "] or [1, " + expectedWidth + "]");
            }

            SynopResult<float[]> dataRes = raw.ToF32Array();
            if (dataRes.IsErr) return SynopResult<Tensor>.Err(dataRes.Error);
            ReadOnlySpan<long> rowDims = stackalloc long[] { 1L, expectedWidth };
            return Tensor.FromF32Finite(dataRes.Value, rowDims);
        }

        private static SynopResult<float[]> LoadFiniteVector(
            SafetensorsBundle bundle,
            string name,
            int expectedLen)
        {
            SynopResult<Tensor> tRes = bundle.GetTensor(name);
            if (tRes.IsErr) return SynopResult<float[]>.Err(tRes.Error);
            using Tensor t = tRes.Value;

            SynopUnitResult fin = t.AssertFinite();
            if (fin.IsErr) return SynopResult<float[]>.Err(fin.Error);

            SynopResult<nuint> numelRes = t.Numel();
            if (numelRes.IsErr) return SynopResult<float[]>.Err(numelRes.Error);
            if (checked((int)numelRes.Value) != expectedLen)
            {
                return SynopResult<float[]>.Err(
                    SynopStatus.ErrInvalidArg,
                    "Vector tensor '" + name + "' must have " + expectedLen + " elements, got " + numelRes.Value);
            }
            return t.ToF32Array();
        }

        private static SynopResult<Tensor> BuildScaleRowTensor(int width, float scale)
        {
            float[] buf = new float[width];
            for (int i = 0; i < width; i++)
            {
                buf[i] = scale;
            }
            ReadOnlySpan<long> dims = stackalloc long[] { 1L, width };
            return Tensor.FromF32Finite(buf, dims);
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            _w1?.Dispose();
            _b1?.Dispose();
            _w2?.Dispose();
            _b2?.Dispose();
            _loraA?.Dispose();
            _loraB?.Dispose();
            _loraScaleTensor?.Dispose();
            _w1 = null;
            _b1 = null;
            _w2 = null;
            _b2 = null;
            _loraA = null;
            _loraB = null;
            _loraScaleTensor = null;
            _obsMean = null;
            _obsInvStd = null;
            GC.SuppressFinalize(this);
        }
    }
}
#endif
