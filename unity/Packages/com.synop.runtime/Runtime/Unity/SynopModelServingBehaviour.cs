#if UNITY_5_3_OR_NEWER
using System;
using System.IO;
using Unity.Collections;
using UnityEngine;
using SynOP.Compute;
using SynOP.Safety;
using SynOP.Serve;

namespace SynOP.Unity
{
    /// <summary>
    /// Drop-in Unity `MonoBehaviour` for zero-GC real-time serving of offline-trained `.safetensors`
    /// policy/classifier weights loaded from a `TextAsset` (`.bytes`), `StreamingAssets`, or Addressables,
    /// with live hot-swap cutover and instant rollback backed by `SynopTrainedArtifactStore`.
    /// </summary>
    public class SynopModelServingBehaviour : MonoBehaviour, IDisposable
    {
        [SerializeField] private TextAsset? _modelBytesAsset = null;
        [SerializeField] private string _streamingAssetsRelativePath = string.Empty;
        [SerializeField] private int _obsDim = 8;
        [SerializeField] private int _actionDim = 4;
        [SerializeField] private bool _autoLoadOnEnable = true;
        [SerializeField] private ActivationOp _hiddenActivation = ActivationOp.Relu;
        [SerializeField] private float _loraScale = 1.0f;

        private SynopTrainedArtifactStore? _store;
        private SynopLinearPolicyModel? _activeModel;
        private SynopLinearPolicyModel? _previousModel;

        public int ObsDim => _activeModel != null && _activeModel.IsValid ? _activeModel.ObsDim : _obsDim;
        public int ActionDim => _activeModel != null && _activeModel.IsValid ? _activeModel.ActionDim : _actionDim;
        public bool IsModelLoaded => _activeModel != null && _activeModel.IsValid;
        public bool CanRollback => _store != null && _store.CanRollback && _previousModel != null && _previousModel.IsValid;
        public ulong ActiveGeneration => _store != null ? _store.ActiveGeneration : 0UL;
        public string ActiveVersionTag => _store != null && _store.HasActiveArtifact ? _store.ActiveVersion.VersionTag : string.Empty;
        public SynopLinearPolicyModel? ActiveModel => _activeModel;
        public SynopTrainedArtifactStore? ArtifactStore => _store;

        /// <summary>Programmatically configures asset references and dimensions before `OnEnable` or manual loading.</summary>
        public void Configure(
            int obsDim,
            int actionDim,
            TextAsset? modelBytesAsset = null,
            string? streamingAssetsRelativePath = null,
            bool autoLoadOnEnable = true,
            ActivationOp hiddenActivation = ActivationOp.Relu,
            float loraScale = 1.0f)
        {
            _obsDim = obsDim;
            _actionDim = actionDim;
            _modelBytesAsset = modelBytesAsset;
            _streamingAssetsRelativePath = streamingAssetsRelativePath ?? string.Empty;
            _autoLoadOnEnable = autoLoadOnEnable;
            _hiddenActivation = hiddenActivation;
            _loraScale = loraScale;
        }

        protected virtual void OnEnable()
        {
            if (!_autoLoadOnEnable)
            {
                return;
            }

            if (_modelBytesAsset != null)
            {
                byte[] assetBytes = _modelBytesAsset.bytes;
                if (assetBytes != null && assetBytes.Length > 0)
                {
                    SynopResult<WeightSwapReceipt> res = LoadFromBytes(assetBytes, versionTag: "v1");
                    if (res.IsErr)
                    {
                        Debug.LogError("[SynOP] Failed to load TextAsset model on OnEnable: " + res.Error.Message);
                    }
                    return;
                }
            }

            if (!string.IsNullOrEmpty(_streamingAssetsRelativePath))
            {
                SynopResult<WeightSwapReceipt> res = LoadFromStreamingAssets(_streamingAssetsRelativePath, versionTag: "v1");
                if (res.IsErr)
                {
                    Debug.LogError("[SynOP] Failed to load StreamingAssets model on OnEnable: " + res.Error.Message);
                }
            }
        }

        protected virtual void OnDisable()
        {
            DisposeModel();
        }

        protected virtual void OnDestroy()
        {
            DisposeModel();
        }

        /// <summary>Loads an initial `.safetensors` policy from memory (e.g., `TextAsset.bytes` or downloaded Addressables).</summary>
        public SynopResult<WeightSwapReceipt> LoadFromBytes(
            ReadOnlySpan<byte> safetensorsBytes,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            return LoadOrSwapFromBytesInternal(safetensorsBytes, versionTag, manifest, sourceLabel: "memory");
        }

        /// <summary>Loads an initial `.safetensors` policy from an absolute file path.</summary>
        public SynopResult<WeightSwapReceipt> LoadFromFile(
            string path,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            return LoadOrSwapFromFileInternal(path, versionTag, manifest);
        }

        /// <summary>Loads an initial `.safetensors` policy relative to `Application.streamingAssetsPath`.</summary>
        public SynopResult<WeightSwapReceipt> LoadFromStreamingAssets(
            string relativePath,
            string versionTag = "v1",
            SynopArtifactManifest? manifest = null)
        {
            if (string.IsNullOrEmpty(relativePath))
            {
                return SynopResult<WeightSwapReceipt>.Err(
                    SynopStatus.ErrInvalidArg,
                    "relativePath must not be empty");
            }
            string fullPath = Path.Combine(Application.streamingAssetsPath ?? string.Empty, relativePath);
            return LoadOrSwapFromFileInternal(fullPath, versionTag, manifest);
        }

        /// <summary>
        /// Zero-downtime hot-swap from new `.safetensors` patch bytes.
        /// Validates the candidate before cutting over and retains the previous policy for instant `RollbackModel()`.
        /// </summary>
        public SynopResult<WeightSwapReceipt> HotSwapFromBytes(
            ReadOnlySpan<byte> safetensorsBytes,
            string versionTag = "v2",
            SynopArtifactManifest? manifest = null)
        {
            return LoadOrSwapFromBytesInternal(safetensorsBytes, versionTag, manifest, sourceLabel: "hotswap-memory");
        }

        /// <summary>Zero-downtime hot-swap from a new `.safetensors` patch file on disk.</summary>
        public SynopResult<WeightSwapReceipt> HotSwapFromFile(
            string path,
            string versionTag = "v2",
            SynopArtifactManifest? manifest = null)
        {
            return LoadOrSwapFromFileInternal(path, versionTag, manifest);
        }

        /// <summary>Atomically rolls back to the retained previous policy generation.</summary>
        public SynopResult<WeightSwapReceipt> RollbackModel()
        {
            if (_store == null || !_store.IsValid || _previousModel == null || !_previousModel.IsValid)
            {
                return SynopResult<WeightSwapReceipt>.Err(
                    SynopStatus.ErrInvalidArg,
                    "No previous policy retained for rollback");
            }

            SynopResult<WeightSwapReceipt> rbRes = _store.Rollback();
            if (rbRes.IsErr)
            {
                return rbRes;
            }

            _activeModel?.Dispose();
            _activeModel = _previousModel;
            _previousModel = null;
            _obsDim = _activeModel.ObsDim;
            _actionDim = _activeModel.ActionDim;
            return rbRes;
        }

        /// <summary>Commits the active generation and releases retained rollback memory.</summary>
        public SynopUnitResult CommitActiveModel()
        {
            if (_store == null || !_store.IsValid || !IsModelLoaded)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "No active policy loaded to commit"));
            }

            SynopUnitResult commitRes = _store.CommitActive();
            if (commitRes.IsErr)
            {
                return commitRes;
            }

            _previousModel?.Dispose();
            _previousModel = null;
            return SynopUnitResult.Ok();
        }

        /// <summary>Zero-GC real-time policy inference into `actionOut` (length >= `ActionDim`).</summary>
        public SynopUnitResult InferActionInto(ReadOnlySpan<float> observation, Span<float> actionOut)
        {
            if (_activeModel == null || !_activeModel.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "No policy model loaded"));
            }
            return _activeModel.InferLogitsInto(observation, actionOut);
        }

        /// <summary>Zero-GC `NativeArray&lt;float&gt;` policy inference overload.</summary>
        public SynopUnitResult InferActionInto(NativeArray<float> observation, NativeArray<float> actionOut)
        {
            if (_activeModel == null || !_activeModel.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "No policy model loaded"));
            }
            return _activeModel.InferLogitsInto(observation, actionOut);
        }

        /// <summary>Zero-GC softmax probability inference into `probabilitiesOut`.</summary>
        public SynopUnitResult InferProbabilitiesInto(ReadOnlySpan<float> observation, Span<float> probabilitiesOut)
        {
            if (_activeModel == null || !_activeModel.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "No policy model loaded"));
            }
            return _activeModel.InferProbabilitiesInto(observation, probabilitiesOut);
        }

        /// <summary>Zero-GC `NativeArray&lt;float&gt;` softmax probability inference overload.</summary>
        public SynopUnitResult InferProbabilitiesInto(NativeArray<float> observation, NativeArray<float> probabilitiesOut)
        {
            if (_activeModel == null || !_activeModel.IsValid)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "No policy model loaded"));
            }
            return _activeModel.InferProbabilitiesInto(observation, probabilitiesOut);
        }

        private SynopResult<WeightSwapReceipt> LoadOrSwapFromBytesInternal(
            ReadOnlySpan<byte> safetensorsBytes,
            string versionTag,
            SynopArtifactManifest? manifest,
            string sourceLabel)
        {
            SynopUnitResult storeReady = EnsureStoreCreated();
            if (storeReady.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(storeReady.Error);
            }

            SynopArtifactManifest effectiveManifest = manifest ?? BuildEffectiveManifest(versionTag);

            // Validate & build candidate model BEFORE touching store/active generation.
            SynopResult<SynopLinearPolicyModel> candidateModelRes = SynopLinearPolicyModel.FromSafetensorsBytes(
                safetensorsBytes,
                _hiddenActivation,
                _loraScale);
            if (candidateModelRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(candidateModelRes.Error);
            }

            SynopLinearPolicyModel candidateModel = candidateModelRes.Value;
            SynopUnitResult dimCheck = VerifyConfiguredDimensions(candidateModel);
            if (dimCheck.IsErr)
            {
                candidateModel.Dispose();
                return SynopResult<WeightSwapReceipt>.Err(dimCheck.Error);
            }

            SynopResult<WeightSwapReceipt> swapRes = _store!.LoadSafetensorsFromBytes(
                safetensorsBytes,
                versionTag,
                effectiveManifest,
                sourceLabel);
            if (swapRes.IsErr)
            {
                candidateModel.Dispose();
                return swapRes;
            }

            InstallSwappedModel(candidateModel);
            return swapRes;
        }

        private SynopResult<WeightSwapReceipt> LoadOrSwapFromFileInternal(
            string fullPath,
            string versionTag,
            SynopArtifactManifest? manifest)
        {
            SynopUnitResult storeReady = EnsureStoreCreated();
            if (storeReady.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(storeReady.Error);
            }

            SynopArtifactManifest effectiveManifest = manifest ?? BuildEffectiveManifest(versionTag);

            SynopResult<SynopLinearPolicyModel> candidateModelRes = SynopLinearPolicyModel.FromSafetensorsFile(
                fullPath,
                _hiddenActivation,
                _loraScale);
            if (candidateModelRes.IsErr)
            {
                return SynopResult<WeightSwapReceipt>.Err(candidateModelRes.Error);
            }

            SynopLinearPolicyModel candidateModel = candidateModelRes.Value;
            SynopUnitResult dimCheck = VerifyConfiguredDimensions(candidateModel);
            if (dimCheck.IsErr)
            {
                candidateModel.Dispose();
                return SynopResult<WeightSwapReceipt>.Err(dimCheck.Error);
            }

            SynopResult<WeightSwapReceipt> swapRes = _store!.LoadSafetensorsFromFile(
                fullPath,
                versionTag,
                effectiveManifest);
            if (swapRes.IsErr)
            {
                candidateModel.Dispose();
                return swapRes;
            }

            InstallSwappedModel(candidateModel);
            return swapRes;
        }

        private SynopUnitResult EnsureStoreCreated()
        {
            if (_store != null && _store.IsValid)
            {
                return SynopUnitResult.Ok();
            }
            SynopResult<SynopTrainedArtifactStore> res = SynopTrainedArtifactStore.Create();
            if (res.IsErr)
            {
                return SynopUnitResult.Err(res.Error);
            }
            _store = res.Value;
            return SynopUnitResult.Ok();
        }

        private SynopArtifactManifest BuildEffectiveManifest(string versionTag)
        {
            int expectedObs = _obsDim > 0 ? _obsDim : -1;
            int expectedAct = _actionDim > 0 ? _actionDim : -1;
            return SynopArtifactManifest.ForLinearPolicy(
                modelId: "unity_serving_policy",
                obsDim: expectedObs,
                hiddenDim: -1,
                actionDim: expectedAct,
                versionTag: versionTag);
        }

        private SynopUnitResult VerifyConfiguredDimensions(SynopLinearPolicyModel candidate)
        {
            if (_obsDim > 0 && candidate.ObsDim != _obsDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "Candidate model obsDim (" + candidate.ObsDim + ") does not match configured _obsDim (" + _obsDim + ")"));
            }
            if (_actionDim > 0 && candidate.ActionDim != _actionDim)
            {
                return SynopUnitResult.Err(new SynopError(
                    SynopStatus.ErrInvalidArg,
                    "Candidate model actionDim (" + candidate.ActionDim + ") does not match configured _actionDim (" + _actionDim + ")"));
            }
            return SynopUnitResult.Ok();
        }

        private void InstallSwappedModel(SynopLinearPolicyModel candidateModel)
        {
            if (_activeModel != null)
            {
                _previousModel?.Dispose();
                _previousModel = _activeModel;
            }
            _activeModel = candidateModel;
            _obsDim = candidateModel.ObsDim;
            _actionDim = candidateModel.ActionDim;
        }

        public void DisposeModel()
        {
            _activeModel?.Dispose();
            _activeModel = null;
            _previousModel?.Dispose();
            _previousModel = null;
            _store?.Dispose();
            _store = null;
        }

        public void Dispose()
        {
            DisposeModel();
            GC.SuppressFinalize(this);
        }
    }
}
#endif
