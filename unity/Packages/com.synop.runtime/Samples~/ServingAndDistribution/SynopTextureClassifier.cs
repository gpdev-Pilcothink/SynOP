#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Core;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// Complete zero-GC `Texture2D` vision classifier example:
    /// `Texture2D` -> `MediaInterop.Texture2DToNchwF32` -> offline-trained `.safetensors`
    /// classifier (`SynopLinearPolicyModel` managed by `SynopTrainedArtifactStore`) ->
    /// live Rust `Softmax` -> top-1 class label and confidence score.
    ///
    /// Prerequisites:
    /// - Enable Read/Write on `inputTexture` in the Unity Texture Import Settings.
    /// - Export offline-trained weights in standard `[Out, In]` layout with `w1` shape
    ///   `[hiddenDim, 3 * width * height]` and `w2` shape `[numClasses, hiddenDim]`, renamed to
    ///   `.bytes` for `TextAsset` or placed in `StreamingAssets`.
    /// </summary>
    public class SynopTextureClassifier : MonoBehaviour
    {
        [Header("Input Texture (Read/Write Enabled)")]
        [SerializeField] private Texture2D? _inputTexture = null;
        [SerializeField] private bool _flipVertical = true;

        [Header("Distributed Classifier Model (.safetensors)")]
        [SerializeField] private TextAsset? _classifierModelAsset = null;
        [SerializeField] private string _streamingAssetsModelPath = "SynOP/texture_classifier.safetensors";

        [Header("Class Labels & Confidence Gate")]
        [SerializeField] private string[] _classLabels = new string[] { "grass", "stone", "water", "hazard" };
        [SerializeField] private float _confidenceThreshold = 0.5f;

        public event Action<int, string, float>? OnClassificationResult;

        private SynopTrainedArtifactStore? _artifactStore;
        private SynopLinearPolicyModel? _classifierModel;
        private SynopLinearPolicyModel? _previousClassifierModel;
        private float[]? _pixelScratch;
        private float[]? _probScratch;

        public int LastPredictedClassIndex { get; private set; } = -1;
        public string LastPredictedLabel { get; private set; } = string.Empty;
        public float LastConfidence { get; private set; }

        private void Awake()
        {
            if (_inputTexture == null)
            {
                Debug.LogError("[SynOP] inputTexture is not assigned.");
                enabled = false;
                return;
            }

            int expectedObsDim = checked(_inputTexture.width * _inputTexture.height * 3);
            _pixelScratch = new float[expectedObsDim];

            SynopResult<SynopTrainedArtifactStore> storeRes = SynopTrainedArtifactStore.Create();
            if (storeRes.IsErr)
            {
                Debug.LogError("[SynOP] Failed to initialize ArtifactStore: " + storeRes.Error.Message);
                enabled = false;
                return;
            }
            _artifactStore = storeRes.Value;

            if (_classifierModelAsset != null && _classifierModelAsset.bytes != null && _classifierModelAsset.bytes.Length > 0)
            {
                LoadClassifierFromBytes(_classifierModelAsset.bytes, "v1");
            }
            else if (!string.IsNullOrEmpty(_streamingAssetsModelPath))
            {
                SynopArtifactManifest manifest = SynopArtifactManifest.ForLinearPolicy(
                    modelId: "texture_classifier",
                    obsDim: expectedObsDim,
                    hiddenDim: -1,
                    actionDim: _classLabels.Length > 0 ? _classLabels.Length : -1);

                SynopResult<WeightSwapReceipt> loadRes = _artifactStore.LoadSafetensorsFromStreamingAssets(
                    _streamingAssetsModelPath,
                    "v1",
                    manifest);
                if (loadRes.IsOk && _artifactStore.ActiveSafetensors != null)
                {
                    SynopResult<SynopLinearPolicyModel> modelRes = SynopLinearPolicyModel.FromBundle(_artifactStore.ActiveSafetensors);
                    if (modelRes.IsOk)
                    {
                        _classifierModel = modelRes.Value;
                        _probScratch = new float[_classifierModel.ActionDim];
                    }
                    else
                    {
                        Debug.LogError("[SynOP] Failed to bind texture classifier weights: " + modelRes.Error.Message);
                    }
                }
                else if (loadRes.IsErr)
                {
                    Debug.LogWarning("[SynOP] StreamingAssets model not loaded: " + loadRes.Error.Message);
                }
            }
        }

        /// <summary>Loads or hot-swaps classifier weights from `.safetensors` bytes (`TextAsset` or Addressables).</summary>
        public bool LoadClassifierFromBytes(byte[] safetensorsBytes, string versionTag)
        {
            if (_artifactStore == null || _inputTexture == null || safetensorsBytes == null || safetensorsBytes.Length == 0)
            {
                return false;
            }

            int expectedObsDim = checked(_inputTexture.width * _inputTexture.height * 3);
            SynopArtifactManifest manifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "texture_classifier",
                obsDim: expectedObsDim,
                hiddenDim: -1,
                actionDim: _classLabels.Length > 0 ? _classLabels.Length : -1,
                versionTag: versionTag);

            SynopResult<WeightSwapReceipt> swapRes = _artifactStore.LoadSafetensorsFromBytes(
                safetensorsBytes,
                versionTag,
                manifest);
            if (swapRes.IsErr || _artifactStore.ActiveSafetensors == null)
            {
                Debug.LogError("[SynOP] Classifier artifact rejected: " + swapRes.Error.Message);
                return false;
            }

            SynopResult<SynopLinearPolicyModel> modelRes = SynopLinearPolicyModel.FromBundle(_artifactStore.ActiveSafetensors);
            if (modelRes.IsErr)
            {
                Debug.LogError("[SynOP] Classifier model build failed: " + modelRes.Error.Message);
                return false;
            }

            if (_classifierModel != null)
            {
                _previousClassifierModel?.Dispose();
                _previousClassifierModel = _classifierModel;
            }
            _classifierModel = modelRes.Value;
            if (_probScratch == null || _probScratch.Length != _classifierModel.ActionDim)
            {
                _probScratch = new float[_classifierModel.ActionDim];
            }
            return true;
        }

        /// <summary>Rolls back to the previously active classifier artifact generation.</summary>
        public bool RollbackClassifier()
        {
            if (_artifactStore == null || !_artifactStore.CanRollback || _previousClassifierModel == null)
            {
                return false;
            }
            SynopResult<WeightSwapReceipt> rbRes = _artifactStore.Rollback();
            if (rbRes.IsErr)
            {
                Debug.LogError("[SynOP] Classifier rollback failed: " + rbRes.Error.Message);
                return false;
            }

            _classifierModel?.Dispose();
            _classifierModel = _previousClassifierModel;
            _previousClassifierModel = null;
            return true;
        }

        /// <summary>Runs a zero-GC frame classification pass on `_inputTexture` and returns the top-1 class index.</summary>
        public int RunFrameInference()
        {
            if (_inputTexture == null || _pixelScratch == null || _classifierModel == null || _probScratch == null)
            {
                return -1;
            }

            SynopResult<Tensor> inputRes = MediaInterop.Texture2DToNchwF32(_inputTexture, _pixelScratch, _flipVertical);
            if (inputRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Input conversion rejected: " + inputRes.Error.Message);
                return -1;
            }

            using Tensor nchwInput = inputRes.Value;
            SynopUnitResult probRes = _classifierModel.InferProbabilitiesFromTensorInto(nchwInput, _probScratch);
            if (probRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Classifier inference failed: " + probRes.Error.Message);
                return -1;
            }

            int bestIdx = 0;
            float bestProb = _probScratch[0];
            for (int i = 1; i < _probScratch.Length; i++)
            {
                if (_probScratch[i] > bestProb)
                {
                    bestProb = _probScratch[i];
                    bestIdx = i;
                }
            }

            string label = (bestIdx >= 0 && bestIdx < _classLabels.Length)
                ? _classLabels[bestIdx]
                : "class_" + bestIdx;

            LastPredictedClassIndex = bestIdx;
            LastPredictedLabel = label;
            LastConfidence = bestProb;

            if (bestProb >= _confidenceThreshold)
            {
                OnClassificationResult?.Invoke(bestIdx, label, bestProb);
                Debug.Log("[SynOP] Texture predicted '" + label + "' (confidence=" + bestProb.ToString("F3") + ")");
            }

            return bestIdx;
        }

        private void OnDestroy()
        {
            _classifierModel?.Dispose();
            _classifierModel = null;
            _previousClassifierModel?.Dispose();
            _previousClassifierModel = null;
            _artifactStore?.Dispose();
            _artifactStore = null;
        }
    }
}
#endif
