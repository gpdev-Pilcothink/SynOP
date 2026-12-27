#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Io;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// Low-VRAM quantized `.gguf` weight distribution &amp; real-time serving example:
    /// Loads a `.gguf` v3 artifact (`TextAsset.bytes` or `StreamingAssets`) via
    /// `SynopTrainedArtifactStore`, validates its manifest with `SynopArtifactManifest.ValidateGguf`,
    /// packs weights into compact GGUF `Q8_0` / `Q4_K` blocks or `FP8 E4M3`, and runs real-time
    /// quantized linear inference via `SynopCompute.GgufLinear` and `SynopCompute.Fp8ScaledLinear`.
    /// </summary>
    public class SynopGgufQuantizedServeExample : MonoBehaviour
    {
        public enum LowVramQuantMode
        {
            GgufQ8_0 = 0,
            GgufQ4_K = 1,
            Fp8E4M3 = 2,
        }

        [Header("GGUF Artifact Source")]
        [SerializeField] private TextAsset? _ggufModelAsset = null;
        [SerializeField] private string _streamingAssetsGgufPath = "SynOP/compact_head.gguf";
        [SerializeField] private string _weightTensorName = "head.weight";
        [SerializeField] private string _biasTensorName = "head.bias";

        [Header("Quantized Runtime Mode (Low-VRAM / Mobile / Steam Deck)")]
        [SerializeField] private LowVramQuantMode _quantMode = LowVramQuantMode.GgufQ8_0;

        private SynopTrainedArtifactStore? _artifactStore;
        private Tensor? _packedGgufBlocks;
        private Fp8QuantizedWeight _fp8Weight;
        private bool _hasFp8Weight;
        private Tensor? _biasTensor;

        private int _outFeatures;
        private int _inFeatures;

        public bool IsReady => (_packedGgufBlocks != null && _packedGgufBlocks.IsValid) || _hasFp8Weight;
        public int InFeatures => _inFeatures;
        public int OutFeatures => _outFeatures;

        private void Awake()
        {
            SynopResult<SynopTrainedArtifactStore> storeRes = SynopTrainedArtifactStore.Create();
            if (storeRes.IsErr)
            {
                Debug.LogError("[SynOP] Failed to create ArtifactStore: " + storeRes.Error.Message);
                enabled = false;
                return;
            }
            _artifactStore = storeRes.Value;

            if (_ggufModelAsset != null && _ggufModelAsset.bytes != null && _ggufModelAsset.bytes.Length > 0)
            {
                LoadQuantizedHeadFromBytes(_ggufModelAsset.bytes, "v1");
            }
            else if (!string.IsNullOrEmpty(_streamingAssetsGgufPath))
            {
                LoadQuantizedHeadFromStreamingAssets(_streamingAssetsGgufPath, "v1");
            }
        }

        /// <summary>Loads and validates a `.gguf` artifact from memory (`TextAsset` or Addressables) and packs it for low-VRAM serving.</summary>
        public bool LoadQuantizedHeadFromBytes(byte[] ggufBytes, string versionTag)
        {
            if (_artifactStore == null || ggufBytes == null || ggufBytes.Length == 0)
            {
                return false;
            }

            SynopArtifactManifest manifest = new SynopArtifactManifest(
                modelId: "gguf_quantized_head",
                versionTag: versionTag,
                new SynopTensorSpec(_weightTensorName, new long[] { -1L, -1L }, required: true, checkFinite: true),
                new SynopTensorSpec(_biasTensorName, new long[] { -1L }, required: false, checkFinite: true));

            SynopResult<WeightSwapReceipt> swapRes = _artifactStore.LoadGgufFromBytes(ggufBytes, versionTag, manifest);
            if (swapRes.IsErr || _artifactStore.ActiveGguf == null)
            {
                Debug.LogError("[SynOP] GGUF artifact rejected: " + swapRes.Error.Message);
                return false;
            }

            return PrepareQuantizedWeights(_artifactStore.ActiveGguf);
        }

        /// <summary>Loads and validates a `.gguf` artifact from `StreamingAssets`.</summary>
        public bool LoadQuantizedHeadFromStreamingAssets(string relativePath, string versionTag)
        {
            if (_artifactStore == null || string.IsNullOrEmpty(relativePath))
            {
                return false;
            }

            SynopArtifactManifest manifest = new SynopArtifactManifest(
                modelId: "gguf_quantized_head",
                versionTag: versionTag,
                new SynopTensorSpec(_weightTensorName, new long[] { -1L, -1L }, required: true, checkFinite: true),
                new SynopTensorSpec(_biasTensorName, new long[] { -1L }, required: false, checkFinite: true));

            SynopResult<WeightSwapReceipt> swapRes = _artifactStore.LoadGgufFromStreamingAssets(relativePath, versionTag, manifest);
            if (swapRes.IsErr || _artifactStore.ActiveGguf == null)
            {
                Debug.LogError("[SynOP] GGUF StreamingAssets load failed: " + swapRes.Error.Message);
                return false;
            }

            return PrepareQuantizedWeights(_artifactStore.ActiveGguf);
        }

        /// <summary>Runs zero-GC quantized linear inference (`[1, InFeatures]` -> `output[0..OutFeatures]`).</summary>
        public SynopUnitResult InferLinearInto(ReadOnlySpan<float> inputFeatures, Span<float> outputLogits)
        {
            if (!IsReady)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "Quantized GGUF weights not loaded"));
            }
            if (inputFeatures.Length != _inFeatures)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "inputFeatures length mismatch"));
            }
            if (outputLogits.Length < _outFeatures)
            {
                return SynopUnitResult.Err(new SynopError(SynopStatus.ErrInvalidArg, "outputLogits span too small"));
            }

            ReadOnlySpan<long> inDims = stackalloc long[] { 1L, _inFeatures };
            SynopResult<Tensor> xRes = Tensor.FromF32Finite(inputFeatures, inDims);
            if (xRes.IsErr)
            {
                return SynopUnitResult.Err(xRes.Error);
            }

            using Tensor x = xRes.Value;
            SynopResult<Tensor> yRes;
            if (_quantMode == LowVramQuantMode.Fp8E4M3)
            {
                yRes = SynopCompute.Fp8ScaledLinear(
                    x,
                    _fp8Weight.WeightFp8,
                    _fp8Weight.Scale,
                    isE5m2: false,
                    bias: _biasTensor);
            }
            else
            {
                GgufScheme scheme = _quantMode == LowVramQuantMode.GgufQ4_K
                    ? GgufScheme.Q4_K
                    : GgufScheme.Q8_0;
                yRes = SynopCompute.GgufLinear(
                    x,
                    _packedGgufBlocks!,
                    (nuint)_outFeatures,
                    (nuint)_inFeatures,
                    scheme,
                    bias: _biasTensor);
            }

            if (yRes.IsErr)
            {
                return SynopUnitResult.Err(yRes.Error);
            }

            using Tensor y = yRes.Value;
            SynopUnitResult fin = y.AssertFinite();
            if (fin.IsErr)
            {
                return fin;
            }
            return y.CopyF32To(outputLogits.Slice(0, _outFeatures));
        }

        private bool PrepareQuantizedWeights(GgufFile gguf)
        {
            SynopResult<nuint> countRes = gguf.TensorCount();
            if (countRes.IsErr)
            {
                return false;
            }

            GgufTensorInfo? weightInfo = null;
            GgufTensorInfo? biasInfo = null;
            int count = checked((int)countRes.Value);
            for (int i = 0; i < count; i++)
            {
                SynopResult<GgufTensorInfo> infoRes = gguf.TensorInfoAt((nuint)i);
                if (infoRes.IsErr) continue;
                GgufTensorInfo info = infoRes.Value;
                if (string.Equals(info.Name, _weightTensorName, StringComparison.Ordinal))
                {
                    weightInfo = info;
                }
                else if (string.Equals(info.Name, _biasTensorName, StringComparison.Ordinal))
                {
                    biasInfo = info;
                }
            }

            if (!weightInfo.HasValue || weightInfo.Value.Dims.Length != 2)
            {
                Debug.LogError("[SynOP] Missing 2D weight tensor '" + _weightTensorName + "' in GGUF file.");
                return false;
            }

            int outFeat = checked((int)weightInfo.Value.Dims[0]);
            int inFeat = checked((int)weightInfo.Value.Dims[1]);

            SynopResult<byte[]> wBytesRes = gguf.TensorBytes(_weightTensorName);
            if (wBytesRes.IsErr)
            {
                Debug.LogError("[SynOP] Failed to read GGUF weight bytes: " + wBytesRes.Error.Message);
                return false;
            }

            float[] wFloats = DecodeLittleEndianF32(wBytesRes.Value);
            SynopResult<Tensor> denseWeightRes = Tensor.FromF32Finite(wFloats, new long[] { outFeat, inFeat });
            if (denseWeightRes.IsErr)
            {
                Debug.LogError("[SynOP] Non-finite or invalid GGUF weight tensor: " + denseWeightRes.Error.Message);
                return false;
            }
            using Tensor denseWeight = denseWeightRes.Value;

            DisposeQuantizedWeights();

            if (_quantMode == LowVramQuantMode.Fp8E4M3)
            {
                SynopResult<Fp8QuantizedWeight> fp8Res = SynopCompute.QuantizeFp8E4M3(denseWeight, perChannel: true);
                if (fp8Res.IsErr)
                {
                    Debug.LogError("[SynOP] FP8 quantization failed: " + fp8Res.Error.Message);
                    return false;
                }
                _fp8Weight = fp8Res.Value;
                _hasFp8Weight = true;
            }
            else if (_quantMode == LowVramQuantMode.GgufQ4_K)
            {
                SynopResult<Tensor> q4Res = SynopCompute.GgufPackQ4K(denseWeight);
                if (q4Res.IsErr)
                {
                    Debug.LogError("[SynOP] GGUF Q4_K packing failed (inFeatures must be multiple of 256): " + q4Res.Error.Message);
                    return false;
                }
                _packedGgufBlocks = q4Res.Value;
            }
            else
            {
                SynopResult<Tensor> q8Res = SynopCompute.GgufPackQ8_0(denseWeight);
                if (q8Res.IsErr)
                {
                    Debug.LogError("[SynOP] GGUF Q8_0 packing failed (inFeatures must be multiple of 32): " + q8Res.Error.Message);
                    return false;
                }
                _packedGgufBlocks = q8Res.Value;
            }

            if (biasInfo.HasValue)
            {
                SynopResult<byte[]> bBytesRes = gguf.TensorBytes(_biasTensorName);
                if (bBytesRes.IsOk)
                {
                    float[] bFloats = DecodeLittleEndianF32(bBytesRes.Value);
                    SynopResult<Tensor> bRes = Tensor.FromF32Finite(bFloats, new long[] { outFeat });
                    if (bRes.IsOk)
                    {
                        _biasTensor = bRes.Value;
                    }
                }
            }

            _outFeatures = outFeat;
            _inFeatures = inFeat;
            SynopResult<uint> verRes = gguf.Version();
            uint ggufVersion = verRes.IsOk ? verRes.Value : 0u;
            Debug.Log(
                "[SynOP] GGUF v" + ggufVersion + " quantized head ready: [" +
                outFeat + " x " + inFeat + "] mode=" + _quantMode);
            return true;
        }

        private static unsafe float[] DecodeLittleEndianF32(byte[] bytes)
        {
            int count = bytes.Length / 4;
            float[] dst = new float[count];
            for (int i = 0; i < count; i++)
            {
                int o = i * 4;
                uint bits = (uint)bytes[o]
                    | ((uint)bytes[o + 1] << 8)
                    | ((uint)bytes[o + 2] << 16)
                    | ((uint)bytes[o + 3] << 24);
                dst[i] = *(float*)&bits;
            }
            return dst;
        }

        private void DisposeQuantizedWeights()
        {
            _packedGgufBlocks?.Dispose();
            _packedGgufBlocks = null;
            if (_hasFp8Weight)
            {
                _fp8Weight.Dispose();
                _hasFp8Weight = false;
            }
            _biasTensor?.Dispose();
            _biasTensor = null;
        }

        private void OnDestroy()
        {
            DisposeQuantizedWeights();
            _artifactStore?.Dispose();
            _artifactStore = null;
        }
    }
}
#endif
