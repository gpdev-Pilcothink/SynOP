#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Core;
using SynOP.Safety;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// Microphone / `AudioClip` voice command trigger example:
    /// Captures PCM audio -> `MediaInterop.AudioClipToMonoTensorF32` -> zero-GC temporal
    /// RMS-energy &amp; zero-crossing-rate feature extraction -> offline-trained `.safetensors`
    /// command classifier (`SynopLinearPolicyModel`) -> gameplay command event dispatch.
    /// </summary>
    public class SynopAudioCommandTrigger : MonoBehaviour
    {
        [Header("Audio Input")]
        [SerializeField] private AudioClip? _testAudioClip = null;
        [SerializeField] private bool _useMicrophone = false;
        [SerializeField] private int _sampleRate = 16000;
        [SerializeField] private int _clipWindowSeconds = 1;

        [Header("Offline-Trained Command Classifier (.safetensors.bytes)")]
        [SerializeField] private TextAsset? _commandModelAsset = null;
        [SerializeField] private string _streamingAssetsModelPath = "SynOP/voice_commands.safetensors";
        [SerializeField] private int _numTemporalWindows = 8;

        [Header("Command Labels & Trigger Debounce")]
        [SerializeField] private string[] _commandNames = new string[] { "silence", "attack", "defend", "heal" };
        [SerializeField] private int _silenceClassIndex = 0;
        [SerializeField] private float _confidenceThreshold = 0.75f;
        [SerializeField] private float _triggerCooldownSeconds = 0.5f;

        public event Action<string, float>? OnVoiceCommandTriggered;

        private SynopLinearPolicyModel? _commandModel;
        private AudioClip? _activeClip;
        private string? _micDeviceName;

        private float[]? _pcmScratch;
        private float[]? _monoScratch;
        private float[]? _featureScratch;
        private float[]? _probScratch;
        private float _lastTriggerTime = -10.0f;

        private void Awake()
        {
            int featureDim = Math.Max(2, _numTemporalWindows * 2);
            _featureScratch = new float[featureDim];

            if (_commandModelAsset != null && _commandModelAsset.bytes != null && _commandModelAsset.bytes.Length > 0)
            {
                SynopResult<SynopLinearPolicyModel> res = SynopLinearPolicyModel.FromSafetensorsBytes(_commandModelAsset.bytes);
                if (res.IsOk)
                {
                    _commandModel = res.Value;
                }
                else
                {
                    Debug.LogError("[SynOP] Failed to load voice command model: " + res.Error.Message);
                }
            }
            else if (!string.IsNullOrEmpty(_streamingAssetsModelPath))
            {
                string fullPath = System.IO.Path.Combine(Application.streamingAssetsPath ?? string.Empty, _streamingAssetsModelPath);
                SynopResult<SynopLinearPolicyModel> res = SynopLinearPolicyModel.FromSafetensorsFile(fullPath);
                if (res.IsOk)
                {
                    _commandModel = res.Value;
                }
                else
                {
                    Debug.LogWarning("[SynOP] Voice command model not loaded from StreamingAssets: " + res.Error.Message);
                }
            }

            if (_commandModel != null)
            {
                _probScratch = new float[_commandModel.ActionDim];
                if (_commandModel.ObsDim != featureDim)
                {
                    _featureScratch = new float[_commandModel.ObsDim];
                }
            }
        }

        private void OnEnable()
        {
            if (_useMicrophone && Microphone.devices.Length > 0)
            {
                _micDeviceName = Microphone.devices[0];
                _activeClip = Microphone.Start(_micDeviceName, loop: true, _clipWindowSeconds, _sampleRate);
            }
            else
            {
                _activeClip = _testAudioClip;
            }

            AllocatePcmBuffers(_activeClip);
        }

        private void OnDisable()
        {
            if (_useMicrophone && !string.IsNullOrEmpty(_micDeviceName) && Microphone.IsRecording(_micDeviceName))
            {
                Microphone.End(_micDeviceName);
            }
        }

        private void Update()
        {
            if (_useMicrophone && _activeClip != null && Time.time - _lastTriggerTime >= _triggerCooldownSeconds)
            {
                EvaluateClip(_activeClip);
            }
        }

        /// <summary>Evaluates an `AudioClip` using zero-GC PCM conversion and fires `OnVoiceCommandTriggered` on match.</summary>
        public string? EvaluateClip(AudioClip clip)
        {
            if (clip == null || _commandModel == null || !_commandModel.IsValid || _featureScratch == null || _probScratch == null)
            {
                return null;
            }

            AllocatePcmBuffers(clip);
            if (_pcmScratch == null || _monoScratch == null)
            {
                return null;
            }

            // 1. Convert Unity AudioClip PCM to finite mono Rust Tensor with zero GC allocations.
            SynopResult<Tensor> monoRes = MediaInterop.AudioClipToMonoTensorF32(clip, _pcmScratch, offsetSamples: 0);
            if (monoRes.IsErr)
            {
                Debug.LogWarning("[SynOP] AudioClip conversion failed: " + monoRes.Error.Message);
                return null;
            }

            using Tensor monoTensor = monoRes.Value;
            SynopUnitResult copyRes = monoTensor.CopyF32To(new Span<float>(_monoScratch, 0, clip.samples));
            if (copyRes.IsErr)
            {
                return null;
            }

            // 2. Extract compact fixed-length temporal RMS + zero-crossing features matching offline training.
            ExtractTemporalFeatures(_monoScratch, clip.samples, _featureScratch);

            // 3. Classify command via live Rust Tensor MLP + Softmax.
            SynopResult<int> predRes = _commandModel.InferArgmax(_featureScratch, _probScratch, out float confidence);
            if (predRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Voice command inference failed: " + predRes.Error.Message);
                return null;
            }

            int classIdx = predRes.Value;
            if (classIdx == _silenceClassIndex || confidence < _confidenceThreshold)
            {
                return null;
            }

            string command = (classIdx >= 0 && classIdx < _commandNames.Length)
                ? _commandNames[classIdx]
                : "command_" + classIdx;

            _lastTriggerTime = Time.time;
            OnVoiceCommandTriggered?.Invoke(command, confidence);
            Debug.Log("[SynOP] Triggered gameplay command '" + command + "' (confidence=" + confidence.ToString("F3") + ")");
            return command;
        }

        private void AllocatePcmBuffers(AudioClip? clip)
        {
            if (clip == null || clip.samples <= 0 || clip.channels <= 0)
            {
                return;
            }
            int interleaved = checked(clip.samples * clip.channels);
            if (_pcmScratch == null || _pcmScratch.Length < interleaved)
            {
                _pcmScratch = new float[interleaved];
            }
            if (_monoScratch == null || _monoScratch.Length < clip.samples)
            {
                _monoScratch = new float[clip.samples];
            }
        }

        private static void ExtractTemporalFeatures(float[] monoPcm, int sampleCount, float[] featuresOut)
        {
            int windows = Math.Max(1, featuresOut.Length / 2);
            int stride = Math.Max(1, sampleCount / windows);

            for (int w = 0; w < windows; w++)
            {
                int start = w * stride;
                int end = (w == windows - 1) ? sampleCount : Math.Min(sampleCount, start + stride);
                int len = Math.Max(1, end - start);

                float sumSq = 0.0f;
                int zeroCrossings = 0;
                for (int i = start; i < end; i++)
                {
                    float s = monoPcm[i];
                    sumSq += s * s;
                    if (i > start && ((monoPcm[i - 1] >= 0f && s < 0f) || (monoPcm[i - 1] < 0f && s >= 0f)))
                    {
                        zeroCrossings++;
                    }
                }

                featuresOut[w] = Mathf.Sqrt(sumSq / len);
                featuresOut[windows + w] = (float)zeroCrossings / len;
            }

            for (int i = windows * 2; i < featuresOut.Length; i++)
            {
                featuresOut[i] = 0.0f;
            }
        }

        private void OnDestroy()
        {
            _commandModel?.Dispose();
            _commandModel = null;
        }
    }
}
#endif
