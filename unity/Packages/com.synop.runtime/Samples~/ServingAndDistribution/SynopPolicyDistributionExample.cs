#if UNITY_5_3_OR_NEWER
using System;
using UnityEngine;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

namespace SynOP.Examples
{
    /// <summary>
    /// End-to-end NPC steering policy example:
    /// Offline-trained `.safetensors` weights -> distributed via Unity `TextAsset` (`.bytes`),
    /// `StreamingAssets`, or `Addressables` -> real-time zero-GC `FixedUpdate` serving via
    /// `SynopModelServingBehaviour` -> zero-downtime live v2 DLC hot-swap and instant rollback.
    ///
    /// Expected `.safetensors` tensor keys (standard PyTorch / Rust / UE5 `[Out, In]` layout):
    /// - `w1`: `[hiddenDim, 8]`, `b1`: `[hiddenDim]`
    /// - `w2`: `[2, hiddenDim]`, `b2`: `[2]` (action[0] = steer [-1, 1], action[1] = throttle [0, 1])
    /// - Optional `obs_mean` `[8]`, `obs_inv_std` `[8]`, `lora_a` `[rank, hiddenDim|8]`, `lora_b` `[2, rank]`, `lora_scale` `[1]`
    /// </summary>
    [RequireComponent(typeof(SynopModelServingBehaviour))]
    public class SynopPolicyDistributionExample : MonoBehaviour
    {
        [Header("Policy Serving Component")]
        [SerializeField] private SynopModelServingBehaviour? _policyServer = null;

        [Header("Offline-Trained .safetensors Artifacts (rename to .bytes for TextAsset)")]
        [SerializeField] private TextAsset? _basePolicyV1Asset = null;
        [SerializeField] private TextAsset? _patchPolicyV2Asset = null;
        [SerializeField] private string _streamingAssetsPolicyPath = "SynOP/npc_steering_v1.safetensors";

        [Header("NPC Locomotion")]
        [SerializeField] private Transform? _targetWaypoint = null;
        [SerializeField] private float _maxSpeed = 6.0f;
        [SerializeField] private float _turnSpeedDeg = 180.0f;

        // Pre-allocated frame buffers keep FixedUpdate strictly 0B GC.
        private readonly float[] _obsBuffer = new float[8];
        private readonly float[] _actionBuffer = new float[2];
        private float _currentSpeed;
        private float _lastSteer;

        private void Awake()
        {
            if (_policyServer == null)
            {
                _policyServer = GetComponent<SynopModelServingBehaviour>();
            }
            if (_policyServer != null)
            {
                _policyServer.Configure(
                    obsDim: _obsBuffer.Length,
                    actionDim: _actionBuffer.Length,
                    modelBytesAsset: _basePolicyV1Asset,
                    streamingAssetsRelativePath: _streamingAssetsPolicyPath,
                    autoLoadOnEnable: true);
            }
        }

        private void FixedUpdate()
        {
            if (_policyServer == null || !_policyServer.IsModelLoaded || _targetWaypoint == null)
            {
                return;
            }

            // 1. Build 8D egocentric observation with zero heap allocations.
            Vector3 toTarget = _targetWaypoint.position - transform.position;
            float dist = toTarget.magnitude;
            float invDist = dist > 1e-4f ? 1.0f / dist : 0.0f;
            Vector3 localDir = transform.InverseTransformDirection(toTarget * invDist);
            Vector3 fwd = transform.forward;

            _obsBuffer[0] = localDir.x;
            _obsBuffer[1] = localDir.y;
            _obsBuffer[2] = localDir.z;
            _obsBuffer[3] = Mathf.Clamp(dist * 0.1f, 0.0f, 1.0f);
            _obsBuffer[4] = fwd.x;
            _obsBuffer[5] = fwd.z;
            _obsBuffer[6] = _currentSpeed / Mathf.Max(0.01f, _maxSpeed);
            _obsBuffer[7] = _lastSteer;

            // 2. Execute live Rust Tensor inference into pre-allocated action span (0B GC).
            SynopUnitResult inferRes = _policyServer.InferActionInto(_obsBuffer, _actionBuffer);
            if (inferRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Policy inference rejected: " + inferRes.Error.Message);
                return;
            }

            // 3. Apply bounded steering and throttle in Unity physics step.
            float steer = Mathf.Clamp(_actionBuffer[0], -1.0f, 1.0f);
            float throttle = Mathf.Clamp01(_actionBuffer[1]);
            _lastSteer = steer;
            _currentSpeed = Mathf.Lerp(_currentSpeed, throttle * _maxSpeed, Time.fixedDeltaTime * 5.0f);

            transform.Rotate(0.0f, steer * _turnSpeedDeg * Time.fixedDeltaTime, 0.0f, Space.Self);
            transform.position += transform.forward * (_currentSpeed * Time.fixedDeltaTime);
        }

        /// <summary>Hot-swaps the assigned v2 patch `TextAsset` without stopping the simulation loop.</summary>
        public void ApplyV2PatchAsset()
        {
            if (_patchPolicyV2Asset == null)
            {
                Debug.LogWarning("[SynOP] No v2 patch TextAsset assigned.");
                return;
            }
            ApplyLivePatch(_patchPolicyV2Asset.bytes, "v2-patch");
        }

        /// <summary>
        /// Zero-downtime live hot-swap from any byte source (Addressables download, CDN patch, or DLC bundle).
        /// Corrupted/NaN weights or shape mismatches are rejected automatically before cutover.
        /// </summary>
        public bool ApplyLivePatch(byte[] patchSafetensorsBytes, string versionTag)
        {
            if (_policyServer == null || patchSafetensorsBytes == null || patchSafetensorsBytes.Length == 0)
            {
                return false;
            }

            SynopResult<WeightSwapReceipt> swapRes = _policyServer.HotSwapFromBytes(patchSafetensorsBytes, versionTag);
            if (swapRes.IsErr)
            {
                Debug.LogError("[SynOP] Live patch rejected (active model unchanged): " + swapRes.Error.Message);
                return false;
            }

            WeightSwapReceipt receipt = swapRes.Value;
            Debug.Log(
                "[SynOP] Hot-swapped policy to '" + versionTag + "' (gen " +
                receipt.PreviousGen + " -> " + receipt.ActiveGen +
                ", rollbackRetained=" + receipt.RollbackRetained + ")");
            return true;
        }

        /// <summary>Instantly reverts to the previous retained policy generation if canary metrics regress.</summary>
        public bool RollbackToPreviousPolicy()
        {
            if (_policyServer == null || !_policyServer.CanRollback)
            {
                Debug.LogWarning("[SynOP] No previous policy retained for rollback.");
                return false;
            }

            SynopResult<WeightSwapReceipt> rbRes = _policyServer.RollbackModel();
            if (rbRes.IsErr)
            {
                Debug.LogError("[SynOP] Rollback failed: " + rbRes.Error.Message);
                return false;
            }

            Debug.Log(
                "[SynOP] Rolled back policy to '" + _policyServer.ActiveVersionTag +
                "' (activeGen=" + rbRes.Value.ActiveGen + ")");
            return true;
        }

        /// <summary>Commits the active generation once validated, freeing retained rollback memory.</summary>
        public void CommitActivePolicy()
        {
            if (_policyServer == null)
            {
                return;
            }
            SynopUnitResult commitRes = _policyServer.CommitActiveModel();
            if (commitRes.IsErr)
            {
                Debug.LogWarning("[SynOP] Commit skipped: " + commitRes.Error.Message);
            }
        }
    }
}
#endif
