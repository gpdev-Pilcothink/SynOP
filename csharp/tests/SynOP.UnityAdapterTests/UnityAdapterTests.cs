using System;
using System.IO;
using System.Text.Json;
using SynOP.Compute;
using SynOP.Core;
using SynOP.Io;
using SynOP.Rl;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.ThreeD;
using SynOP.Unity;
using Unity.Collections;
using UnityEngine;
using Xunit;
using Xunit.Abstractions;

namespace SynOP.UnityAdapterTests
{
    public sealed class UnityAdapterTests
    {
        private readonly ITestOutputHelper _output;

        public UnityAdapterTests(ITestOutputHelper output)
        {
            _output = output;
        }
        // ====================================================================
        // 1. SynopUnityExtensions (NativeArray<float> <-> live Rust Tensor)
        // ====================================================================

        [Fact]
        public void NativeArrayFiniteRoundTripAndNanRejection()
        {
            using NativeArray<float> src = new NativeArray<float>(
                new float[] { 1.5f, -2.25f, 3.75f, 4.0f },
                Allocator.Temp);
            ReadOnlySpan<long> dims = stackalloc long[] { 2L, 2L };

            using Tensor tensor = SynopUnityExtensions.FromNativeArrayFinite(src, dims).Unwrap();
            Assert.True(tensor.IsValid);
            Assert.Equal(new long[] { 2L, 2L }, tensor.Shape().Unwrap());

            // Run a live native op (tensor + tensor) and copy directly back into a NativeArray<float>.
            using Tensor doubled = tensor.AddFinite(tensor).Unwrap();
            using NativeArray<float> dst = new NativeArray<float>(4, Allocator.Temp);
            doubled.CopyF32ToNativeArray(dst).Unwrap();

            Assert.Equal(3.0f, dst[0], 5);
            Assert.Equal(-4.5f, dst[1], 5);
            Assert.Equal(7.5f, dst[2], 5);
            Assert.Equal(8.0f, dst[3], 5);

            // Non-finite inputs (NaN / Inf) must be rejected by Rust's finite boundary check.
            using NativeArray<float> withNan = new NativeArray<float>(
                new float[] { 1.0f, float.NaN, 2.0f, 3.0f },
                Allocator.Temp);
            SynopResult<Tensor> nanRes = SynopUnityExtensions.FromNativeArrayFinite(withNan, dims);
            Assert.True(nanRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, nanRes.Error.Code);
            SynopException ex = Assert.Throws<SynopException>(() => nanRes.Unwrap());
            Assert.Equal(SynopStatus.ErrNonFinite, ex.StatusCode);

            using NativeArray<float> withInf = new NativeArray<float>(
                new float[] { 1.0f, float.PositiveInfinity, 2.0f, 3.0f },
                Allocator.Temp);
            SynopResult<Tensor> infRes = SynopUnityExtensions.FromNativeArrayFinite(withInf, dims);
            Assert.True(infRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, infRes.Error.Code);

            // Uncreated NativeArray / null Tensor guards return clean ErrNullPointer instead of crashing.
            NativeArray<float> uncreated = default;
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopUnityExtensions.FromNativeArrayFinite(uncreated, dims).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                tensor.CopyF32ToNativeArray(uncreated).Error.Code);
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SynopUnityExtensions.CopyF32ToNativeArray(null!, dst).Error.Code);
        }

        // ====================================================================
        // 2. MediaInterop (Texture2D -> NCHW Tensor, AudioClip -> Mono Tensor)
        // ====================================================================

        [Fact]
        public void Texture2DToNchwF32ConvertsRgbLayoutAndVerticalFlip()
        {
            // Unity Texture2D raw layout is bottom-to-top rows (row 0 = bottom, row 1 = top).
            using Texture2D tex = new Texture2D(2, 2);
            tex.SetPixels32(new Color32[]
            {
                // Bottom row (y=0 in Unity)
                new Color32(255, 0,   0,   128), // (x=0, bottom-left)  -> pure red
                new Color32(0,   255, 0,   64),  // (x=1, bottom-right) -> pure green
                // Top row (y=1 in Unity)
                new Color32(0,   0,   255, 255), // (x=0, top-left)     -> pure blue
                new Color32(51,  102, 204, 17),  // (x=1, top-right)    -> (0.2, 0.4, 0.8)
            });

            float[] scratch = new float[3 * 2 * 2];

            // Default flipVertical = true puts Unity's top row first (NCHW row 0).
            using Tensor flipped = MediaInterop.Texture2DToNchwF32(tex, scratch, flipVertical: true).Unwrap();
            Assert.Equal(new long[] { 1L, 3L, 2L, 2L }, flipped.Shape().Unwrap());
            float[] data = flipped.ToF32Array().Unwrap();
            Assert.Equal(12, data.Length);

            // Plane 0 (R): [top-left=0, top-right=0.2, bottom-left=1.0, bottom-right=0]
            Assert.Equal(0.0f, data[0], 5);
            Assert.Equal(0.2f, data[1], 4);
            Assert.Equal(1.0f, data[2], 5);
            Assert.Equal(0.0f, data[3], 5);

            // Plane 1 (G): [top-left=0, top-right=0.4, bottom-left=0, bottom-right=1.0]
            Assert.Equal(0.0f, data[4], 5);
            Assert.Equal(0.4f, data[5], 4);
            Assert.Equal(0.0f, data[6], 5);
            Assert.Equal(1.0f, data[7], 5);

            // Plane 2 (B): [top-left=1.0, top-right=0.8, bottom-left=0, bottom-right=0]
            Assert.Equal(1.0f, data[8], 5);
            Assert.Equal(0.8f, data[9], 4);
            Assert.Equal(0.0f, data[10], 5);
            Assert.Equal(0.0f, data[11], 5);

            // flipVertical = false preserves raw row order (bottom row first).
            using Tensor unflipped = MediaInterop.Texture2DToNchwF32(tex, scratch, flipVertical: false).Unwrap();
            float[] rawData = unflipped.ToF32Array().Unwrap();
            Assert.Equal(1.0f, rawData[0], 5); // bottom-left R
            Assert.Equal(0.0f, rawData[2], 5); // top-left R
            Assert.Equal(1.0f, rawData[10], 5); // top-left B

            // Validation guards
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                MediaInterop.Texture2DToNchwF32(null!, scratch).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                MediaInterop.Texture2DToNchwF32(tex, new float[11]).Error.Code);
        }

        [Fact]
        public void AudioClipToMonoTensorF32DownmixesMultiChannelPcm()
        {
            // Stereo clip: 4 samples x 2 channels
            AudioClip stereo = AudioClip.Create("stereo_test", 4, 2, 16000, false);
            Assert.True(stereo.SetData(
                new float[]
                {
                    0.2f, 0.6f,   // mean = 0.4
                    -1.0f, 1.0f,  // mean = 0.0
                    0.5f, 0.5f,   // mean = 0.5
                    -0.4f, -0.8f, // mean = -0.6
                },
                offsetSamples: 0));

            float[] scratch = new float[4 * 2];
            using Tensor mono = MediaInterop.AudioClipToMonoTensorF32(stereo, scratch).Unwrap();
            Assert.Equal(new long[] { 4L }, mono.Shape().Unwrap());
            float[] pcm = mono.ToF32Array().Unwrap();
            Assert.Equal(0.4f, pcm[0], 5);
            Assert.Equal(0.0f, pcm[1], 5);
            Assert.Equal(0.5f, pcm[2], 5);
            Assert.Equal(-0.6f, pcm[3], 5);

            // 4-channel clip: 2 samples x 4 channels
            AudioClip quad = AudioClip.Create("quad_test", 2, 4, 48000, false);
            Assert.True(quad.SetData(
                new float[]
                {
                    0.1f, 0.2f, 0.3f, 0.4f,   // mean = 0.25
                    -0.2f, 0.4f, 0.6f, 0.8f,  // mean = 0.40
                },
                offsetSamples: 0));
            using Tensor quadMono = MediaInterop.AudioClipToMonoTensorF32(quad, new float[8]).Unwrap();
            float[] quadPcm = quadMono.ToF32Array().Unwrap();
            Assert.Equal(0.25f, quadPcm[0], 5);
            Assert.Equal(0.40f, quadPcm[1], 5);

            // Non-finite PCM sample is rejected by Rust finite tensor boundary.
            AudioClip badClip = AudioClip.Create("nan_test", 2, 1, 16000, false);
            Assert.True(badClip.SetData(new float[] { 0.1f, float.NaN }, 0));
            SynopResult<Tensor> badRes = MediaInterop.AudioClipToMonoTensorF32(badClip, new float[2]);
            Assert.True(badRes.IsErr);
            Assert.Equal(SynopStatus.ErrNonFinite, badRes.Error.Code);

            // Guard checks
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                MediaInterop.AudioClipToMonoTensorF32(null!, scratch).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                MediaInterop.AudioClipToMonoTensorF32(stereo, new float[7]).Error.Code);
        }

        // ====================================================================
        // 3. SpatialInterop (Camera LH->RH + 3DGS Render, Transform WritePose7)
        // ====================================================================

        [Fact]
        public void FromUnityCameraConvertsIntrinsicsExtrinsicsAndRenders3Dgs()
        {
            // Case A: Default Unity camera at origin looking along +Z (OpenGL w2c = diag(1, 1, -1, 1)).
            Camera identityCam = new Camera
            {
                fieldOfView = 90.0f, // tan(45 deg) == 1.0 => fy == 0.5 * height
            };

            CameraIntrinsics cam = SpatialInterop.FromUnityCamera(identityCam, 16u, 12u).Unwrap();
            Assert.Equal(16u, cam.Width);
            Assert.Equal(12u, cam.Height);
            Assert.Equal(6.0f, cam.Fy, 4);
            Assert.Equal(6.0f, cam.Fx, 4);
            Assert.Equal(8.0f, cam.Cx, 5);
            Assert.Equal(6.0f, cam.Cy, 5);

            // diag(1, -1, -1) * diag(1, 1, -1) == diag(1, -1, +1) -> +Z forward!
            Assert.Equal(1.0f, cam.R00, 5);
            Assert.Equal(-1.0f, cam.R11, 5);
            Assert.Equal(1.0f, cam.R22, 5);
            Assert.Equal(0.0f, cam.Tx, 5);
            Assert.Equal(0.0f, cam.Ty, 5);
            Assert.Equal(0.0f, cam.Tz, 5);

            // Case B: Camera with 90 deg yaw + translation in OpenGL view coordinates (det(R_gl) = +1).
            Camera posedCam = new Camera
            {
                fieldOfView = 60.0f,
                worldToCameraMatrix = new Matrix4x4
                {
                    m00 = 0f,  m01 = 0f, m02 = 1f,  m03 = 1.5f,
                    m10 = 0f,  m11 = 1f, m12 = 0f,  m13 = -2.0f,
                    m20 = -1f, m21 = 0f, m22 = 0f,  m23 = -5.0f,
                    m30 = 0f,  m31 = 0f, m32 = 0f,  m33 = 1f,
                },
            };

            CameraIntrinsics posed = SpatialInterop.FromUnityCamera(posedCam, 8u, 8u).Unwrap();
            float expectedFy = 0.5f * 8u / Mathf.Tan(30.0f * Mathf.Deg2Rad);
            Assert.Equal(expectedFy, posed.Fy, 4);
            Assert.Equal(expectedFy, posed.Fx, 4);

            // Verify rows 1 and 2 negated, row 0 unchanged, and det(R) == +1 (proper RH rotation).
            Assert.Equal(0f, posed.R00, 5);  Assert.Equal(0f, posed.R01, 5);  Assert.Equal(1f, posed.R02, 5);
            Assert.Equal(0f, posed.R10, 5);  Assert.Equal(-1f, posed.R11, 5); Assert.Equal(0f, posed.R12, 5);
            Assert.Equal(1f, posed.R20, 5);  Assert.Equal(0f, posed.R21, 5);  Assert.Equal(0f, posed.R22, 5);
            Assert.Equal(1.5f, posed.Tx, 5);
            Assert.Equal(2.0f, posed.Ty, 5);
            Assert.Equal(5.0f, posed.Tz, 5);

            float det =
                posed.R00 * (posed.R11 * posed.R22 - posed.R12 * posed.R21) -
                posed.R01 * (posed.R10 * posed.R22 - posed.R12 * posed.R20) +
                posed.R02 * (posed.R10 * posed.R21 - posed.R11 * posed.R20);
            Assert.Equal(1.0f, det, 5);

            // Feed the converted Unity camera directly into live Rust 3DGS rendering!
            using GaussianSplat3dScene scene = GaussianSplat3dScene.Create(12u, 42UL).Unwrap();
            using GaussianSplatRenderResult render = scene.RenderCamera(posed).Unwrap();
            Assert.Equal((nuint)(8 * 8 * 3), render.Image.Numel().Unwrap());
            render.Image.AssertFinite().Unwrap();

            // Error guards
            Assert.Equal(
                SynopStatus.ErrNullPointer,
                SpatialInterop.FromUnityCamera(null!, 8u, 8u).Error.Code);
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SpatialInterop.FromUnityCamera(identityCam, 0u, 8u).Error.Code);
            Camera badFovCam = new Camera { fieldOfView = 180.0f };
            Assert.Equal(
                SynopStatus.ErrInvalidArg,
                SpatialInterop.FromUnityCamera(badFovCam, 8u, 8u).Error.Code);
        }

        [Fact]
        public void WritePose7RoundTripsThroughLiveRustTensor()
        {
            Transform tr = new Transform
            {
                position = new Vector3(1.25f, -3.5f, 7.75f),
                rotation = new Quaternion(0.0f, 0.70710677f, 0.0f, 0.70710677f),
            };

            Span<float> poseBuf = stackalloc float[7];
            SpatialInterop.WritePose7(tr, poseBuf);

            // Round-trip through live Rust finite Tensor -> Span copy.
            ReadOnlySpan<long> dims = stackalloc long[] { 7L };
            using Tensor poseTensor = Tensor.FromF32Finite(poseBuf, dims).Unwrap();
            Span<float> readBack = stackalloc float[7];
            poseTensor.CopyF32To(readBack).Unwrap();

            Assert.Equal(1.25f, readBack[0], 5);
            Assert.Equal(-3.5f, readBack[1], 5);
            Assert.Equal(7.75f, readBack[2], 5);
            Assert.Equal(0.0f, readBack[3], 5);
            Assert.Equal(0.70710677f, readBack[4], 5);
            Assert.Equal(0.0f, readBack[5], 5);
            Assert.Equal(0.70710677f, readBack[6], 5);

            // Validation guards
            Assert.Throws<ArgumentNullException>(() => SpatialInterop.WritePose7(null!, new float[7]));
            Assert.Throws<ArgumentException>(() => SpatialInterop.WritePose7(tr, new float[6]));
        }

        // ====================================================================
        // 4. SynopVecEnvBehaviour (Concrete Subclass -> Live Rust SyncVecEnv)
        // ====================================================================

        private sealed class TestCartEnv : SynopVecEnvBehaviour
        {
            private readonly float[] _pos;
            private readonly float[] _vel;
            private readonly int[] _steps;

            public int ResetCalls { get; private set; }
            public int StepCalls { get; private set; }
            public ulong?[] ReceivedSeeds { get; }

            public TestCartEnv(int numEnvs, int obsDim, int actionDim)
            {
                ConfigureDimensions(numEnvs, obsDim, actionDim);
                int n = Math.Max(1, numEnvs);
                _pos = new float[n];
                _vel = new float[n];
                _steps = new int[n];
                ReceivedSeeds = new ulong?[n];
            }

            protected override SynopUnitResult OnResetEnv(int envIndex, ulong? seed, Span<float> obsOut)
            {
                ResetCalls++;
                ReceivedSeeds[envIndex] = seed;
                float seedOffset = seed.HasValue ? (float)(seed.Value % 10UL) * 0.01f : 0.0f;
                _pos[envIndex] = envIndex * 0.1f + seedOffset;
                _vel[envIndex] = 0.0f;
                _steps[envIndex] = 0;

                obsOut[0] = _pos[envIndex];
                obsOut[1] = _vel[envIndex];
                obsOut[2] = (float)envIndex;
                obsOut[3] = 0.0f;
                return SynopUnitResult.Ok();
            }

            protected override SynopResult<EnvStepOutput> OnStepEnv(
                int envIndex,
                ReadOnlySpan<float> action,
                Span<float> nextObsOut)
            {
                StepCalls++;
                float force = action[0];
                _vel[envIndex] += force * 0.5f;
                _pos[envIndex] += _vel[envIndex];
                _steps[envIndex]++;

                bool terminated = Math.Abs(_pos[envIndex]) >= 2.0f;
                bool truncated = !terminated && _steps[envIndex] >= 3;
                float reward = terminated ? -1.0f : (1.0f - 0.1f * Math.Abs(_pos[envIndex]));

                nextObsOut[0] = _pos[envIndex];
                nextObsOut[1] = _vel[envIndex];
                nextObsOut[2] = (float)envIndex;
                nextObsOut[3] = (float)_steps[envIndex];

                return SynopResult<EnvStepOutput>.Ok(new EnvStepOutput(reward, terminated, truncated));
            }
        }

        [Fact]
        public void SynopVecEnvBehaviourRunsLiveSyncVecEnvResetStepAndDeterministicDispose()
        {
            using TestCartEnv env = new TestCartEnv(numEnvs: 3, obsDim: 4, actionDim: 1);
            Assert.False(env.IsInitialized);
            Assert.Equal(3, env.NumEnvs);
            Assert.Equal(4, env.ObsDim);
            Assert.Equal(1, env.ActionDim);

            // Calling ResetAll / StepAll before InitializeVecEnv fails cleanly.
            Assert.Equal(SynopStatus.ErrInvalidArg, env.ResetAll().Error.Code);
            Assert.Equal(SynopStatus.ErrInvalidArg, env.StepAll(new float[] { 0f, 0f, 0f }).Error.Code);

            // Initialize live Rust SyncVecEnv via IL2CPP AOT static trampolines + GCHandle.
            env.InitializeVecEnv().Unwrap();
            Assert.True(env.IsInitialized);

            float[] initialObs = env.ResetAll(seed: 42UL).Unwrap();
            Assert.Equal(3 * 4, initialObs.Length);
            Assert.Equal(3, env.ResetCalls);
            // Rust SyncVecEnv offsets per-env seeds deterministically (baseSeed + envIndex).
            Assert.Equal(42UL, env.ReceivedSeeds[0]);
            Assert.Equal(43UL, env.ReceivedSeeds[1]);
            Assert.Equal(44UL, env.ReceivedSeeds[2]);
            for (int i = 0; i < initialObs.Length; i++)
            {
                Assert.True(!float.IsNaN(initialObs[i]) && !float.IsInfinity(initialObs[i]));
            }
            Assert.Equal(0.02f, initialObs[0], 4);  // env 0: 0.0 + (42 % 10) * 0.01
            Assert.Equal(0.13f, initialObs[4], 4);  // env 1: 0.1 + (43 % 10) * 0.01
            Assert.Equal(0.24f, initialObs[8], 4);  // env 2: 0.2 + (44 % 10) * 0.01

            // Step 1: env 0 small force (alive), env 1 large force (terminates immediately: pos >= 2.0), env 2 zero force (alive).
            VecEnvStepResult step1 = env.StepAll(new float[] { 0.5f, 5.0f, 0.0f }).Unwrap();
            Assert.Equal(3, env.StepCalls);
            Assert.Equal(3 * 4, step1.ObsFlat.Length);
            Assert.Equal(3, step1.Steps.Length);
            for (int i = 0; i < step1.ObsFlat.Length; i++)
            {
                Assert.True(!float.IsNaN(step1.ObsFlat[i]) && !float.IsInfinity(step1.ObsFlat[i]));
            }

            Assert.False(step1.Steps[0].Terminated);
            Assert.False(step1.Steps[0].Truncated);
            Assert.False(step1.Steps[0].Done);
            Assert.True(!float.IsNaN(step1.Steps[0].Reward) && step1.Steps[0].Reward > 0f);

            Assert.True(step1.Steps[1].Terminated);
            Assert.False(step1.Steps[1].Truncated);
            Assert.True(step1.Steps[1].Done);
            Assert.Equal(-1.0f, step1.Steps[1].Reward, 5);

            Assert.False(step1.Steps[2].Done);

            // Step 2 & Step 3: env 2 hits truncation at step 3.
            env.StepAll(new float[] { 0.0f, 0.0f, 0.0f }).Unwrap();
            VecEnvStepResult step3 = env.StepAll(new float[] { 0.0f, 0.0f, 0.0f }).Unwrap();
            Assert.False(step3.Steps[2].Terminated);
            Assert.True(step3.Steps[2].Truncated);
            Assert.True(step3.Steps[2].Done);

            // Deterministic disposal frees native SyncVecEnv + GCHandle and is idempotent.
            env.Dispose();
            Assert.False(env.IsInitialized);
            env.Dispose();
            Assert.False(env.IsInitialized);
            Assert.Equal(SynopStatus.ErrInvalidArg, env.ResetAll().Error.Code);

            // Negative / zero dimension validation guard.
            using TestCartEnv badEnv = new TestCartEnv(numEnvs: 0, obsDim: 4, actionDim: 1);
            Assert.Equal(SynopStatus.ErrInvalidArg, badEnv.InitializeVecEnv().Error.Code);
            Assert.False(badEnv.IsInitialized);
        }

        // ====================================================================
        // Helpers for Building Live Offline-Trained .safetensors / .gguf Artifacts
        // ====================================================================

        private static byte[] BuildSimplePolicySafetensors(
            int obsDim,
            int hiddenDim,
            int actionDim,
            float[] w1Data,
            float[] b1Data,
            float[] w2Data,
            float[] b2Data,
            float[]? obsMean = null,
            float[]? obsInvStd = null,
            float[]? loraA = null,
            int loraInputDim = 0,
            int loraRank = 0,
            float[]? loraB = null,
            float? loraScale = null,
            bool allowNonFinite = false)
        {
            var names = new System.Collections.Generic.List<string>(9);
            var tensors = new System.Collections.Generic.List<Tensor>(9);
            try
            {
                Tensor Make(float[] data, long[] dims) =>
                    allowNonFinite
                        ? Tensor.FromF32(data, dims).Unwrap()
                        : Tensor.FromF32Finite(data, dims).Unwrap();

                names.Add("w1");
                tensors.Add(Make(w1Data, new long[] { hiddenDim, obsDim }));
                names.Add("b1");
                tensors.Add(Make(b1Data, new long[] { hiddenDim }));
                names.Add("w2");
                tensors.Add(Make(w2Data, new long[] { actionDim, hiddenDim }));
                names.Add("b2");
                tensors.Add(Make(b2Data, new long[] { actionDim }));

                if (obsMean != null && obsInvStd != null)
                {
                    names.Add("obs_mean");
                    tensors.Add(Make(obsMean, new long[] { obsDim }));
                    names.Add("obs_inv_std");
                    tensors.Add(Make(obsInvStd, new long[] { obsDim }));
                }
                if (loraA != null && loraB != null)
                {
                    names.Add("lora_a");
                    tensors.Add(Make(loraA, new long[] { loraRank, loraInputDim }));
                    names.Add("lora_b");
                    tensors.Add(Make(loraB, new long[] { actionDim, loraRank }));
                    if (loraScale.HasValue)
                    {
                        names.Add("lora_scale");
                        tensors.Add(Make(new float[] { loraScale.Value }, new long[] { 1L }));
                    }
                }

                return SynopIo.SerializeSafetensors(names.ToArray(), tensors.ToArray()).Unwrap();
            }
            finally
            {
                for (int i = 0; i < tensors.Count; i++)
                {
                    tensors[i].Dispose();
                }
            }
        }

        private static byte[] BuildConstantActionPolicyBytes(int obsDim, int hiddenDim, int actionDim, float[] biasOut, bool injectNan = false)
        {
            float[] w1 = new float[obsDim * hiddenDim];
            float[] b1 = new float[hiddenDim];
            float[] w2 = new float[hiddenDim * actionDim];
            if (injectNan)
            {
                w1[0] = float.NaN;
            }
            return BuildSimplePolicySafetensors(obsDim, hiddenDim, actionDim, w1, b1, w2, biasOut, allowNonFinite: injectNan);
        }

        private static unsafe float[] DecodeLittleEndianF32(byte[] bytes)
        {
            Assert.Equal(0, bytes.Length % 4);
            float[] result = new float[bytes.Length / 4];
            for (int i = 0; i < result.Length; i++)
            {
                int o = i * 4;
                uint bits = (uint)bytes[o]
                    | ((uint)bytes[o + 1] << 8)
                    | ((uint)bytes[o + 2] << 16)
                    | ((uint)bytes[o + 3] << 24);
                result[i] = *(float*)&bits;
            }
            return result;
        }

        // ====================================================================
        // 5. SynopArtifactManifest (Schema, Shape, and Finite Verification)
        // ====================================================================

        [Fact]
        public void ArtifactManifestValidatesSafetensorsAndRejectsMissingShapeOrNan()
        {
            byte[] validBytes = BuildConstantActionPolicyBytes(obsDim: 4, hiddenDim: 3, actionDim: 2, new float[] { 0.5f, -0.5f });
            SynopArtifactManifest manifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "steering_policy",
                obsDim: 4,
                hiddenDim: 3,
                actionDim: 2,
                versionTag: "1.0.0",
                requireObsNorm: false,
                requireLora: false);

            using (SafetensorsBundle validBundle = SynopIo.DeserializeSafetensors(validBytes).Unwrap())
            {
                manifest.ValidateSafetensors(validBundle).Unwrap();
            }

            // Missing required optional-turned-required tensor -> ErrInvalidArg
            SynopArtifactManifest requireNormManifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "steering_policy",
                obsDim: 4,
                hiddenDim: 3,
                actionDim: 2,
                requireObsNorm: true);
            using (SafetensorsBundle validBundle = SynopIo.DeserializeSafetensors(validBytes).Unwrap())
            {
                SynopUnitResult missingRes = requireNormManifest.ValidateSafetensors(validBundle);
                Assert.True(missingRes.IsErr);
                Assert.Equal(SynopStatus.ErrInvalidArg, missingRes.Error.Code);
            }

            // Shape mismatch (obsDim=5 vs expected 4) -> ErrInvalidArg
            byte[] wrongShapeBytes = BuildConstantActionPolicyBytes(obsDim: 5, hiddenDim: 3, actionDim: 2, new float[] { 0.1f, 0.2f });
            using (SafetensorsBundle wrongBundle = SynopIo.DeserializeSafetensors(wrongShapeBytes).Unwrap())
            {
                SynopUnitResult shapeRes = manifest.ValidateSafetensors(wrongBundle);
                Assert.True(shapeRes.IsErr);
                Assert.Equal(SynopStatus.ErrInvalidArg, shapeRes.Error.Code);
            }

            // Non-finite (NaN) weight -> ErrNonFinite
            byte[] nanBytes = BuildConstantActionPolicyBytes(obsDim: 4, hiddenDim: 3, actionDim: 2, new float[] { 0.1f, 0.2f }, injectNan: true);
            using (SafetensorsBundle nanBundle = SynopIo.DeserializeSafetensors(nanBytes).Unwrap())
            {
                SynopUnitResult nanRes = manifest.ValidateSafetensors(nanBundle);
                Assert.True(nanRes.IsErr);
                Assert.Equal(SynopStatus.ErrNonFinite, nanRes.Error.Code);
            }

            // Null bundle guard -> ErrNullPointer
            Assert.Equal(SynopStatus.ErrNullPointer, manifest.ValidateSafetensors(null!).Error.Code);
        }

        // ====================================================================
        // 6. SynopTrainedArtifactStore (StreamingAssets + Bytes + HotSwap + Rollback)
        // ====================================================================

        [Fact]
        public void TrainedArtifactStoreSafetensorsFileAndBytesHotSwapCommitAndRollback()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "synop_unity_store_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(tempDir);
            string prevStreamingRoot = Application.streamingAssetsPath;
            try
            {
                Application.streamingAssetsPath = tempDir;
                byte[] v1Bytes = BuildConstantActionPolicyBytes(4, 3, 2, new float[] { 1.25f, -0.75f });
                byte[] v2Bytes = BuildConstantActionPolicyBytes(4, 3, 2, new float[] { -3.5f, 4.5f });
                byte[] badV3Bytes = BuildConstantActionPolicyBytes(4, 3, 2, new float[] { 0f, 0f }, injectNan: true);

                string relFile = "policy_v1.safetensors";
                File.WriteAllBytes(Path.Combine(tempDir, relFile), v1Bytes);

                SynopArtifactManifest manifest = SynopArtifactManifest.ForLinearPolicy("npc_policy", 4, -1, 2);

                using SynopTrainedArtifactStore store = SynopTrainedArtifactStore.Create().Unwrap();
                Assert.True(store.IsValid);
                Assert.False(store.HasActiveArtifact);
                Assert.False(store.CanRollback);

                // 1. Load baseline v1 from StreamingAssets
                WeightSwapReceipt r1 = store.LoadSafetensorsFromStreamingAssets(relFile, "v1", manifest).Unwrap();
                Assert.True(store.HasActiveArtifact);
                Assert.False(store.CanRollback);
                Assert.Equal("v1", store.ActiveVersion.VersionTag);
                Assert.Equal(SynopArtifactFormat.Safetensors, store.ActiveVersion.Format);
                Assert.Equal(r1.ActiveGen, store.ActiveGeneration);
                using (Tensor b2V1 = store.ActiveSafetensors!.GetTensor("b2").Unwrap())
                {
                    float[] vals = b2V1.ToF32Array().Unwrap();
                    Assert.Equal(1.25f, vals[0], 5);
                    Assert.Equal(-0.75f, vals[1], 5);
                }

                // 2. Live zero-downtime hot-swap to v2 from bytes
                WeightSwapReceipt r2 = store.LoadSafetensorsFromBytes(v2Bytes, "v2", manifest, "addressables-patch").Unwrap();
                Assert.True(r2.ActiveGen > r1.ActiveGen);
                Assert.True(r2.RollbackRetained);
                Assert.True(store.CanRollback);
                Assert.Equal("v2", store.ActiveVersion.VersionTag);
                using (Tensor b2V2 = store.ActiveSafetensors!.GetTensor("b2").Unwrap())
                {
                    float[] vals = b2V2.ToF32Array().Unwrap();
                    Assert.Equal(-3.5f, vals[0], 5);
                    Assert.Equal(4.5f, vals[1], 5);
                }

                // 3. Corrupted NaN v3 patch is rejected cleanly; v2 stays live untouched
                ulong genBeforeBad = store.ActiveGeneration;
                SynopResult<WeightSwapReceipt> badRes = store.LoadSafetensorsFromBytes(badV3Bytes, "v3-corrupt", manifest);
                Assert.True(badRes.IsErr);
                Assert.Equal(SynopStatus.ErrNonFinite, badRes.Error.Code);
                Assert.Equal(genBeforeBad, store.ActiveGeneration);
                Assert.Equal("v2", store.ActiveVersion.VersionTag);
                Assert.True(store.CanRollback);

                // 4. Rollback to retained v1 via live Rust WeightHotSwapCoordinator
                WeightSwapReceipt rb = store.Rollback().Unwrap();
                Assert.False(rb.RollbackRetained);
                Assert.False(store.CanRollback);
                Assert.Equal("v1", store.ActiveVersion.VersionTag);
                using (Tensor b2Restored = store.ActiveSafetensors!.GetTensor("b2").Unwrap())
                {
                    float[] vals = b2Restored.ToF32Array().Unwrap();
                    Assert.Equal(1.25f, vals[0], 5);
                    Assert.Equal(-0.75f, vals[1], 5);
                }

                // 5. Push v2 again and CommitActive to free rollback snapshot
                store.LoadSafetensorsFromBytes(v2Bytes, "v2-stable", manifest).Unwrap();
                Assert.True(store.CanRollback);
                store.CommitActive().Unwrap();
                Assert.False(store.CanRollback);
                Assert.Equal(SynopStatus.ErrInvalidArg, store.Rollback().Error.Code);

                // Idempotent dispose
                store.Dispose();
                store.Dispose();
                Assert.False(store.IsValid);
            }
            finally
            {
                Application.streamingAssetsPath = prevStreamingRoot;
                if (Directory.Exists(tempDir))
                {
                    Directory.Delete(tempDir, recursive: true);
                }
            }
        }

        // ====================================================================
        // 7. SynopLinearPolicyModel (Numerical Accuracy + ObsNorm + LoRA + NativeArray)
        // ====================================================================

        [Fact]
        public void LinearPolicyModelNumericalInferenceObsNormLoraAndNativeArrayZeroGc()
        {
            // Standard PyTorch / Rust / UE5 [Out, In] Linear weight layout:
            // obs=[3.0, -0.5], obs_mean=[1.0, -1.0], obs_inv_std=[0.5, 2.0] => x=[1.0, 1.0]
            // w1 [2, 2] = [[2, 1], [-3, 1]], b1=[0.5, 0.5] => x @ w1^T + b1 = [3.5, -1.5] => ReLU h=[3.5, 0.0]
            // w2 [2, 2] = [[1, 0.5], [-1, 2]], b2=[0.25, -0.25] => h @ w2^T + b2 = base=[3.75, -3.75]
            // lora_a [1, 2] = [[2.0, 1.0]], lora_b [2, 1] = [[0.25], [0.5]], lora_scale=0.5
            //   => delta = ((h @ lora_a^T) @ lora_b^T) * 0.5 = ([7.0] @ [[0.25, 0.5]]) * 0.5 = [0.875, 1.75]
            //   => adapted=[4.625, -2.0]
            byte[] modelBytes = BuildSimplePolicySafetensors(
                obsDim: 2,
                hiddenDim: 2,
                actionDim: 2,
                w1Data: new float[] { 2f, 1f, -3f, 1f },
                b1Data: new float[] { 0.5f, 0.5f },
                w2Data: new float[] { 1f, 0.5f, -1f, 2f },
                b2Data: new float[] { 0.25f, -0.25f },
                obsMean: new float[] { 1f, -1f },
                obsInvStd: new float[] { 0.5f, 2f },
                loraA: new float[] { 2f, 1f },
                loraInputDim: 2,
                loraRank: 1,
                loraB: new float[] { 0.25f, 0.5f },
                loraScale: 0.5f);

            using SynopLinearPolicyModel model = SynopLinearPolicyModel.FromSafetensorsBytes(modelBytes).Unwrap();
            Assert.True(model.IsValid);
            Assert.Equal(2, model.ObsDim);
            Assert.Equal(2, model.HiddenDim);
            Assert.Equal(2, model.ActionDim);
            Assert.True(model.HasObsNormalization);
            Assert.True(model.HasLora);
            Assert.Equal(0.5f, model.LoraScale, 5);

            ReadOnlySpan<float> obs = stackalloc float[] { 3.0f, -0.5f };
            Span<float> logits = stackalloc float[2];
            model.InferLogitsInto(obs, logits).Unwrap();
            Assert.Equal(4.625f, logits[0], 4);
            Assert.Equal(-2.0f, logits[1], 4);

            // NativeArray<float> zero-GC overload produces identical numerical logits & probabilities
            using NativeArray<float> obsNative = new NativeArray<float>(new float[] { 3.0f, -0.5f }, Allocator.Temp);
            using NativeArray<float> logitsNative = new NativeArray<float>(2, Allocator.Temp);
            using NativeArray<float> probsNative = new NativeArray<float>(2, Allocator.Temp);

            model.InferLogitsInto(obsNative, logitsNative).Unwrap();
            Assert.Equal(4.625f, logitsNative[0], 4);
            Assert.Equal(-2.0f, logitsNative[1], 4);

            model.InferProbabilitiesInto(obsNative, probsNative).Unwrap();
            double e0 = Math.Exp(4.625);
            double e1 = Math.Exp(-2.0);
            float expectedP0 = (float)(e0 / (e0 + e1));
            float expectedP1 = (float)(e1 / (e0 + e1));
            Assert.InRange(Math.Abs(probsNative[0] - expectedP0), 0f, 1e-4f);
            Assert.InRange(Math.Abs(probsNative[1] - expectedP1), 0f, 1e-4f);
            Assert.InRange(Math.Abs((probsNative[0] + probsNative[1]) - 1.0f), 0f, 1e-4f);

            // InferArgmax returns top-1 class and exact confidence
            Span<float> probsScratch = stackalloc float[2];
            int bestClass = model.InferArgmax(obs, probsScratch, out float conf).Unwrap();
            Assert.Equal(0, bestClass);
            Assert.InRange(Math.Abs(conf - expectedP0), 0f, 1e-4f);

            // Disabling LoRA via SetLoraScale(0) restores exact base logits [3.75, -3.75]
            model.SetLoraScale(0.0f).Unwrap();
            model.InferLogitsInto(obs, logits).Unwrap();
            Assert.Equal(3.75f, logits[0], 4);
            Assert.Equal(-3.75f, logits[1], 4);

            // Non-finite input / LoRA scale rejected cleanly
            ReadOnlySpan<float> badObs = stackalloc float[] { float.NaN, 0.0f };
            Assert.Equal(SynopStatus.ErrNonFinite, model.InferLogitsInto(badObs, logits).Error.Code);
            Assert.Equal(SynopStatus.ErrNonFinite, model.SetLoraScale(float.PositiveInfinity).Error.Code);
        }

        // ====================================================================
        // 8. SynopNpcDialogueSession (Streaming + Budget + PrefixCache + Grammar + Multi-LoRA)
        // ====================================================================

        [Fact]
        public void NpcDialogueSessionStreamingPrefixCacheGrammarMaskAndMultiLora()
        {
            string[] vocab = new string[]
            {
                "<eos>",
                "Hail",
                " hero",
                "!",
                " [ATTACK]",
                " [DEFEND]",
                " [HEAL]",
                " end",
            };

            SamplingParams greedy = ServeRuntime.SamplingParamsGreedy(maxNewTokens: 16u).Unwrap();
            using SynopNpcDialogueSession session = SynopNpcDialogueSession.Create(
                vocabEntries: vocab,
                eosTokenIds: new uint[] { 0u },
                samplingParams: greedy,
                maxNewTokens: 16u,
                kvPageSizeTokens: 4u,
                kvPoolBlocks: 32u,
                maxActiveLoraAdapters: 8u,
                seed: 77UL).Unwrap();

            Assert.True(session.IsValid);
            Assert.Equal(8u, session.VocabSize);

            // Register two distinct NPC LoRA personas and verify live MultiLoraBatchDispatcher query
            Assert.Equal(11UL, session.RegisterPersona("blacksmith", 11UL).Unwrap());
            Assert.Equal(22UL, session.RegisterPersona("alchemist", 22UL).Unwrap());
            Assert.True(session.ResidentLoraAdapterCount().IsOk);

            // Warm 4-token system prompt page for blacksmith
            uint[] sharedPrefix = new uint[] { 1u, 2u, 3u, 7u };
            uint[] fullPrompt = new uint[] { 1u, 2u, 3u, 7u, 4u };

            session.SwitchPersona("blacksmith").Unwrap();
            ulong insertedPages = session.CacheSystemPromptPrefix(sharedPrefix).Unwrap();
            Assert.True(insertedPages >= 1UL);

            // Blacksmith gets a prefix-cache hit on fullPrompt
            session.BeginTurn(fullPrompt, out PrefixMatchInfo blacksmithHit).Unwrap();
            Assert.Equal(4u, blacksmithHit.MatchedTokens);
            Assert.True(blacksmithHit.RecomputeSavedTokens >= 4UL);
            Assert.True(session.PrefixCacheMetrics().Unwrap().HitTokensTotal >= 4UL);

            // Alchemist (different adapterSlotId=22) is 4-tuple isolated and does NOT hit blacksmith's cached KV pages
            session.SwitchPersona("alchemist").Unwrap();
            PrefixMatchInfo alchemistMiss = session.MatchCachedPrefix(fullPrompt).Unwrap();
            Assert.Equal(0u, alchemistMiss.MatchedTokens);

            // Switch back to blacksmith for frame-budgeted streaming + grammar bitmask test
            session.SwitchPersona("blacksmith").Unwrap();
            session.AddStopSequence(new uint[] { 7u, 3u }).Unwrap();
            session.BeginTurn(fullPrompt, out _).Unwrap();

            SynopInferenceBudget budget = new SynopInferenceBudget(maxTokensPerFrame: 2, maxMillisecondsPerFrame: 500.0);
            budget.BeginFrame();

            float[] logitsToken1 = new float[] { -5f, 8f, 0f, 0f, 0f, 0f, 0f, 0f }; // "Hail"
            float[] logitsToken2 = new float[] { -5f, 0f, 8f, 0f, 0f, 0f, 0f, 0f }; // " hero"
            float[] logitsToken3 = new float[] { -5f, 0f, 0f, 8f, 0f, 0f, 0f, 0f }; // "!"

            // Frame 1: emits 2 tokens, pauses on 3rd token due to frame token budget
            Assert.True(session.TryStepToken(logitsToken1, ref budget, out SynopNpcDialogueStepResult step1).Unwrap());
            Assert.Equal(1u, step1.TokenId);
            Assert.Equal("Hail", step1.TextDelta);
            Assert.Equal(11UL, step1.ActivePersonaAdapterId);
            Assert.False(step1.IsFinished);

            Assert.True(session.TryStepToken(logitsToken2, ref budget, out SynopNpcDialogueStepResult step2).Unwrap());
            Assert.Equal(2u, step2.TokenId);
            Assert.Equal(" hero", step2.TextDelta);
            Assert.Equal(2, budget.TokensUsedThisFrame);
            Assert.False(budget.HasBudget);

            Assert.False(session.TryStepToken(logitsToken3, ref budget, out _).Unwrap());
            Assert.Equal(2, session.GeneratedCount);

            // Frame 2: GrammarBitmaskFsm restricts sampling strictly to [DEFEND]=5 or [HEAL]=6
            budget.BeginFrame();
            session.SetGrammarAllowedTokens(new uint[] { 5u, 6u }).Unwrap();
            Assert.True(session.HasGrammarConstraint);

            // Disallowed token 4 ([ATTACK]) has huge logit 100.0, but grammar forces token 5 ([DEFEND])!
            float[] grammarLogits = new float[] { -5f, -5f, -5f, -5f, 100.0f, 2.0f, 1.0f, -5f };
            Assert.True(session.TryStepToken(grammarLogits, ref budget, out SynopNpcDialogueStepResult step3).Unwrap());
            Assert.Equal(5u, step3.TokenId);
            Assert.Equal(" [DEFEND]", step3.TextDelta);

            // Clear grammar and emit EOS token 0 -> finishes cleanly with StopReason.EosToken
            session.ClearGrammar();
            Assert.False(session.HasGrammarConstraint);
            float[] eosLogits = new float[] { 10.0f, -5f, -5f, -5f, -5f, -5f, -5f, -5f };
            Assert.True(session.TryStepToken(eosLogits, ref budget, out SynopNpcDialogueStepResult step4).Unwrap());
            Assert.Equal(0u, step4.TokenId);
            Assert.True(step4.IsFinished);
            Assert.Equal(StopReason.EosToken, step4.StopReason);
            Assert.True(session.IsFinished);

            // Second turn: verify multi-token stop sequence [7, 3] triggers StopSequenceMatched
            session.BeginTurn(sharedPrefix, out _).Unwrap();
            float[] tok7Logits = new float[] { -5f, 0f, 0f, 0f, 0f, 0f, 0f, 9f };
            SynopNpcDialogueStepResult seqA = session.StepToken(tok7Logits).Unwrap();
            Assert.False(seqA.IsFinished);
            SynopNpcDialogueStepResult seqB = session.StepToken(logitsToken3).Unwrap();
            Assert.True(seqB.IsFinished);
            Assert.Equal(StopReason.StopSequenceMatched, seqB.StopReason);
        }

        // ====================================================================
        // 9. SynopPipelineServeBridge (Multi-Paradigm PipelineRegistry + Finite Checks)
        // ====================================================================

        [Fact]
        public void PipelineServeBridgeRegistersAndExecutesPipelinesWithFiniteValidation()
        {
            using SynopPipelineServeBridge bridge = SynopPipelineServeBridge.Create().Unwrap();
            Assert.True(bridge.IsValid);
            Assert.Equal(0u, bridge.RouteCount().Unwrap());

            SamplingParams greedy = ServeRuntime.SamplingParamsGreedy(4u).Unwrap();
            bridge.RegisterAutoregressive("npc/dialogue", greedy, new uint[] { 0u }, maxNewTokens: 4u).Unwrap();
            bridge.RegisterEncoder("npc/embed", EncoderPoolingMode.MeanPool, l2Normalize: true).Unwrap();

            float[] lower = new float[16];
            float[] upper = new float[16];
            for (int i = 0; i < 16; i++)
            {
                lower[i] = -0.5f;
                upper[i] = 0.5f;
            }
            bridge.RegisterRealtimeControl("npc/control", lower, upper, defaultHz: 50.0f, historyWindow: 4u).Unwrap();
            bridge.RegisterWorldRollout("npc/world").Unwrap();

            Assert.Equal(4u, bridge.RouteCount().Unwrap());
            Assert.Equal(PipelineKind.Autoregressive, bridge.GetRouteKind("npc/dialogue").Unwrap());
            Assert.Equal(PipelineKind.Encoder, bridge.GetRouteKind("npc/embed").Unwrap());
            Assert.Equal(PipelineKind.RealtimeControl, bridge.GetRouteKind("npc/control").Unwrap());
            Assert.Equal(PipelineKind.WorldRollout, bridge.GetRouteKind("npc/world").Unwrap());
            Assert.Null(bridge.GetRouteKind("npc/missing").Unwrap());

            // [1, 2, 16] matches TinyLlamaJson hidden_size=16
            float[] inputData = new float[1 * 2 * 16];
            for (int i = 0; i < inputData.Length; i++)
            {
                inputData[i] = ((i % 7) - 3) * 0.1f;
            }
            ReadOnlySpan<long> dims = stackalloc long[] { 1L, 2L, 16L };

            // Autoregressive via Span
            PipelineExecutionResult arRes = bridge.InvokeSpan("npc/dialogue", inputData, dims, reqId: 1UL, maxSteps: 2u).Unwrap();
            Assert.Equal(PipelineKind.Autoregressive, arRes.Info.PipelineKind);
            Assert.True(arRes.Info.StepsExecuted >= 1u);
            Assert.True(arRes.GeneratedTokens.Length >= 1);

            // Encoder via NativeArray<float>
            using NativeArray<float> nativeInput = new NativeArray<float>(inputData, Allocator.Temp);
            PipelineExecutionResult encRes = bridge.InvokeNativeArray("npc/embed", nativeInput, dims, reqId: 2UL, maxSteps: 1u).Unwrap();
            Assert.Equal(PipelineKind.Encoder, encRes.Info.PipelineKind);

            // RealtimeControl via Span
            PipelineExecutionResult ctrlRes = bridge.InvokeSpan("npc/control", inputData, dims, reqId: 3UL, maxSteps: 2u).Unwrap();
            Assert.Equal(PipelineKind.RealtimeControl, ctrlRes.Info.PipelineKind);
            Assert.Equal(2u, ctrlRes.Info.StepsExecuted);
            Assert.True(ctrlRes.Info.SafetyClamped);

            // Finite boundary rejects NaN on both Span and NativeArray
            inputData[5] = float.NaN;
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                bridge.InvokeSpan("npc/embed", inputData, dims, reqId: 4UL).Error.Code);

            using NativeArray<float> nanNative = new NativeArray<float>(inputData, Allocator.Temp);
            Assert.Equal(
                SynopStatus.ErrNonFinite,
                bridge.InvokeNativeArray("npc/embed", nanNative, dims, reqId: 5UL).Error.Code);
        }

        // ====================================================================
        // 10. SynopModelServingBehaviour (Unity Lifecycle + HotSwap + Rollback + Zero-GC)
        // ====================================================================

        private sealed class TestableModelServingBehaviour : SynopModelServingBehaviour
        {
            public void TriggerEnable() => OnEnable();
            public void TriggerDisable() => OnDisable();
            public void TriggerDestroy() => OnDestroy();
        }

        [Fact]
        public void ModelServingBehaviourLifecycleLoadHotSwapRollbackAndZeroGcInference()
        {
            byte[] v1Bytes = BuildConstantActionPolicyBytes(obsDim: 4, hiddenDim: 3, actionDim: 2, new float[] { 1.0f, -1.0f });
            byte[] v2Bytes = BuildConstantActionPolicyBytes(obsDim: 4, hiddenDim: 3, actionDim: 2, new float[] { -2.0f, 5.0f });
            byte[] nanV3Bytes = BuildConstantActionPolicyBytes(obsDim: 4, hiddenDim: 3, actionDim: 2, new float[] { 0f, 0f }, injectNan: true);
            byte[] wrongDimV4Bytes = BuildConstantActionPolicyBytes(obsDim: 6, hiddenDim: 3, actionDim: 2, new float[] { 0f, 0f });

            TextAsset v1Asset = new TextAsset(v1Bytes, "npc_policy_v1.safetensors.bytes");

            using TestableModelServingBehaviour behaviour = new TestableModelServingBehaviour();
            behaviour.Configure(obsDim: 4, actionDim: 2, modelBytesAsset: v1Asset, autoLoadOnEnable: true);
            Assert.False(behaviour.IsModelLoaded);

            // OnEnable auto-loads v1 TextAsset
            behaviour.TriggerEnable();
            Assert.True(behaviour.IsModelLoaded);
            Assert.False(behaviour.CanRollback);
            Assert.Equal("v1", behaviour.ActiveVersionTag);
            Assert.Equal(4, behaviour.ObsDim);
            Assert.Equal(2, behaviour.ActionDim);

            ReadOnlySpan<float> obs = stackalloc float[] { 0.1f, 0.2f, 0.3f, 0.4f };
            Span<float> act = stackalloc float[2];
            behaviour.InferActionInto(obs, act).Unwrap();
            Assert.Equal(1.0f, act[0], 4);
            Assert.Equal(-1.0f, act[1], 4);

            // NativeArray<float> overload
            using NativeArray<float> obsNat = new NativeArray<float>(new float[] { 0.1f, 0.2f, 0.3f, 0.4f }, Allocator.Temp);
            using NativeArray<float> actNat = new NativeArray<float>(2, Allocator.Temp);
            behaviour.InferActionInto(obsNat, actNat).Unwrap();
            Assert.Equal(1.0f, actNat[0], 4);
            Assert.Equal(-1.0f, actNat[1], 4);

            // Live hot-swap to v2
            WeightSwapReceipt swapReceipt = behaviour.HotSwapFromBytes(v2Bytes, "v2").Unwrap();
            Assert.True(swapReceipt.RollbackRetained);
            Assert.True(behaviour.CanRollback);
            Assert.Equal("v2", behaviour.ActiveVersionTag);
            behaviour.InferActionInto(obs, act).Unwrap();
            Assert.Equal(-2.0f, act[0], 4);
            Assert.Equal(5.0f, act[1], 4);

            // Invalid patches (NaN / wrong obsDim) rejected without disturbing live v2
            Assert.Equal(SynopStatus.ErrNonFinite, behaviour.HotSwapFromBytes(nanV3Bytes, "v3-nan").Error.Code);
            Assert.Equal(SynopStatus.ErrInvalidArg, behaviour.HotSwapFromBytes(wrongDimV4Bytes, "v4-dim").Error.Code);
            Assert.Equal("v2", behaviour.ActiveVersionTag);
            behaviour.InferActionInto(obs, act).Unwrap();
            Assert.Equal(-2.0f, act[0], 4);
            Assert.Equal(5.0f, act[1], 4);

            // Rollback restores exact v1 predictions
            behaviour.RollbackModel().Unwrap();
            Assert.False(behaviour.CanRollback);
            Assert.Equal("v1", behaviour.ActiveVersionTag);
            behaviour.InferActionInto(obs, act).Unwrap();
            Assert.Equal(1.0f, act[0], 4);
            Assert.Equal(-1.0f, act[1], 4);

            // Re-apply v2 and commit
            behaviour.HotSwapFromBytes(v2Bytes, "v2-stable").Unwrap();
            behaviour.CommitActiveModel().Unwrap();
            Assert.False(behaviour.CanRollback);

            // OnDisable / OnDestroy / Dispose are deterministic and idempotent
            behaviour.TriggerDisable();
            Assert.False(behaviour.IsModelLoaded);
            Assert.Equal(SynopStatus.ErrInvalidArg, behaviour.InferActionInto(obs, act).Error.Code);
            behaviour.TriggerDestroy();
            behaviour.Dispose();
        }

        // ====================================================================
        // 11. GGUF Quantized Distribution + FP8 / Q8_0 / Q4_K Low-VRAM Inference
        // ====================================================================

        [Fact]
        public void GgufQuantizedDistributionManifestValidationAndLowVramInference()
        {
            const int outFeat = 2;
            const int inFeat = 256;
            float[] wData = new float[outFeat * inFeat];
            float[] xData = new float[inFeat];
            for (int i = 0; i < wData.Length; i++)
            {
                wData[i] = ((i % 29) - 14) * 0.04f;
            }
            for (int i = 0; i < xData.Length; i++)
            {
                xData[i] = ((i % 17) - 8) * 0.05f;
            }
            float[] bData = new float[] { 0.3f, -0.45f };

            byte[] ggufV1Bytes;
            byte[] ggufV2Bytes;
            byte[] ggufNanBytes;

            using (Tensor w1 = Tensor.FromF32Finite(wData, new long[] { outFeat, inFeat }).Unwrap())
            using (Tensor b1 = Tensor.FromF32Finite(bData, new long[] { outFeat }).Unwrap())
            using (GgufWriter gw = GgufWriter.Create().Unwrap())
            {
                gw.AddMetaStr("general.architecture", "synop_compact_head").Unwrap();
                gw.AddMetaU32("synop.quant_version", 1u).Unwrap();
                gw.AddDenseTensor("head.weight", w1).Unwrap();
                gw.AddDenseTensor("head.bias", b1).Unwrap();
                ggufV1Bytes = gw.FinishBytes().Unwrap();
            }

            float[] b2Data = new float[] { -0.6f, 0.9f };
            using (Tensor w2 = Tensor.FromF32Finite(wData, new long[] { outFeat, inFeat }).Unwrap())
            using (Tensor b2 = Tensor.FromF32Finite(b2Data, new long[] { outFeat }).Unwrap())
            using (GgufWriter gw = GgufWriter.Create().Unwrap())
            {
                gw.AddMetaStr("general.architecture", "synop_compact_head").Unwrap();
                gw.AddDenseTensor("head.weight", w2).Unwrap();
                gw.AddDenseTensor("head.bias", b2).Unwrap();
                ggufV2Bytes = gw.FinishBytes().Unwrap();
            }

            float[] wNanData = (float[])wData.Clone();
            wNanData[10] = float.NaN;
            using (Tensor wNan = Tensor.FromF32(wNanData, new long[] { outFeat, inFeat }).Unwrap())
            using (GgufWriter gw = GgufWriter.Create().Unwrap())
            {
                gw.AddDenseTensor("head.weight", wNan).Unwrap();
                ggufNanBytes = gw.FinishBytes().Unwrap();
            }

            SynopArtifactManifest manifest = new SynopArtifactManifest(
                modelId: "gguf_head",
                versionTag: "v1",
                new SynopTensorSpec("head.weight", new long[] { outFeat, inFeat }, required: true, checkFinite: true),
                new SynopTensorSpec("head.bias", new long[] { outFeat }, required: true, checkFinite: true));

            // NaN inside GGUF is rejected by ValidateGguf
            using (GgufFile nanFile = GgufFile.Parse(ggufNanBytes).Unwrap())
            {
                Assert.Equal(SynopStatus.ErrNonFinite, manifest.ValidateGguf(nanFile).Error.Code);
            }

            string tempPath = Path.Combine(Path.GetTempPath(), "synop_unity_gguf_" + Guid.NewGuid().ToString("N") + ".gguf");
            try
            {
                File.WriteAllBytes(tempPath, ggufV1Bytes);

                using SynopTrainedArtifactStore store = SynopTrainedArtifactStore.Create().Unwrap();
                store.LoadGgufFromFile(tempPath, "v1", manifest).Unwrap();
                Assert.Equal(SynopArtifactFormat.Gguf, store.ActiveVersion.Format);
                Assert.Equal(3u, store.ActiveGguf!.Version().Unwrap());
                Assert.Equal((nuint)2, store.ActiveGguf.TensorCount().Unwrap());

                // Hot-swap to v2 and roll back to v1
                store.LoadGgufFromBytes(ggufV2Bytes, "v2", manifest).Unwrap();
                Assert.True(store.CanRollback);
                Assert.Equal("v2", store.ActiveVersion.VersionTag);
                store.Rollback().Unwrap();
                Assert.Equal("v1", store.ActiveVersion.VersionTag);

                // Extract weight & bias from active GGUF and verify FP8 E4M3, Q8_0, and Q4_K inference against dense reference
                float[] loadedW = DecodeLittleEndianF32(store.ActiveGguf!.TensorBytes("head.weight").Unwrap());
                float[] loadedB = DecodeLittleEndianF32(store.ActiveGguf.TensorBytes("head.bias").Unwrap());

                using Tensor wDense = Tensor.FromF32Finite(loadedW, new long[] { outFeat, inFeat }).Unwrap();
                using Tensor bDense = Tensor.FromF32Finite(loadedB, new long[] { outFeat }).Unwrap();
                using Tensor x = Tensor.FromF32Finite(xData, new long[] { 1L, inFeat }).Unwrap();
                using Tensor refMm = x.MatMul(wDense, transposeB: true).Unwrap();
                float[] refRaw = refMm.ToF32Array().Unwrap();
                float ref0 = refRaw[0] + loadedB[0];
                float ref1 = refRaw[1] + loadedB[1];

                // FP8 E4M3 scaled linear
                using (Fp8QuantizedWeight fp8 = SynopCompute.QuantizeFp8E4M3(wDense, perChannel: true).Unwrap())
                using (Tensor yFp8 = SynopCompute.Fp8ScaledLinear(x, fp8.WeightFp8, fp8.Scale, isE5m2: false, bias: bDense).Unwrap())
                {
                    yFp8.AssertFinite().Unwrap();
                    float[] outFp8 = yFp8.ToF32Array().Unwrap();
                    Assert.Equal(2, outFp8.Length);
                    Assert.InRange(Math.Abs(outFp8[0] - ref0), 0f, 0.25f);
                    Assert.InRange(Math.Abs(outFp8[1] - ref1), 0f, 0.25f);
                }

                // GGUF Q8_0 packed linear
                using (Tensor q8Blocks = SynopCompute.GgufPackQ8_0(wDense).Unwrap())
                using (Tensor yQ8 = SynopCompute.GgufLinear(x, q8Blocks, outFeat, inFeat, GgufScheme.Q8_0, bias: bDense).Unwrap())
                {
                    yQ8.AssertFinite().Unwrap();
                    float[] outQ8 = yQ8.ToF32Array().Unwrap();
                    Assert.Equal(2, outQ8.Length);
                    Assert.InRange(Math.Abs(outQ8[0] - ref0), 0f, 0.1f);
                    Assert.InRange(Math.Abs(outQ8[1] - ref1), 0f, 0.1f);
                }

                // GGUF Q4_K packed linear
                using (Tensor q4Blocks = SynopCompute.GgufPackQ4K(wDense).Unwrap())
                using (Tensor yQ4 = SynopCompute.GgufLinear(x, q4Blocks, outFeat, inFeat, GgufScheme.Q4_K, bias: bDense).Unwrap())
                {
                    yQ4.AssertFinite().Unwrap();
                    float[] outQ4 = yQ4.ToF32Array().Unwrap();
                    Assert.Equal(2, outQ4.Length);
                    Assert.InRange(Math.Abs(outQ4[0] - ref0), 0f, 0.35f);
                    Assert.InRange(Math.Abs(outQ4[1] - ref1), 0f, 0.35f);
                }
            }
            finally
            {
                if (File.Exists(tempPath))
                {
                    File.Delete(tempPath);
                }
            }
        }

        // ====================================================================
        // 12. End-to-End Texture2D -> MediaInterop -> SynopLinearPolicyModel Classifier
        // ====================================================================

        [Fact]
        public void TextureClassifierEndToEndPipelineZeroGc()
        {
            // 2x2 RGB texture -> 12 NCHW floats: [R0..R3, G0..G3, B0..B3]
            // Standard [Out, In] layout: w1 [2, 12], row 0 sums R plane, row 1 sums B plane -> class 0 = red, class 1 = blue.
            float[] w1 = new float[2 * 12];
            for (int r = 0; r < 4; r++) w1[0 * 12 + r] = 1.0f;      // R -> hidden[0]
            for (int b = 8; b < 12; b++) w1[1 * 12 + b] = 1.0f;     // B -> hidden[1]
            float[] b1 = new float[] { 0f, 0f };
            float[] w2 = new float[] { 2f, -2f, -2f, 2f };          // [2, 2]: row 0 -> class 0 (red), row 1 -> class 1 (blue)
            float[] b2 = new float[] { 0f, 0f };

            byte[] classifierBytes = BuildSimplePolicySafetensors(12, 2, 2, w1, b1, w2, b2);
            using SynopLinearPolicyModel classifier = SynopLinearPolicyModel.FromSafetensorsBytes(classifierBytes).Unwrap();

            float[] pixelScratch = new float[12];
            float[] probs = new float[2];

            using (Texture2D redTex = new Texture2D(2, 2))
            {
                redTex.SetPixels32(new Color32[]
                {
                    new Color32(255, 0, 0, 255),
                    new Color32(255, 0, 0, 255),
                    new Color32(255, 0, 0, 255),
                    new Color32(255, 0, 0, 255),
                });
                using Tensor nchw = MediaInterop.Texture2DToNchwF32(redTex, pixelScratch, flipVertical: true).Unwrap();
                classifier.InferProbabilitiesFromTensorInto(nchw, probs).Unwrap();
                Assert.True(probs[0] > 0.99f);
                Assert.True(probs[1] < 0.01f);
            }

            using (Texture2D blueTex = new Texture2D(2, 2))
            {
                blueTex.SetPixels32(new Color32[]
                {
                    new Color32(0, 0, 255, 255),
                    new Color32(0, 0, 255, 255),
                    new Color32(0, 0, 255, 255),
                    new Color32(0, 0, 255, 255),
                });
                using Tensor nchw = MediaInterop.Texture2DToNchwF32(blueTex, pixelScratch, flipVertical: true).Unwrap();
                classifier.InferProbabilitiesFromTensorInto(nchw, probs).Unwrap();
                Assert.True(probs[1] > 0.99f);
                Assert.True(probs[0] < 0.01f);
            }
        }

        // ====================================================================
        // 13. Cross-Engine Python Export (.safetensors + LoRA + .gguf + Vision) Parity
        // ====================================================================

        private static float[] ReadJsonFloatArray(JsonElement obj, string propName)
        {
            JsonElement arr = obj.GetProperty(propName);
            int len = arr.GetArrayLength();
            float[] values = new float[len];
            int idx = 0;
            foreach (JsonElement item in arr.EnumerateArray())
            {
                values[idx++] = item.GetSingle();
            }
            return values;
        }

        private static int ArgMaxIndex(ReadOnlySpan<float> values)
        {
            int bestIdx = 0;
            float bestVal = values[0];
            for (int i = 1; i < values.Length; i++)
            {
                if (values[i] > bestVal)
                {
                    bestVal = values[i];
                    bestIdx = i;
                }
            }
            return bestIdx;
        }

        [Fact]
        public void CrossEnginePythonExportedSafetensorsAndGgufParityIfPresent()
        {
            string? modelDir = Environment.GetEnvironmentVariable("SYNOP_CROSS_ENGINE_MODEL_DIR");
            if (string.IsNullOrWhiteSpace(modelDir) || !Directory.Exists(modelDir))
            {
                // Self-contained fallback when env var is unset: validate exact 8->16->4 + LoRA + 48->16->3 schema.
                byte[] fallbackV1 = BuildConstantActionPolicyBytes(8, 16, 4, new float[] { 2.0f, -1.0f, -1.0f, -1.0f });
                byte[] fallbackV2 = BuildConstantActionPolicyBytes(8, 16, 4, new float[] { -1.0f, -1.0f, 3.0f, -1.0f });
                SynopArtifactManifest fbManifest = SynopArtifactManifest.ForLinearPolicy("npc_policy_fallback", 8, 16, 4);

                using SynopTrainedArtifactStore fbStore = SynopTrainedArtifactStore.Create().Unwrap();
                fbStore.LoadSafetensorsFromBytes(fallbackV1, "v1", fbManifest).Unwrap();
                using (SynopLinearPolicyModel m1 = SynopLinearPolicyModel.FromBundle(fbStore.ActiveSafetensors!).Unwrap())
                {
                    float[] fbObs = new float[] { 0.8f, 0.1f, -0.2f, 0.0f, 0.5f, -0.1f, 0.2f, 0.9f };
                    Span<float> fbProbs1 = stackalloc float[4];
                    Assert.Equal(0, m1.InferArgmax(fbObs, fbProbs1, out _).Unwrap());
                }
                fbStore.LoadSafetensorsFromBytes(fallbackV2, "v2", fbManifest).Unwrap();
                using (SynopLinearPolicyModel m2 = SynopLinearPolicyModel.FromBundle(fbStore.ActiveSafetensors!).Unwrap())
                {
                    float[] fbObs = new float[] { 0.8f, 0.1f, -0.2f, 0.0f, 0.5f, -0.1f, 0.2f, 0.9f };
                    Span<float> fbProbs2 = stackalloc float[4];
                    Assert.Equal(2, m2.InferArgmax(fbObs, fbProbs2, out _).Unwrap());
                }
                fbStore.Rollback().Unwrap();
                Assert.Equal("v1", fbStore.ActiveVersion.VersionTag);
                _output.WriteLine("[SKIP-FALLBACK] SYNOP_CROSS_ENGINE_MODEL_DIR unset; verified 8->16->4 self-contained fallback.");
                return;
            }

            string v1Path = Path.Combine(modelDir, "npc_policy_v1.safetensors");
            string v2Path = Path.Combine(modelDir, "npc_policy_v2_patch.safetensors");
            string ggufPath = Path.Combine(modelDir, "npc_policy_v1.gguf");
            string visionPath = Path.Combine(modelDir, "vision_classifier_v1.safetensors");
            string refPath = Path.Combine(modelDir, "reference_eval.json");

            Assert.True(File.Exists(v1Path), "Missing " + v1Path);
            Assert.True(File.Exists(v2Path), "Missing " + v2Path);
            Assert.True(File.Exists(ggufPath), "Missing " + ggufPath);
            Assert.True(File.Exists(visionPath), "Missing " + visionPath);
            Assert.True(File.Exists(refPath), "Missing " + refPath);

            using JsonDocument refDoc = JsonDocument.Parse(File.ReadAllText(refPath));
            JsonElement root = refDoc.RootElement;
            int obsDim = root.GetProperty("obs_dim").GetInt32();
            int hiddenDim = root.GetProperty("hidden_dim").GetInt32();
            int actionDim = root.GetProperty("action_dim").GetInt32();
            int loraRank = root.GetProperty("lora_rank").GetInt32();
            float expectedLoraScale = root.GetProperty("lora_scale").GetSingle();
            Assert.Equal(8, obsDim);
            Assert.Equal(16, hiddenDim);
            Assert.Equal(4, actionDim);
            Assert.Equal(4, loraRank);

            JsonElement casesElem = root.GetProperty("cases");
            Assert.True(casesElem.GetArrayLength() >= 2);

            SynopArtifactManifest v1Manifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "npc_policy_v1",
                obsDim: obsDim,
                hiddenDim: hiddenDim,
                actionDim: actionDim,
                versionTag: "v1",
                requireObsNorm: true,
                requireLora: false);

            SynopArtifactManifest v2Manifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "npc_policy_v2_patch",
                obsDim: obsDim,
                hiddenDim: hiddenDim,
                actionDim: actionDim,
                versionTag: "v2-lora",
                requireObsNorm: true,
                requireLora: true,
                loraRank: loraRank);

            float maxAbsErrV1 = 0f;
            float maxAbsErrV2 = 0f;
            float maxAbsErrRollback = 0f;
            float maxAbsErrGguf = 0f;
            float maxAbsErrVision = 0f;

            // 1-3. Load v1 -> Hot-Swap v2 (with LoRA) -> Rollback v1 and verify exact Python parity
            using SynopTrainedArtifactStore store = SynopTrainedArtifactStore.Create().Unwrap();
            store.LoadSafetensorsFromFile(v1Path, "v1", v1Manifest).Unwrap();
            Assert.Equal("v1", store.ActiveVersion.VersionTag);
            Assert.False(store.CanRollback);

            // Capture obs_mean & obs_inv_std from v1 bundle for GGUF parity verification below
            float[] obsMeanV1;
            float[] obsInvStdV1;
            using (Tensor meanT = store.ActiveSafetensors!.GetTensor("obs_mean").Unwrap())
            using (Tensor invT = store.ActiveSafetensors.GetTensor("obs_inv_std").Unwrap())
            {
                obsMeanV1 = meanT.ToF32Array().Unwrap();
                obsInvStdV1 = invT.ToF32Array().Unwrap();
            }

            Span<float> logits = stackalloc float[actionDim];
            Span<float> probs = stackalloc float[actionDim];

            using (SynopLinearPolicyModel v1Model = SynopLinearPolicyModel.FromBundle(store.ActiveSafetensors!).Unwrap())
            {
                Assert.True(v1Model.HasObsNormalization);
                Assert.False(v1Model.HasLora);

                foreach (JsonElement evalCase in casesElem.EnumerateArray())
                {
                    float[] obs = ReadJsonFloatArray(evalCase, "obs");
                    float[] pyV1Logits = ReadJsonFloatArray(evalCase, "v1_logits");
                    int pyV1Action = evalCase.GetProperty("v1_action").GetInt32();

                    v1Model.InferLogitsInto(obs, logits).Unwrap();
                    for (int a = 0; a < actionDim; a++)
                    {
                        float err = Math.Abs(logits[a] - pyV1Logits[a]);
                        if (err > maxAbsErrV1) maxAbsErrV1 = err;
                        Assert.True(err < 1e-4f, $"v1 logit[{a}] mismatch: unity={logits[a]} vs python={pyV1Logits[a]}");
                    }
                    int pred = v1Model.InferArgmax(obs, probs, out float conf).Unwrap();
                    Assert.Equal(pyV1Action, pred);
                    Assert.Equal(pyV1Action, ArgMaxIndex(logits));
                    Assert.True(conf > 0f && conf <= 1.0001f);
                }
            }

            // Hot-swap to v2 patch (with trained output-layer LoRA)
            WeightSwapReceipt swapReceipt = store.LoadSafetensorsFromFile(v2Path, "v2-lora", v2Manifest).Unwrap();
            Assert.True(swapReceipt.RollbackRetained);
            Assert.True(store.CanRollback);
            Assert.Equal("v2-lora", store.ActiveVersion.VersionTag);

            using (SynopLinearPolicyModel v2Model = SynopLinearPolicyModel.FromBundle(store.ActiveSafetensors!).Unwrap())
            {
                Assert.True(v2Model.HasObsNormalization);
                Assert.True(v2Model.HasLora);
                Assert.InRange(Math.Abs(v2Model.LoraScale - expectedLoraScale), 0f, 1e-5f);

                foreach (JsonElement evalCase in casesElem.EnumerateArray())
                {
                    float[] obs = ReadJsonFloatArray(evalCase, "obs");
                    float[] pyV2Logits = ReadJsonFloatArray(evalCase, "v2_logits");
                    int pyV2Action = evalCase.GetProperty("v2_action").GetInt32();

                    v2Model.InferLogitsInto(obs, logits).Unwrap();
                    for (int a = 0; a < actionDim; a++)
                    {
                        float err = Math.Abs(logits[a] - pyV2Logits[a]);
                        if (err > maxAbsErrV2) maxAbsErrV2 = err;
                        Assert.True(err < 1e-4f, $"v2 logit[{a}] mismatch: unity={logits[a]} vs python={pyV2Logits[a]}");
                    }
                    int pred = v2Model.InferArgmax(obs, probs, out _).Unwrap();
                    Assert.Equal(pyV2Action, pred);
                    Assert.Equal(pyV2Action, ArgMaxIndex(logits));
                }
            }

            // Rollback restores exact v1 predictions
            WeightSwapReceipt rbReceipt = store.Rollback().Unwrap();
            Assert.False(rbReceipt.RollbackRetained);
            Assert.False(store.CanRollback);
            Assert.Equal("v1", store.ActiveVersion.VersionTag);

            using (SynopLinearPolicyModel rbModel = SynopLinearPolicyModel.FromBundle(store.ActiveSafetensors!).Unwrap())
            {
                Assert.False(rbModel.HasLora);
                foreach (JsonElement evalCase in casesElem.EnumerateArray())
                {
                    float[] obs = ReadJsonFloatArray(evalCase, "obs");
                    float[] pyV1Logits = ReadJsonFloatArray(evalCase, "v1_logits");
                    int pyV1Action = evalCase.GetProperty("v1_action").GetInt32();

                    rbModel.InferLogitsInto(obs, logits).Unwrap();
                    for (int a = 0; a < actionDim; a++)
                    {
                        float err = Math.Abs(logits[a] - pyV1Logits[a]);
                        if (err > maxAbsErrRollback) maxAbsErrRollback = err;
                        Assert.True(err < 1e-4f, $"rollback logit[{a}] mismatch: unity={logits[a]} vs python={pyV1Logits[a]}");
                    }
                    Assert.Equal(pyV1Action, ArgMaxIndex(logits));
                }
            }

            // 4. Load Python-exported npc_policy_v1.gguf and verify dense F32 inference parity
            SynopArtifactManifest ggufManifest = new SynopArtifactManifest(
                modelId: "npc_policy_v1_gguf",
                versionTag: "v1-gguf",
                new SynopTensorSpec("w1", new long[] { hiddenDim, obsDim }, required: true, checkFinite: true),
                new SynopTensorSpec("b1", new long[] { hiddenDim }, required: true, checkFinite: true),
                new SynopTensorSpec("w2", new long[] { actionDim, hiddenDim }, required: true, checkFinite: true),
                new SynopTensorSpec("b2", new long[] { actionDim }, required: true, checkFinite: true));

            using (SynopTrainedArtifactStore ggufStore = SynopTrainedArtifactStore.Create().Unwrap())
            {
                ggufStore.LoadGgufFromFile(ggufPath, "v1-gguf", ggufManifest).Unwrap();
                Assert.Equal(SynopArtifactFormat.Gguf, ggufStore.ActiveVersion.Format);
                Assert.Equal(3u, ggufStore.ActiveGguf!.Version().Unwrap());
                Assert.Equal((nuint)4, ggufStore.ActiveGguf.TensorCount().Unwrap());

                float[] gW1 = DecodeLittleEndianF32(ggufStore.ActiveGguf.TensorBytes("w1").Unwrap());
                float[] gB1 = DecodeLittleEndianF32(ggufStore.ActiveGguf.TensorBytes("b1").Unwrap());
                float[] gW2 = DecodeLittleEndianF32(ggufStore.ActiveGguf.TensorBytes("w2").Unwrap());
                float[] gB2 = DecodeLittleEndianF32(ggufStore.ActiveGguf.TensorBytes("b2").Unwrap());

                JsonElement case0 = casesElem[0];
                float[] rawObs0 = ReadJsonFloatArray(case0, "obs");
                float[] pyV1Logits0 = ReadJsonFloatArray(case0, "v1_logits");
                int pyV1Action0 = case0.GetProperty("v1_action").GetInt32();
                float[] normObs0 = new float[obsDim];
                for (int i = 0; i < obsDim; i++)
                {
                    normObs0[i] = (rawObs0[i] - obsMeanV1[i]) * obsInvStdV1[i];
                }

                using Tensor tX = Tensor.FromF32Finite(normObs0, new long[] { 1L, obsDim }).Unwrap();
                using Tensor tW1 = Tensor.FromF32Finite(gW1, new long[] { hiddenDim, obsDim }).Unwrap();
                using Tensor tB1 = Tensor.FromF32Finite(gB1, new long[] { 1L, hiddenDim }).Unwrap();
                using Tensor tW2 = Tensor.FromF32Finite(gW2, new long[] { actionDim, hiddenDim }).Unwrap();
                using Tensor tB2 = Tensor.FromF32Finite(gB2, new long[] { 1L, actionDim }).Unwrap();
                using Tensor z1 = tX.MatMul(tW1, transposeB: true).Unwrap();
                using Tensor z1b = z1.Add(tB1).Unwrap();
                using Tensor h1 = SynopCompute.Activation(z1b, ActivationOp.Relu).Unwrap();
                using Tensor z2 = h1.MatMul(tW2, transposeB: true).Unwrap();
                using Tensor gLogitsT = z2.Add(tB2).Unwrap();
                float[] gLogits = gLogitsT.ToF32Array().Unwrap();

                for (int a = 0; a < actionDim; a++)
                {
                    float err = Math.Abs(gLogits[a] - pyV1Logits0[a]);
                    if (err > maxAbsErrGguf) maxAbsErrGguf = err;
                    Assert.True(err < 1e-4f, $"gguf logit[{a}] mismatch: unity={gLogits[a]} vs python={pyV1Logits0[a]}");
                }
                Assert.Equal(pyV1Action0, ArgMaxIndex(gLogits));
            }

            // 5. Load Python-exported vision_classifier_v1.safetensors and run Texture2D -> NCHW -> Classifier parity
            SynopArtifactManifest visionManifest = SynopArtifactManifest.ForLinearPolicy(
                modelId: "vision_classifier_v1",
                obsDim: 48,
                hiddenDim: 16,
                actionDim: 3,
                versionTag: "v1");
            using (SynopTrainedArtifactStore visStore = SynopTrainedArtifactStore.Create().Unwrap())
            {
                visStore.LoadSafetensorsFromFile(visionPath, "v1", visionManifest).Unwrap();
                using SynopLinearPolicyModel visModel = SynopLinearPolicyModel.FromBundle(visStore.ActiveSafetensors!).Unwrap();
                Assert.Equal(48, visModel.ObsDim);
                Assert.Equal(16, visModel.HiddenDim);
                Assert.Equal(3, visModel.ActionDim);

                Color32[] classColors = new Color32[]
                {
                    new Color32(255, 0, 0, 255),
                    new Color32(0, 255, 0, 255),
                    new Color32(0, 0, 255, 255),
                };
                float[] pixelScratch = new float[48];
                float[] visProbs = new float[3];
                float[] visLogits = new float[3];
                bool hasVisionCases = root.TryGetProperty("vision_cases", out JsonElement visCasesElem);

                for (int cls = 0; cls < 3; cls++)
                {
                    using Texture2D tex = new Texture2D(4, 4);
                    Color32[] pixels = new Color32[16];
                    for (int p = 0; p < 16; p++) pixels[p] = classColors[cls];
                    tex.SetPixels32(pixels);

                    using Tensor nchw = MediaInterop.Texture2DToNchwF32(tex, pixelScratch, flipVertical: true).Unwrap();
                    visModel.InferProbabilitiesFromTensorInto(nchw, visProbs).Unwrap();
                    Assert.Equal(cls, ArgMaxIndex(visProbs));
                    Assert.True(visProbs[cls] > 0.99f);

                    if (hasVisionCases && cls < visCasesElem.GetArrayLength())
                    {
                        float[] pyVisLogits = ReadJsonFloatArray(visCasesElem[cls], "logits");
                        visModel.InferLogitsInto(pixelScratch, visLogits).Unwrap();
                        for (int k = 0; k < 3; k++)
                        {
                            float err = Math.Abs(visLogits[k] - pyVisLogits[k]);
                            if (err > maxAbsErrVision) maxAbsErrVision = err;
                            Assert.True(err < 1e-4f, $"vision logit[{cls},{k}] mismatch: unity={visLogits[k]} vs python={pyVisLogits[k]}");
                        }
                    }
                }
            }

            _output.WriteLine(
                $"[PASS] Unity Cross-Engine Python Export Parity: " +
                $"max_abs_err(v1={maxAbsErrV1:E2}, v2_lora={maxAbsErrV2:E2}, rollback={maxAbsErrRollback:E2}, " +
                $"gguf={maxAbsErrGguf:E2}, vision={maxAbsErrVision:E2})");
        }
    }
}
