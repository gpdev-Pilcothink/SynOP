extern "C" {

// Single-Launch Persistent CTA Fused MegaMoE Forward (F32):
// Route/Dispatch -> Gate/Up Grouped GEMM -> SwiGLU (silu(gate) * up) -> Down Grouped GEMM -> Weighted Combine.
// Uses a grid-stride persistent CTA loop over all (token, k) assignments and an on-chip
// shared-memory SwiGLU tile buffer (TILE_I = 64) so ZERO [M, H] / [M, 2*I] / [M, I]
// intermediate tensors are ever materialized in HBM.
__global__ void synop_megamoe_persistent_fwd_f32(
    const float* __restrict__ x,             // [T, H]
    const int* __restrict__ topk_ids,        // [T, K]
    const float* __restrict__ topk_weights,  // [T, K]
    const float* __restrict__ w_gate_up,     // [E, 2*I, H]
    const float* __restrict__ w_down,        // [E, H, I]
    float* __restrict__ out,                 // [T, H] (zero-initialized)
    unsigned long long num_tokens,
    unsigned long long top_k,
    unsigned long long num_experts,
    unsigned long long hidden_dim,
    unsigned long long inter_dim
) {
    constexpr unsigned long long TILE_I = 64ULL;
    __shared__ float sh_h[TILE_I];

    const unsigned long long total_tasks = num_tokens * top_k;
    const unsigned long long expert_gu_stride = 2ULL * inter_dim * hidden_dim;
    const unsigned long long expert_dn_stride = hidden_dim * inter_dim;

    for (unsigned long long task = (unsigned long long)blockIdx.x;
         task < total_tasks;
         task += (unsigned long long)gridDim.x) {
        const unsigned long long tok = task / top_k;
        const int eid = topk_ids[task];
        if (eid < 0 || (unsigned long long)eid >= num_experts) {
            continue;
        }
        const float weight = topk_weights[task];
        const float* x_row = x + tok * hidden_dim;
        const float* w_gate = w_gate_up + (unsigned long long)eid * expert_gu_stride;
        const float* w_up = w_gate + inter_dim * hidden_dim;
        const float* w_dn = w_down + (unsigned long long)eid * expert_dn_stride;
        float* out_row = out + tok * hidden_dim;

        for (unsigned long long i0 = 0ULL; i0 < inter_dim; i0 += TILE_I) {
            const unsigned long long tile_len =
                (i0 + TILE_I <= inter_dim) ? TILE_I : (inter_dim - i0);

            // Stage 1: Fused Gate/Up dot products + SwiGLU into on-chip shared memory.
            for (unsigned long long ii = (unsigned long long)threadIdx.x;
                 ii < tile_len;
                 ii += (unsigned long long)blockDim.x) {
                const unsigned long long i_idx = i0 + ii;
                const float* wg_row = w_gate + i_idx * hidden_dim;
                const float* wu_row = w_up + i_idx * hidden_dim;
                float g_acc = 0.0f;
                float u_acc = 0.0f;
                for (unsigned long long d = 0ULL; d < hidden_dim; ++d) {
                    const float xv = x_row[d];
                    g_acc = fmaf(xv, wg_row[d], g_acc);
                    u_acc = fmaf(xv, wu_row[d], u_acc);
                }
                const float sig = 1.0f / (1.0f + expf(-g_acc));
                sh_h[ii] = (g_acc * sig) * u_acc;
            }
            __syncthreads();

            // Stage 2: Down projection + weighted combine directly into out[tok, :].
            for (unsigned long long d = (unsigned long long)threadIdx.x;
                 d < hidden_dim;
                 d += (unsigned long long)blockDim.x) {
                const float* wd_row = w_dn + d * inter_dim + i0;
                float y_acc = 0.0f;
                for (unsigned long long ii = 0ULL; ii < tile_len; ++ii) {
                    y_acc = fmaf(sh_h[ii], wd_row[ii], y_acc);
                }
                atomicAdd(&out_row[d], weight * y_acc);
            }
            __syncthreads();
        }
    }
}

// Optional always-active shared expert branch fused accumulation into out[T, H].
__global__ void synop_megamoe_shared_expert_add_f32(
    const float* __restrict__ x,               // [T, H]
    const float* __restrict__ shared_w_gate_up,// [2*I, H]
    const float* __restrict__ shared_w_down,   // [H, I]
    float* __restrict__ out,                   // [T, H]
    unsigned long long num_tokens,
    unsigned long long hidden_dim,
    unsigned long long inter_dim,
    unsigned long long shared_gate_sigmoid
) {
    constexpr unsigned long long TILE_I = 64ULL;
    __shared__ float sh_h[TILE_I];
    __shared__ float sh_gate_scale;

    const float* w_gate = shared_w_gate_up;
    const float* w_up = shared_w_gate_up + inter_dim * hidden_dim;

    for (unsigned long long tok = (unsigned long long)blockIdx.x;
         tok < num_tokens;
         tok += (unsigned long long)gridDim.x) {
        const float* x_row = x + tok * hidden_dim;
        float* out_row = out + tok * hidden_dim;

        if (threadIdx.x == 0) {
            if (shared_gate_sigmoid != 0ULL) {
                float mean_x = 0.0f;
                for (unsigned long long d = 0ULL; d < hidden_dim; ++d) {
                    mean_x += x_row[d];
                }
                mean_x /= (float)hidden_dim;
                sh_gate_scale = 1.0f / (1.0f + expf(-mean_x));
            } else {
                sh_gate_scale = 1.0f;
            }
        }
        __syncthreads();
        const float gate_scale = sh_gate_scale;

        for (unsigned long long i0 = 0ULL; i0 < inter_dim; i0 += TILE_I) {
            const unsigned long long tile_len =
                (i0 + TILE_I <= inter_dim) ? TILE_I : (inter_dim - i0);

            for (unsigned long long ii = (unsigned long long)threadIdx.x;
                 ii < tile_len;
                 ii += (unsigned long long)blockDim.x) {
                const unsigned long long i_idx = i0 + ii;
                const float* wg_row = w_gate + i_idx * hidden_dim;
                const float* wu_row = w_up + i_idx * hidden_dim;
                float g_acc = 0.0f;
                float u_acc = 0.0f;
                for (unsigned long long d = 0ULL; d < hidden_dim; ++d) {
                    const float xv = x_row[d];
                    g_acc = fmaf(xv, wg_row[d], g_acc);
                    u_acc = fmaf(xv, wu_row[d], u_acc);
                }
                const float sig = 1.0f / (1.0f + expf(-g_acc));
                sh_h[ii] = (g_acc * sig) * u_acc;
            }
            __syncthreads();

            for (unsigned long long d = (unsigned long long)threadIdx.x;
                 d < hidden_dim;
                 d += (unsigned long long)blockDim.x) {
                const float* wd_row = shared_w_down + d * inter_dim + i0;
                float y_acc = 0.0f;
                for (unsigned long long ii = 0ULL; ii < tile_len; ++ii) {
                    y_acc = fmaf(sh_h[ii], wd_row[ii], y_acc);
                }
                out_row[d] += gate_scale * y_acc;
            }
            __syncthreads();
        }
    }
}

} // extern "C"
