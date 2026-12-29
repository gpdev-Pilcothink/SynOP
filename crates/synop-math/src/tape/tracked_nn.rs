use synop_compute::{
    ActivationOp, ComputeResult, DenseTensor, RopeFreqTable, VarlenFlashAttnParams, activation,
    adaptive_avg_pool2d, add, add_bias, avg_pool2d, batchnorm2d, bce_with_logits_fwd_bwd,
    cast_bf16_to_f32, cast_f32_to_bf16, conv1d, conv2d, cross_entropy_fwd_bwd, dropout, embedding,
    flash_attn_varlen, groupnorm, huber_loss_fwd_bwd, kl_div_fwd_bwd, l1_loss_fwd_bwd, layernorm,
    matmul_ex, max_pool2d, mse_loss_fwd_bwd, mul, rmsnorm, rope, rope_scaled_varlen_fwd, scale_f32,
    sdpa, softmax, sub, swiglu, transpose_12,
};
use synop_dtype::ScalarDType;
use synop_opschema::PrecisionPolicy;

use super::Tape;
use super::grad_store::{NodeId, OpRecord, TrackedTensor, tensor_dims_i64};

impl Tape {
    pub fn add(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = add(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Add { a: a.id, b: b.id }))
    }

    pub fn reshape(&mut self, x: &TrackedTensor, new_dims: &[i64]) -> ComputeResult<TrackedTensor> {
        let orig_dims: Vec<i64> = x
            .data
            .shape()
            .as_slice()
            .iter()
            .map(|d| d.as_concrete().unwrap_or(0))
            .collect();
        let out = x.data.reshape(new_dims)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Reshape {
                x: x.id,
                orig_dims,
            },
        ))
    }

    pub fn transpose_12(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = transpose_12(&self.ctx, &x.data)?;
        Ok(self.push(out, x.requires_grad, OpRecord::Transpose12 { x: x.id }))
    }

    pub fn matmul(
        &mut self,
        a: &TrackedTensor,
        b: &TrackedTensor,
        transpose_b: bool,
    ) -> ComputeResult<TrackedTensor> {
        // Automatic Mixed-Precision (AMP): when `MixedBf16` is active and master weights are F32,
        // cast operands to BF16 -> execute cuBLASLt BF16 Tensor Core GEMM -> cast output to F32!
        let out = if self.precision == PrecisionPolicy::MixedBf16
            && a.data.dtype() == ScalarDType::F32
            && b.data.dtype() == ScalarDType::F32
            && b.data.rank() == 2
        {
            let a_bf = cast_f32_to_bf16(&self.ctx, &a.data)?;
            let b_bf = cast_f32_to_bf16(&self.ctx, &b.data)?;
            let y_bf = matmul_ex(&self.ctx, &a_bf, &b_bf, false, transpose_b)?;
            cast_bf16_to_f32(&self.ctx, &y_bf)?
        } else {
            matmul_ex(&self.ctx, &a.data, &b.data, false, transpose_b)?
        };
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::MatMul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
                transpose_b,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn embedding(
        &mut self,
        table: &TrackedTensor,
        ids: &DenseTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = embedding(&self.ctx, &table.data, ids)?;
        let vocab = table.data.dims()[0];
        let op = if table.requires_grad {
            OpRecord::Embedding {
                table: table.id,
                ids: ids.clone(),
                vocab,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, table.requires_grad, op))
    }

    pub fn rmsnorm(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, rstd) = rmsnorm(&self.ctx, &x.data, &w.data, eps)?;
        let req = x.requires_grad || w.requires_grad;
        let op = if req {
            OpRecord::RmsNorm {
                x: x.id,
                w: w.id,
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn rope(
        &mut self,
        x: &TrackedTensor,
        theta: f32,
        pos_offset: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = rope(&self.ctx, &x.data, theta, pos_offset)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Rope {
                x: x.id,
                theta,
                pos_offset,
            },
        ))
    }

    /// Scaled long-context RoPE (YaRN / NTK / DynamicNTK / Llama3 / LongRoPE) with arbitrary
    /// `position_ids` on 3D packed ragged `[total_tokens, H, D]` or 4D batched `[B, H, S, D]`.
    pub fn rope_scaled_varlen(
        &mut self,
        x: &TrackedTensor,
        position_ids: &[i32],
        freq_table: &RopeFreqTable,
        interleaved: bool,
    ) -> ComputeResult<TrackedTensor> {
        let out = rope_scaled_varlen_fwd(&self.ctx, &x.data, position_ids, freq_table, interleaved)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::RopeScaledVarlen {
                x: x.id,
                position_ids: position_ids.to_vec(),
                freq_table: freq_table.clone(),
                interleaved,
            },
        ))
    }

    pub fn softmax(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = softmax(&self.ctx, &x.data)?;
        let op = if x.requires_grad {
            OpRecord::Softmax {
                x: x.id,
                y_val: out.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, op))
    }

    pub fn swiglu(
        &mut self,
        gate: &TrackedTensor,
        up: &TrackedTensor,
    ) -> ComputeResult<TrackedTensor> {
        let out = swiglu(&self.ctx, &gate.data, &up.data)?;
        let req = gate.requires_grad || up.requires_grad;
        let op = if req {
            OpRecord::SwiGlu {
                gate: gate.id,
                up: up.id,
                gate_val: gate.data.clone(),
                up_val: up.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn sdpa(
        &mut self,
        q: &TrackedTensor,
        k: &TrackedTensor,
        v: &TrackedTensor,
        is_causal: bool,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = sdpa(&self.ctx, &q.data, &k.data, &v.data, is_causal)?;
        let req = q.requires_grad || k.requires_grad || v.requires_grad;
        let op = if req {
            OpRecord::Sdpa {
                q: q.id,
                k: k.id,
                v: v.id,
                q_val: q.data.clone(),
                k_val: k.data.clone(),
                v_val: v.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                is_causal,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Zero-padding ragged/varlen $O(T)$-memory FlashAttention-2 with GQA, bottom-right causal
    /// masking, sliding window, and optional logit soft-capping.
    ///
    /// - `q`: `[total_q, H_q, D]` (F32)
    /// - `k`, `v`: `[total_k, H_kv, D]` (F32, `H_q % H_kv == 0`)
    /// - `cu_seqlens_q`, `cu_seqlens_k`: `[B + 1]` (I32)
    pub fn flash_attn_varlen(
        &mut self,
        q: &TrackedTensor,
        k: &TrackedTensor,
        v: &TrackedTensor,
        cu_seqlens_q: &DenseTensor,
        cu_seqlens_k: &DenseTensor,
        params: &VarlenFlashAttnParams,
    ) -> ComputeResult<TrackedTensor> {
        let (out, lse) = flash_attn_varlen(
            &self.ctx,
            &q.data,
            &k.data,
            &v.data,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
        )?;
        let req = q.requires_grad || k.requires_grad || v.requires_grad;
        let op = if req {
            OpRecord::FlashAttnVarlen {
                q: q.id,
                k: k.id,
                v: v.id,
                q_val: q.data.clone(),
                k_val: k.data.clone(),
                v_val: v.data.clone(),
                o_val: out.clone(),
                lse_val: lse,
                cu_seqlens_q: cu_seqlens_q.clone(),
                cu_seqlens_k: cu_seqlens_k.clone(),
                params: *params,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Fused Cross-Entropy Loss: records exact `dlogits` on the tape and returns `(loss_f32, loss_node_id)`.
    pub fn cross_entropy_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlogits) = cross_entropy_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dlogits)))
    }

    pub fn mse_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = mse_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn l1_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = l1_loss_fwd_bwd(&self.ctx, &pred.data, target)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn huber_loss(
        &mut self,
        pred: &TrackedTensor,
        target: &DenseTensor,
        delta: f32,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dp) = huber_loss_fwd_bwd(&self.ctx, &pred.data, target, delta)?;
        Ok((loss, self.push_scalar_loss(pred, dp)))
    }

    pub fn bce_with_logits_loss(
        &mut self,
        logits: &TrackedTensor,
        targets: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dx) = bce_with_logits_fwd_bwd(&self.ctx, &logits.data, targets)?;
        Ok((loss, self.push_scalar_loss(logits, dx)))
    }

    pub fn kl_div_loss(
        &mut self,
        log_probs: &TrackedTensor,
        target_probs: &DenseTensor,
    ) -> ComputeResult<(f32, NodeId)> {
        let (loss, dlq) = kl_div_fwd_bwd(&self.ctx, &log_probs.data, target_probs)?;
        Ok((loss, self.push_scalar_loss(log_probs, dlq)))
    }

    pub fn sub(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = sub(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        Ok(self.push(out, req, OpRecord::Sub { a: a.id, b: b.id }))
    }

    pub fn mul(&mut self, a: &TrackedTensor, b: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        let out = mul(&self.ctx, &a.data, &b.data)?;
        let req = a.requires_grad || b.requires_grad;
        let op = if req {
            OpRecord::Mul {
                a: a.id,
                b: b.id,
                a_val: a.data.clone(),
                b_val: b.data.clone(),
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn scale(&mut self, x: &TrackedTensor, factor: f32) -> ComputeResult<TrackedTensor> {
        let out = scale_f32(&self.ctx, &x.data, factor)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Scale { x: x.id, factor },
        ))
    }

    pub fn add_bias(
        &mut self,
        x: &TrackedTensor,
        bias: &TrackedTensor,
        axis: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = add_bias(&self.ctx, &x.data, &bias.data, axis)?;
        let req = x.requires_grad || bias.requires_grad;
        Ok(self.push(
            out,
            req,
            OpRecord::AddBias {
                x: x.id,
                bias: bias.id,
                axis,
            },
        ))
    }

    pub fn activation(
        &mut self,
        x: &TrackedTensor,
        op: ActivationOp,
    ) -> ComputeResult<TrackedTensor> {
        let out = activation(&self.ctx, &x.data, op)?;
        let rec = if x.requires_grad {
            OpRecord::Activation {
                x: x.id,
                x_val: x.data.clone(),
                op,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, x.requires_grad, rec))
    }

    pub fn relu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Relu)
    }
    pub fn gelu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Gelu)
    }
    pub fn silu(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Silu)
    }
    pub fn sigmoid(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Sigmoid)
    }
    pub fn tanh(&mut self, x: &TrackedTensor) -> ComputeResult<TrackedTensor> {
        self.activation(x, ActivationOp::Tanh)
    }

    pub fn dropout(
        &mut self,
        x: &TrackedTensor,
        p: f32,
        seed: u64,
    ) -> ComputeResult<TrackedTensor> {
        let out = dropout(&self.ctx, &x.data, p, seed)?;
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::Dropout { x: x.id, p, seed },
        ))
    }

    pub fn layernorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) = layernorm(&self.ctx, &x.data, &gamma.data, &beta.data, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::LayerNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn groupnorm(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        num_groups: usize,
        eps: f32,
    ) -> ComputeResult<TrackedTensor> {
        let (out, mean, rstd) =
            groupnorm(&self.ctx, &x.data, &gamma.data, &beta.data, num_groups, eps)?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::GroupNorm {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                mean,
                rstd,
                num_groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    /// Pure-functional BatchNorm2d on Tape: returns `(y, new_running_mean, new_running_var)`.
    #[allow(clippy::too_many_arguments)]
    pub fn batchnorm2d(
        &mut self,
        x: &TrackedTensor,
        gamma: &TrackedTensor,
        beta: &TrackedTensor,
        running_mean: &DenseTensor,
        running_var: &DenseTensor,
        is_train: bool,
        momentum: f32,
        eps: f32,
    ) -> ComputeResult<(TrackedTensor, DenseTensor, DenseTensor)> {
        let (out, save_mean, save_rstd, nrm, nrv) = batchnorm2d(
            &self.ctx,
            &x.data,
            &gamma.data,
            &beta.data,
            running_mean,
            running_var,
            is_train,
            momentum,
            eps,
        )?;
        let req = x.requires_grad || gamma.requires_grad || beta.requires_grad;
        let op = if req {
            OpRecord::BatchNorm2d {
                x: x.id,
                gamma: gamma.id,
                beta: beta.id,
                x_val: x.data.clone(),
                gamma_val: gamma.data.clone(),
                save_mean,
                save_rstd,
            }
        } else {
            OpRecord::Leaf
        };
        Ok((self.push(out, req, op), nrm, nrv))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv2d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv2d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        x: &TrackedTensor,
        w: &TrackedTensor,
        bias: Option<&TrackedTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> ComputeResult<TrackedTensor> {
        let out = conv1d(
            &self.ctx,
            &x.data,
            &w.data,
            bias.map(|b| &b.data),
            stride,
            padding,
            dilation,
            groups,
        )?;
        let req = x.requires_grad || w.requires_grad || bias.map(|b| b.requires_grad).unwrap_or(false);
        let op = if req {
            OpRecord::Conv1d {
                x: x.id,
                w: w.id,
                bias: bias.map(|b| b.id),
                x_val: x.data.clone(),
                w_val: w.data.clone(),
                stride,
                padding,
                dilation,
                groups,
            }
        } else {
            OpRecord::Leaf
        };
        Ok(self.push(out, req, op))
    }

    pub fn max_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let (out, argmax) = max_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::MaxPool2d {
                x: x.id,
                argmax,
                in_dims,
            },
        ))
    }

    pub fn avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = avg_pool2d(&self.ctx, &x.data, kernel, stride, padding)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AvgPool2d {
                x: x.id,
                kernel,
                stride,
                padding,
                in_dims,
            },
        ))
    }

    pub fn adaptive_avg_pool2d(
        &mut self,
        x: &TrackedTensor,
        out_hw: [usize; 2],
    ) -> ComputeResult<TrackedTensor> {
        let out = adaptive_avg_pool2d(&self.ctx, &x.data, out_hw)?;
        let in_dims = tensor_dims_i64(&x.data);
        Ok(self.push(
            out,
            x.requires_grad,
            OpRecord::AdaptiveAvgPool2d { x: x.id, in_dims },
        ))
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::{
        ComputeContext, DenseTensor, RopeFreqTable, RopeScalingConfig, VarlenFlashAttnParams,
        i32_tensor_from_slice,
    };

    use super::*;

    fn deterministic_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            out.push(u * 2.0 - 1.0);
        }
        out
    }

    #[test]
    fn rope_scaled_varlen_autograd_matches_finite_diff() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let position_ids = [0i32, 1, 2, 0, 1];
        let shape = [5i64, 2, 8];
        let numel = 5 * 2 * 8;
        let x_data = deterministic_vec(numel, 777);
        let dy_data = deterministic_vec(numel, 888);

        let yarn_cfg = RopeScalingConfig::yarn(4.0, 4096);
        let cases = [
            ("YaRN_full_neox", 8usize, false),
            ("YaRN_full_interleaved", 8usize, true),
            ("YaRN_partial_neox", 4usize, false),
            ("YaRN_partial_interleaved", 4usize, true),
        ];

        for (label, rotary_dim, interleaved) in cases {
            let freq_table = RopeFreqTable::build(10_000.0, rotary_dim, &yarn_cfg, 16384).unwrap();

            let mut tape = Tape::new(ctx.clone());
            let x_leaf = tape.leaf(DenseTensor::from_f32_slice(&ctx, &shape, &x_data).unwrap(), true);
            let y_node = tape
                .rope_scaled_varlen(&x_leaf, &position_ids, &freq_table, interleaved)
                .unwrap();

            let dy_t = DenseTensor::from_f32_slice(&ctx, &shape, &dy_data).unwrap();
            let grads = tape.backward(&y_node, dy_t.clone()).unwrap();
            let dx_backward = grads.get(&x_leaf).unwrap().to_f32_vec(&ctx).unwrap();

            // Also verify Tape::grad reachability pruning path produces identical gradient
            let grad_api = tape
                .grad(&[&y_node], &[dy_t], &[&x_leaf], false)
                .unwrap()
                .remove(0)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();
            assert_eq!(dx_backward, grad_api);

            let eps = 1e-3_f32;
            let mut max_err = 0.0_f32;
            for i in 0..numel {
                let mut xp = x_data.clone();
                let mut xm = x_data.clone();
                xp[i] += eps;
                xm[i] -= eps;

                let mut tp = Tape::new(ctx.clone());
                let lp_in = tp.leaf(DenseTensor::from_f32_slice(&ctx, &shape, &xp).unwrap(), false);
                let yp = tp
                    .rope_scaled_varlen(&lp_in, &position_ids, &freq_table, interleaved)
                    .unwrap()
                    .data()
                    .to_f32_vec(&ctx)
                    .unwrap();

                let mut tm = Tape::new(ctx.clone());
                let lm_in = tm.leaf(DenseTensor::from_f32_slice(&ctx, &shape, &xm).unwrap(), false);
                let ym = tm
                    .rope_scaled_varlen(&lm_in, &position_ids, &freq_table, interleaved)
                    .unwrap()
                    .data()
                    .to_f32_vec(&ctx)
                    .unwrap();

                let lp: f64 = yp
                    .iter()
                    .zip(dy_data.iter())
                    .map(|(&y, &g)| (y as f64) * (g as f64))
                    .sum();
                let lm: f64 = ym
                    .iter()
                    .zip(dy_data.iter())
                    .map(|(&y, &g)| (y as f64) * (g as f64))
                    .sum();
                let num_grad = ((lp - lm) / (2.0 * eps as f64)) as f32;
                let err = (dx_backward[i] - num_grad).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            println!(
                "[synop-math Tape::rope_scaled_varlen FD] {:26} | max_err={:.2e}",
                label, max_err
            );
            assert!(
                max_err < 1e-4,
                "{} Tape::rope_scaled_varlen FD error {} >= 1e-4",
                label,
                max_err
            );
        }
    }

    #[test]
    fn flash_attn_varlen_autograd_matches_finite_diff() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let cu_data = [0i32, 3, 7, 9];
        let total_tokens = 9usize;
        let h_q = 4usize;
        let h_kv = 2usize;
        let head_dim = 8usize;

        let q_shape = [total_tokens as i64, h_q as i64, head_dim as i64];
        let kv_shape = [total_tokens as i64, h_kv as i64, head_dim as i64];
        let q_numel = total_tokens * h_q * head_dim;
        let kv_numel = total_tokens * h_kv * head_dim;

        let q_data: Vec<f32> = deterministic_vec(q_numel, 1001)
            .into_iter()
            .map(|x| x * 0.5)
            .collect();
        let k_data: Vec<f32> = deterministic_vec(kv_numel, 1002)
            .into_iter()
            .map(|x| x * 0.5)
            .collect();
        let v_data: Vec<f32> = deterministic_vec(kv_numel, 1003)
            .into_iter()
            .map(|x| x * 0.5)
            .collect();
        let dy_data: Vec<f32> = deterministic_vec(q_numel, 1004)
            .into_iter()
            .map(|x| x * 0.25)
            .collect();

        let cu_t = i32_tensor_from_slice(&ctx, &[cu_data.len() as i64], &cu_data).unwrap();
        let mut params = VarlenFlashAttnParams::causal(head_dim);
        params.logit_softcap = Some(10.0);

        let mut tape = Tape::new(ctx.clone());
        let q_leaf = tape.leaf(DenseTensor::from_f32_slice(&ctx, &q_shape, &q_data).unwrap(), true);
        let k_leaf = tape.leaf(DenseTensor::from_f32_slice(&ctx, &kv_shape, &k_data).unwrap(), true);
        let v_leaf = tape.leaf(DenseTensor::from_f32_slice(&ctx, &kv_shape, &v_data).unwrap(), true);

        let y_node = tape
            .flash_attn_varlen(&q_leaf, &k_leaf, &v_leaf, &cu_t, &cu_t, &params)
            .unwrap();

        let dy_t = DenseTensor::from_f32_slice(&ctx, &q_shape, &dy_data).unwrap();
        let grads = tape.backward(&y_node, dy_t.clone()).unwrap();
        let dq_bwd = grads.get(&q_leaf).unwrap().to_f32_vec(&ctx).unwrap();
        let dk_bwd = grads.get(&k_leaf).unwrap().to_f32_vec(&ctx).unwrap();
        let dv_bwd = grads.get(&v_leaf).unwrap().to_f32_vec(&ctx).unwrap();

        // Also verify Tape::grad reachability pruning path produces identical (dq, dk, dv)
        let grad_api = tape
            .grad(&[&y_node], &[dy_t], &[&q_leaf, &k_leaf, &v_leaf], false)
            .unwrap();
        assert_eq!(dq_bwd, grad_api[0].as_ref().unwrap().to_f32_vec(&ctx).unwrap());
        assert_eq!(dk_bwd, grad_api[1].as_ref().unwrap().to_f32_vec(&ctx).unwrap());
        assert_eq!(dv_bwd, grad_api[2].as_ref().unwrap().to_f32_vec(&ctx).unwrap());

        let eval_loss = |q_v: &[f32], k_v: &[f32], v_v: &[f32]| -> f64 {
            let mut t = Tape::new(ctx.clone());
            let ql = t.leaf(DenseTensor::from_f32_slice(&ctx, &q_shape, q_v).unwrap(), false);
            let kl = t.leaf(DenseTensor::from_f32_slice(&ctx, &kv_shape, k_v).unwrap(), false);
            let vl = t.leaf(DenseTensor::from_f32_slice(&ctx, &kv_shape, v_v).unwrap(), false);
            let out = t
                .flash_attn_varlen(&ql, &kl, &vl, &cu_t, &cu_t, &params)
                .unwrap()
                .data()
                .to_f32_vec(&ctx)
                .unwrap();
            out.iter()
                .zip(dy_data.iter())
                .map(|(&y, &g)| (y as f64) * (g as f64))
                .sum()
        };

        let eps = 1e-3_f32;
        let mut max_err_q = 0.0_f32;
        for i in 0..q_numel {
            let mut qp = q_data.clone();
            let mut qm = q_data.clone();
            qp[i] += eps;
            qm[i] -= eps;
            let num = ((eval_loss(&qp, &k_data, &v_data) - eval_loss(&qm, &k_data, &v_data))
                / (2.0 * eps as f64)) as f32;
            max_err_q = max_err_q.max((dq_bwd[i] - num).abs());
        }

        let mut max_err_k = 0.0_f32;
        for i in 0..kv_numel {
            let mut kp = k_data.clone();
            let mut km = k_data.clone();
            kp[i] += eps;
            km[i] -= eps;
            let num = ((eval_loss(&q_data, &kp, &v_data) - eval_loss(&q_data, &km, &v_data))
                / (2.0 * eps as f64)) as f32;
            max_err_k = max_err_k.max((dk_bwd[i] - num).abs());
        }

        let mut max_err_v = 0.0_f32;
        for i in 0..kv_numel {
            let mut vp = v_data.clone();
            let mut vm = v_data.clone();
            vp[i] += eps;
            vm[i] -= eps;
            let num = ((eval_loss(&q_data, &k_data, &vp) - eval_loss(&q_data, &k_data, &vm))
                / (2.0 * eps as f64)) as f32;
            max_err_v = max_err_v.max((dv_bwd[i] - num).abs());
        }

        println!(
            "[synop-math Tape::flash_attn_varlen FD] cu=[0,3,7,9] GQA 4/2 causal softcap=10.0 | max_err_dq={max_err_q:.2e}, max_err_dk={max_err_k:.2e}, max_err_dv={max_err_v:.2e}"
        );
        assert!(
            max_err_q < 1e-4,
            "Tape::flash_attn_varlen dQ FD error {max_err_q:.2e} >= 1e-4"
        );
        assert!(
            max_err_k < 1e-4,
            "Tape::flash_attn_varlen dK FD error {max_err_k:.2e} >= 1e-4"
        );
        assert!(
            max_err_v < 1e-4,
            "Tape::flash_attn_varlen dV FD error {max_err_v:.2e} >= 1e-4"
        );
    }
}
