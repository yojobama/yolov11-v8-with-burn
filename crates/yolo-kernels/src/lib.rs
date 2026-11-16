// SPDX-License-Identifier: AGPL-3.0-or-later
//! Custom fused GPU kernels for the YOLO training forward pass.
//!
//! `scale_shift_silu(x, scale, shift) = silu(x * scale[c] + shift[c])` over an NCHW tensor, in a single pass.
//! Together with batch statistics computed by ordinary (differentiable) Burn ops this is a fused
//! BatchNorm + SiLU: the scale/shift are `gamma * invstd` and `beta - mean * gamma * invstd`.

use burn::backend::{
    TensorMetadata, Autodiff, Backend, Dispatch, backend_extension,
    autodiff::{
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    tensor::FloatTensor,
};
use burn::backend::fusion::custom::TensorSpec;
use burn::tensor::{Shape, Slice, Tensor};

mod kernel;

#[backend_extension(Cube, Autodiff, Fusion)]
pub trait YoloKernels: Backend {
    /// `silu(x * scale[c] + shift[c])`; `x` is `[N, C, H, W]`, `scale` and `shift` are `[C]`.
    #[fusion(dtype = x, shape = x)]
    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self>;

    /// Training-mode BatchNorm + SiLU. `x`: `[N, C, H, W]`; `gamma`/`beta`: `[C]`.
    /// Returns `(y, stats)` where `stats` is `[2, C]` = batch mean and biased batch variance (not differentiable;
    /// the backward of `y` already accounts for the dependence of the statistics on `x`).
    #[fusion(meta = |x, _gamma, _beta, _eps| (x.clone(), TensorSpec::new(Shape::new([2, x.shape[1]]), x.dtype)))]
    fn batch_norm_silu_train(x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl YoloKernels for burn_cubecl::CubeBackend {
    fn batch_norm_silu_train(x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>) {
        kernel::batch_norm_silu_train(x, gamma, beta, eps)
    }

    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self> {
        kernel::scale_shift_silu(x, scale, shift)
    }
}

impl<B: Backend + YoloKernels, C: CheckpointStrategy> YoloKernels for Autodiff<B, C> {
    fn batch_norm_silu_train(x: FloatTensor<Self>, gamma: FloatTensor<Self>, beta: FloatTensor<Self>, eps: f32) -> (FloatTensor<Self>, FloatTensor<Self>) {
        #[derive(Debug)]
        struct BnBackward {
            eps: f32,
        }

        impl<B: Backend> Backward<B, 3> for BnBackward {
            // x, gamma, beta, stats
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_g, node_b] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (x, gamma, beta, stats) = ops.state;
                let shape = x.shape();
                let (n, c, hw) = (shape[0], shape[1], shape[2] * shape[3]);
                let m = (n * hw) as f32;
                let ch = |t: FloatTensor<B>| B::float_reshape(t, [1, c, 1, 1].into());
                let mean = ch(B::float_slice(stats.clone(), &[Slice::new(0, Some(1), 1), Slice::new(0, Some(c as isize), 1)]));
                let var = ch(B::float_slice(stats, &[Slice::new(1, Some(2), 1), Slice::new(0, Some(c as isize), 1)]));
                let invstd = B::float_recip(B::float_sqrt(B::float_add_scalar(var, self.eps.into())));
                let (g4, b4) = (ch(gamma), ch(beta));

                let xhat = B::float_mul(B::float_sub(x, mean), invstd.clone());
                let z = B::float_add(B::float_mul(xhat.clone(), g4.clone()), b4);
                let sig = B::sigmoid(z.clone());
                let one_minus = B::float_add_scalar(B::float_neg(sig.clone()), 1.0.into());
                let slope = B::float_add_scalar(B::float_mul(z, one_minus), 1.0.into());
                let dz = B::float_mul(g, B::float_mul(sig, slope));

                let sum_nhw = |t: FloatTensor<B>| B::float_sum_dim(B::float_sum_dim(B::float_sum_dim(t, 0), 2), 3); // [1,C,1,1]
                let dbeta = sum_nhw(dz.clone());
                let dgamma = sum_nhw(B::float_mul(dz.clone(), xhat.clone()));

                if let Some(node) = node_x {
                    // dx = gamma * invstd / m * (m * dz - dbeta - xhat * dgamma)
                    let inner = B::float_sub(B::float_sub(B::float_mul_scalar(dz, m.into()), dbeta.clone()), B::float_mul(xhat, dgamma.clone()));
                    let coef = B::float_mul_scalar(B::float_mul(g4, invstd), (1.0 / m).into());
                    grads.register::<B>(node.id, B::float_mul(inner, coef));
                }
                if let Some(node) = node_g {
                    grads.register::<B>(node.id, B::float_reshape(dgamma, [c].into()));
                }
                if let Some(node) = node_b {
                    grads.register::<B>(node.id, B::float_reshape(dbeta, [c].into()));
                }
            }
        }

        let (xp, gp, bp) = (x.primitive().clone(), gamma.primitive().clone(), beta.primitive().clone());
        let prep = BnBackward { eps }.prepare::<C>([x.node(), gamma.node(), beta.node()]).compute_bound().stateful();
        let (y, stats) = B::batch_norm_silu_train(x.into_primitive(), gamma.into_primitive(), beta.into_primitive(), eps);
        match prep {
            OpsKind::Tracked(prep) => {
                let y = prep.finish((xp, gp, bp, stats.clone()), y);
                (y, FloatTensor::<Self>::new(stats))
            }
            OpsKind::UnTracked(prep) => (prep.finish(y), FloatTensor::<Self>::new(stats)),
        }
    }

    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct Backwards;

        impl<B: Backend> Backward<B, 3> for Backwards {
            // The forward inputs; `z` is recomputed here instead of being stored.
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>);

            fn backward(self, ops: Ops<Self::State, 3>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let [node_x, node_s, node_t] = ops.parents;
                let g = grads.consume::<B>(&ops.node);
                let (x, scale, shift) = ops.state;
                let shape = x.shape();
                let c = shape[1];
                let (s4, t4) = (B::float_reshape(scale, [1, c, 1, 1].into()), B::float_reshape(shift, [1, c, 1, 1].into()));

                // z = x*s + t;  dz = g * sig(z) * (1 + z * (1 - sig(z)))
                let z = B::float_add(B::float_mul(x.clone(), s4.clone()), t4);
                let sig = B::sigmoid(z.clone());
                let one_minus = B::float_add_scalar(B::float_neg(sig.clone()), 1.0.into());
                let slope = B::float_add_scalar(B::float_mul(z, one_minus), 1.0.into());
                let dz = B::float_mul(g, B::float_mul(sig, slope));

                let reduce = |t: FloatTensor<B>| {
                    // sum over N, H, W -> [C]
                    let t = B::float_sum_dim(t, 0);
                    let t = B::float_sum_dim(t, 2);
                    let t = B::float_sum_dim(t, 3);
                    B::float_reshape(t, [c].into())
                };
                if let Some(node) = node_s {
                    grads.register::<B>(node.id, reduce(B::float_mul(dz.clone(), x)));
                }
                if let Some(node) = node_t {
                    grads.register::<B>(node.id, reduce(dz.clone()));
                }
                if let Some(node) = node_x {
                    grads.register::<B>(node.id, B::float_mul(dz, s4));
                }
            }
        }

        match Backwards.prepare::<C>([x.node(), scale.node(), shift.node()]).compute_bound().stateful() {
            OpsKind::Tracked(prep) => {
                let (xp, sp, tp) = (x.primitive().clone(), scale.primitive().clone(), shift.primitive().clone());
                let out = B::scale_shift_silu(x.into_primitive(), scale.into_primitive(), shift.into_primitive());
                prep.finish((xp, sp, tp), out)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::scale_shift_silu(x.into_primitive(), scale.into_primitive(), shift.into_primitive())),
        }
    }
}

/// Fused `silu(x * scale[c] + shift[c])`. `x`: `[N, C, H, W]`, `scale`/`shift`: `[C]`.
pub fn scale_shift_silu(x: Tensor<4>, scale: Tensor<1>, shift: Tensor<1>) -> Tensor<4> {
    Tensor::from_dispatch(<Dispatch as YoloKernels>::scale_shift_silu(x.into_dispatch(), scale.into_dispatch(), shift.into_dispatch()))
}

/// Fused training-mode BatchNorm + SiLU. Returns the activation and `[2, C]` batch statistics (mean, biased variance);
/// the caller updates running statistics from them.
pub fn batch_norm_silu_train(x: Tensor<4>, gamma: Tensor<1>, beta: Tensor<1>, eps: f32) -> (Tensor<4>, Tensor<2>) {
    let (y, stats) = <Dispatch as YoloKernels>::batch_norm_silu_train(x.into_dispatch(), gamma.into_dispatch(), beta.into_dispatch(), eps);
    (Tensor::from_dispatch(y), Tensor::from_dispatch(stats))
}
