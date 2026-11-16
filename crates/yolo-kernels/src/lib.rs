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
use burn::tensor::Tensor;

mod kernel;

#[backend_extension(Cube, Autodiff, Fusion)]
pub trait YoloKernels: Backend {
    /// `silu(x * scale[c] + shift[c])`; `x` is `[N, C, H, W]`, `scale` and `shift` are `[C]`.
    #[fusion(dtype = x, shape = x)]
    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl YoloKernels for burn_cubecl::CubeBackend {
    fn scale_shift_silu(x: FloatTensor<Self>, scale: FloatTensor<Self>, shift: FloatTensor<Self>) -> FloatTensor<Self> {
        kernel::scale_shift_silu(x, scale, shift)
    }
}

impl<B: Backend + YoloKernels, C: CheckpointStrategy> YoloKernels for Autodiff<B, C> {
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
