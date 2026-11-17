use alloc::boxed::Box;
use burn_backend::{Backend, TensorMetadata, TensorPrimitive, tensor::FloatTensor};
use burn_std::tensor::container::TensorContainer;

use crate::{
    NodeId,
    graph::{NodeRef, Requirement},
    tensor::AutodiffTensor,
};

#[cfg(feature = "std")]
use crate::collections::HashMap;
#[cfg(feature = "std")]
use burn_backend::distributed::DistributedParams;

/// Gradient identifier.
pub type GradID = u64;

#[cfg(feature = "std")]
#[derive(Clone)]
pub(crate) struct GradSyncContext {
    pub n_required_map: HashMap<NodeId, usize>,
    pub distributed_params: HashMap<NodeId, DistributedParams>,
}

/// Hook type executed when a gradient is registered.
type OnRegisterHook = Box<dyn FnMut(&NodeId, &mut TensorContainer<GradID>) + Send + Sync>;

/// Trait for registering distributed gradients.
pub trait DistributedRegistration: Send + Sync {
    /// Performs distributed registration operations on the tensor with the corresponding [`NodeId`].
    fn on_register(&mut self, node_id: &NodeId, container: &mut TensorContainer<GradID>);
}

#[derive(Default)]
pub(crate) enum BackwardMode {
    #[default]
    Standard,
    // Distributed registration hook.
    #[cfg(feature = "std")]
    Distributed(Box<dyn FnOnce(GradSyncContext) -> Box<dyn DistributedRegistration>>),
}

/// Gradients container used during the backward pass.
pub struct Gradients {
    container: TensorContainer<GradID>,
    /// Local patch (burn-test): further gradients registered for a node that already has one, not yet summed
    /// (each a `FloatTensor<B>`). They are added on first access, or handed over unsummed by
    /// [`consume_parts`](Self::consume_parts) so a fused backward kernel can read them directly instead of paying
    /// a separate add kernel.
    extra: alloc::collections::BTreeMap<GradID, alloc::vec::Vec<Box<dyn core::any::Any + Send>>>,
    /// Optional hook called after each gradient is registered, used to trigger
    /// distributed gradient synchronization operations.
    on_register: Option<OnRegisterHook>,
}

impl Gradients {
    /// Creates a new gradients container.
    pub fn new<B: Backend>(root_node: NodeRef, root_tensor: FloatTensor<B>) -> Self {
        Self::new_with_hook::<B>(root_node, root_tensor, None)
    }

    /// Creates a new gradients container.
    fn new_with_hook<B: Backend>(
        root_node: NodeRef,
        root_tensor: FloatTensor<B>,
        on_register: Option<OnRegisterHook>,
    ) -> Self {
        let mut gradients = Self {
            container: TensorContainer::new(),
            extra: Default::default(),
            on_register,
        };
        gradients.register::<B>(
            root_node.id,
            B::float_ones(
                root_tensor.shape(),
                &root_tensor.device(),
                root_tensor.dtype().into(),
            ),
        );
        gradients
    }

    /// Creates a new gradients container with a registration hook for distributed gradients.
    #[cfg(feature = "std")]
    pub fn new_distributed<B: Backend>(
        root_node: NodeRef,
        root_tensor: FloatTensor<B>,
        mut reg: Box<dyn DistributedRegistration>,
    ) -> Self {
        let on_register: Option<OnRegisterHook> = Some(Box::new(move |id, container| {
            reg.on_register(id, container);
        }));
        Self::new_with_hook::<B>(root_node, root_tensor, on_register)
    }

    /// Consumes the gradients for a given tensor.
    ///
    /// Each tensor should be consumed exactly 1 time if its gradients are only required during the
    /// backward pass, otherwise, it may be consume multiple times.
    ///
    /// # Panics
    ///
    /// When the tensor is untracked, or no gradient was registered for it.
    pub fn consume<B: Backend>(&mut self, node: &NodeRef) -> FloatTensor<B> {
        self.consume_if_registered::<B>(node)
            .expect("Can't consume the gradients before they are registered at least once.")
    }

    /// Consumes the gradients for a given tensor, if any were registered.
    ///
    /// # Panics
    ///
    /// When the tensor is untracked.
    pub fn consume_if_registered<B: Backend>(&mut self, node: &NodeRef) -> Option<FloatTensor<B>> {
        self.flush::<B>(node.id.value);
        let tensor = match node.requirement {
            Requirement::Grad => self.container.get::<TensorPrimitive<B>>(&node.id.value),
            Requirement::GradInBackward => {
                self.container.remove::<TensorPrimitive<B>>(&node.id.value)
            }
            Requirement::None => panic!("Trying to consume the gradients for an untracked tensor"),
        };
        tensor.map(|tensor| tensor.tensor())
    }

    /// Removes a grad tensor from the container.
    pub fn remove<B: Backend>(&mut self, tensor: &AutodiffTensor<B>) -> Option<FloatTensor<B>> {
        self.flush::<B>(tensor.node.id.value);
        self.container
            .remove::<TensorPrimitive<B>>(&tensor.node.id.value)
            .map(|tensor| tensor.tensor())
    }

    /// Gets a grad tensor from the container.
    pub fn get<B: Backend>(&self, tensor: &AutodiffTensor<B>) -> Option<FloatTensor<B>> {
        let id = tensor.node.id.value;
        let main = self.container.get::<TensorPrimitive<B>>(&id).map(|tensor| tensor.tensor())?;
        let parts = self.extra.get(&id).into_iter().flatten();
        Some(parts.fold(main, |acc, p| {
            B::float_add(p.downcast_ref::<FloatTensor<B>>().expect("gradient type").clone(), acc)
        }))
    }

    /// Local patch (burn-test): adds up the deferred gradients of `id` into the container.
    fn flush<B: Backend>(&mut self, id: GradID) {
        if let Some(parts) = self.extra.remove(&id) {
            let mut acc = self
                .container
                .remove::<TensorPrimitive<B>>(&id)
                .expect("deferred gradients without a first one")
                .tensor();
            for p in parts {
                acc = B::float_add(*p.downcast::<FloatTensor<B>>().expect("gradient type"), acc);
            }
            self.container.register::<TensorPrimitive<B>>(id, TensorPrimitive::Float(acc));
        }
    }

    /// Local patch (burn-test): consumes the gradients of an intermediate node as the list of the separately
    /// registered parts (their sum is the gradient), so the caller can fuse the accumulation into its own kernel.
    /// For nodes whose gradient must be kept (leaves that require it), returns the single summed gradient.
    ///
    /// # Panics
    ///
    /// When the tensor is untracked, or no gradient was registered for it.
    pub fn consume_parts<B: Backend>(&mut self, node: &NodeRef) -> alloc::vec::Vec<FloatTensor<B>> {
        match node.requirement {
            Requirement::GradInBackward => {
                let id = node.id.value;
                let main = self
                    .container
                    .remove::<TensorPrimitive<B>>(&id)
                    .expect("Can't consume the gradients before they are registered at least once.")
                    .tensor();
                let mut out = alloc::vec![main];
                if let Some(parts) = self.extra.remove(&id) {
                    out.extend(parts.into_iter().map(|p| *p.downcast::<FloatTensor<B>>().expect("gradient type")));
                }
                out
            }
            _ => alloc::vec![self.consume::<B>(node)],
        }
    }

    /// Register a grad tensor in the container.
    ///
    /// If the tensor already exists, add both tensors together before saving the result.
    ///
    /// If the registered tensor is distributed, launches a syncing operation on the gradients.
    pub fn register<B: Backend>(&mut self, node_id: NodeId, value: FloatTensor<B>) {
        // Local patch (burn-test): without a registration hook, a further gradient for the same node is kept
        // aside instead of being added right away (see `extra`).
        if self.on_register.is_none() {
            if let Some(old) = self.container.remove::<TensorPrimitive<B>>(&node_id.value) {
                self.container.register::<TensorPrimitive<B>>(node_id.value, old);
                self.extra.entry(node_id.value).or_default().push(Box::new(value));
            } else {
                self.container.register::<TensorPrimitive<B>>(node_id.value, TensorPrimitive::Float(value));
            }
            return;
        }
        self.flush::<B>(node_id.value);
        let out =
            if let Some(tensor_old) = self.container.remove::<TensorPrimitive<B>>(&node_id.value) {
                B::float_add(value, tensor_old.tensor())
            } else {
                value
            };

        self.container
            .register::<TensorPrimitive<B>>(node_id.value, TensorPrimitive::Float(out));

        if let Some(hook) = &mut self.on_register {
            hook(&node_id, &mut self.container);
        }
    }
}
