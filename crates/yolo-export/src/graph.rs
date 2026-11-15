// SPDX-License-Identifier: AGPL-3.0-or-later
//! Graph builder that emits the op forms valid for a given ONNX opset.
use crate::proto::{Attr, FLOAT, INT64, Node, Tensor};

pub struct Graph {
    pub opset: i64,
    pub nodes: Vec<Node>,
    pub inits: Vec<Tensor>,
    n: usize,
}

impl Graph {
    pub fn new(opset: i64) -> Self {
        Self { opset, nodes: Vec::new(), inits: Vec::new(), n: 0 }
    }

    fn fresh(&mut self, base: &str) -> String {
        self.n += 1;
        format!("{base}_{}", self.n)
    }

    pub fn f32_init(&mut self, base: &str, dims: &[usize], data: &[f32]) -> String {
        let name = self.fresh(base);
        self.inits.push(Tensor {
            name: name.clone(),
            dims: dims.iter().map(|&d| d as i64).collect(),
            dtype: FLOAT,
            raw: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        name
    }

    pub fn i64_init(&mut self, base: &str, data: &[i64]) -> String {
        let name = self.fresh(base);
        self.inits.push(Tensor {
            name: name.clone(),
            dims: vec![data.len() as i64],
            dtype: INT64,
            raw: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
        name
    }

    fn node(&mut self, op: &str, inputs: Vec<String>, n_out: usize, attrs: Vec<(&str, Attr)>) -> Vec<String> {
        let name = self.fresh(&op.to_lowercase());
        let outputs: Vec<String> = (0..n_out).map(|i| format!("{name}_o{i}")).collect();
        self.nodes.push(Node {
            op: op.to_string(),
            name,
            inputs,
            outputs: outputs.clone(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        });
        outputs
    }

    fn one(&mut self, op: &str, inputs: Vec<String>, attrs: Vec<(&str, Attr)>) -> String {
        self.node(op, inputs, 1, attrs).remove(0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv(&mut self, x: &str, w: String, b: String, k: [usize; 2], stride: [usize; 2], pad: [usize; 2], group: usize) -> String {
        self.one(
            "Conv",
            vec![x.into(), w, b],
            vec![
                ("kernel_shape", Attr::Ints(vec![k[0] as i64, k[1] as i64])),
                ("strides", Attr::Ints(vec![stride[0] as i64, stride[1] as i64])),
                ("pads", Attr::Ints(vec![pad[0] as i64, pad[1] as i64, pad[0] as i64, pad[1] as i64])),
                ("dilations", Attr::Ints(vec![1, 1])),
                ("group", Attr::Int(group as i64)),
            ],
        )
    }

    pub fn sigmoid(&mut self, x: &str) -> String {
        self.one("Sigmoid", vec![x.into()], vec![])
    }
    pub fn mul(&mut self, a: &str, b: &str) -> String {
        self.one("Mul", vec![a.into(), b.into()], vec![])
    }
    pub fn add(&mut self, a: &str, b: &str) -> String {
        self.one("Add", vec![a.into(), b.into()], vec![])
    }
    pub fn sub(&mut self, a: &str, b: &str) -> String {
        self.one("Sub", vec![a.into(), b.into()], vec![])
    }
    pub fn matmul(&mut self, a: &str, b: &str) -> String {
        self.one("MatMul", vec![a.into(), b.into()], vec![])
    }

    /// SiLU as `x * sigmoid(x)` (the SiLU op itself only exists from opset 22 on... nowhere earlier).
    pub fn silu(&mut self, x: &str) -> String {
        let s = self.sigmoid(x);
        self.mul(x, &s)
    }

    pub fn concat(&mut self, xs: Vec<String>, axis: i64) -> String {
        self.one("Concat", xs, vec![("axis", Attr::Int(axis))])
    }

    pub fn reshape(&mut self, x: &str, shape: &[i64]) -> String {
        let s = self.i64_init("shape", shape);
        self.one("Reshape", vec![x.into(), s], vec![])
    }

    pub fn transpose(&mut self, x: &str, perm: &[i64]) -> String {
        self.one("Transpose", vec![x.into()], vec![("perm", Attr::Ints(perm.to_vec()))])
    }

    /// Softmax over the last axis of a tensor of rank `rank`. Opset <13 flattens dims from `axis`, which
    /// for the last axis is the same thing as a per-axis softmax.
    pub fn softmax_last(&mut self, x: &str, rank: usize) -> String {
        self.one("Softmax", vec![x.into()], vec![("axis", Attr::Int(rank as i64 - 1))])
    }

    pub fn maxpool(&mut self, x: &str, k: usize) -> String {
        self.one(
            "MaxPool",
            vec![x.into()],
            vec![
                ("kernel_shape", Attr::Ints(vec![k as i64; 2])),
                ("strides", Attr::Ints(vec![1, 1])),
                ("pads", Attr::Ints(vec![(k / 2) as i64; 4])),
            ],
        )
    }

    /// Nearest-neighbour 2x upsample with torch semantics (asymmetric, floor).
    pub fn upsample2x(&mut self, x: &str) -> String {
        let scales = self.f32_init("scales", &[4], &[1.0, 1.0, 2.0, 2.0]);
        // `roi` is a required input before opset 13; an empty tensor is valid in every opset.
        let roi = self.f32_init("roi", &[0], &[]);
        self.one(
            "Resize",
            vec![x.into(), roi, scales],
            vec![
                ("mode", Attr::Str("nearest".into())),
                ("coordinate_transformation_mode", Attr::Str("asymmetric".into())),
                ("nearest_mode", Attr::Str("floor".into())),
            ],
        )
    }

    /// Split `x` along `axis` into pieces of the given sizes. The sizes moved from an attribute to an input in opset 13.
    pub fn split(&mut self, x: &str, sizes: &[usize], axis: i64) -> Vec<String> {
        let sz: Vec<i64> = sizes.iter().map(|&s| s as i64).collect();
        if self.opset >= 13 {
            let s = self.i64_init("split", &sz);
            self.node("Split", vec![x.into(), s], sizes.len(), vec![("axis", Attr::Int(axis))])
        } else {
            self.node("Split", vec![x.into()], sizes.len(), vec![("axis", Attr::Int(axis)), ("split", Attr::Ints(sz))])
        }
    }
}
