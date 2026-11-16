// SPDX-License-Identifier: AGPL-3.0-or-later
//! Structural checks of the emitted ONNX. Numerical checks against Ultralytics/ONNX Runtime live in
//! scripts/verify_onnx.py.
use burn::prelude::*;
use yolo_core::{Yolo, YoloConfig};
use yolo_export::{ExportOptions, export_onnx};

/// Minimal protobuf wire reader: yields `(field, value)` where value is a varint or a length-delimited slice.
enum V<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

fn fields(mut b: &[u8]) -> Vec<(u32, V<'_>)> {
    fn varint(b: &mut &[u8]) -> u64 {
        let (mut v, mut s) = (0u64, 0);
        loop {
            let x = b[0];
            *b = &b[1..];
            v |= ((x & 0x7f) as u64) << s;
            if x & 0x80 == 0 {
                return v;
            }
            s += 7;
        }
    }
    let mut out = Vec::new();
    while !b.is_empty() {
        let t = varint(&mut b);
        let (f, w) = ((t >> 3) as u32, t & 7);
        match w {
            0 => out.push((f, V::Int(varint(&mut b)))),
            2 => {
                let n = varint(&mut b) as usize;
                out.push((f, V::Bytes(&b[..n])));
                b = &b[n..];
            }
            5 => b = &b[4..],
            _ => panic!("unexpected wire type {w}"),
        }
    }
    out
}

struct NodeInfo {
    op: String,
    n_inputs: usize,
    attrs: Vec<String>,
}

struct Parsed {
    ir: u64,
    opset: u64,
    nodes: Vec<NodeInfo>,
    input_dims: Vec<Vec<String>>, // per graph input: "N" fixed or symbol name
}

fn parse(bytes: &[u8]) -> Parsed {
    let (mut ir, mut opset, mut nodes, mut input_dims) = (0, 0, Vec::new(), Vec::new());
    for (f, v) in fields(bytes) {
        match (f, v) {
            (1, V::Int(i)) => ir = i,
            (8, V::Bytes(b)) => {
                for (f, v) in fields(b) {
                    if let (2, V::Int(i)) = (f, v) {
                        opset = i;
                    }
                }
            }
            (7, V::Bytes(g)) => {
                for (f, v) in fields(g) {
                    match (f, v) {
                        (1, V::Bytes(n)) => {
                            let (mut op, mut n_inputs, mut attrs) = (String::new(), 0, Vec::new());
                            for (f, v) in fields(n) {
                                match (f, v) {
                                    (1, V::Bytes(_)) => n_inputs += 1,
                                    (4, V::Bytes(b)) => op = String::from_utf8(b.to_vec()).unwrap(),
                                    (5, V::Bytes(a)) => {
                                        for (f, v) in fields(a) {
                                            if let (1, V::Bytes(name)) = (f, v) {
                                                attrs.push(String::from_utf8(name.to_vec()).unwrap());
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            nodes.push(NodeInfo { op, n_inputs, attrs });
                        }
                        (11, V::Bytes(vi)) => {
                            // ValueInfo -> type(2) -> tensor_type(1) -> shape(2) -> dim(1)*
                            let mut dims = Vec::new();
                            for (f, v) in fields(vi) {
                                if let (2, V::Bytes(ty)) = (f, v) {
                                    for (_, v) in fields(ty) {
                                        if let V::Bytes(t) = v {
                                            for (f, v) in fields(t) {
                                                if let (2, V::Bytes(shape)) = (f, v) {
                                                    for (_, v) in fields(shape) {
                                                        if let V::Bytes(d) = v {
                                                            for (f, v) in fields(d) {
                                                                match (f, v) {
                                                                    (1, V::Int(i)) => dims.push(i.to_string()),
                                                                    (2, V::Bytes(s)) => dims.push(String::from_utf8(s.to_vec()).unwrap()),
                                                                    _ => {}
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            input_dims.push(dims);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Parsed { ir, opset, nodes, input_dims }
}

fn model(name: &str) -> Yolo {
    Yolo::new(YoloConfig::parse(name, 4).unwrap(), &Device::vulkan(Default::default()))
}

fn ops<'a>(p: &'a Parsed, op: &str) -> Vec<&'a NodeInfo> {
    p.nodes.iter().filter(|n| n.op == op).collect()
}

#[test]
fn rejects_unsupported_opset_and_size() {
    let y = model("v8n");
    assert!(export_onnx(&y, &ExportOptions::new(64, 10)).is_err());
    assert!(export_onnx(&y, &ExportOptions::new(64, 25)).is_err());
    assert!(export_onnx(&y, &ExportOptions::new(100, 17)).is_err());
}

#[test]
fn split_form_and_ir_version_follow_the_opset() {
    let y = model("v8n");
    let old = parse(&export_onnx(&y, &ExportOptions::new(64, 11)).unwrap());
    let new = parse(&export_onnx(&y, &ExportOptions::new(64, 18)).unwrap());
    assert_eq!((old.opset, old.ir), (11, 6));
    assert_eq!((new.opset, new.ir), (18, 8));
    // opset < 13: Split sizes are an attribute and the node has one input; from 13 they are a second input.
    for n in ops(&old, "Split") {
        assert_eq!((n.n_inputs, n.attrs.contains(&"split".to_string())), (1, true));
    }
    for n in ops(&new, "Split") {
        assert_eq!((n.n_inputs, n.attrs.contains(&"split".to_string())), (2, false));
    }
    assert!(!ops(&old, "Split").is_empty());
}

#[test]
fn resize_always_carries_a_roi_input() {
    let p = parse(&export_onnx(&model("v8n"), &ExportOptions::new(64, 11)).unwrap());
    let r = ops(&p, "Resize");
    assert_eq!(r.len(), 2);
    assert!(r.iter().all(|n| n.n_inputs == 3));
}

#[test]
fn v8_only_uses_matmul_and_softmax_for_dfl() {
    let p = parse(&export_onnx(&model("v8n"), &ExportOptions::new(64, 17)).unwrap());
    assert_eq!((ops(&p, "MatMul").len(), ops(&p, "Softmax").len()), (1, 1));
    // Ultralytics v8n has 64 Conv2d; one is the fixed DFL projection, which is a MatMul here.
    assert_eq!(ops(&p, "Conv").len(), 63);
}

#[test]
fn v11_has_attention_and_dynamic_batch_is_symbolic() {
    let y = model("v11n");
    let mut o = ExportOptions::new(64, 17);
    o.dynamic_batch = true;
    let dynamic = parse(&export_onnx(&y, &o).unwrap());
    // DFL (1 matmul + 1 softmax) plus one attention (2 matmul + 1 softmax) in C2PSA
    assert_eq!((ops(&dynamic, "MatMul").len(), ops(&dynamic, "Softmax").len()), (3, 2));
    assert_eq!(dynamic.input_dims[0], ["batch", "3", "64", "64"]);
    let fixed = parse(&export_onnx(&y, &ExportOptions::new(64, 17)).unwrap());
    assert_eq!(fixed.input_dims[0], ["1", "3", "64", "64"]);
    // Ultralytics v11n has 88 Conv2d, again minus the DFL projection.
    assert_eq!(ops(&fixed, "Conv").len(), 87);
}
