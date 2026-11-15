// SPDX-License-Identifier: AGPL-3.0-or-later
//! Minimal protobuf encoder for the handful of ONNX messages we emit (wire format only).

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn tag(out: &mut Vec<u8>, field: u32, wire: u8) {
    varint(out, ((field as u64) << 3) | wire as u64);
}

fn put_varint(out: &mut Vec<u8>, field: u32, v: i64) {
    tag(out, field, 0);
    varint(out, v as u64);
}

fn put_bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    tag(out, field, 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn put_str(out: &mut Vec<u8>, field: u32, s: &str) {
    put_bytes(out, field, s.as_bytes());
}

#[derive(Clone, Debug)]
pub enum Attr {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    Str(String),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, Attr)>,
}

impl Node {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for i in &self.inputs {
            put_str(&mut o, 1, i);
        }
        for i in &self.outputs {
            put_str(&mut o, 2, i);
        }
        put_str(&mut o, 3, &self.name);
        put_str(&mut o, 4, &self.op);
        for (name, a) in &self.attrs {
            let mut at = Vec::new();
            put_str(&mut at, 1, name);
            match a {
                Attr::Float(f) => {
                    tag(&mut at, 2, 5);
                    at.extend_from_slice(&f.to_le_bytes());
                    put_varint(&mut at, 20, 1);
                }
                Attr::Int(i) => {
                    put_varint(&mut at, 3, *i);
                    put_varint(&mut at, 20, 2);
                }
                Attr::Str(s) => {
                    put_str(&mut at, 4, s);
                    put_varint(&mut at, 20, 3);
                }
                Attr::Ints(v) => {
                    for i in v {
                        put_varint(&mut at, 8, *i);
                    }
                    put_varint(&mut at, 20, 7);
                }
            }
            put_bytes(&mut o, 5, &at);
        }
        o
    }
}

pub const FLOAT: i32 = 1;
pub const INT64: i32 = 7;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<i64>,
    pub dtype: i32,
    pub raw: Vec<u8>,
}

impl Tensor {
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        for d in &self.dims {
            put_varint(&mut o, 1, *d);
        }
        put_varint(&mut o, 2, self.dtype as i64);
        put_str(&mut o, 8, &self.name);
        put_bytes(&mut o, 9, &self.raw);
        o
    }
}

#[derive(Clone, Debug)]
pub enum Dim {
    Fixed(i64),
    Sym(String),
}

#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub name: String,
    pub dtype: i32,
    pub dims: Vec<Dim>,
}

impl ValueInfo {
    pub fn encode(&self) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in &self.dims {
            let mut dm = Vec::new();
            match d {
                Dim::Fixed(v) => put_varint(&mut dm, 1, *v),
                Dim::Sym(s) => put_str(&mut dm, 2, s),
            }
            put_bytes(&mut shape, 1, &dm);
        }
        let mut tensor = Vec::new();
        put_varint(&mut tensor, 1, self.dtype as i64);
        put_bytes(&mut tensor, 2, &shape);
        let mut ty = Vec::new();
        put_bytes(&mut ty, 1, &tensor);
        let mut o = Vec::new();
        put_str(&mut o, 1, &self.name);
        put_bytes(&mut o, 2, &ty);
        o
    }
}

pub struct Model {
    pub ir_version: i64,
    pub opset: i64,
    pub producer: String,
    pub graph_name: String,
    pub nodes: Vec<Node>,
    pub initializers: Vec<Tensor>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
}

impl Model {
    pub fn encode(&self) -> Vec<u8> {
        let mut g = Vec::new();
        for n in &self.nodes {
            put_bytes(&mut g, 1, &n.encode());
        }
        put_str(&mut g, 2, &self.graph_name);
        for t in &self.initializers {
            put_bytes(&mut g, 5, &t.encode());
        }
        for i in &self.inputs {
            put_bytes(&mut g, 11, &i.encode());
        }
        for o in &self.outputs {
            put_bytes(&mut g, 12, &o.encode());
        }
        let mut m = Vec::new();
        put_varint(&mut m, 1, self.ir_version);
        put_str(&mut m, 2, &self.producer);
        let mut ops = Vec::new();
        put_str(&mut ops, 1, "");
        put_varint(&mut ops, 2, self.opset);
        put_bytes(&mut m, 8, &ops);
        put_bytes(&mut m, 7, &g);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_encoding() {
        let mut o = Vec::new();
        varint(&mut o, 300);
        assert_eq!(o, [0xAC, 0x02]);
        let mut o = Vec::new();
        varint(&mut o, 1);
        assert_eq!(o, [1]);
    }

    #[test]
    fn negative_int_is_ten_bytes() {
        let mut o = Vec::new();
        put_varint(&mut o, 3, -1);
        assert_eq!(o.len(), 1 + 10);
    }
}
