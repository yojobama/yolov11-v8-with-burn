use burn_onnx::ModelGen;

fn main() {
    let dir = std::env::var("BENCH_ARTIFACTS").unwrap_or_else(|_| "/tmp/burn-artifacts/bench".into());
    println!("cargo:rerun-if-env-changed=BENCH_ARTIFACTS");
    println!("cargo:rerun-if-changed=build.rs");
    let mut gen_ = ModelGen::new();
    for name in ["resnet50", "mobilenet_v2"] {
        for batch in [1, 32] {
            let path = format!("{dir}/{name}_b{batch}.onnx");
            println!("cargo:rerun-if-changed={path}");
            gen_.input(&path);
        }
    }
    gen_.out_dir("model/").run_from_script();
}
