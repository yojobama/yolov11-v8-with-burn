//! The candidate the many-rows and few-rows autotunes race a float routine as
//! ([`MatmulTuneCandidate`]).

use super::base::MatmulProduct;
use crate::tune::{Arithmetic, CandidatePriority, Predictor, TuneCandidate};
use cubek::matmul::kernels::plan::MatmulCall;
use cubek::matmul::kernels::{
    MatmulBlueprint, MatmulRoutine, MatmulRoutineCandidate, MatmulRoutinePrepared,
    MatmulRoutineProblem, MatmulTuneKey,
};
use cubek::microkernel::matmul::MatmulMicrokernel;
use cubek::std::routine::Routine;

/// One candidate of a matmul autotune: a float routine at one of its settings, prepared for the
/// device the autotune is built for.
///
/// Its priority is its routine's estimate timed at the device's peaks, against the product's
/// roofline ([`Predictor::predict_priority`]).
#[derive(Debug, Clone)]
pub(super) struct MatmulTuneCandidate<R: Routine> {
    candidate: MatmulRoutineCandidate<R>,
    predictor: Predictor,
}

/// Local patch (burn-test): time the matmul tuner spends planning (listing, estimating, preparing candidates),
/// printed with `CUBECL_COMPILE_STATS=1`.
pub(crate) mod plan_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static LIST_NS: AtomicU64 = AtomicU64::new(0);
    pub static PRIORITY_NS: AtomicU64 = AtomicU64::new(0);
    pub static BLUEPRINT_NS: AtomicU64 = AtomicU64::new(0);
    pub static CALLS: AtomicU64 = AtomicU64::new(0);
    pub static BY_ROUTINE: std::sync::Mutex<Vec<(&'static str, u64, u64)>> = std::sync::Mutex::new(Vec::new());
    pub static THREADS: std::sync::Mutex<Vec<std::thread::ThreadId>> = std::sync::Mutex::new(Vec::new());
    pub fn add_for(name: &'static str, started: std::time::Instant) {
        let ns = started.elapsed().as_nanos() as u64;
        {
            let mut t = BY_ROUTINE.lock().unwrap();
            match t.iter_mut().find(|e| e.0 == name) {
                Some(e) => { e.1 += 1; e.2 += ns; }
                None => t.push((name, 1, ns)),
            }
            let id = std::thread::current().id();
            let mut th = THREADS.lock().unwrap();
            if !th.contains(&id) { th.push(id); }
        }
        add(&PRIORITY_NS, started);
    }
    pub fn add(counter: &AtomicU64, started: std::time::Instant) {
        counter.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        if CALLS.fetch_add(1, Relaxed) % 5000 == 4999 && std::env::var_os("CUBECL_COMPILE_STATS").is_some() {
            eprintln!(
                "[matmul plan] list {:.2} s, priority {:.2} s, blueprint {:.2} s (summed, {} calls)",
                LIST_NS.load(Relaxed) as f64 / 1e9,
                PRIORITY_NS.load(Relaxed) as f64 / 1e9,
                BLUEPRINT_NS.load(Relaxed) as f64 / 1e9,
                CALLS.load(Relaxed)
            );
            let t = BY_ROUTINE.lock().unwrap();
            let mut v: Vec<_> = t.iter().collect();
            v.sort_by_key(|e| std::cmp::Reverse(e.2));
            for e in v.iter().take(6) {
                eprintln!("[matmul plan]   {:>8.2} s  {:>5} calls  {}", e.2 as f64 / 1e9, e.1, e.0.rsplit("::").next().unwrap_or(e.0));
            }
            eprintln!("[matmul plan]   threads that estimated: {}", THREADS.lock().unwrap().len());
        }
    }
}

/// Local patch (burn-test): `CUBECL_TUNE_SKIP=Token,Token` drops every candidate routine whose type name contains a
/// token (e.g. `CubeStaged`, `HypercubeLastArrival`), before it is listed, estimated or prepared.
fn routine_skipped<R>() -> bool {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let name = std::any::type_name::<R>();
    LIST.get_or_init(|| std::env::var("CUBECL_TUNE_SKIP").map(|v| v.split(',').map(str::to_string).collect()).unwrap_or_default())
        .iter()
        .any(|t| !t.is_empty() && name.contains(t.as_str()))
}

impl<R: Routine + Copy> MatmulTuneCandidate<R> {
    /// Every setting `routine` lists on `predictor`'s device, its default first.
    pub(super) fn list(routine: R, predictor: &Predictor) -> Vec<Self> {
        if routine_skipped::<R>() {
            return Vec::new();
        }
        let started = std::time::Instant::now();
        let listed = Self::list_all(routine, predictor);
        plan_stats::add(&plan_stats::LIST_NS, started);
        listed
    }

    fn list_all(routine: R, predictor: &Predictor) -> Vec<Self> {
        MatmulRoutineCandidate::list(routine, predictor.hardware())
            .into_iter()
            .map(|candidate| Self {
                candidate,
                predictor: predictor.clone(),
            })
            .collect()
    }

    /// `call`'s product by the routine at its setting ([`MatmulRoutineCandidate::launch`]).
    pub(super) fn launch<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulCall,
    ) -> Result<MatmulProduct, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        let client = call.client.clone();
        self.candidate
            .launch(call)
            .map(|handle| MatmulProduct { client, handle })
    }
}

impl<R, M: MatmulMicrokernel, SM: PartialEq> TuneCandidate for MatmulTuneCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>,
{
    type Strategy = R::Settings;
    type Key = MatmulTuneKey;
    type Blueprint = MatmulRoutinePrepared<M, SM>;

    fn strategy(&self) -> &R::Settings {
        self.candidate.settings()
    }

    /// Its estimate timed at the device's peaks, on the largest matrix instruction the device
    /// offers the product's element where it runs on one; last on a packed key, which a float
    /// routine declines before compiling anything.
    fn priority(&self, key: &MatmulTuneKey) -> CandidatePriority {
        if key.is_packed() {
            return CandidatePriority::LAST;
        }
        let started = std::time::Instant::now();
        let shape = key.shape();
        let priority = self.predictor.predict_priority::<R>(
            &MatmulRoutineProblem::from(&shape),
            self.candidate.settings(),
            Arithmetic::product(self.predictor.hardware(), shape.elem),
        );
        plan_stats::add_for(std::any::type_name::<R>(), started);
        priority
    }

    fn blueprint(&self, key: &MatmulTuneKey) -> Option<MatmulRoutinePrepared<M, SM>> {
        let started = std::time::Instant::now();
        let prepared = self.candidate.prepared(key);
        plan_stats::add(&plan_stats::BLUEPRINT_NS, started);
        prepared
    }
}
