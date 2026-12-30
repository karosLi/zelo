pub mod egraph;
pub mod loop_closed_form;
pub mod partial_eval;
pub mod pure_eval;
pub mod static_regex;
pub mod vec_fusion;

use zelo_syntax::hir::HirProgram;

#[derive(Debug, Clone, Default)]
pub struct OptStats {
    pub egraph_rewrites: usize,
    pub specialized_functions: usize,
    pub unrolled_loops: usize,
    pub dead_branches_eliminated: usize,
    pub fused_vec_allocs: usize,
    pub closed_form_loops: usize,
    pub static_regex_dfas: usize,
}

/// Runs the Zelo mid-end optimizer with configurable algebraic/closed-form passes.
/// - Always runs `partial_eval`, `static_regex`, and `egraph`.
/// - Runs `vec_fusion` only when `allow_alg_opt` is true.
/// - Runs `loop_closed_form` only when `allow_closed_form && allow_alg_opt` is true.
pub fn optimize_program_with_flags(
    prog: &mut HirProgram,
    allow_closed_form: bool,
    allow_alg_opt: bool,
) -> OptStats {
    let mut stats = OptStats::default();
    partial_eval::run_partial_evaluation(prog, &mut stats);
    static_regex::run_static_regex_dfa(prog, &mut stats);
    if allow_alg_opt {
        vec_fusion::run_vec_fusion(prog, &mut stats);
    }
    if allow_closed_form && allow_alg_opt {
        loop_closed_form::run_loop_closed_form(prog, &mut stats);
    }
    egraph::run_egraph_pass_with_opts(prog, &mut stats, allow_alg_opt);
    stats
}

/// Runs the full Zelo mid-end optimizer:
/// 1. Open-program partial evaluation (`@specialize` specialization + static loop unrolling + dead-branch elimination)
/// 2. Compile-time static regex DFA codegen (`static_regex`)
/// 3. Non-escaping `Vec<T>` producer-consumer loop fusion (`vec_fusion`)
/// 4. Tail-call loop normalization & O(1)/O(log N)/O(log M) affine/modular closed-form rewriting (`loop_closed_form`)
/// 5. E-Graph equality saturation & cost-guided extraction across all functions
pub fn optimize_program(prog: &mut HirProgram) -> OptStats {
    optimize_program_with_flags(prog, true, true)
}

/// Same as `optimize_program`, except skips C-runtime closed-form intrinsics so Direct ARM64
/// `--dev` builds remain 100% self-contained with zero LLVM/C fallback.
pub fn optimize_program_no_closed_form(prog: &mut HirProgram) -> OptStats {
    optimize_program_with_flags(prog, false, true)
}
