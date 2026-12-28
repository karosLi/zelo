pub mod egraph;
pub mod partial_eval;
pub mod pure_eval;

use zelo_syntax::hir::HirProgram;

#[derive(Debug, Clone, Default)]
pub struct OptStats {
    pub egraph_rewrites: usize,
    pub specialized_functions: usize,
    pub unrolled_loops: usize,
    pub dead_branches_eliminated: usize,
}

/// Runs the full Zelo mid-end optimizer:
/// 1. Open-program partial evaluation (`@specialize` specialization + static loop unrolling + dead-branch elimination)
/// 2. E-Graph equality saturation & cost-guided extraction across all functions
pub fn optimize_program(prog: &mut HirProgram) -> OptStats {
    let mut stats = OptStats::default();
    partial_eval::run_partial_evaluation(prog, &mut stats);
    egraph::run_egraph_pass(prog, &mut stats);
    stats
}
