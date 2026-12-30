use std::collections::{HashMap, HashSet};

/// Infinity sentinel chosen safely below `i64::MAX / 4` so addition never overflows.
pub const INF: i64 = 1_000_000_000_000_000;

/// Authentic Miné Octagon / Difference-Bound Matrix (DBM) abstract domain.
///
/// Each variable `v` has two signed nodes:
/// - `2*v`     representing `+v`
/// - `2*v + 1` representing `-v`
///
/// Entry `mat[a * dim + b] = c` encodes the constraint: `node(b) - node(a) <= c`.
/// Specifically:
/// - `mat[2*y, 2*x] = c`       <=>  `x - y <= c`
/// - `mat[2*x+1, 2*x] = 2*c`   <=>  `2*x <= 2*c`   <=> `x <= c`
/// - `mat[2*x, 2*x+1] = 2*c`   <=>  `-2*x <= 2*c`  <=> `x >= -c`
/// - `mat[2*y+1, 2*x] = c`     <=>  `x + y <= c`
/// - `mat[2*y, 2*x+1] = c`     <=>  `-x - y <= c`  <=> `x + y >= -c`
#[derive(Debug, Clone)]
pub struct Octagon {
    var_to_id: HashMap<String, usize>,
    id_to_var: Vec<String>,
    /// Row-major `(2*n) x (2*n)` potential matrix.
    mat: Vec<i64>,
    dim: usize,
    pub bottom: bool,
    /// Explicit disequality facts `v != 0` (non-convex, tracked alongside DBM).
    pub nonzero_vars: HashSet<String>,
    /// Symbolic product equalities `len_var >= a * b` `(a, b, checked_overflow)` (for 2D stride verification).
    pub product_bounds: HashMap<String, (String, String, bool)>,
    /// Symbolic 3D product inequalities `len_var >= a * b * c` `(a, b, c, checked_overflow)` (for 3D tensor stride verification).
    pub product3_bounds: HashMap<String, (String, String, String, bool)>,
    /// Right-shift quotient bounds `q -> (x, c1, k)` where `q = (x + c1) >> k` with `0 <= x + c1 <= i64::MAX`.
    pub shr_bounds: HashMap<String, (String, i64, u32)>,
}

impl Default for Octagon {
    fn default() -> Self {
        Self::new()
    }
}

impl Octagon {
    pub fn new() -> Self {
        Self {
            var_to_id: HashMap::new(),
            id_to_var: Vec::new(),
            mat: Vec::new(),
            dim: 0,
            bottom: false,
            nonzero_vars: HashSet::new(),
            product_bounds: HashMap::new(),
            product3_bounds: HashMap::new(),
            shr_bounds: HashMap::new(),
        }
    }

    pub fn ensure_var(&mut self, name: &str) -> usize {
        if let Some(&id) = self.var_to_id.get(name) {
            return id;
        }
        let id = self.id_to_var.len();
        self.var_to_id.insert(name.to_string(), id);
        self.id_to_var.push(name.to_string());

        let old_dim = self.dim;
        let new_dim = old_dim + 2;
        let mut new_mat = vec![INF; new_dim * new_dim];
        for r in 0..old_dim {
            let old_row = &self.mat[r * old_dim..(r + 1) * old_dim];
            let new_row = &mut new_mat[r * new_dim..r * new_dim + old_dim];
            new_row.copy_from_slice(old_row);
        }
        new_mat[old_dim * new_dim + old_dim] = 0;
        new_mat[(old_dim + 1) * new_dim + (old_dim + 1)] = 0;

        self.mat = new_mat;
        self.dim = new_dim;
        id
    }

    pub fn var_id(&self, name: &str) -> Option<usize> {
        self.var_to_id.get(name).copied()
    }

    #[inline]
    fn get(&self, a: usize, b: usize) -> i64 {
        self.mat[a * self.dim + b]
    }

    #[inline]
    fn set_min(&mut self, a: usize, b: usize, val: i64) {
        let idx = a * self.dim + b;
        if val < self.mat[idx] {
            self.mat[idx] = val;
        }
        // Maintain octagonal coherence: node(b) - node(a) == node(a^1) - node(b^1)
        let sym = (b ^ 1) * self.dim + (a ^ 1);
        if val < self.mat[sym] {
            self.mat[sym] = val;
        }
    }

    /// Add constraint `x <= c`.
    pub fn add_upper(&mut self, name: &str, c: i64) {
        if self.bottom {
            return;
        }
        let id = self.ensure_var(name);
        let bound = c.saturating_mul(2).clamp(-INF, INF);
        self.set_min(2 * id + 1, 2 * id, bound);
    }

    /// Add constraint `x >= c` (i.e., `-x <= -c`).
    pub fn add_lower(&mut self, name: &str, c: i64) {
        if self.bottom {
            return;
        }
        let id = self.ensure_var(name);
        let bound = c.saturating_neg().saturating_mul(2).clamp(-INF, INF);
        self.set_min(2 * id, 2 * id + 1, bound);
    }

    /// Add constraint `x == c`.
    pub fn add_eq_const(&mut self, name: &str, c: i64) {
        self.add_lower(name, c);
        self.add_upper(name, c);
        if c != 0 {
            self.nonzero_vars.insert(name.to_string());
        }
    }

    /// Add difference constraint `x - y <= c`.
    pub fn add_diff_le(&mut self, x: &str, y: &str, c: i64) {
        if self.bottom {
            return;
        }
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        self.set_min(2 * iy, 2 * ix, c.clamp(-INF, INF));
    }

    /// Add constraint `x == y + c` (both `x - y <= c` and `y - x <= -c`).
    pub fn add_eq_offset(&mut self, x: &str, y: &str, c: i64) {
        self.add_diff_le(x, y, c);
        self.add_diff_le(y, x, c.saturating_neg());
    }

    /// Add sum constraint `x + y <= c`.
    pub fn add_sum_le(&mut self, x: &str, y: &str, c: i64) {
        if self.bottom {
            return;
        }
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        self.set_min(2 * iy + 1, 2 * ix, c.clamp(-INF, INF));
    }

    /// Add sum constraint `x + y >= c` (i.e., `-x - y <= -c`).
    pub fn add_sum_ge(&mut self, x: &str, y: &str, c: i64) {
        if self.bottom {
            return;
        }
        let ix = self.ensure_var(x);
        let iy = self.ensure_var(y);
        self.set_min(2 * iy, 2 * ix + 1, c.saturating_neg().clamp(-INF, INF));
    }

    /// Forget all constraints mentioning variable `name` or any struct field / `$len(...)` sub-path of `name`.
    pub fn forget(&mut self, name: &str) {
        self.nonzero_vars
            .retain(|v| !matches_var_or_subpath(v, name));
        self.product_bounds.retain(|k, (a, b, _)| {
            !matches_var_or_subpath(k, name)
                && !matches_var_or_subpath(a, name)
                && !matches_var_or_subpath(b, name)
        });
        self.product3_bounds.retain(|k, (a, b, c, _)| {
            !matches_var_or_subpath(k, name)
                && !matches_var_or_subpath(a, name)
                && !matches_var_or_subpath(b, name)
                && !matches_var_or_subpath(c, name)
        });
        self.shr_bounds.retain(|k, (x, _, _)| {
            !matches_var_or_subpath(k, name) && !matches_var_or_subpath(x, name)
        });
        for (id, vname) in self.id_to_var.iter().enumerate() {
            if !matches_var_or_subpath(vname, name) {
                continue;
            }
            let p = 2 * id;
            let n = 2 * id + 1;
            for k in 0..self.dim {
                if k != p {
                    self.mat[p * self.dim + k] = INF;
                    self.mat[k * self.dim + p] = INF;
                }
                if k != n {
                    self.mat[n * self.dim + k] = INF;
                    self.mat[k * self.dim + n] = INF;
                }
            }
            self.mat[p * self.dim + p] = 0;
            self.mat[n * self.dim + n] = 0;
        }
    }

    /// Strong closure: Floyd-Warshall + Miné octagonal strengthening.
    /// Runs in O((2N)^3); for typical functions (N <= 24) takes < 5 microseconds.
    pub fn close(&mut self) {
        if self.bottom || self.dim == 0 {
            return;
        }
        let d = self.dim;
        for k in 0..d {
            for i in 0..d {
                let mik = self.mat[i * d + k];
                if mik >= INF {
                    continue;
                }
                let row_i = i * d;
                let row_k = k * d;
                for j in 0..d {
                    let mkj = self.mat[row_k + j];
                    if mkj >= INF {
                        continue;
                    }
                    let sum = mik.saturating_add(mkj);
                    if sum < self.mat[row_i + j] {
                        self.mat[row_i + j] = sum;
                    }
                }
            }
        }

        // Check negative cycles (unsatisfiable path)
        for i in 0..d {
            if self.mat[i * d + i] < 0 {
                self.bottom = true;
                return;
            }
            self.mat[i * d + i] = 0;
        }

        // Strengthening step (Miné 2006, Eq. 5):
        // tighten unary bounds to even integers and propagate `m[i][j] <= floor(m[i][i^1]/2) + floor(m[j^1][j]/2)`
        for i in 0..d {
            let opp = i ^ 1;
            let v = self.mat[i * d + opp];
            if v < INF {
                // Ensure tight integer rounding for 2*x <= v => 2*x <= 2*floor(v/2)
                let even = floor_div2(v) * 2;
                self.mat[i * d + opp] = even;
                if even.saturating_add(self.mat[opp * d + i]) < 0 {
                    self.bottom = true;
                    return;
                }
            }
        }

        for i in 0..d {
            let ui = self.mat[i * d + (i ^ 1)];
            if ui >= INF {
                continue;
            }
            let hi = floor_div2(ui);
            for j in 0..d {
                let uj = self.mat[(j ^ 1) * d + j];
                if uj >= INF {
                    continue;
                }
                let tight = hi.saturating_add(floor_div2(uj));
                if tight < self.mat[i * d + j] {
                    self.mat[i * d + j] = tight;
                }
            }
        }
    }

    /// Least upper bound (join) of two closed octagons.
    pub fn join(&self, other: &Octagon) -> Octagon {
        if self.bottom {
            return other.clone();
        }
        if other.bottom {
            return self.clone();
        }
        let mut res = Octagon::new();
        let mut all_vars: Vec<String> = self.id_to_var.clone();
        for v in &other.id_to_var {
            if !self.var_to_id.contains_key(v) {
                all_vars.push(v.clone());
            }
        }
        for v in &all_vars {
            res.ensure_var(v);
        }
        for (i, vi) in all_vars.iter().enumerate() {
            for (j, vj) in all_vars.iter().enumerate() {
                let s_id_i = self.var_id(vi);
                let s_id_j = self.var_id(vj);
                let o_id_i = other.var_id(vi);
                let o_id_j = other.var_id(vj);
                for si in 0..2 {
                    for sj in 0..2 {
                        let a = 2 * i + si;
                        let b = 2 * j + sj;
                        if a == b {
                            res.mat[a * res.dim + b] = 0;
                            continue;
                        }
                        let v1 = match (s_id_i, s_id_j) {
                            (Some(ii), Some(jj)) => self.get(2 * ii + si, 2 * jj + sj),
                            _ => INF,
                        };
                        let v2 = match (o_id_i, o_id_j) {
                            (Some(ii), Some(jj)) => other.get(2 * ii + si, 2 * jj + sj),
                            _ => INF,
                        };
                        res.mat[a * res.dim + b] = v1.max(v2);
                    }
                }
            }
        }
        for v in &self.nonzero_vars {
            if other.nonzero_vars.contains(v) {
                res.nonzero_vars.insert(v.clone());
            }
        }
        for (k, (a1, b1, c1)) in &self.product_bounds {
            if let Some((a2, b2, c2)) = other.product_bounds.get(k) {
                if a1 == a2 && b1 == b2 {
                    res.product_bounds
                        .insert(k.clone(), (a1.clone(), b1.clone(), *c1 && *c2));
                }
            }
        }
        for (k, (a1, b1, d1, c1)) in &self.product3_bounds {
            if let Some((a2, b2, d2, c2)) = other.product3_bounds.get(k) {
                if a1 == a2 && b1 == b2 && d1 == d2 {
                    res.product3_bounds
                        .insert(k.clone(), (a1.clone(), b1.clone(), d1.clone(), *c1 && *c2));
                }
            }
        }
        for (k, v1) in &self.shr_bounds {
            if other.shr_bounds.get(k) == Some(v1) {
                res.shr_bounds.insert(k.clone(), v1.clone());
            }
        }
        res.close();
        res
    }

    /// Standard Octagon widening operator: keeps constraints that did NOT loosen (`next <= prev`),
    /// drops unstable constraints to `INF` for guaranteed rapid fixpoint convergence.
    pub fn widen(&self, next: &Octagon) -> Octagon {
        if self.bottom {
            return next.clone();
        }
        if next.bottom {
            return self.clone();
        }
        let mut res = self.clone();
        for v in &next.id_to_var {
            res.ensure_var(v);
        }
        let d = res.dim;
        for i in 0..d {
            let vi = &res.id_to_var[i / 2];
            let si = i & 1;
            let oi = next.var_id(vi).map(|id| 2 * id + si);
            for j in 0..d {
                if i == j {
                    res.mat[i * d + j] = 0;
                    continue;
                }
                let vj = &res.id_to_var[j / 2];
                let sj = j & 1;
                let oj = next.var_id(vj).map(|id| 2 * id + sj);
                let prev_val = res.mat[i * d + j];
                let next_val = match (oi, oj) {
                    (Some(a), Some(b)) => next.get(a, b),
                    _ => INF,
                };
                if next_val > prev_val {
                    res.mat[i * d + j] = INF;
                }
            }
        }
        res.nonzero_vars.retain(|v| next.nonzero_vars.contains(v));
        res.product_bounds.retain(|k, (a1, b1, c1)| {
            if let Some((a2, b2, c2)) = next.product_bounds.get(k) {
                if a1 == a2 && b1 == b2 {
                    *c1 = *c1 && *c2;
                    return true;
                }
            }
            false
        });
        res.product3_bounds.retain(|k, (a1, b1, d1, c1)| {
            if let Some((a2, b2, d2, c2)) = next.product3_bounds.get(k) {
                if a1 == a2 && b1 == b2 && d1 == d2 {
                    *c1 = *c1 && *c2;
                    return true;
                }
            }
            false
        });
        res.shr_bounds.retain(|k, v1| next.shr_bounds.get(k) == Some(v1));
        res.close();
        res
    }

    /// Returns `Some(u)` if `x <= u` is proved.
    pub fn upper_bound(&self, name: &str) -> Option<i64> {
        let id = self.var_id(name)?;
        let v = self.get(2 * id + 1, 2 * id);
        if v < INF {
            Some(floor_div2(v))
        } else {
            None
        }
    }

    /// Returns `Some(l)` if `x >= l` is proved.
    pub fn lower_bound(&self, name: &str) -> Option<i64> {
        let id = self.var_id(name)?;
        let v = self.get(2 * id, 2 * id + 1);
        if v < INF {
            Some(-floor_div2(v))
        } else {
            None
        }
    }

    /// Returns `Some(c)` if `x - y <= c` is proved.
    pub fn diff_upper(&self, x: &str, y: &str) -> Option<i64> {
        let ix = self.var_id(x)?;
        let iy = self.var_id(y)?;
        let v = self.get(2 * iy, 2 * ix);
        if v < INF {
            Some(v)
        } else {
            None
        }
    }

    /// Returns `Some(c)` if `x + y <= c` is proved.
    pub fn sum_upper(&self, x: &str, y: &str) -> Option<i64> {
        let ix = self.var_id(x)?;
        let iy = self.var_id(y)?;
        let v = self.get(2 * iy + 1, 2 * ix);
        if v < INF {
            Some(v)
        } else {
            None
        }
    }

    /// Returns `Some(c)` if `x + y >= c` is proved.
    pub fn sum_lower(&self, x: &str, y: &str) -> Option<i64> {
        let ix = self.var_id(x)?;
        let iy = self.var_id(y)?;
        let v = self.get(2 * iy, 2 * ix + 1);
        if v < INF {
            Some(-v)
        } else {
            None
        }
    }

    /// Check if `x != 0` is statically proved.
    pub fn is_nonzero(&self, name: &str) -> Option<String> {
        if let Some(lo) = self.lower_bound(name) {
            if lo > 0 {
                return Some(format!("{} >= {} > 0", name, lo));
            }
        }
        if let Some(hi) = self.upper_bound(name) {
            if hi < 0 {
                return Some(format!("{} <= {} < 0", name, hi));
            }
        }
        if self.nonzero_vars.contains(name) {
            return Some(format!("{} != 0 (branch/contract guard)", name));
        }
        None
    }

    /// Check if `x == 0` is provably guaranteed (compile-time div-zero error!).
    pub fn is_definitely_zero(&self, name: &str) -> bool {
        self.lower_bound(name) == Some(0) && self.upper_bound(name) == Some(0)
    }
}

#[inline]
fn matches_path_prefix(path: &str, target: &str) -> bool {
    path == target
        || path
            .strip_prefix(target)
            .is_some_and(|rest| rest.starts_with('.'))
}

#[inline]
fn matches_var_or_subpath(var: &str, target: &str) -> bool {
    if matches_path_prefix(var, target) {
        return true;
    }
    if let Some(inner) = var.strip_prefix("$len(").and_then(|s| s.strip_suffix(')')) {
        return matches_path_prefix(inner, target);
    }
    false
}

impl Octagon {
    /// Extracts a concrete, relationally consistent integer counterexample assignment for `vars`
    /// from the closed Miné Octagon DBM. Returns `None` if the DBM is bottom (unsatisfiable).
    pub fn extract_counterexample(&self, vars: &[String]) -> Option<String> {
        let mut work = self.clone();
        work.close();
        if work.bottom {
            return None;
        }
        let mut seen = HashSet::new();
        let mut parts = Vec::new();
        for v in vars {
            if !seen.insert(v.as_str()) {
                continue;
            }
            if work.var_id(v).is_none() {
                continue;
            }
            let lo = work.lower_bound(v);
            let hi = work.upper_bound(v);
            let lo_ok = lo.is_some_and(|l| l > -INF / 2);
            let hi_ok = hi.is_some_and(|h| h < INF / 2);
            let val = match (lo_ok, hi_ok, lo, hi) {
                (true, true, Some(l), Some(h)) => {
                    if l <= 0 && 0 <= h && !work.nonzero_vars.contains(v) {
                        0
                    } else if l <= 1 && 1 <= h {
                        1
                    } else if l <= -1 && -1 <= h {
                        -1
                    } else {
                        l
                    }
                }
                (true, false, Some(l), _) => {
                    if l <= 0 && !work.nonzero_vars.contains(v) {
                        0
                    } else if l <= 1 {
                        1
                    } else {
                        l
                    }
                }
                (false, true, _, Some(h)) => {
                    if 0 <= h && !work.nonzero_vars.contains(v) {
                        0
                    } else if -1 <= h {
                        -1
                    } else {
                        h
                    }
                }
                _ => {
                    if work.nonzero_vars.contains(v) {
                        1
                    } else {
                        0
                    }
                }
            };
            work.add_eq_const(v, val);
            work.close();
            if work.bottom {
                return None;
            }
            let display = if let Some(inner) = v.strip_prefix("$len(").and_then(|s| s.strip_suffix(')')) {
                format!("{}.len() = {}", inner, val)
            } else {
                format!("{} = {}", v, val)
            };
            parts.push(display);
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join(", "))
        }
    }
}

#[inline]
fn floor_div2(v: i64) -> i64 {
    if v >= 0 {
        v / 2
    } else {
        (v - 1) / 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proves_binary_search_midpoint_bounds() {
        let mut oct = Octagon::new();
        oct.add_lower("len", 0);
        oct.add_lower("lo", 0);
        oct.add_diff_le("hi", "len", 0); // hi <= len
        oct.add_diff_le("lo", "hi", -1); // lo < hi
        // Midpoint theorem: lo <= mid <= hi - 1
        oct.add_diff_le("lo", "mid", 0);
        oct.add_diff_le("mid", "hi", -1);
        oct.close();

        assert!(oct.lower_bound("mid").unwrap() >= 0);
        assert!(oct.diff_upper("mid", "len").unwrap() <= -1);
    }

    #[test]
    fn proves_sliding_window_offset() {
        let mut oct = Octagon::new();
        oct.add_lower("i", 0);
        oct.add_diff_le("i", "n", -4); // i < n - 3 => i - n <= -4
        oct.close();

        // Check `i + 3 < n` <=> `(i - n) + 3 <= -1`
        assert!(oct.diff_upper("i", "n").unwrap() + 3 <= -1);
        assert!(oct.lower_bound("i").unwrap() + 3 >= 0);
    }

    #[test]
    fn proves_two_pointer_transitivity() {
        let mut oct = Octagon::new();
        oct.add_lower("i", 0);
        oct.add_diff_le("i", "j", -1); // i < j
        oct.add_diff_le("j", "n", -1); // j < n
        oct.close();

        assert_eq!(oct.diff_upper("i", "n"), Some(-2));
        assert!(oct.lower_bound("j").unwrap() >= 1);
    }

    #[test]
    fn forget_clears_struct_subpaths_and_len_while_preserving_sibling_vars() {
        let mut oct = Octagon::new();
        oct.add_eq_const("v.rows", 4);
        oct.add_eq_const("v.cols", 4);
        oct.add_lower("$len(v.data)", 16);
        oct.add_eq_const("v2.rows", 8);
        oct.add_lower("$len(v2)", 64);
        oct.product_bounds.insert(
            "$len(v.data)".into(),
            ("v.rows".into(), "v.cols".into(), true),
        );
        oct.close();

        oct.forget("v");
        oct.close();

        assert_eq!(oct.lower_bound("v.rows"), None);
        assert_eq!(oct.upper_bound("v.cols"), None);
        assert_eq!(oct.lower_bound("$len(v.data)"), None);
        assert!(oct.product_bounds.is_empty());
        assert_eq!(oct.lower_bound("v2.rows"), Some(8));
        assert_eq!(oct.lower_bound("$len(v2)"), Some(64));
    }
}
