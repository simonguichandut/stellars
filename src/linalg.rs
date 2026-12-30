//! Banded LU solver (for the Henyey Jacobian) and a tridiagonal solver (for mixing).

use crate::error::{PhysResult, PhysicsError};

/// Square band matrix with `kl` sub- and `ku` super-diagonals, stored row-wise with
/// room for the fill-in produced by partial pivoting.
#[derive(Debug, Clone)]
pub struct BandMatrix {
    n: usize,
    kl: usize,
    ku: usize,
    w: usize,
    data: Vec<f64>,
}

impl BandMatrix {
    pub fn new(n: usize, kl: usize, ku: usize) -> Self {
        let w = 2 * kl + ku + 1;
        Self { n, kl, ku, w, data: vec![0.0; n * w] }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        debug_assert!(j + self.kl >= i && j <= i + self.kl + self.ku, "({i},{j}) outside band");
        i * self.w + (j + self.kl - i)
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        let k = self.idx(i, j);
        self.data[k] = v;
    }

    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        let k = self.idx(i, j);
        self.data[k] += v;
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[self.idx(i, j)]
    }

    /// Solve A x = b in place (A is destroyed); returns x.
    pub fn solve(mut self, mut b: Vec<f64>) -> PhysResult<Vec<f64>> {
        let n = self.n;
        let span = self.kl + self.ku;
        for k in 0..n {
            let last_row = (k + self.kl + 1).min(n);
            let last_col = (k + span + 1).min(n);
            let mut p = k;
            let mut best = self.get(k, k).abs();
            for i in k + 1..last_row {
                let v = self.get(i, k).abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best == 0.0 || !best.is_finite() {
                return Err(PhysicsError::Singular(k));
            }
            if p != k {
                for j in k..last_col {
                    let (a, c) = (self.idx(k, j), self.idx(p, j));
                    self.data.swap(a, c);
                }
                b.swap(k, p);
            }
            let pivot = self.get(k, k);
            for i in k + 1..last_row {
                let f = self.get(i, k) / pivot;
                if f == 0.0 {
                    continue;
                }
                for j in k + 1..last_col {
                    let v = self.get(k, j);
                    let id = self.idx(i, j);
                    self.data[id] -= f * v;
                }
                b[i] -= f * b[k];
            }
        }
        let mut x = vec![0.0; n];
        for k in (0..n).rev() {
            let last_col = (k + span + 1).min(n);
            let mut s = b[k];
            for j in k + 1..last_col {
                s -= self.get(k, j) * x[j];
            }
            x[k] = s / self.get(k, k);
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};
    use proptest::prelude::*;

    proptest! {
        /// The banded LU (with pivoting) agrees with a dense LU for random band
        /// matrices, including ones with tiny diagonals that force row swaps.
        #[test]
        fn band_matches_dense(
            n in 1usize..60, kl in 0usize..6, ku in 0usize..6,
            seed in any::<u64>(), diag_scale in prop::sample::select(vec![1e-3, 1.0, 10.0]),
        ) {
            let mut state = seed | 1;
            let mut rnd = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            };
            let mut band = BandMatrix::new(n, kl, ku);
            let mut dense = DMatrix::<f64>::zeros(n, n);
            for i in 0..n {
                for j in i.saturating_sub(kl)..(i + ku + 1).min(n) {
                    let v = if i == j { diag_scale * (rnd() + 0.6f64.copysign(rnd())) } else { rnd() };
                    band.set(i, j, v);
                    dense[(i, j)] = v;
                }
            }
            let b: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let Some(xd) = dense.clone().lu().solve(&DVector::from_vec(b.clone())) else { return Ok(()) };
            let cond = dense.clone().svd(false, false).singular_values;
            let kappa = cond.max() / cond.min();
            prop_assume!(kappa < 1e8);
            let x = band.solve(b).unwrap();
            for i in 0..n {
                prop_assert!((x[i] - xd[i]).abs() < 1e-14 * kappa * (1.0 + xd.amax()), "{}: {} vs {}", i, x[i], xd[i]);
            }
        }
    }

    #[test]
    fn singular_matrix_is_reported() {
        let mut band = BandMatrix::new(3, 1, 1);
        band.set(0, 0, 1.0);
        band.set(1, 1, 1.0);
        assert!(matches!(band.solve(vec![1.0; 3]), Err(PhysicsError::Singular(2))));
    }
}
