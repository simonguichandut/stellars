//! Forward-mode automatic differentiation.
//!
//! Microphysics is written once, generic over a scalar `S: Real`, and evaluated
//! either with `f64` or with dual numbers. The structure solve uses [`Ad`], a dual
//! number carrying the gradient with respect to the four structure variables of one
//! mesh point, (ln r, ln P, ln T, L/L☉), which gives an exact Henyey Jacobian. Inner
//! iterations (the electron density in the EOS, the MLT cubic) are solved in `f64`
//! and differentiated with one Newton step in dual arithmetic (implicit function
//! theorem), so no derivative ever comes from finite differences.

pub use num_dual::DualNum;
use num_dual::{DualSVec, DualSVec64};

/// Gradient with respect to one point's (ln r, ln P, ln T, L/L☉).
pub type Ad = DualSVec64<4>;

/// Number of structure variables per mesh point.
pub const NVAR: usize = 4;

/// Scalar types the microphysics can be evaluated with.
pub trait Real: DualNum<Primitive = f64> + Copy + Send + Sync {}
impl<T: DualNum<Primitive = f64> + Copy + Send + Sync> Real for T {}

/// Independent variable `i` with value `x`.
pub fn seed(x: f64, i: usize) -> Ad {
    Ad::from_re(x).derivative(i)
}

/// Gradient part of a dual number (zero if it carries none).
pub fn grad(x: &Ad) -> [f64; NVAR] {
    partials(x)
}

/// Partial derivatives of a vector dual number over any scalar type.
pub fn partials<S: Real, const N: usize>(x: &DualSVec<S, N>) -> [S; N] {
    match &x.eps.0 {
        Some(m) => std::array::from_fn(|i| m[i]),
        None => [S::from(0.0); N],
    }
}

/// Drop the derivative part.
pub fn freeze(x: Ad) -> Ad {
    Ad::from(x.re)
}

/// Clamp by value; the result is constant when clamped.
pub fn clamp<S: Real>(x: S, lo: f64, hi: f64) -> S {
    if x.re() < lo {
        S::from(lo)
    } else if x.re() > hi {
        S::from(hi)
    } else {
        x
    }
}

/// Minimum by value.
pub fn min<S: Real>(x: S, c: f64) -> S {
    if x.re() > c { S::from(c) } else { x }
}

/// Maximum of two by value.
pub fn max2<S: Real>(a: S, b: S) -> S {
    if a.re() >= b.re() { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeds_gradients_and_clamping() {
        let x = seed(2.0, 1);
        let y = seed(3.0, 3);
        let f = x * x * y;
        assert_eq!(f.re, 12.0);
        assert_eq!(grad(&f), [0.0, 12.0, 0.0, 4.0]);
        assert_eq!(grad(&freeze(f)), [0.0; 4]);
        assert_eq!(grad(&clamp(x, 0.0, 1.0)), [0.0; 4]);
        assert_eq!(grad(&clamp(x, 0.0, 5.0)), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn nested_duals_give_second_derivatives() {
        // f(a, b) = a² b with inner seeds in (a, b) and outer seed in a.
        let a = DualSVec::<Ad, 2>::from_re(seed(2.0, 0)).derivative(0);
        let b = DualSVec::<Ad, 2>::from_re(Ad::from(3.0)).derivative(1);
        let [fa, fb] = partials(&(a * a * b));
        assert_eq!(fa.re, 12.0); // 2ab
        assert_eq!(fb.re, 4.0); // a²
        assert_eq!(grad(&fa)[0], 6.0); // ∂²f/∂a² = 2b
        assert_eq!(grad(&fb)[0], 4.0); // ∂²f/∂a∂b = 2a
    }
}
