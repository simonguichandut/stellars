//! Reimers (1975): Ṁ = 4×10⁻¹³ η (L/L☉)(R/R☉)/(M/M☉)  M☉ yr⁻¹.

use super::{MassLoss, WindInput};
use crate::constants::{LSUN, MSUN, RSUN, YEAR};

#[derive(Debug, Clone, Copy)]
pub struct Reimers {
    pub eta: f64,
}

impl MassLoss for Reimers {
    fn mdot(&self, s: &WindInput) -> f64 {
        4.0e-13 * self.eta * (s.luminosity / LSUN) * (s.radius / RSUN) / (s.mass / MSUN) * MSUN / YEAR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solar_value() {
        let s = |m: f64, l: f64, r: f64| WindInput { mass: m, luminosity: l, radius: r, x_center: 0.7, y_center: 0.3 };
        let mdot = Reimers { eta: 0.5 }.mdot(&s(MSUN, LSUN, RSUN)) * YEAR / MSUN;
        assert!((mdot / 2.0e-13 - 1.0).abs() < 1e-12, "mdot = {mdot:e} Msun/yr");
        // Ṁ ∝ L R / M.
        let big = Reimers { eta: 0.5 }.mdot(&s(2.0 * MSUN, 100.0 * LSUN, 10.0 * RSUN)) * YEAR / MSUN;
        assert!((big / (2.0e-13 * 500.0) - 1.0).abs() < 1e-12);
    }
}
