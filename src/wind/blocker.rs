//! Blöcker (1995) AGB wind, in MESA's form:
//! Ṁ = η 4.83×10⁻⁹ (M/M☉)^{−2.1} (L/L☉)^{2.7} Ṁ_Reimers(η = 1).
//! And MESA's switch from a red-giant-branch to an AGB prescription.

use super::{MassLoss, Reimers, WindInput};
use crate::constants::{LSUN, MSUN};

#[derive(Debug, Clone, Copy)]
pub struct Blocker {
    pub eta: f64,
}

impl MassLoss for Blocker {
    fn mdot(&self, s: &WindInput) -> f64 {
        let reimers = Reimers { eta: 1.0 }.mdot(s);
        self.eta * 4.83e-9 * (s.mass / MSUN).powf(-2.1) * (s.luminosity / LSUN).powf(2.7) * reimers
    }
}

/// Reimers until core helium is exhausted, then Blöcker: MESA's `cool_wind_RGB_scheme`
/// and `cool_wind_AGB_scheme`, switched when X_c < 0.01 and Y_c < `switch_y_center`
/// (`RGB_to_AGB_wind_switch`).
#[derive(Debug, Clone, Copy)]
pub struct RgbAgbWind {
    pub rgb: Reimers,
    pub agb: Blocker,
    pub switch_y_center: f64,
}

impl MassLoss for RgbAgbWind {
    fn mdot(&self, s: &WindInput) -> f64 {
        if s.x_center < 0.01 && s.y_center < self.switch_y_center {
            self.agb.mdot(s)
        } else {
            self.rgb.mdot(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{RSUN, YEAR};

    fn input(m: f64, l: f64, r: f64, yc: f64) -> WindInput {
        WindInput { mass: m * MSUN, luminosity: l * LSUN, radius: r * RSUN, x_center: 0.0, y_center: yc }
    }

    #[test]
    fn blocker_scaling() {
        // A 0.8 Msun AGB star at 5000 Lsun and 250 Rsun: Reimers(1) = 6.25e-6 Msun/yr,
        // times 4.83e-9 × 0.8^-2.1 × 5000^2.7.
        let s = input(0.8, 5000.0, 250.0, 0.0);
        let mdot = Blocker { eta: 0.7 }.mdot(&s) * YEAR / MSUN;
        let expected = 0.7 * 4.83e-9 * 0.8f64.powf(-2.1) * 5000f64.powf(2.7) * 4e-13 * 5000.0 * 250.0 / 0.8;
        assert!((mdot / expected - 1.0).abs() < 1e-12, "{mdot:e} vs {expected:e}");
        assert!(mdot > 1e-5 && mdot < 1e-3, "superwind-like rate {mdot:e}");
    }

    #[test]
    fn switch_after_core_helium_exhaustion() {
        let w = RgbAgbWind { rgb: Reimers { eta: 0.8 }, agb: Blocker { eta: 0.7 }, switch_y_center: 1e-4 };
        let rgb = input(0.9, 2000.0, 150.0, 0.98);
        let agb = input(0.9, 2000.0, 150.0, 1e-5);
        assert_eq!(w.mdot(&rgb), Reimers { eta: 0.8 }.mdot(&rgb));
        assert_eq!(w.mdot(&agb), Blocker { eta: 0.7 }.mdot(&agb));
    }
}
