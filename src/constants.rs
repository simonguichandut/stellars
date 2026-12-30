//! Physical constants (CGS) and solar reference values.

use std::f64::consts::PI;

pub const G: f64 = 6.674_30e-8;
pub const C_LIGHT: f64 = 2.997_924_58e10;
pub const A_RAD: f64 = 7.565_723e-15;
pub const SIGMA_SB: f64 = 5.670_374e-5;
pub const K_B: f64 = 1.380_649e-16;
pub const N_A: f64 = 6.022_140_76e23;
pub const M_E: f64 = 9.109_383_7e-28;
pub const H_PLANCK: f64 = 6.626_070_15e-27;
pub const EV: f64 = 1.602_176_634e-12;
pub const MEV: f64 = 1.602_176_634e-6;
/// Square of the elementary charge [erg cm].
pub const E2: f64 = 4.803_204_71e-10 * 4.803_204_71e-10;

pub const MSUN: f64 = 1.988_41e33;
pub const RSUN: f64 = 6.957e10;
pub const LSUN: f64 = 3.828e33;
pub const YEAR: f64 = 3.155_76e7;

pub const FOUR_PI: f64 = 4.0 * PI;
