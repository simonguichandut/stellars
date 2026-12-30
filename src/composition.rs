//! Chemical composition: the network species plus an inert "other metals" fraction.

pub const NSPEC: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Species {
    H1 = 0,
    He3,
    He4,
    C12,
    N14,
    O16,
    Ne20,
    Mg24,
}

impl Species {
    pub const ALL: [Species; NSPEC] = [
        Species::H1,
        Species::He3,
        Species::He4,
        Species::C12,
        Species::N14,
        Species::O16,
        Species::Ne20,
        Species::Mg24,
    ];

    pub const fn idx(self) -> usize {
        self as usize
    }

    /// Mass number (integer, so that the lumped network conserves mass exactly).
    pub const fn a(self) -> f64 {
        match self {
            Species::H1 => 1.0,
            Species::He3 => 3.0,
            Species::He4 => 4.0,
            Species::C12 => 12.0,
            Species::N14 => 14.0,
            Species::O16 => 16.0,
            Species::Ne20 => 20.0,
            Species::Mg24 => 24.0,
        }
    }

    pub const fn z(self) -> f64 {
        match self {
            Species::H1 => 1.0,
            Species::He3 | Species::He4 => 2.0,
            Species::C12 => 6.0,
            Species::N14 => 7.0,
            Species::O16 => 8.0,
            Species::Ne20 => 10.0,
            Species::Mg24 => 12.0,
        }
    }
}

/// Representative nucleus for the inert remainder of the metals (Ne-like).
pub const A_OTHER: f64 = 20.0;
pub const Z_OTHER: f64 = 10.0;

/// Grevesse & Sauval (1998) mass fractions of C, N, O relative to Z.
const GS98_C: f64 = 0.173;
const GS98_N: f64 = 0.053;
const GS98_O: f64 = 0.482;

/// Number abundances per gram (in moles) used by the EOS.
#[derive(Debug, Clone, Copy)]
pub struct Abundances {
    pub nu_h: f64,
    pub nu_he: f64,
    pub nu_z: f64,
    /// Electrons from (assumed fully ionized) metals.
    pub e_z: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Composition {
    pub x: [f64; NSPEC],
    pub x_other: f64,
}

impl Composition {
    /// Homogeneous composition with hydrogen fraction `x_h`, metallicity `z`
    /// (split with GS98 CNO ratios) and initial ³He mass fraction `x_he3`.
    pub fn scaled_solar(x_h: f64, z: f64, x_he3: f64) -> Self {
        let y = 1.0 - x_h - z;
        let mut x = [0.0; NSPEC];
        x[Species::H1.idx()] = x_h;
        x[Species::He3.idx()] = x_he3;
        x[Species::He4.idx()] = y - x_he3;
        x[Species::C12.idx()] = GS98_C * z;
        x[Species::N14.idx()] = GS98_N * z;
        x[Species::O16.idx()] = GS98_O * z;
        let x_other = z * (1.0 - GS98_C - GS98_N - GS98_O);
        Self { x, x_other }
    }

    pub fn get(&self, s: Species) -> f64 {
        self.x[s.idx()]
    }

    pub fn hydrogen(&self) -> f64 {
        self.get(Species::H1)
    }

    pub fn helium(&self) -> f64 {
        self.get(Species::He3) + self.get(Species::He4)
    }

    pub fn metals(&self) -> f64 {
        (1.0 - self.hydrogen() - self.helium()).max(0.0)
    }

    /// Molar abundances Y_i = X_i / A_i.
    pub fn molar(&self) -> [f64; NSPEC] {
        let mut y = [0.0; NSPEC];
        for s in Species::ALL {
            y[s.idx()] = self.x[s.idx()] / s.a();
        }
        y
    }

    /// Set from molar abundances, renormalising so that mass fractions sum to one.
    pub fn set_molar(&mut self, y: &[f64; NSPEC]) {
        let mut sum = 0.0;
        for s in Species::ALL {
            self.x[s.idx()] = (y[s.idx()] * s.a()).max(0.0);
            sum += self.x[s.idx()];
        }
        let target = 1.0 - self.x_other;
        if sum > 0.0 {
            for xi in &mut self.x {
                *xi *= target / sum;
            }
        }
    }

    pub fn abundances(&self) -> Abundances {
        let x = &self.x;
        let nu_h = x[Species::H1.idx()];
        let nu_he = x[Species::He3.idx()] / 3.0 + x[Species::He4.idx()] / 4.0;
        let mut nu_z = self.x_other / A_OTHER;
        let mut e_z = self.x_other * Z_OTHER / A_OTHER;
        for s in [Species::C12, Species::N14, Species::O16, Species::Ne20, Species::Mg24] {
            nu_z += x[s.idx()] / s.a();
            e_z += x[s.idx()] * s.z() / s.a();
        }
        Abundances { nu_h, nu_he, nu_z, e_z }
    }

    /// Electrons per baryon for full ionization, Y_e = Σ Z_i Y_i.
    pub fn ye(&self) -> f64 {
        let mut ye = self.x_other / A_OTHER * Z_OTHER;
        for s in Species::ALL {
            ye += self.x[s.idx()] / s.a() * s.z();
        }
        ye
    }

    /// Mean mass number, Ā = 1 / Σ Y_i.
    pub fn abar(&self) -> f64 {
        let mut ions = self.x_other / A_OTHER;
        for s in Species::ALL {
            ions += self.x[s.idx()] / s.a();
        }
        ions.recip()
    }

    /// Mean ion charge for full ionization, Z̄ = Σ Z_i Y_i / Σ Y_i.
    pub fn zbar(&self) -> f64 {
        let mut ions = self.x_other / A_OTHER;
        for s in Species::ALL {
            ions += self.x[s.idx()] / s.a();
        }
        self.ye() / ions
    }

    /// ζ² = Σ Z_i (Z_i + 1) Y_i, used for weak screening.
    pub fn zeta2(&self) -> f64 {
        let mut z2 = self.x_other / A_OTHER * Z_OTHER * (Z_OTHER + 1.0);
        for s in Species::ALL {
            z2 += self.x[s.idx()] / s.a() * s.z() * (s.z() + 1.0);
        }
        z2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn scaled_solar_is_normalized() {
        let c = Composition::scaled_solar(0.7, 0.02, 3e-5);
        let sum: f64 = c.x.iter().sum::<f64>() + c.x_other;
        assert!((sum - 1.0).abs() < 1e-15);
        assert!((c.hydrogen() - 0.7).abs() < 1e-15 && (c.metals() - 0.02).abs() < 1e-15);
        // Fully ionized solar mixture: μ ≈ 0.61.
        let ab = c.abundances();
        let mu = 1.0 / (ab.nu_h + ab.nu_he + ab.nu_z + ab.nu_h + 2.0 * ab.nu_he + ab.e_z);
        assert!((mu - 0.612).abs() < 0.005, "mu = {mu}");
    }

    proptest! {
        /// `set_molar` inverts `molar` and always restores Σ X = 1.
        #[test]
        fn molar_round_trip(x in 0.0f64..0.8, z in 0.0f64..0.05, scale in 0.5f64..2.0) {
            let c = Composition::scaled_solar(x, z, 1e-5);
            let mut d = c;
            d.set_molar(&c.molar());
            for i in 0..NSPEC {
                prop_assert!((d.x[i] - c.x[i]).abs() < 1e-15);
            }
            let y = c.molar().map(|v| v * scale);
            d.set_molar(&y);
            let sum: f64 = d.x.iter().sum::<f64>() + d.x_other;
            prop_assert!((sum - 1.0).abs() < 1e-14);
        }
    }
}
