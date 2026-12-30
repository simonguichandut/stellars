//! Electron-conduction opacity.
//!
//! Thermal conductivities K of a fully ionized one-component plasma, as tabulated by
//! Cassisi et al. (2007, ApJ 661, 1094) from Potekhin's calculations (electron–ion
//! and electron–electron scattering, liquid and solid phases, arbitrary degeneracy
//! and relativity). The table (`condtabl.data`, as distributed with MESA) gives
//! log K(log ρ, log T) for 15 ion charges Z = 1…60. A mixture is represented by the
//! one-component plasma with Z = Z̄, the mean ion charge, as in MESA.
//!
//! The conductive opacity is κ_cond = 16σT³/(3ρK); it combines with the radiative
//! opacity as 1/κ = 1/κ_rad + 1/κ_cond.

use std::path::Path;

use anyhow::{Context, bail};

use super::tables::Table;
use crate::ad::Real;
use crate::constants::SIGMA_SB;

pub struct Conduction {
    log_z: Vec<f64>,
    /// log₁₀ K(log T, log ρ), one per Z.
    tables: Vec<Table>,
}

impl Conduction {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut lines = text.lines().skip(1).filter(|l| !l.trim().is_empty());
        let (mut log_z, mut tables) = (Vec::new(), Vec::new());
        while let Some(header) = lines.next() {
            let h: Vec<f64> = header.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
            let (z, log_t) = (h[0], h[1..].to_vec());
            let nt = log_t.len();
            let (mut log_rho, mut rows) = (Vec::new(), Vec::new());
            // Rows: log ρ, then log K at each log T. A block ends at the next header,
            // recognised by its log T row (first entry an ion charge ≥ 1, then 3.000).
            while log_rho.len() < 71 {
                let line = lines.next().context("truncated conduction table")?;
                let v: Vec<f64> = line.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
                if v.len() != nt + 1 {
                    bail!("conduction table: row with {} entries, expected {}", v.len(), nt + 1);
                }
                log_rho.push(v[0]);
                rows.push(v[1..].to_vec());
            }
            // Transpose to [i_T][i_ρ].
            let f: Vec<f64> = (0..nt).flat_map(|it| rows.iter().map(move |r| r[it])).collect();
            log_z.push(z.log10());
            tables.push(Table::new(log_t, log_rho, f));
        }
        if tables.len() < 2 {
            bail!("conduction table: found {} ion charges", tables.len());
        }
        Ok(Self { log_z, tables })
    }

    /// log₁₀ K [erg cm⁻¹ s⁻¹ K⁻¹], linear in log Z between the tabulated charges
    /// (clamped to Z ∈ [1, 60]; log ρ and log T are clamped to the table).
    pub fn log_conductivity<S: Real>(&self, rho: S, t: S, zbar: f64) -> S {
        let (lrho, lt) = (rho.log10(), t.log10());
        let lz = zbar.max(1.0).log10().clamp(self.log_z[0], *self.log_z.last().unwrap());
        let i = self.log_z.partition_point(|&g| g <= lz).clamp(1, self.log_z.len() - 1) - 1;
        let w = (lz - self.log_z[i]) / (self.log_z[i + 1] - self.log_z[i]);
        let a = self.tables[i].eval(lt, lrho);
        if w == 0.0 { a } else { a * (1.0 - w) + self.tables[i + 1].eval(lt, lrho) * w }
    }

    /// κ_cond = 16σT³/(3ρK) [cm² g⁻¹].
    pub fn kappa<S: Real>(&self, rho: S, t: S, zbar: f64) -> S {
        let k = (self.log_conductivity(rho, t, zbar) * std::f64::consts::LN_10).exp();
        t.powi(3) * (16.0 * SIGMA_SB / 3.0) / (rho * k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{Ad, seed};
    use crate::constants::{C_LIGHT, E2, H_PLANCK, K_B, M_E, N_A};
    use proptest::prelude::*;
    use std::f64::consts::PI;
    use std::sync::LazyLock;

    static COND: LazyLock<Conduction> = LazyLock::new(|| {
        Conduction::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/data/kap/condtabl.data"))).unwrap()
    });

    #[test]
    fn reproduces_table_nodes() {
        // Spot values from condtabl.data: Z = 1, log ρ = −6, log T = 3 and 10;
        // Z = 2, log ρ = 0, log T = 7.
        assert_eq!(COND.tables.len(), 15);
        let k = |lrho: f64, lt: f64, z: f64| COND.log_conductivity(10f64.powf(lrho), 10f64.powf(lt), z);
        assert!((k(-6.0, 3.0, 1.0) - 2.528).abs() < 1e-9);
        assert!((k(-6.0, 10.0, 1.0) - 18.702).abs() < 1e-9);
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/data/kap/condtabl.data")).unwrap();
        let row: Vec<f64> = text
            .lines()
            .skip_while(|l| !l.trim_start().starts_with("2.00   3.000"))
            .find(|l| l.trim_start().starts_with("0.00 "))
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert!((k(0.0, 7.0, 2.0) - row[1 + 16]).abs() < 1e-9);
    }

    /// Degenerate electron–ion conductivity in the liquid (Yakovlev & Urpin 1980):
    /// K = π² k² T n_e / (3 m* ν), with ν = 4 Z e⁴ m* Λ / (3π ħ³) and m* = m_e √(1+x²).
    /// The Coulomb logarithm Λ is taken as 1; the tables include its true value
    /// (≈ 0.5–2) and electron–electron scattering, so agreement within a factor ~2
    /// checks the units and the conversion to an opacity.
    fn kappa_yakovlev_urpin(rho: f64, t: f64, z: f64, a: f64) -> f64 {
        let hbar = H_PLANCK / (2.0 * PI);
        let n_e = rho * N_A * z / a;
        let x = hbar * (3.0 * PI * PI * n_e).cbrt() / (M_E * C_LIGHT);
        let m_star = M_E * (1.0 + x * x).sqrt();
        let nu = 4.0 * z * E2 * E2 * m_star / (3.0 * PI * hbar.powi(3));
        let k = PI * PI * K_B * K_B * t * n_e / (3.0 * m_star * nu);
        16.0 * SIGMA_SB * t.powi(3) / (3.0 * rho * k)
    }

    #[test]
    fn degenerate_limit_matches_yakovlev_urpin() {
        for (rho, t, z, a) in [(1.0e5, 3.0e7, 2.0, 4.0), (1.0e6, 1.0e8, 2.0, 4.0), (1.0e6, 1.0e7, 6.0, 12.0), (1.0e8, 1.0e8, 8.0, 16.0)] {
            let ratio = COND.kappa(rho, t, z) / kappa_yakovlev_urpin(rho, t, z, a);
            assert!((0.4..2.5).contains(&ratio), "rho = {rho:e}, T = {t:e}, Z = {z}: ratio {ratio}");
        }
    }

    #[test]
    fn trends() {
        // More charge scatters more; higher density conducts better (per gram).
        let k = |rho: f64, t: f64, z: f64| COND.kappa(rho, t, z);
        assert!(k(1e6, 1e7, 6.0) > k(1e6, 1e7, 2.0));
        assert!(k(1e6, 1e7, 2.0) < k(1e4, 1e7, 2.0));
        // Solar core: conduction is negligible next to κ_rad ≈ 1.
        assert!(k(150.0, 1.57e7, 1.4) > 1e2, "{}", k(150.0, 1.57e7, 1.4));
        // Red-giant helium core: conduction dominates (κ_cond < κ_es = 0.2 for He).
        assert!(k(3e5, 5e7, 2.0) < 0.1, "{}", k(3e5, 5e7, 2.0));
    }

    proptest! {
        #[test]
        fn derivatives_match_finite_differences(lrho in -5.0f64..11.0, lt in 3.5f64..9.5, z in 1.0f64..30.0) {
            let (rho, t) = (10f64.powf(lrho), 10f64.powf(lt));
            let k: Ad = COND.kappa(seed(rho, 0), seed(t, 1), z);
            let h = 1e-6;
            let fd = |dr: f64, dt: f64| COND.kappa(rho * (1.0 + dr), t * (1.0 + dt), z);
            let d_rho = (fd(h, 0.0) - fd(-h, 0.0)) / (2.0 * h);
            let d_t = (fd(0.0, h) - fd(0.0, -h)) / (2.0 * h);
            let g = crate::ad::grad(&k);
            prop_assert!((g[0] * rho - d_rho).abs() <= 1e-5 * d_rho.abs().max(k.re), "d/d ln rho: {} vs {}", g[0] * rho, d_rho);
            prop_assert!((g[1] * t - d_t).abs() <= 1e-5 * d_t.abs().max(k.re), "d/d ln T: {} vs {}", g[1] * t, d_t);
        }
    }
}
