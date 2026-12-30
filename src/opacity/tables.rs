//! Tabulated Rosseland mean opacities in MESA's `kap_data` format.
//!
//! High temperatures use OPAL (Iglesias & Rogers 1996) tables for the GS98 mixture,
//! low temperatures use Ferguson et al. (2005); the two are blended smoothly in
//! log T ∈ [3.80, 3.88]. Within a table we interpolate log κ(log T, log R), with
//! log R = log ρ − 3 log T + 18, using C¹ bicubic Hermite patches. Between tables we
//! interpolate linearly in X and Z (composition is fixed during a structure solve,
//! so only smoothness in T and ρ matters for the Newton iteration).
//!
//! Where carbon and oxygen are enhanced (helium-burning products), OPAL Type 2 tables
//! are blended in, as in MESA: fully for X ≤ 0.70 and ΔZ = Z − Z_base ≥ 0.01, not at
//! all for X ≥ 0.71 or ΔZ ≤ 0.001, linearly in between (in log κ), and only above
//! log T = 4.1 (the tables have gaps below 4.0). The C and O excesses are taken over
//! the base mixture; neon and magnesium (from ¹⁴N + α) count as oxygen.

use std::path::Path;

use anyhow::{Context, bail};

use super::Opacity;
use super::type2::Type2;
use crate::ad::{self, Ad, DualNum, Real};
use crate::composition::{Composition, Species};

const BLEND_LO: f64 = 3.80;
const BLEND_HI: f64 = 3.88;

/// One log κ(log T, log R) table with node derivatives for Hermite interpolation.
/// (Also used for other functions on a (log T, y) grid.)
pub(super) struct Table {
    log_t: Vec<f64>,
    log_r: Vec<f64>,
    /// Row-major [i_t][i_r] values and derivatives.
    f: Vec<f64>,
    ft: Vec<f64>,
    fr: Vec<f64>,
    ftr: Vec<f64>,
}

/// Derivative of a sampled function on a non-uniform grid (3-point formula).
fn node_derivatives(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|i| {
            if i == 0 {
                (y[1] - y[0]) / (x[1] - x[0])
            } else if i == n - 1 {
                (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2])
            } else {
                let (h0, h1) = (x[i] - x[i - 1], x[i + 1] - x[i]);
                (y[i + 1] - y[i]) * h0 / (h1 * (h0 + h1)) + (y[i] - y[i - 1]) * h1 / (h0 * (h0 + h1))
            }
        })
        .collect()
}

/// Cell index, local coordinate in [0, 1] and width. Outside the grid the value is
/// clamped (so its derivative vanishes).
fn cell<S: Real>(grid: &[f64], x: S) -> (usize, S, f64) {
    let n = grid.len();
    let x = ad::clamp(x, grid[0], grid[n - 1]);
    let i = grid.partition_point(|&g| g <= x.re()).clamp(1, n - 1) - 1;
    let h = grid[i + 1] - grid[i];
    (i, (x - grid[i]) / h, h)
}

impl Table {
    fn parse(path: &Path) -> anyhow::Result<(f64, f64, Self)> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();
        lines.next(); // description
        lines.next(); // header names
        let hdr: Vec<f64> = lines
            .next()
            .context("missing header")?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let (x, z) = (hdr[2], hdr[3]);
        let (n_r, n_t) = (hdr[4] as usize, hdr[7] as usize);
        let mut rest = lines.filter(|l| !l.trim().is_empty());
        rest.next(); // "logT  logR = ..."
        let log_r: Vec<f64> = rest
            .next()
            .context("missing logR row")?
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let mut log_t = Vec::with_capacity(n_t);
        let mut f = Vec::with_capacity(n_t * n_r);
        for line in rest {
            let v: Vec<f64> = line.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
            if v.len() != n_r + 1 {
                bail!("{}: row with {} entries, expected {}", path.display(), v.len(), n_r + 1);
            }
            log_t.push(v[0]);
            f.extend_from_slice(&v[1..]);
        }
        if log_r.len() != n_r || log_t.len() != n_t {
            bail!("{}: table shape mismatch", path.display());
        }
        Ok((x, z, Self::new(log_t, log_r, f)))
    }

    /// `f` is row-major: [i_t][i_r].
    pub(super) fn new(log_t: Vec<f64>, log_r: Vec<f64>, f: Vec<f64>) -> Self {
        let (nt, nr) = (log_t.len(), log_r.len());
        let mut ft = vec![0.0; nt * nr];
        let mut fr = vec![0.0; nt * nr];
        let mut ftr = vec![0.0; nt * nr];
        for i in 0..nt {
            let d = node_derivatives(&log_r, &f[i * nr..(i + 1) * nr]);
            fr[i * nr..(i + 1) * nr].copy_from_slice(&d);
        }
        for j in 0..nr {
            let col: Vec<f64> = (0..nt).map(|i| f[i * nr + j]).collect();
            let colr: Vec<f64> = (0..nt).map(|i| fr[i * nr + j]).collect();
            let d = node_derivatives(&log_t, &col);
            let dr = node_derivatives(&log_t, &colr);
            for i in 0..nt {
                ft[i * nr + j] = d[i];
                ftr[i * nr + j] = dr[i];
            }
        }
        Self { log_t, log_r, f, ft, fr, ftr }
    }

    pub(super) fn eval<S: Real>(&self, lt: S, lr: S) -> S {
        let nr = self.log_r.len();
        let (i, t, ht) = cell(&self.log_t, lt);
        let (j, u, hr) = cell(&self.log_r, lr);
        let h = |s: S| [s * s * (s * 2.0 - 3.0) + 1.0, s * s * (-s * 2.0 + 3.0)];
        let hd = |s: S| [s * (s - 1.0) * (s - 1.0), s * s * (s - 1.0)];
        let (a, da, b, db) = (h(t), hd(t), h(u), hd(u));
        let mut v = S::from(0.0);
        for di in 0..2 {
            for dj in 0..2 {
                let k = (i + di) * nr + (j + dj);
                v += a[di] * b[dj] * self.f[k]
                    + da[di] * b[dj] * self.ft[k] * ht
                    + a[di] * db[dj] * self.fr[k] * hr
                    + da[di] * db[dj] * self.ftr[k] * ht * hr;
            }
        }
        v
    }
}

/// Tables at one metallicity, sorted by X.
struct ZSet {
    z: f64,
    tables: Vec<(f64, Table)>,
}

impl ZSet {
    fn eval<S: Real>(&self, x: f64, lt: S, lr: S) -> S {
        let t = &self.tables;
        let x = x.clamp(t[0].0, t[t.len() - 1].0);
        let i = t.partition_point(|(xi, _)| *xi <= x).clamp(1, t.len() - 1) - 1;
        let w = (x - t[i].0) / (t[i + 1].0 - t[i].0);
        t[i].1.eval(lt, lr) * (1.0 - w) + t[i + 1].1.eval(lt, lr) * w
    }
}

struct Family {
    zsets: Vec<ZSet>,
}

impl Family {
    fn load(dir: &Path, prefix: &str) -> anyhow::Result<Self> {
        let mut entries: Vec<(f64, f64, Table)> = Vec::new();
        for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let path = e?.path();
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default();
            if name.starts_with(prefix) && name.ends_with(".data") {
                entries.push(Table::parse(&path).with_context(|| format!("parsing {}", path.display()))?);
            }
        }
        if entries.is_empty() {
            bail!("no opacity tables matching {prefix}* in {}", dir.display());
        }
        entries.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.total_cmp(&b.0)));
        let mut zsets: Vec<ZSet> = Vec::new();
        for (x, z, t) in entries {
            match zsets.last_mut() {
                Some(zs) if (zs.z - z).abs() < 1e-12 => zs.tables.push((x, t)),
                _ => zsets.push(ZSet { z, tables: vec![(x, t)] }),
            }
        }
        Ok(Self { zsets })
    }

    fn eval<S: Real>(&self, x: f64, z: f64, lt: S, lr: S) -> S {
        let zs = &self.zsets;
        if zs.len() == 1 {
            return zs[0].eval(x, lt, lr);
        }
        let z = z.clamp(zs[0].z, zs[zs.len() - 1].z);
        let i = zs.partition_point(|s| s.z <= z).clamp(1, zs.len() - 1) - 1;
        let w = (z - zs[i].z) / (zs[i + 1].z - zs[i].z);
        zs[i].eval(x, lt, lr) * (1.0 - w) + zs[i + 1].eval(x, lt, lr) * w
    }
}

pub struct TableOpacity {
    high: Family,
    low: Family,
    type2: Option<Type2>,
}

impl TableOpacity {
    /// Type 1 tables only.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let high = Family::load(dir, "gs98_z")?;
        let low = Family::load(dir, "lowT_fa05_gs98_z")?;
        log::debug!(
            "loaded opacity tables from {}: Z = {:?}",
            dir.display(),
            high.zsets.iter().map(|z| z.z).collect::<Vec<_>>()
        );
        Ok(Self { high, low, type2: None })
    }

    /// Type 1 tables plus the Type 2 (C/O-enhanced) tables for base metallicity `zbase`.
    pub fn load_with_type2(dir: &Path, zbase: f64) -> anyhow::Result<Self> {
        let mut k = Self::load(dir)?;
        k.type2 = Some(Type2::load(dir, "gs98_co_z", zbase)?);
        Ok(k)
    }

    /// Weight of the Type 2 tables and the (ΔX_C, ΔX_O) excesses.
    fn type2_weight(t2: &Type2, lt: f64, comp: &Composition) -> (f64, f64, f64) {
        let ramp = |v: f64, lo: f64, hi: f64| ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
        let w = ramp(-comp.hydrogen(), -0.71, -0.70)
            * ramp(comp.metals() - t2.zbase, 0.001, 0.01)
            * ramp(lt, TYPE2_T_LO, TYPE2_T_HI);
        if w == 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let (fc, fo) = t2.zfracs();
        let dxc = comp.get(Species::C12) - t2.zbase * fc;
        let dxo = comp.get(Species::O16) + comp.get(Species::Ne20) + comp.get(Species::Mg24) - t2.zbase * fo;
        (w, dxc.max(0.0), dxo.max(0.0))
    }
}

/// log T range over which the Type 2 tables are faded in.
const TYPE2_T_LO: f64 = 4.1;
const TYPE2_T_HI: f64 = 4.2;

impl TableOpacity {
    /// log₁₀ κ, blending the low- and high-temperature families.
    fn log_kappa<S: Real>(&self, rho: S, t: S, comp: &Composition) -> S {
        let (x, z) = (comp.hydrogen(), comp.metals());
        let lt = t.log10();
        let lr = rho.log10() - lt * 3.0 + 18.0;
        if let Some(t2) = &self.type2 {
            let (w, dxc, dxo) = Self::type2_weight(t2, lt.re(), comp);
            if w >= 1.0 {
                return t2.eval(x, dxc, dxo, lt, lr);
            } else if w > 0.0 {
                return self.high.eval(x, z, lt, lr) * (1.0 - w) + t2.eval(x, dxc, dxo, lt, lr) * w;
            }
        }
        if lt.re() >= BLEND_HI {
            self.high.eval(x, z, lt, lr)
        } else if lt.re() <= BLEND_LO {
            self.low.eval(x, z, lt, lr)
        } else {
            let s = (lt - BLEND_LO) / (BLEND_HI - BLEND_LO);
            let w = -(s * std::f64::consts::PI).cos() * 0.5 + 0.5;
            self.low.eval(x, z, lt, lr) * (-w + 1.0) + self.high.eval(x, z, lt, lr) * w
        }
    }
}

impl Opacity for TableOpacity {
    fn kappa(&self, rho: f64, t: f64, comp: &Composition) -> f64 {
        10f64.powf(self.log_kappa(rho, t, comp))
    }

    fn kappa_ad(&self, rho: Ad, t: Ad, comp: &Composition) -> Ad {
        (self.log_kappa(rho, t, comp) * std::f64::consts::LN_10).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::seed;
    use proptest::prelude::*;
    use std::sync::LazyLock;

    static KAP: LazyLock<TableOpacity> =
        LazyLock::new(|| TableOpacity::load(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/data/kap"))).unwrap());

    fn rho_of(log_t: f64, log_r: f64) -> f64 {
        10f64.powf(log_r + 3.0 * log_t - 18.0)
    }

    #[test]
    fn hermite_reproduces_nodes() {
        let lt = vec![0.0, 1.0, 3.0];
        let lr = vec![0.0, 0.5, 1.0, 2.0];
        let f: Vec<f64> = lt.iter().flat_map(|a| lr.iter().map(move |b| a * b + a)).collect();
        let t = Table::new(lt.clone(), lr.clone(), f);
        for &a in &lt {
            for &b in &lr {
                assert!((t.eval::<f64>(a, b) - (a * b + a)).abs() < 1e-12);
            }
        }
        // Bilinear function is reproduced exactly inside cells too.
        assert!((t.eval(2.0f64, 0.75) - (2.0 * 0.75 + 2.0)).abs() < 1e-12);
    }

    #[test]
    fn electron_scattering_limit() {
        // Hot and tenuous: electron scattering, κ = 0.2 (1 + X), reduced by the
        // Klein–Nishina correction 1/(1 + (T/4.5×10⁸ K)^0.86).
        let c = Composition::scaled_solar(0.7, 0.02, 0.0);
        let k = KAP.kappa(rho_of(8.0, -6.0), 1e8, &c);
        let expected = 0.2 * 1.7 / (1.0 + (1e8f64 / 4.5e8).powf(0.86));
        assert!((k / expected - 1.0).abs() < 0.05, "kappa = {k}, expected {expected}");
    }

    #[test]
    fn solar_core_and_base_of_convection_zone() {
        // Standard solar model values: κ ≈ 1.3 at the centre, ≈ 20 at the BCZ.
        let core = KAP.kappa(150.0, 1.57e7, &Composition::scaled_solar(0.34, 0.019, 0.0));
        assert!((1.0..1.7).contains(&core), "core kappa = {core}");
        let bcz = KAP.kappa(0.19, 2.2e6, &Composition::scaled_solar(0.74, 0.018, 0.0));
        assert!((12.0..30.0).contains(&bcz), "BCZ kappa = {bcz}");
    }

    #[test]
    fn continuous_across_family_blend() {
        let c = Composition::scaled_solar(0.7, 0.02, 0.0);
        let mut prev: Option<f64> = None;
        for i in 0..=400 {
            let lt = 3.70 + 0.3 * i as f64 / 400.0;
            let lk = KAP.log_kappa(rho_of(lt, -3.0), 10f64.powf(lt), &c);
            if let Some(p) = prev {
                assert!((lk - p).abs() < 0.03, "jump of {} at log T = {lt}", lk - p);
            }
            prev = Some(lk);
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(300))]

        /// The interpolant is C¹, so AD derivatives match centred differences
        /// (away from the clamped table edges).
        #[test]
        fn derivatives_match_finite_differences(log_t in 3.5f64..7.5, log_r in -7.5f64..0.5, x in 0.0f64..0.75) {
            let c = Composition::scaled_solar(x, 0.018, 0.0);
            let (lrho, lt) = (rho_of(log_t, log_r).ln(), log_t * std::f64::consts::LN_10);
            let k = KAP.kappa_ad(seed(lrho, 0).exp(), seed(lt, 1).exp(), &c);
            let g = crate::ad::grad(&k);
            let h = 1e-6;
            let f = |a: f64, b: f64| KAP.kappa(a.exp(), b.exp(), &c).ln();
            let fd = [(f(lrho + h, lt) - f(lrho - h, lt)) / (2.0 * h), (f(lrho, lt + h) - f(lrho, lt - h)) / (2.0 * h)];
            for i in 0..2 {
                prop_assert!((g[i] / k.re - fd[i]).abs() < 1e-5 * (1.0 + fd[i].abs()), "d ln κ: ad {:?} fd {:?}", g, fd);
            }
        }
    }
}
