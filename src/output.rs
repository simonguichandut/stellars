//! CSV output: one history file plus profile snapshots.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Serialize;

use crate::composition::Species;
use crate::constants::*;
use crate::star::Star;

#[derive(Debug, Clone, Serialize)]
pub struct HistoryRow {
    pub model: usize,
    pub age_yr: f64,
    pub dt_yr: f64,
    pub mass_msun: f64,
    pub luminosity_lsun: f64,
    pub radius_rsun: f64,
    pub teff: f64,
    pub t_center: f64,
    pub rho_center: f64,
    pub p_center: f64,
    pub x_center: f64,
    pub y_center: f64,
    pub x_surf: f64,
    pub y_surf: f64,
    pub z_surf: f64,
    pub l_pp_lsun: f64,
    pub l_cno_lsun: f64,
    pub l_he_lsun: f64,
    /// Neutrino luminosity of the nuclear reactions.
    pub l_nu_lsun: f64,
    /// Thermal neutrino luminosity.
    pub l_nu_th_lsun: f64,
    pub l_grav_lsun: f64,
    pub m_conv_core_msun: f64,
    pub r_cz_base_rsun: f64,
    pub m_cz_base_msun: f64,
    pub mdot_msun_yr: f64,
    pub newton_iters: usize,
    /// Helium core mass: outermost point with X(¹H) < 0.1 (MESA's convention).
    pub m_he_core_msun: f64,
    /// Carbon–oxygen core mass: outermost point with X(¹H) < 0.01 and X(⁴He) < 0.1.
    pub m_co_core_msun: f64,
    /// Energy conservation over the last step, (ΔE − Δt Ė_sources)/|E|, and summed over
    /// the run (MESA's `rel_E_err` and `rel_run_E_err`); E = ∫(u − Gm/r) dm.
    pub rel_e_err: f64,
    pub rel_run_e_err: f64,
    /// Criterion that set the step that produced this model.
    pub dt_limiter: &'static str,
}

impl HistoryRow {
    pub fn from_star(star: &Star, dt: f64, mdot: f64, newton_iters: usize) -> Self {
        let c = star.center();
        let surf = star.comp.last().expect("empty model");
        let (r_cz, m_cz) = envelope_base(star);
        let n_core = star.states.iter().take_while(|s| s.convective).count();
        let m_core = if n_core == 0 { 0.0 } else { star.states[n_core - 1].m };
        Self {
            model: star.model,
            age_yr: star.age / YEAR,
            dt_yr: dt / YEAR,
            mass_msun: star.mass / MSUN,
            luminosity_lsun: star.luminosity() / LSUN,
            radius_rsun: star.radius() / RSUN,
            teff: star.teff(),
            t_center: c.t,
            rho_center: c.rho,
            p_center: c.p,
            x_center: star.comp[0].hydrogen(),
            y_center: star.comp[0].helium(),
            x_surf: surf.hydrogen(),
            y_surf: surf.helium(),
            z_surf: surf.metals(),
            l_pp_lsun: star.integrate(|s| s.eps_pp) / LSUN,
            l_cno_lsun: star.integrate(|s| s.eps_cno) / LSUN,
            l_he_lsun: star.integrate(|s| s.eps_he) / LSUN,
            l_nu_lsun: star.integrate(|s| s.eps_nu_nuc) / LSUN,
            l_nu_th_lsun: star.integrate(|s| s.eps_nu_th) / LSUN,
            l_grav_lsun: star.integrate(|s| s.eps_grav) / LSUN,
            m_conv_core_msun: m_core / MSUN,
            r_cz_base_rsun: r_cz / RSUN,
            m_cz_base_msun: m_cz / MSUN,
            mdot_msun_yr: mdot * YEAR / MSUN,
            newton_iters,
            m_he_core_msun: star
                .comp
                .iter()
                .zip(&star.states)
                .take_while(|(c, _)| c.hydrogen() < 0.1)
                .last()
                .map_or(0.0, |(_, s)| s.m / MSUN),
            m_co_core_msun: star
                .comp
                .iter()
                .zip(&star.states)
                .take_while(|(c, _)| c.hydrogen() < 0.01 && c.helium() < 0.1)
                .last()
                .map_or(0.0, |(_, s)| s.m / MSUN),
            rel_e_err: 0.0,
            rel_run_e_err: 0.0,
            dt_limiter: "",
        }
    }
}

/// (r, m) at the base of the outer convection zone, interpolated linearly to where
/// ∇_rad = ∇_ad between the last radiative and first convective points; the radiative
/// photospheric layers (T < 10⁵ K) are skipped.
fn envelope_base(star: &Star) -> (f64, f64) {
    let st = &star.states;
    let mut k = st.len() - 1;
    while k > 0 && !st[k].convective && st[k].t < 1.0e5 {
        k -= 1;
    }
    if !st[k].convective {
        return (star.radius(), star.mass);
    }
    while k > 0 && st[k - 1].convective {
        k -= 1;
    }
    if k == 0 {
        return (st[0].r, st[0].m);
    }
    let (a, b) = (&st[k - 1], &st[k]);
    let (ya, yb) = (a.nabla_rad - a.nabla_ad, b.nabla_rad - b.nabla_ad);
    let f = if ya < 0.0 && yb > 0.0 { ya / (ya - yb) } else { 1.0 };
    (a.r + f * (b.r - a.r), a.m + f * (b.m - a.m))
}

pub struct Output {
    dir: PathBuf,
    history: csv::Writer<File>,
}

#[derive(Serialize)]
struct ProfileRow {
    k: usize,
    q: f64,
    m_msun: f64,
    r_rsun: f64,
    l_lsun: f64,
    p: f64,
    t: f64,
    rho: f64,
    mu: f64,
    kappa: f64,
    nabla: f64,
    nabla_ad: f64,
    nabla_rad: f64,
    eps_nuc: f64,
    eps_pp: f64,
    eps_cno: f64,
    eps_he: f64,
    eps_nu_th: f64,
    eps_grav: f64,
    d_mix: f64,
    v_conv: f64,
    x_h_ion: f64,
    eta: f64,
    convective: u8,
    h1: f64,
    he3: f64,
    he4: f64,
    c12: f64,
    n14: f64,
    o16: f64,
    ne20: f64,
    mg24: f64,
}

impl Output {
    pub fn create(dir: &Path) -> anyhow::Result<Self> {
        fs::create_dir_all(dir.join("profiles"))
            .with_context(|| format!("creating {}", dir.display()))?;
        let history = csv::Writer::from_path(dir.join("history.csv"))?;
        Ok(Self { dir: dir.to_path_buf(), history })
    }

    pub fn write_history(&mut self, row: &HistoryRow) -> anyhow::Result<()> {
        self.history.serialize(row)?;
        self.history.flush()?;
        Ok(())
    }

    pub fn write_profile(&self, star: &Star) -> anyhow::Result<PathBuf> {
        let path = self.dir.join("profiles").join(format!("profile_{:05}.csv", star.model));
        let mut w = csv::Writer::from_path(&path)?;
        for (k, (s, c)) in star.states.iter().zip(&star.comp).enumerate() {
            let x = |sp: Species| c.get(sp);
            w.serialize(ProfileRow {
                k,
                q: star.mesh.q[k],
                m_msun: s.m / MSUN,
                r_rsun: s.r / RSUN,
                l_lsun: s.l,
                p: s.p,
                t: s.t,
                rho: s.rho,
                mu: s.mu,
                kappa: s.kappa,
                nabla: s.nabla,
                nabla_ad: s.nabla_ad,
                nabla_rad: s.nabla_rad,
                eps_nuc: s.eps_nuc,
                eps_pp: s.eps_pp,
                eps_cno: s.eps_cno,
                eps_he: s.eps_he,
                eps_nu_th: s.eps_nu_th,
                eps_grav: s.eps_grav,
                d_mix: s.d_mix,
                v_conv: s.v_conv,
                x_h_ion: s.x_h_ion,
                eta: s.eta,
                convective: s.convective as u8,
                h1: x(Species::H1),
                he3: x(Species::He3),
                he4: x(Species::He4),
                c12: x(Species::C12),
                n14: x(Species::N14),
                o16: x(Species::O16),
                ne20: x(Species::Ne20),
                mg24: x(Species::Mg24),
            })?;
        }
        w.flush()?;
        Ok(path)
    }
}
