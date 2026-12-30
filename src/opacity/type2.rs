//! OPAL Type 2 tables: opacities for C- and O-enhanced mixtures (Iglesias & Rogers
//! 1993), in MESA's `kap_data` format (`gs98_co_z*_x*.data`).
//!
//! Each file holds, for one X and base metallicity Z_base, 58 tables at excesses
//! (ΔX_C, ΔX_O) over the base mixture's carbon and oxygen, on a triangular grid bounded
//! by ΔX_C + ΔX_O ≤ D = 1 − X − Z_base (the edge has Y = 0). The grid is symmetric
//! about the diagonal ΔX_C = ΔX_O. On each side, the tables form rows of constant
//! min(ΔX_C, ΔX_O) = g, with g ∈ {0, 0.01, 0.03, 0.1, 0.2, 0.4} (those with 2g ≤ D). Each
//! row runs from the diagonal (g, g) to the edge (D − g, g).
//!
//! Interpolation at (ΔX_C, ΔX_O): with lo = min, hi = max, the fractional position
//! s = (hi − lo)/(D − 2 lo) between diagonal and edge is kept; in the two rows that
//! bracket lo, κ is interpolated linearly along the row at the point with the same s,
//! then linearly in lo between the rows. This is continuous everywhere, including
//! across the diagonal. Above the last row (both excesses > 0.4, or > 0.2 at X = 0.35),
//! the last row is used. Points beyond the edge (possible when interpolating between X)
//! are scaled back onto it.

use std::path::Path;

use anyhow::{Context, bail, ensure};

use super::tables::Table;
use crate::ad::Real;

/// One row: g, and its tables as (position along the row = the larger excess, index).
struct Row {
    g: f64,
    nodes: Vec<(f64, usize)>,
}

/// All tables of one file (one X, one Z_base).
pub(super) struct Type2Set {
    pub(super) x: f64,
    /// Base-mixture mass fractions of C, O, Ne relative to Z.
    pub(super) zfrac_c: f64,
    pub(super) zfrac_o: f64,
    d: f64,
    tables: Vec<Table>,
    /// Rows on the C-rich side (ΔX_C ≥ ΔX_O = g) and the O-rich side.
    rows_c: Vec<Row>,
    rows_o: Vec<Row>,
}

fn numbers(line: &str) -> anyhow::Result<Vec<f64>> {
    line.split_whitespace().map(|s| s.parse::<f64>().with_context(|| format!("bad number {s:?}"))).collect()
}

impl Type2Set {
    pub(super) fn parse(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();
        lines.next(); // description
        lines.next(); // header names
        let hdr = numbers(lines.next().context("missing header")?)?;
        ensure!(hdr.len() >= 15 && hdr[0] == 2.0, "not a Type 2 file");
        let (n_tables, x, z, zfrac_c, zfrac_o) = (hdr[2] as usize, hdr[3], hdr[4], hdr[5], hdr[7]);
        let (n_r, n_t) = (hdr[9] as usize, hdr[12] as usize);
        let d = 1.0 - x - z;

        let mut tables = Vec::with_capacity(n_tables);
        let mut excess = Vec::with_capacity(n_tables);
        let mut rest = lines.filter(|l| !l.trim().is_empty()).peekable();
        while tables.len() < n_tables {
            let line = rest.next().context("unexpected end of file")?;
            if !line.trim_start().starts_with("Table") {
                continue;
            }
            // "Table X Y Zbase dXC dXO" then the values.
            let v = numbers(rest.next().context("missing table header")?)?;
            ensure!(v.len() == 6, "bad table header");
            excess.push((v[4], v[5]));
            rest.next(); // "logT  logR = ..."
            let log_r = numbers(rest.next().context("missing logR row")?)?;
            ensure!(log_r.len() == n_r, "logR row with {} entries", log_r.len());
            let mut log_t = Vec::with_capacity(n_t);
            let mut f = Vec::with_capacity(n_t * n_r);
            for _ in 0..n_t {
                let v = numbers(rest.next().context("missing table row")?)?;
                ensure!(v.len() == n_r + 1, "row with {} entries, expected {}", v.len(), n_r + 1);
                log_t.push(v[0]);
                f.extend_from_slice(&v[1..]);
            }
            tables.push(Table::new(log_t, log_r, f));
        }

        // Rows: g from the diagonal tables; nodes on each side.
        let mut gs: Vec<f64> = excess.iter().filter(|(c, o)| (c - o).abs() < 1e-9).map(|e| e.0).collect();
        gs.sort_by(f64::total_cmp);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
        let rows = |c_rich: bool| -> anyhow::Result<Vec<Row>> {
            gs.iter()
                .map(|&g| {
                    let mut nodes: Vec<(f64, usize)> = excess
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &(c, o))| {
                            let (lo, hi) = if c_rich { (o, c) } else { (c, o) };
                            (close(lo, g) && hi >= g - 1e-9).then_some((hi, i))
                        })
                        .collect();
                    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let (first, last) = (nodes[0].0, nodes[nodes.len() - 1].0);
                    if !close(first, g) || !close(last, d - g) {
                        bail!("row g = {g} spans [{first}, {last}], expected [{g}, {}]", d - g);
                    }
                    Ok(Row { g, nodes })
                })
                .collect()
        };
        let (rows_c, rows_o) = (rows(true)?, rows(false)?);
        Ok(Self { x, zfrac_c, zfrac_o, d, tables, rows_c, rows_o })
    }

    /// log₁₀ κ at excesses (dxc, dxo) ≥ 0.
    pub(super) fn eval<S: Real>(&self, dxc: f64, dxo: f64, lt: S, lr: S) -> S {
        let (mut c, mut o) = (dxc.max(0.0), dxo.max(0.0));
        if c + o > self.d {
            let f = self.d / (c + o);
            c *= f;
            o *= f;
        }
        let (lo, hi, rows) = if c >= o { (o, c, &self.rows_c) } else { (c, o, &self.rows_o) };
        let span = self.d - 2.0 * lo;
        let s = if span > 1e-12 { ((hi - lo) / span).clamp(0.0, 1.0) } else { 0.0 };
        let row_eval = |row: &Row| -> S {
            let p = row.g + s * (self.d - 2.0 * row.g);
            let n = &row.nodes;
            let k = n.partition_point(|&(q, _)| q <= p).clamp(1, n.len() - 1) - 1;
            let w = ((p - n[k].0) / (n[k + 1].0 - n[k].0)).clamp(0.0, 1.0);
            self.tables[n[k].1].eval(lt, lr) * (1.0 - w) + self.tables[n[k + 1].1].eval(lt, lr) * w
        };
        let last = rows.len() - 1;
        if lo >= rows[last].g {
            return row_eval(&rows[last]);
        }
        let j = rows.partition_point(|r| r.g <= lo).clamp(1, last) - 1;
        let w = (lo - rows[j].g) / (rows[j + 1].g - rows[j].g);
        row_eval(&rows[j]) * (1.0 - w) + row_eval(&rows[j + 1]) * w
    }
}

/// Type 2 tables for the two metallicities that bracket Z_base, each a set over X.
pub(super) struct Type2 {
    pub(super) zbase: f64,
    /// [(z, sets sorted by x)], one or two entries.
    zsets: Vec<(f64, Vec<Type2Set>)>,
}

impl Type2 {
    pub(super) fn load(dir: &Path, prefix: &str, zbase: f64) -> anyhow::Result<Self> {
        let mut files: Vec<(f64, std::path::PathBuf)> = Vec::new();
        for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let path = e?.path();
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or_default().to_owned();
            if let Some(rest) = name.strip_prefix(prefix)
                && let Some(zs) = rest.split("_x").next()
                && name.ends_with(".data")
            {
                files.push((zs.parse().with_context(|| format!("metallicity in {name}"))?, path));
            }
        }
        let mut zs: Vec<f64> = files.iter().map(|f| f.0).collect();
        zs.sort_by(f64::total_cmp);
        zs.dedup();
        ensure!(!zs.is_empty(), "no Type 2 tables matching {prefix}* in {}", dir.display());
        let zc = zbase.clamp(zs[0], zs[zs.len() - 1]);
        let i = zs.partition_point(|&z| z <= zc).clamp(1, zs.len().max(2) - 1) - 1;
        let wanted: Vec<f64> = if zs.len() == 1 || (zs[i] - zc).abs() < 1e-12 { vec![zs[i]] } else { vec![zs[i], zs[i + 1]] };
        let mut zsets = Vec::new();
        for z in wanted {
            let mut sets: Vec<Type2Set> = files
                .iter()
                .filter(|f| f.0 == z)
                .map(|f| Type2Set::parse(&f.1).with_context(|| format!("parsing {}", f.1.display())))
                .collect::<anyhow::Result<_>>()?;
            sets.sort_by(|a, b| a.x.total_cmp(&b.x));
            zsets.push((z, sets));
        }
        Ok(Self { zbase, zsets })
    }

    /// Base-mixture C and O fractions of Z.
    pub(super) fn zfracs(&self) -> (f64, f64) {
        let s = &self.zsets[0].1[0];
        (s.zfrac_c, s.zfrac_o)
    }

    /// log₁₀ κ for hydrogen fraction x and excesses (dxc, dxo), at Z_base.
    pub(super) fn eval<S: Real>(&self, x: f64, dxc: f64, dxo: f64, lt: S, lr: S) -> S {
        let in_x = |sets: &[Type2Set]| -> S {
            let x = x.clamp(sets[0].x, sets[sets.len() - 1].x);
            let i = sets.partition_point(|s| s.x <= x).clamp(1, sets.len() - 1) - 1;
            let w = (x - sets[i].x) / (sets[i + 1].x - sets[i].x);
            sets[i].eval(dxc, dxo, lt, lr) * (1.0 - w) + sets[i + 1].eval(dxc, dxo, lt, lr) * w
        };
        match self.zsets.as_slice() {
            [(_, a)] => in_x(a),
            [(za, a), (zb, b)] => {
                let w = ((self.zbase - za) / (zb - za)).clamp(0.0, 1.0);
                in_x(a) * (1.0 - w) + in_x(b) * w
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opacity::Opacity;
    use crate::opacity::TableOpacity;
    use crate::composition::{Composition, Species};
    use std::sync::LazyLock;

    const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/kap");

    static SET: LazyLock<Type2Set> =
        LazyLock::new(|| Type2Set::parse(&Path::new(DIR).join("gs98_co_z0.02_x0.0.data")).unwrap());
    static KAP: LazyLock<TableOpacity> = LazyLock::new(|| TableOpacity::load_with_type2(Path::new(DIR), 0.02).unwrap());

    /// He-burning core composition: X = 0, metals at Z_base = 0.02 plus (C, O) excess.
    fn core(xc_excess: f64, xo_excess: f64) -> Composition {
        let mut c = Composition::scaled_solar(0.0, 0.02, 0.0);
        let y = c.get(Species::He4);
        c.x[Species::C12 as usize] += xc_excess;
        c.x[Species::O16 as usize] += xo_excess;
        c.x[Species::He4 as usize] = y - xc_excess - xo_excess;
        c
    }

    #[test]
    fn reproduces_table_nodes_and_rows_span_the_triangle() {
        assert_eq!(SET.tables.len(), 58);
        assert!((SET.d - 0.98).abs() < 1e-12);
        let g: Vec<f64> = SET.rows_c.iter().map(|r| r.g).collect();
        assert_eq!(g, vec![0.0, 0.01, 0.03, 0.1, 0.2, 0.4]);
        let (lt, lr): (f64, f64) = (7.5, -3.0);
        let nodes = SET.rows_c.iter().flat_map(|r| r.nodes.iter().map(move |&(hi, i)| (hi, r.g, i)));
        let nodes = nodes.chain(SET.rows_o.iter().flat_map(|r| r.nodes.iter().map(move |&(hi, i)| (r.g, hi, i))));
        for (c, o, i) in nodes {
            {
                let v: f64 = SET.eval(c, o, lt, lr);
                let want = SET.tables[i].eval(lt, lr);
                assert!((v - want).abs() < 1e-12, "({c}, {o}): {v} vs {want}");
            }
        }
    }

    #[test]
    fn continuous_across_diagonal_and_edge() {
        let (lt, lr): (f64, f64) = (7.8, -2.0);
        for c in [0.005, 0.05, 0.15, 0.3, 0.45] {
            let (a, b) = (SET.eval(c + 1e-7, c, lt, lr), SET.eval(c, c + 1e-7, lt, lr));
            assert!((a - b).abs() < 1e-5, "diagonal at {c}: {a} vs {b}");
        }
        // Beyond the edge: scaled back onto it.
        assert!((SET.eval(0.6, 0.5, lt, lr) - SET.eval(0.6 * 0.98 / 1.1, 0.5 * 0.98 / 1.1, lt, lr)).abs() < 1e-12);
    }

    #[test]
    fn zero_excess_matches_type1_tables() {
        // The Type 2 table with no excess is the base mixture: it agrees with the
        // Type 1 table at the same X and Z to OPAL's precision.
        let k1 = TableOpacity::load(Path::new(DIR)).unwrap();
        for (lt, lr) in [(5.0, -4.0), (6.0, -3.0), (7.0, -2.0), (8.0, -3.0)] {
            let t = 10f64.powf(lt);
            let rho = 10f64.powf(lr + 3.0 * lt - 18.0);
            let comp = Composition::scaled_solar(0.0, 0.02, 0.0);
            let a = k1.kappa(rho, t, &comp).log10();
            let b: f64 = SET.eval(0.0, 0.0, lt, lr);
            assert!((a - b).abs() < 0.03, "log T = {lt}: Type 1 {a}, Type 2 {b}");
        }
    }

    #[test]
    fn carbon_and_oxygen_raise_the_opacity_of_helium_burning_cores() {
        // Free-free and bound-free absorption scale as Σ X Z²/A: 1 for He, 3 for C, 4 for O.
        let (t, rho) = (1.0e8, 1.0e4);
        let k_he = KAP.kappa(rho, t, &core(0.0, 0.0));
        let k_c = KAP.kappa(rho, t, &core(0.5, 0.0));
        let k_o = KAP.kappa(rho, t, &core(0.0, 0.5));
        assert!(k_he < k_c && k_c < k_o, "{k_he} {k_c} {k_o}");
        // Electron scattering (0.2 cm²/g for X = 0) bounds all of them from below.
        assert!(k_he > 0.2);
        // Without Type 2, Z would be clamped to the Type 1 maximum (0.04).
        let k1 = TableOpacity::load(Path::new(DIR)).unwrap();
        assert!(k1.kappa(rho, t, &core(0.0, 0.5)) < k_o);
    }

    #[test]
    fn blend_is_continuous_in_composition() {
        // Across ΔZ = 0.001 (Type 2 starts) and 0.01 (Type 2 only).
        let (t, rho) = (5.0e7, 3.0e2);
        for dz in [0.001, 0.01] {
            let a = KAP.kappa(rho, t, &core(dz * (1.0 - 1e-6), 0.0));
            let b = KAP.kappa(rho, t, &core(dz * (1.0 + 1e-6), 0.0));
            assert!((a / b - 1.0).abs() < 1e-5, "ΔZ = {dz}: {a} vs {b}");
        }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        use crate::ad::{grad, seed};
        let comp = core(0.2, 0.3);
        for (t, rho) in [(1.0e8, 1.0e4), (3.0e7, 10.0), (2.0e5, 1e-5)] {
            let k = grad(&KAP.kappa_ad(seed(rho, 0), seed(t, 1), &comp));
            let h = 1e-6;
            let dr = (KAP.kappa(rho * (1.0 + h), t, &comp) - KAP.kappa(rho * (1.0 - h), t, &comp)) / (2.0 * h * rho);
            let dt = (KAP.kappa(rho, t * (1.0 + h), &comp) - KAP.kappa(rho, t * (1.0 - h), &comp)) / (2.0 * h * t);
            assert!((k[0] / dr - 1.0).abs() < 1e-4, "d/dρ at T = {t:e}: {} vs {dr}", k[0]);
            assert!((k[1] / dt - 1.0).abs() < 1e-4, "d/dT at T = {t:e}: {} vs {dt}", k[1]);
        }
    }
}
