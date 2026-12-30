//! Lagrangian mesh in fractional mass q = m/M.
//!
//! Points are described by z = ln(q/(1−q)), which keeps full relative precision in q
//! near the centre and in 1 − q near the surface. The initial mesh is uniform in the
//! coordinate ξ = W q + z: logarithmic in q near the centre, logarithmic in 1 − q near
//! the surface (needed to resolve the thin outer layers), roughly uniform in the bulk.
//! The last point is the photosphere, q = 1.

#[derive(Debug, Clone)]
pub struct Mesh {
    /// z = ln(q/(1−q)) for all points except the photosphere.
    pub z: Vec<f64>,
    /// Weight W of the mesh coordinate ξ = W q + z.
    pub weight: f64,
    /// Fractional mass at each point.
    pub q: Vec<f64>,
    /// Fractional mass between point k and k+1 (accurate near the surface).
    pub dq: Vec<f64>,
    /// Fractional mass associated with each point (for integrals and mixing).
    pub w: Vec<f64>,
    /// Share of each interval's mass given to its outer point (the inner one gets
    /// 1 − θ), in the energy equation and in `w`. ½ is the trapezoid rule. An
    /// alternating pattern in ε cancels in every interval when θ = ½, which leaves a
    /// near null space when ε_grav is large (very short steps); θ > ½ removes it.
    pub theta: f64,
}

pub fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Mesh {
    pub fn new(n: usize, q_center: f64, surface_dq: f64, weight: f64) -> Self {
        assert!(n >= 10);
        let z0 = (q_center / (1.0 - q_center)).ln();
        let zs = ((1.0 - surface_dq) / surface_dq).ln();
        let (xi0, xis) = (xi(weight, z0), xi(weight, zs));
        let z = (0..n - 1)
            .map(|i| z_of_xi(weight, xi0 + (xis - xi0) * i as f64 / (n - 2) as f64, z0, zs))
            .collect();
        Self::from_logit(z, weight)
    }

    pub fn from_logit(z: Vec<f64>, weight: f64) -> Self {
        let n = z.len() + 1;
        let mut q: Vec<f64> = z.iter().map(|&zi| logistic(zi)).collect();
        let mut omq: Vec<f64> = z.iter().map(|&zi| logistic(-zi)).collect();
        q.push(1.0);
        omq.push(0.0);
        let dq: Vec<f64> = (0..n - 1)
            .map(|k| if q[k] < 0.5 { q[k + 1] - q[k] } else { omq[k] - omq[k + 1] })
            .collect();
        Self { z, weight, q, dq, w: Vec::new(), theta: 0.5 }.with_theta(0.5)
    }

    /// The same mesh with interval mass split θ (outer point) : 1 − θ (inner point).
    pub fn with_theta(mut self, theta: f64) -> Self {
        let (n, q, dq) = (self.q.len(), &self.q, &self.dq);
        let mut w = vec![0.0; n];
        w[0] = q[0] + (1.0 - theta) * dq[0];
        for k in 1..n - 1 {
            w[k] = theta * dq[k - 1] + (1.0 - theta) * dq[k];
        }
        w[n - 1] = theta * dq[n - 2];
        self.w = w;
        self.theta = theta;
        self
    }

    pub fn len(&self) -> usize {
        self.q.len()
    }

    /// The mesh after the total mass changes from `m_old` to `m_new` < `m_old`, with
    /// the mass removed from the surface: interior points keep their mass coordinate
    /// m, and only an outer layer (at least 20 times the mass lost, and ≥ 2% of the
    /// star) is compressed, with 1 − q scaled by a constant so that the surface
    /// resolution is kept. (The composition must then be remapped by m.)
    pub fn after_mass_loss(&self, m_old: f64, m_new: f64) -> Self {
        let dm = m_old - m_new;
        if dm <= 0.0 {
            return self.clone();
        }
        let layer = (20.0 * dm).max(0.02 * m_old).min(0.5 * m_old).max(1.01 * dm);
        let m_t = m_old - layer;
        let shrink = m_old * (m_new - m_t) / (m_new * (m_old - m_t));
        let z = self
            .z
            .iter()
            .map(|&zk| {
                let (q, omq) = (logistic(zk), logistic(-zk));
                if q * m_old <= m_t {
                    let q_new = q * m_old / m_new;
                    (q_new / (1.0 - q_new)).ln()
                } else {
                    let omq_new = omq * shrink;
                    ((1.0 - omq_new) / omq_new).ln()
                }
            })
            .collect();
        Self::from_logit(z, self.weight).with_theta(self.theta)
    }

    /// Mesh coordinate ξ of point k (not defined for the photosphere).
    pub fn xi(&self, k: usize) -> f64 {
        xi(self.weight, self.z[k])
    }
}

pub fn xi(weight: f64, z: f64) -> f64 {
    weight * logistic(z) + z
}

/// Invert ξ(z), which is monotonic, by bisection.
fn z_of_xi(weight: f64, target: f64, z_lo: f64, z_hi: f64) -> f64 {
    let (mut lo, mut hi) = (z_lo - 1.0, z_hi + 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if xi(weight, mid) < target { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_loss_keeps_interior_mass_coordinates() {
        let mesh = Mesh::new(400, 1e-6, 1e-11, 25.0);
        let (m_old, m_new) = (1.0, 0.999);
        let after = mesh.after_mass_loss(m_old, m_new);
        assert_eq!(after.len(), mesh.len());
        let mut kept = 0;
        for k in 0..mesh.len() - 1 {
            let (m0, m1) = (mesh.q[k] * m_old, after.q[k] * m_new);
            if m0 <= m_old - 0.02 {
                assert!((m1 / m0 - 1.0).abs() < 1e-12, "point {k}: m {m0} -> {m1}");
                kept += 1;
            }
            assert!(after.q[k] < after.q[k + 1]);
        }
        assert!(kept > 250);
        // The outer layer is compressed uniformly in 1 − q (surface resolution kept).
        let n = mesh.len();
        let ratio = (1.0 - after.q[n - 2]) / (1.0 - mesh.q[n - 2]);
        let expect = m_old * (m_new - 0.98) / (m_new * 0.02);
        assert!((ratio / expect - 1.0).abs() < 1e-6, "{ratio} vs {expect}");
        // Large losses (envelope stripping) still give a valid mesh.
        let stripped = mesh.after_mass_loss(1.0, 0.6);
        assert!(stripped.q.windows(2).all(|w| w[0] < w[1]) && stripped.z.iter().all(|z| z.is_finite()));
    }

    #[test]
    fn initial_mesh_layout() {
        let (n, qc, sdq, w) = (300, 1e-6, 1e-11, 25.0);
        let m = Mesh::new(n, qc, sdq, w);
        assert_eq!(m.len(), n);
        assert!((m.q[0] / qc - 1.0).abs() < 1e-9);
        assert!((m.dq[n - 2] / sdq - 1.0).abs() < 1e-6, "surface dq = {:e}", m.dq[n - 2]);
        assert!(m.q.windows(2).all(|p| p[1] > p[0]));
        assert!((m.w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        // Uniform in ξ.
        let d0 = m.xi(1) - m.xi(0);
        assert!((1..n - 2).all(|k| ((m.xi(k + 1) - m.xi(k)) / d0 - 1.0).abs() < 1e-9));
    }
}
