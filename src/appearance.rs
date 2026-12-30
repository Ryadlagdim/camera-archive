//! Apparence corporelle, sans visage.
//!
//! Un modele OSNet (re-identification de personnes) transforme le recadrage du
//! corps en un vecteur de 512 valeurs. Deux passages se ressemblent quand le
//! cosinus entre leurs vecteurs est eleve. Aucun visage n'est utilise, aucune
//! identite n'est stockee: seulement une signature d'apparence, a valider a la main.

use anyhow::{bail, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

pub struct Embedder {
    session: Session,
    input_name: String,
    pub batch: usize,
    pub height: usize,
    pub width: usize,
    pub dim: usize,
}

impl Embedder {
    pub fn load(path: &Path) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(4);
        let session = Session::builder()?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .commit_from_file(path)?;
        let input_name = session
            .inputs
            .first()
            .map(|i| i.name.to_string())
            .unwrap_or_else(|| "input".to_string());
        let mut e = Embedder {
            session,
            input_name,
            batch: 1,
            height: 256,
            width: 128,
            dim: 512,
        };
        // Le modele peut imposer une taille et un lot fixes: on essaie les
        // combinaisons courantes en validant par une vraie inference.
        for (b, h, w) in [
            (1usize, 256usize, 128usize),
            (16, 256, 128),
            (1, 128, 64),
            (16, 128, 64),
        ] {
            e.batch = b;
            e.height = h;
            e.width = w;
            if e.run(&vec![0f32; 3 * b * h * w]).is_ok() {
                return Ok(e);
            }
        }
        bail!("le modele d'apparence refuse toutes les tailles essayees")
    }

    fn run(&mut self, chw: &[f32]) -> Result<Vec<f32>> {
        let tensor =
            Tensor::from_array((vec![self.batch, 3, self.height, self.width], chw.to_vec()))?;
        let outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        if let Some(d) = shape.last() {
            self.dim = *d as usize;
        }
        Ok(data.to_vec())
    }

    /// Signature d'apparence d'un recadrage RGB24 (w x h).
    pub fn embed(&mut self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<f32>> {
        let mut chw = vec![0f32; 3 * self.height * self.width];
        resize_imagenet(rgb, w, h, &mut chw, self.height, self.width);
        let mut lot = Vec::with_capacity(3 * self.batch * self.height * self.width);
        for _ in 0..self.batch {
            lot.extend_from_slice(&chw);
        }
        let out = self.run(&lot)?;
        let dim = self.dim.min(out.len());
        let mut v = out[0..dim].to_vec();
        l2_normalise(&mut v);
        Ok(v)
    }
}

pub fn l2_normalise(v: &mut [f32]) {
    let norme: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norme > 1e-8 {
        for x in v.iter_mut() {
            *x /= norme;
        }
    }
}

pub fn cosinus(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// Recadrage du corps redimensionne en (h x w), normalise comme ImageNet.
fn resize_imagenet(rgb: &[u8], sw: u32, sh: u32, out: &mut [f32], h: usize, w: usize) {
    const MOY: [f32; 3] = [0.485, 0.456, 0.406];
    const ECART: [f32; 3] = [0.229, 0.224, 0.225];
    let plane = h * w;
    let sx = sw as f32 / w as f32;
    let sy = sh as f32 / h as f32;
    for y in 0..h {
        let src_y = ((y as f32 + 0.5) * sy - 0.5).max(0.0);
        let y0 = src_y.floor() as u32;
        let y1 = (y0 + 1).min(sh.saturating_sub(1));
        let wy = (src_y - y0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            let src_x = ((x as f32 + 0.5) * sx - 0.5).max(0.0);
            let x0 = src_x.floor() as u32;
            let x1 = (x0 + 1).min(sw.saturating_sub(1));
            let wx = (src_x - x0 as f32).clamp(0.0, 1.0);
            let i00 = ((y0 * sw + x0) * 3) as usize;
            let i10 = ((y0 * sw + x1) * 3) as usize;
            let i01 = ((y1 * sw + x0) * 3) as usize;
            let i11 = ((y1 * sw + x1) * 3) as usize;
            for c in 0..3 {
                let p00 = rgb[i00 + c] as f32;
                let p10 = rgb[i10 + c] as f32;
                let p01 = rgb[i01 + c] as f32;
                let p11 = rgb[i11 + c] as f32;
                let v = p00 * (1.0 - wx) * (1.0 - wy)
                    + p10 * wx * (1.0 - wy)
                    + p01 * (1.0 - wx) * wy
                    + p11 * wx * wy;
                out[c * plane + y * w + x] = (v / 255.0 - MOY[c]) / ECART[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosinus_de_deux_vecteurs_identiques() {
        let mut a = vec![0.3f32, 0.4, 0.5];
        l2_normalise(&mut a);
        assert!((cosinus(&a, &a) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cosinus_de_deux_vecteurs_opposes() {
        let mut a = vec![1.0f32, 0.0];
        let mut b = vec![-1.0f32, 0.0];
        l2_normalise(&mut a);
        l2_normalise(&mut b);
        assert!((cosinus(&a, &b) + 1.0).abs() < 1e-5);
    }
}
