//! Detection de personnes: YOLOv8n en ONNX, execute par ONNX Runtime (CPU).
//! Aucun service externe: le modele et le runtime sont fournis avec l'application.

use anyhow::{bail, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

#[derive(Clone, Copy)]
pub struct Detection {
    pub score: f32,
    /// Boite normalisee 0..1 dans l'image source: x1, y1, x2, y2.
    pub bbox: [f32; 4],
}

pub struct Detector {
    session: Session,
    input_name: String,
    pub size: usize,
    pub conf: f32,
    pub iou: f32,
}

impl Detector {
    pub fn load(path: &Path, size: usize, conf: f32, iou: f32) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(4);
        let session = Session::builder()
            .with_context(|| format!("initialisation d'ONNX Runtime"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .commit_from_file(path)
            .with_context(|| format!("chargement du modele {}", path.display()))?;
        let input_name = session
            .inputs
            .first()
            .map(|i| i.name.to_string())
            .unwrap_or_else(|| "images".to_string());
        let mut det = Detector {
            session,
            input_name,
            size,
            conf,
            iou,
        };
        // Le modele peut imposer une taille d'entree fixe: on essaie la taille
        // demandee puis les tailles courantes, en validant par une vraie inference.
        for cand in [size, 640, 320] {
            det.size = cand;
            if det.infer(&vec![0f32; 3 * cand * cand]).is_ok() {
                if cand != size {
                    eprintln!(
                        "Note: le modele impose une entree de {} px, {} px refusee.",
                        cand, size
                    );
                }
                return Ok(det);
            }
        }
        bail!("le modele refuse toutes les tailles d'entree essayees")
    }

    fn infer(&mut self, chw: &[f32]) -> Result<(Vec<usize>, Vec<f32>)> {
        let tensor = Tensor::from_array((vec![1usize, 3, self.size, self.size], chw.to_vec()))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        Ok((dims, data.to_vec()))
    }

    /// Detecte les personnes sur une image RGB24 de (fw x fh).
    pub fn detect(&mut self, frame: &[u8], fw: u32, fh: u32) -> Result<Vec<Detection>> {
        let (chw, scale, pad_x, pad_y) = letterbox(frame, fw, fh, self.size);
        let (shape, data) = self.infer(&chw)?;
        if shape.len() != 3 {
            bail!("sortie du modele inattendue: {:?}", shape);
        }
        // Dispositions possibles: [1, 84, N] (export brut) ou [1, N, 84].
        let (channels, anchors, transposed) = if shape[1] <= shape[2] {
            (shape[1], shape[2], false)
        } else {
            (shape[2], shape[1], true)
        };
        let at = |c: usize, i: usize| -> f32 {
            if transposed {
                data[i * channels + c]
            } else {
                data[c * anchors + i]
            }
        };
        let mut raw: Vec<Detection> = Vec::new();
        for i in 0..anchors {
            if channels == 6 {
                let score = at(4, i);
                let class = at(5, i);
                if score < self.conf || class.round() as i32 != 0 {
                    continue;
                }
                raw.push(Detection {
                    score,
                    bbox: self.to_norm([at(0, i), at(1, i), at(2, i), at(3, i)], scale, pad_x, pad_y, fw, fh),
                });
            } else {
                let score = at(4, i); // classe 0 = personne (COCO)
                if score < self.conf {
                    continue;
                }
                let cx = at(0, i);
                let cy = at(1, i);
                let w = at(2, i);
                let h = at(3, i);
                raw.push(Detection {
                    score,
                    bbox: self.to_norm(
                        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
                        scale,
                        pad_x,
                        pad_y,
                        fw,
                        fh,
                    ),
                });
            }
        }
        Ok(nms(raw, self.iou))
    }

    fn to_norm(&self, b: [f32; 4], scale: f32, pad_x: f32, pad_y: f32, fw: u32, fh: u32) -> [f32; 4] {
        let x1 = ((b[0] - pad_x) / scale / fw as f32).clamp(0.0, 1.0);
        let y1 = ((b[1] - pad_y) / scale / fh as f32).clamp(0.0, 1.0);
        let x2 = ((b[2] - pad_x) / scale / fw as f32).clamp(0.0, 1.0);
        let y2 = ((b[3] - pad_y) / scale / fh as f32).clamp(0.0, 1.0);
        [x1, y1, x2, y2]
    }
}

/// Redimensionne en gardant le ratio et complete en gris 114 jusqu'a size x size.
/// Renvoie les donnees CHW normalisees, l'echelle appliquee et les marges.
pub fn letterbox(frame: &[u8], fw: u32, fh: u32, size: usize) -> (Vec<f32>, f32, f32, f32) {
    let scale = (size as f32 / fw as f32).min(size as f32 / fh as f32);
    let nw = ((fw as f32 * scale).round() as usize).clamp(1, size);
    let nh = ((fh as f32 * scale).round() as usize).clamp(1, size);
    let pad_x = (size - nw) / 2;
    let pad_y = (size - nh) / 2;
    let mut data = vec![114.0f32 / 255.0; 3 * size * size];
    let plane = size * size;
    for y in 0..nh {
        let sy = (y as f32 + 0.5) / scale - 0.5;
        let y0 = sy.floor().max(0.0) as u32;
        let y1 = (y0 + 1).min(fh.saturating_sub(1));
        let wy = (sy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..nw {
            let sx = (x as f32 + 0.5) / scale - 0.5;
            let x0 = sx.floor().max(0.0) as u32;
            let x1 = (x0 + 1).min(fw.saturating_sub(1));
            let wx = (sx - x0 as f32).clamp(0.0, 1.0);
            let idx00 = ((y0 * fw + x0) * 3) as usize;
            let idx10 = ((y0 * fw + x1) * 3) as usize;
            let idx01 = ((y1 * fw + x0) * 3) as usize;
            let idx11 = ((y1 * fw + x1) * 3) as usize;
            let dy = pad_y + y;
            let dx = pad_x + x;
            let o = dy * size + dx;
            for c in 0..3 {
                let p00 = frame[idx00 + c] as f32;
                let p10 = frame[idx10 + c] as f32;
                let p01 = frame[idx01 + c] as f32;
                let p11 = frame[idx11 + c] as f32;
                let v = p00 * (1.0 - wx) * (1.0 - wy)
                    + p10 * wx * (1.0 - wy)
                    + p01 * (1.0 - wx) * wy
                    + p11 * wx * wy;
                data[c * plane + o] = v / 255.0;
            }
        }
    }
    (data, scale, pad_x as f32, pad_y as f32)
}

pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub fn nms(mut dets: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<Detection> = Vec::new();
    for d in dets {
        if kept.iter().all(|k| iou(&k.bbox, &d.bbox) <= iou_thr) {
            kept.push(d);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_garde_le_ratio() {
        let frame = vec![128u8; 320 * 180 * 3];
        let (data, scale, pad_x, pad_y) = letterbox(&frame, 320, 180, 320);
        assert!((scale - 1.0).abs() < 1e-3);
        assert_eq!(pad_x, 0.0);
        assert_eq!(pad_y, 70.0);
        assert_eq!(data.len(), 3 * 320 * 320);
        // La zone completee doit rester au gris 114.
        assert!((data[0] - 114.0 / 255.0).abs() < 1e-6);
        // Le centre de l'image doit etre la valeur source.
        let idx = 160 * 320 + 160;
        assert!((data[idx] - 128.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn nms_supprime_les_doublons() {
        let a = Detection { score: 0.9, bbox: [0.1, 0.1, 0.5, 0.9] };
        let b = Detection { score: 0.8, bbox: [0.11, 0.1, 0.5, 0.9] };
        let c = Detection { score: 0.7, bbox: [0.6, 0.1, 0.95, 0.9] };
        let kept = nms(vec![a, b, c], 0.45);
        assert_eq!(kept.len(), 2);
    }

    #[test]
    fn iou_vaut_un_pour_la_meme_boite() {
        let a = [0.0, 0.0, 1.0, 1.0];
        assert!((iou(&a, &a) - 1.0).abs() < 1e-6);
    }
}
