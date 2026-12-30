//! Moteur d'indexation partage entre la ligne de commande et l'interface.
//! Une seule implementation du suivi, des passages et des signatures d'apparence.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use crate::appearance;
use crate::detect;
use crate::store::{DetRow, Store};
use crate::video;

const GAP_S: f64 = 2.0;

#[derive(Debug, Clone)]
pub struct IndexOptions {
    pub camera: String,
    pub fps: f64,
    pub width: u32,
    pub conf: f32,
    pub iou: f32,
    pub model: PathBuf,
    pub embed: Option<PathBuf>,
    pub thumbs: PathBuf,
    pub limit_seconds: f64,
}

impl Default for IndexOptions {
    fn default() -> Self {
        IndexOptions {
            camera: "camera-1".to_string(),
            fps: 3.0,
            width: 320,
            conf: 0.35,
            iou: 0.45,
            model: PathBuf::from("models/yolov8n.onnx"),
            embed: Some(PathBuf::from("models/osnet_ain_x1_0.onnx")),
            thumbs: PathBuf::from("vignettes"),
            limit_seconds: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct IndexProgress {
    pub t_s: f64,
    pub total_s: f64,
    pub frames: u64,
    pub detections: u64,
    pub passages: u64,
    pub done: bool,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct IndexSummary {
    pub frames: u64,
    pub detections: u64,
    pub passages: i64,
    pub seconds: f64,
    pub elapsed_s: f64,
    pub skipped: bool,
}

struct Track {
    id: i64,
    start_t: f64,
    last_t: f64,
    bbox: [f32; 4],
    frames: i64,
    best_score: f32,
    best_t: f64,
    best_bbox: [f32; 4],
}

pub fn center_dist(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ax = (a[0] + a[2]) * 0.5;
    let ay = (a[1] + a[3]) * 0.5;
    let bx = (b[0] + b[2]) * 0.5;
    let by = (b[1] + b[3]) * 0.5;
    ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
}

/// Indexe un fichier video et ecrit passages et signatures dans la base.
/// `progress` est appele regulierement: l'interface s'en sert pour la barre.
pub fn index_video(
    st: &mut Store,
    path: &Path,
    start_epoch: i64,
    opts: &IndexOptions,
    progress: &dyn Fn(IndexProgress),
) -> Result<IndexSummary> {
    if opts.fps <= 0.0 {
        bail!("la cadence doit etre superieure a 0 image par seconde");
    }
    if !opts.model.is_file() {
        bail!("modele de detection introuvable: {}", opts.model.display());
    }
    let info = video::probe(path)?;
    let source_id = st.upsert_source(
        &path.display().to_string(),
        &opts.camera,
        info.width as i64,
        info.height as i64,
        info.fps,
        info.duration_s,
        &info.codec,
        start_epoch,
    )?;
    let src = st.source(source_id)?.context("source introuvable")?;
    let resume = if src.finished { src.duration_s } else { src.indexed_until_s };
    if src.finished && opts.limit_seconds <= 0.0 {
        return Ok(IndexSummary {
            seconds: src.duration_s,
            skipped: true,
            ..Default::default()
        });
    }

    let mut detector = detect::Detector::load(&opts.model, opts.width as usize, opts.conf, opts.iou)?;
    let mut embedder = match &opts.embed {
        Some(p) if p.is_file() => appearance::Embedder::load(p).ok(),
        _ => None,
    };
    std::fs::create_dir_all(&opts.thumbs).ok();
    // Chemins absolus: sinon la vignette ne s'affiche pas dans l'interface.
    let dossier_vignettes =
        std::fs::canonicalize(&opts.thumbs).unwrap_or_else(|_| opts.thumbs.clone());

    let mut det_total: i64 = st
        .conn
        .query_row(
            "SELECT COUNT(*) FROM detections WHERE source_id = ?1",
            rusqlite::params![source_id],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let mut reader = video::FrameReader::spawn(path, resume, opts.fps, opts.width, &info)?;
    let fw = reader.width;
    let fh = reader.height;
    let mut idx: u32 = 0;
    let mut tracks: Vec<Track> = Vec::new();
    let mut next_track: i64 = 1;
    let mut batch: Vec<DetRow> = Vec::new();
    let mut last_report = resume - 100.0;
    let mut last_t = resume;
    let started = std::time::Instant::now();
    let total = if opts.limit_seconds > 0.0 {
        opts.limit_seconds.min(info.duration_s)
    } else {
        info.duration_s
    };

    while let Some(frame) = reader.next_frame()? {
        let t = resume + idx as f64 / opts.fps;
        if opts.limit_seconds > 0.0 && t > opts.limit_seconds {
            break;
        }
        idx += 1;
        last_t = t;
        let dets = detector.detect(&frame, fw, fh)?;
        let mut used = vec![false; dets.len()];
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, tr) in tracks.iter().enumerate() {
            if t - tr.last_t > GAP_S {
                continue;
            }
            let taille = (((tr.bbox[2] - tr.bbox[0]) + (tr.bbox[3] - tr.bbox[1])) * 0.5).max(0.05);
            for (di, d) in dets.iter().enumerate() {
                let recouvrement = detect::iou(&tr.bbox, &d.bbox);
                let distance = center_dist(&tr.bbox, &d.bbox) / taille;
                if recouvrement < 0.1 && distance > 0.9 {
                    continue;
                }
                let cout = (1.0 - recouvrement) * 0.6 + distance.min(2.0) * 0.4;
                pairs.push((cout, ti, di));
            }
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut track_used = vec![false; tracks.len()];
        let mut assignation: Vec<(usize, usize)> = Vec::new();
        for (_, ti, di) in pairs {
            if track_used[ti] || used[di] {
                continue;
            }
            track_used[ti] = true;
            used[di] = true;
            assignation.push((ti, di));
        }
        for (ti, di) in assignation {
            let d = dets[di];
            let tr = &mut tracks[ti];
            tr.bbox = d.bbox;
            tr.last_t = t;
            tr.frames += 1;
            if d.score > tr.best_score {
                tr.best_score = d.score;
                tr.best_t = t;
                tr.best_bbox = d.bbox;
            }
            batch.push(DetRow {
                t_s: t,
                ts: start_epoch + t.round() as i64,
                score: d.score,
                bbox: d.bbox,
                track: tr.id,
            });
        }
        for (i, d) in dets.iter().enumerate() {
            if used[i] {
                continue;
            }
            tracks.push(Track {
                id: next_track,
                start_t: t,
                last_t: t,
                bbox: d.bbox,
                frames: 1,
                best_score: d.score,
                best_t: t,
                best_bbox: d.bbox,
            });
            batch.push(DetRow {
                t_s: t,
                ts: start_epoch + t.round() as i64,
                score: d.score,
                bbox: d.bbox,
                track: next_track,
            });
            next_track += 1;
        }
        det_total += dets.len() as i64;
        if batch.len() >= 200 {
            st.insert_detections(source_id, &batch)?;
            batch.clear();
        }
        if t - last_report >= 5.0 {
            last_report = t;
            st.set_progress(source_id, t, idx as i64, det_total)?;
            progress(IndexProgress {
                t_s: t,
                total_s: total,
                frames: idx as u64,
                detections: det_total as u64,
                passages: tracks.len() as u64,
                done: false,
                message: format!("{:.0} s sur {:.0} s", t, total),
            });
        }
    }
    drop(reader);
    if !batch.is_empty() {
        st.insert_detections(source_id, &batch)?;
    }
    st.set_progress(source_id, last_t, idx as i64, det_total)?;

    let mut passages = 0i64;
    for tr in &tracks {
        if tr.frames < 1 {
            continue;
        }
        let start_ts = start_epoch + tr.start_t.round() as i64;
        let mut end_ts = start_epoch + (tr.last_t + 1.0 / opts.fps).round() as i64;
        if end_ts <= start_ts {
            end_ts = start_ts + 1;
        }
        let best_ts = start_epoch + tr.best_t.round() as i64;
        let thumb_name = format!(
            "{}-{:05}-{:05}.jpg",
            sanitize(&opts.camera),
            source_id,
            tr.id
        );
        let thumb_path = dossier_vignettes.join(&thumb_name);
        let thumb = match video::extract_thumb(path, tr.best_t, &info, tr.best_bbox, &thumb_path) {
            Ok(()) => Some(thumb_path.display().to_string()),
            Err(_) => None,
        };
        let pid = st.insert_passage(
            source_id,
            &opts.camera,
            start_ts,
            end_ts,
            tr.start_t,
            tr.last_t + 1.0 / opts.fps,
            tr.best_score,
            best_ts,
            tr.best_bbox,
            thumb.as_deref(),
            tr.frames,
        )?;
        if let Some(emb) = embedder.as_mut() {
            if let Ok(crop) = video::crop_raw(
                path,
                tr.best_t,
                &info,
                tr.best_bbox,
                emb.width as u32,
                emb.height as u32,
            ) {
                if crop.len() == (emb.width * emb.height * 3) as usize {
                    if let Ok(v) = emb.embed(&crop, emb.width as u32, emb.height as u32) {
                        st.insert_embedding(pid, &v)?;
                    }
                }
            }
        }
        passages += 1;
    }
    if opts.limit_seconds <= 0.0 || last_t >= info.duration_s - 1.0 {
        st.mark_finished(source_id)?;
    }

    let summary = IndexSummary {
        frames: idx as u64,
        detections: det_total as u64,
        passages,
        seconds: last_t - resume,
        elapsed_s: started.elapsed().as_secs_f64(),
        skipped: false,
    };
    progress(IndexProgress {
        t_s: last_t,
        total_s: total,
        frames: summary.frames,
        detections: summary.detections,
        passages: passages as u64,
        done: true,
        message: format!(
            "{} passages, {} images analysees",
            summary.passages, summary.frames
        ),
    });
    Ok(summary)
}

pub fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

/// Regroupe les passages par apparence. Renvoie des groupes d'identifiants.
pub fn group_passages(
    items: &[(i64, Vec<f32>)],
    threshold: f32,
    exclusions: &[(i64, i64)],
) -> Vec<(Vec<i64>, f32)> {
    let exclus = |a: i64, b: i64| -> bool {
        let (x, y) = if a < b { (a, b) } else { (b, a) };
        exclusions.iter().any(|(p, q)| *p == x && *q == y)
    };
    let mut groupes: Vec<(Vec<f32>, Vec<i64>, Vec<f32>)> = Vec::new();
    for (pid, v) in items {
        let mut best: Option<usize> = None;
        let mut best_sim = threshold;
        for (gi, g) in groupes.iter().enumerate() {
            if g.1.iter().any(|m| exclus(*m, *pid)) {
                continue;
            }
            let s = appearance::cosinus(&g.0, v);
            if s > best_sim {
                best_sim = s;
                best = Some(gi);
            }
        }
        match best {
            Some(gi) => {
                let g = &mut groupes[gi];
                g.1.push(*pid);
                g.2.push(best_sim);
                let n = g.0.len().min(v.len());
                for i in 0..n {
                    g.0[i] = (g.0[i] + v[i]) * 0.5;
                }
                appearance::l2_normalise(&mut g.0);
            }
            None => groupes.push((v.clone(), vec![*pid], vec![1.0])),
        }
    }
    groupes
        .into_iter()
        .map(|(_, ids, sims)| {
            let moyenne = if sims.len() > 1 {
                sims.iter().skip(1).sum::<f32>() / (sims.len() - 1) as f32
            } else {
                1.0
            };
            (ids, moyenne)
        })
        .collect()
}
