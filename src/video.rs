//! Lecture video via ffmpeg/ffprobe en sous-processus.
//! On ne lie pas FFmpeg en C: on l'appelle, ce qui evite toute dependance
//! de compilation sur Windows et permet de livrer un ffmpeg.exe a cote.

use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
    pub codec: String,
}

fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{}.exe", base)
    } else {
        base.to_string()
    }
}

/// Cherche l'outil dans cet ordre: variable d'environnement, a cote de l'exe,
/// sous bin/ a cote de l'exe, puis dans le PATH.
fn find_tool(env_key: &str, base: &str) -> PathBuf {
    if let Ok(p) = std::env::var(env_key) {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let name = exe_name(base);
    let mut essayes: Vec<PathBuf> = Vec::new();
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            let mut cands = vec![dir.join(&name), dir.join("bin").join(&name)];
            if let Some(parent) = dir.parent() {
                cands.push(parent.join(&name));
            }
            for cand in cands {
                if cand.is_file() {
                    return cand;
                }
                essayes.push(cand);
            }
        }
    }
    // Le dossier courant compte aussi: on lance souvent l'exe depuis le dossier
    // qui contient ffmpeg.exe, sans le copier a cote du binaire.
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join(&name);
        if cand.is_file() {
            return cand;
        }
        essayes.push(cand);
    }
    eprintln!(
        "Note: {} introuvable a cote de l'executable ni dans le dossier courant ({}). Recherche dans le PATH.",
        name,
        essayes
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    PathBuf::from(name)
}

pub fn ffmpeg() -> PathBuf {
    find_tool("CAMERA_ARCHIVE_FFMPEG", "ffmpeg")
}

pub fn ffprobe() -> PathBuf {
    find_tool("CAMERA_ARCHIVE_FFPROBE", "ffprobe")
}

fn parse_ratio(s: &str) -> f64 {
    if let Some((a, b)) = s.split_once('/') {
        let n: f64 = a.trim().parse().unwrap_or(0.0);
        let d: f64 = b.trim().parse().unwrap_or(0.0);
        if d > 0.0 {
            return n / d;
        }
        0.0
    } else {
        s.trim().parse().unwrap_or(0.0)
    }
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    let out = Command::new(ffprobe())
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,codec_name:format=duration",
            "-of",
            "default=nw=1",
        ])
        .arg(path)
        .output()
        .with_context(|| format!("ffprobe introuvable ou non executable ({})", ffprobe().display()))?;
    if !out.status.success() {
        bail!(
            "Fichier illisible ou format non pris en charge : {}\nDétail : {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut info = VideoInfo {
        width: 0,
        height: 0,
        fps: 0.0,
        duration_s: 0.0,
        codec: String::new(),
    };
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim();
        match k.trim() {
            "width" => info.width = v.parse().unwrap_or(0),
            "height" => info.height = v.parse().unwrap_or(0),
            "avg_frame_rate" => info.fps = parse_ratio(v),
            "duration" => info.duration_s = v.parse().unwrap_or(0.0),
            "codec_name" => info.codec = v.to_string(),
            _ => {}
        }
    }
    if info.width == 0 || info.height == 0 {
        bail!("aucune piste video lisible dans {}", path.display());
    }
    if info.fps <= 0.0 {
        info.fps = 25.0;
    }
    Ok(info)
}

/// Hauteur de sortie pour une largeur cible, en gardant le ratio et un nombre pair.
pub fn scaled_height(src_w: u32, src_h: u32, target_w: u32) -> u32 {
    if src_w == 0 {
        return target_w;
    }
    let h = (src_h as f64 * target_w as f64 / src_w as f64).round() as u32;
    let h = h.max(2);
    if h % 2 == 0 {
        h
    } else {
        h + 1
    }
}

/// Flux d'images RGB24 redimensionnees, produit par ffmpeg.
pub struct FrameReader {
    child: Child,
    pub width: u32,
    pub height: u32,
    pub frame_bytes: usize,
}

impl FrameReader {
    pub fn spawn(path: &Path, start_s: f64, fps: f64, target_width: u32, src: &VideoInfo) -> Result<Self> {
        let width = target_width;
        let height = scaled_height(src.width, src.height, target_width);
        let mut cmd = Command::new(ffmpeg());
        cmd.arg("-hide_banner").arg("-loglevel").arg("error").arg("-nostdin");
        if start_s > 0.0 {
            cmd.arg("-ss").arg(format!("{:.3}", start_s));
        }
        cmd.arg("-i").arg(path);
        cmd.arg("-an").arg("-sn").arg("-dn");
        cmd.arg("-vf")
            .arg(format!("fps={},scale={}:{}", fps, width, height));
        cmd.arg("-pix_fmt").arg("rgb24");
        cmd.arg("-f").arg("rawvideo").arg("pipe:1");
        cmd.stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .stdin(Stdio::null());
        let child = cmd
            .spawn()
            .with_context(|| format!("impossible de lancer {}", ffmpeg().display()))?;
        Ok(FrameReader {
            child,
            width,
            height,
            frame_bytes: (width as usize) * (height as usize) * 3,
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<Vec<u8>>> {
        let mut buf = vec![0u8; self.frame_bytes];
        let out = self
            .child
            .stdout
            .as_mut()
            .context("ffmpeg n'a pas de sortie")?;
        let mut filled = 0usize;
        while filled < buf.len() {
            match out.read(&mut buf[filled..]) {
                Ok(0) => {
                    if filled == 0 {
                        return Ok(None);
                    }
                    return Ok(None);
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(buf))
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Extrait une image pleine resolution a un instant donne et la recadre sur la personne.
pub fn extract_thumb(
    path: &Path,
    ts_s: f64,
    src: &VideoInfo,
    bbox_norm: [f32; 4],
    out_path: &Path,
) -> Result<()> {
    let (sw, sh) = (src.width as f32, src.height as f32);
    let mut x1 = bbox_norm[0] * sw;
    let mut y1 = bbox_norm[1] * sh;
    let mut x2 = bbox_norm[2] * sw;
    let mut y2 = bbox_norm[3] * sh;
    let pad_x = (x2 - x1) * 0.08;
    let pad_y = (y2 - y1) * 0.08;
    x1 = (x1 - pad_x).max(0.0);
    y1 = (y1 - pad_y).max(0.0);
    x2 = (x2 + pad_x).min(sw);
    y2 = (y2 + pad_y).min(sh);
    let mut cw = ((x2 - x1).round() as u32).max(2);
    let mut ch = ((y2 - y1).round() as u32).max(2);
    if cw % 2 == 1 {
        cw -= 1;
    }
    if ch % 2 == 1 {
        ch -= 1;
    }
    let cx = ((x1.round() as u32).min(src.width.saturating_sub(cw))) & !1;
    let cy = ((y1.round() as u32).min(src.height.saturating_sub(ch))) & !1;
    let filter = format!("crop={}:{}:{}:{},scale=320:-2", cw, ch, cx, cy);
    let out = Command::new(ffmpeg())
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-ss")
        .arg(format!("{:.3}", ts_s))
        .arg("-i")
        .arg(path)
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg(filter)
        .arg("-q:v")
        .arg("3")
        .arg("-y")
        .arg(out_path)
        .output()?;
    if !out.status.success() {
        bail!(
            "extraction de vignette impossible: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}

/// Extrait le recadrage du corps en RGB24 brut, redimensionne a (out_w x out_h).
pub fn crop_raw(
    path: &Path,
    ts_s: f64,
    src: &VideoInfo,
    bbox_norm: [f32; 4],
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>> {
    let filter = format!("{},scale={}:{}", crop_filter(src, bbox_norm), out_w, out_h);
    let out = Command::new(ffmpeg())
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-ss")
        .arg(format!("{:.3}", ts_s))
        .arg("-i")
        .arg(path)
        .arg("-frames:v")
        .arg("1")
        .arg("-vf")
        .arg(filter)
        .arg("-pix_fmt")
        .arg("rgb24")
        .arg("-f")
        .arg("rawvideo")
        .arg("pipe:1")
        .output()?;
    if !out.status.success() {
        bail!(
            "extraction du corps impossible: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(out.stdout)
}

/// Filtre de recadrage autour de la personne, avec 8 pour cent de marge:
/// le fond autour du corps nuit a la comparaison des apparences.
fn crop_filter(src: &VideoInfo, bbox_norm: [f32; 4]) -> String {
    let (sw, sh) = (src.width as f32, src.height as f32);
    let mut x1 = bbox_norm[0] * sw;
    let mut y1 = bbox_norm[1] * sh;
    let mut x2 = bbox_norm[2] * sw;
    let mut y2 = bbox_norm[3] * sh;
    let pad_x = (x2 - x1) * 0.08;
    let pad_y = (y2 - y1) * 0.08;
    x1 = (x1 - pad_x).max(0.0);
    y1 = (y1 - pad_y).max(0.0);
    x2 = (x2 + pad_x).min(sw);
    y2 = (y2 + pad_y).min(sh);
    let mut cw = ((x2 - x1).round() as u32).max(2);
    let mut ch = ((y2 - y1).round() as u32).max(2);
    if cw % 2 == 1 {
        cw -= 1;
    }
    if ch % 2 == 1 {
        ch -= 1;
    }
    let cx = ((x1.round() as u32).min(src.width.saturating_sub(cw))) & !1;
    let cy = ((y1.round() as u32).min(src.height.saturating_sub(ch))) & !1;
    format!("crop={}:{}:{}:{}", cw, ch, cx, cy)
}
