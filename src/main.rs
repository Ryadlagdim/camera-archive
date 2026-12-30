//! camera-archive: indexe des videos de surveillance et retrouve les passages de personnes.
//! Tout reste sur la machine: aucun appel reseau, aucune base de visages.

mod appearance;
mod detect;
mod engine;
mod gui;
mod store;
mod video;

use anyhow::{bail, Context, Result};
use chrono::TimeZone;
use std::path::PathBuf;
use std::time::Instant;
use store::Store;

const DEFAULT_DB: &str = "index.db";
const DEFAULT_MODEL: &str = "models/yolov8n.onnx";
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--self-test") {
        // Double-clic: on ouvre l'interface. Avec --self-test: verification sans ecran.
        let issue = if args.iter().any(|a| a == "--self-test") {
            gui::self_test()
        } else {
            gui::run()
        };
        if let Err(e) = issue {
            eprintln!("Erreur : {:#}", e);
            std::process::exit(1);
        }
        return;
    }
    if let Err(e) = run() {
        eprintln!("\nErreur : {:#}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "aide".to_string());
    let rest: &[String] = if args.is_empty() { &[] } else { &args[1..] };
    match cmd.as_str() {
        "index" => cmd_index(rest),
        "search" | "chercher" => cmd_search(rest),
        "timeline" | "frise" => cmd_timeline(rest),
        "export" => cmd_export(rest),
        "bench" => cmd_bench(rest),
        "info" => cmd_info(rest),
        "verify" => cmd_verify(rest),
        "group" => cmd_group(rest),
        "doctor" => cmd_doctor(rest),
        "gui" | "interface" => {
            if args.iter().any(|a| a == "--self-test") {
                gui::self_test()?;
            } else {
                gui::run()?;
            }
            Ok(())
        }
        "aide" | "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        "--version" | "version" => {
            println!("camera-archive {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => {
            print_help();
            bail!("commande inconnue: {}", other)
        }
    }
}

fn value(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn text(args: &[String], key: &str, default: &str) -> String {
    value(args, key).unwrap_or_else(|| default.to_string())
}

fn number<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    value(args, key)
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

fn positionals(args: &[String], value_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if a.starts_with("--") {
            if value_flags.contains(&a.as_str()) {
                skip = true;
            }
            continue;
        }
        out.push(a.clone());
    }
    out
}

fn fmt_ts(ts: i64) -> String {
    match chrono::DateTime::from_timestamp(ts, 0) {
        Some(d) => d
            .with_timezone(&chrono::Local)
            .format("%d/%m/%Y %H:%M:%S")
            .to_string(),
        None => ts.to_string(),
    }
}

fn fmt_heure(ts: i64) -> String {
    match chrono::DateTime::from_timestamp(ts, 0) {
        Some(d) => d
            .with_timezone(&chrono::Local)
            .format("%H:%M:%S")
            .to_string(),
        None => ts.to_string(),
    }
}

fn parse_local(s: &str) -> Result<i64> {
    let s = s.trim();
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
    ] {
        if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(s, fmt) {
            if let Some(dt) = chrono::Local.from_local_datetime(&ndt).earliest() {
                return Ok(dt.timestamp());
            }
        }
    }
    if let Ok(d) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        if let Some(ndt) = d.and_hms_opt(0, 0, 0) {
            if let Some(dt) = chrono::Local.from_local_datetime(&ndt).earliest() {
                return Ok(dt.timestamp());
            }
        }
    }
    bail!(
        "date/heure non reconnue: \"{}\". Exemples: \"2026-12-30 18:00:00\" ou \"2026-12-30\"",
        s
    )
}

fn file_mtime_epoch(path: &std::path::Path) -> Result<i64> {
    let meta = std::fs::metadata(path)?;
    let modified = meta.modified()?;
    let dur = modified
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    Ok(dur.as_secs() as i64)
}

// ---------- index ----------

fn cmd_index(args: &[String]) -> Result<()> {
    let flags = [
        "--db",
        "--camera",
        "--start",
        "--fps",
        "--width",
        "--conf",
        "--iou",
        "--model",
        "--thumbs",
        "--limit-seconds",
        "--video",
        "--embed",
    ];
    let pos = positionals(args, &flags);
    let video_arg = value(args, "--video")
        .or_else(|| pos.first().cloned())
        .context("indique le fichier video: camera-archive index <fichier.mp4>")?;
    let video_path = PathBuf::from(video_arg);
    if !video_path.is_file() {
        bail!("fichier introuvable: {}", video_path.display());
    }
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let camera = text(args, "--camera", "camera-1");
    let fps: f64 = number(args, "--fps", 3.0);
    let width: u32 = number(args, "--width", 320u32);
    let conf: f32 = number(args, "--conf", 0.35f32);
    let iou: f32 = number(args, "--iou", 0.45f32);
    let model_path = PathBuf::from(text(args, "--model", DEFAULT_MODEL));
    let thumbs_dir = PathBuf::from(text(args, "--thumbs", "vignettes"));
    let limit: f64 = number(args, "--limit-seconds", 0.0);
    if fps <= 0.0 {
        bail!("--fps doit etre superieur a 0");
    }
    if !model_path.is_file() {
        bail!(
            "modele introuvable: {} (place yolov8n.onnx dans models/)",
            model_path.display()
        );
    }

    let start_epoch = match value(args, "--start") {
        Some(s) => parse_local(&s)?,
        None => file_mtime_epoch(&video_path)?,
    };
    let embed = PathBuf::from(text(args, "--embed", "models/osnet_ain_x1_0.onnx"));
    let opts = engine::IndexOptions {
        camera: camera.clone(),
        fps,
        width,
        conf,
        iou,
        model: model_path.clone(),
        embed: if args.iter().any(|a| a == "--no-embed") || !embed.is_file() {
            None
        } else {
            Some(embed)
        },
        thumbs: thumbs_dir.clone(),
        limit_seconds: limit,
    };
    let _verrou = store::Verrou::prendre(&db_path)?;
    let mut st = Store::open(&db_path)?;
    println!("Fichier   : {}", video_path.display());
    println!("Camera    : {}", camera);
    println!("Debut     : {}", fmt_ts(start_epoch));
    println!("Analyse   : {:.1} img/s a {} px de large", fps, width);
    let dernier = std::cell::Cell::new(-1000.0f64);
    let summary = engine::index_video(
        &mut st,
        &video_path,
        start_epoch,
        &opts,
        &|p: engine::IndexProgress| {
            if p.done {
                println!();
                println!("Termine   : {}", p.message);
            } else if p.t_s - dernier.get() >= 10.0 {
                dernier.set(p.t_s);
                println!(
                    "  {:>6.1} s / {:.1} s - {} images, {} detections, {} pistes",
                    p.t_s, p.total_s, p.frames, p.detections, p.passages
                );
            }
        },
    )?;
    if summary.skipped {
        println!("Deja indexe: {}", video_path.display());
        return Ok(());
    }
    println!("Duree     : {:.1} s de calcul", summary.elapsed_s);
    println!("Base      : {}", db_path.display());
    println!("Vignettes : {}", thumbs_dir.display());
    Ok(())
}

// ---------- recherche ----------

fn cmd_search(args: &[String]) -> Result<()> {
    let flags = ["--db", "--from", "--to", "--camera", "--min-duration"];
    let _ = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let st = Store::open(&db_path)?;
    let from = match value(args, "--from") {
        Some(s) => parse_local(&s)?,
        None => i64::MIN / 4,
    };
    let to = match value(args, "--to") {
        Some(s) => parse_local(&s)?,
        None => i64::MAX / 4,
    };
    let camera = value(args, "--camera");
    let min_dur: f64 = number(args, "--min-duration", 0.0);
    let rows = st.search(from, to, camera.as_deref(), min_dur)?;
    if rows.is_empty() {
        println!("Aucun passage sur cette plage.");
        return Ok(());
    }
    println!("{} passage(s) :", rows.len());
    for p in &rows {
        let dur = (p.end_ts - p.start_ts).max(1);
        println!(
            "#{:<5} {} -> {}  ({} s)  {}  score {:.2}  {} images",
            p.id,
            fmt_ts(p.start_ts),
            fmt_heure(p.end_ts),
            dur,
            p.camera,
            p.best_score,
            p.frames
        );
        if let Some(t) = &p.thumb {
            println!("       vignette: {}", t);
        }
    }
    Ok(())
}

fn cmd_timeline(args: &[String]) -> Result<()> {
    let flags = ["--db", "--day"];
    let _ = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let st = Store::open(&db_path)?;
    let day = text(
        args,
        "--day",
        &chrono::Local::now().format("%Y-%m-%d").to_string(),
    );
    let from = parse_local(&day)?;
    let to = from + 86400;
    let rows = st.timeline(from, to)?;
    if rows.is_empty() {
        println!("Aucun passage le {}.", day);
        return Ok(());
    }
    let mut current_hour: i64 = -1;
    for (camera, hour, count) in rows {
        if hour != current_hour {
            current_hour = hour;
            println!("\n{}h", fmt_heure(hour).split(':').next().unwrap_or("?"));
        }
        let barre = "#".repeat(count.min(40) as usize);
        println!("  {:<12} {:>3} {}", camera, count, barre);
    }
    Ok(())
}

// ---------- export ----------

fn cmd_export(args: &[String]) -> Result<()> {
    let flags = ["--db", "--passage", "--out", "--pad"];
    let pos = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let st = Store::open(&db_path)?;
    let id: i64 = match value(args, "--passage") {
        Some(v) => v.parse().context("--passage doit etre un numero")?,
        None => pos
            .first()
            .and_then(|v| v.parse().ok())
            .context("indique le passage: camera-archive export --passage 12 --out clip.mp4")?,
    };
    let p = st
        .passage(id)?
        .with_context(|| format!("aucun passage numero {}", id))?;
    let src = st
        .source(p.source_id)?
        .context("source du passage introuvable")?;
    let out = PathBuf::from(
        value(args, "--out").unwrap_or_else(|| format!("passage-{}.mp4", id)),
    );
    let pad: f64 = number(args, "--pad", 3.0f64);
    let start_s = (p.start_s - pad).max(0.0);
    let end_s = (p.end_s + pad).min(src.duration_s);
    let dur = (end_s - start_s).max(0.2);

    let status = std::process::Command::new(video::ffmpeg())
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-nostdin")
        .arg("-ss")
        .arg(format!("{:.3}", start_s))
        .arg("-i")
        .arg(&src.path)
        .arg("-t")
        .arg(format!("{:.3}", dur))
        .arg("-c")
        .arg("copy")
        .arg("-map")
        .arg("0")
        .arg("-avoid_negative_ts")
        .arg("make_zero")
        .arg("-movflags")
        .arg("+faststart")
        .arg("-y")
        .arg(&out)
        .status()?;
    if !status.success() {
        bail!(
            "L'export a échoué. Vérifie que le dossier de destination est inscriptible et que le disque n'est pas plein."
        );
    }

    let sidecar = out.with_extension("txt");
    std::fs::write(
        &sidecar,
        format!(
            "Camera    : {}\nDebut     : {}\nFin       : {}\nSource    : {}\nPassage   : #{}\nScore     : {:.2}\nNote      : copie du flux original, sans reencodage.\n",
            p.camera,
            fmt_ts(p.start_ts),
            fmt_ts(p.end_ts),
            src.path,
            p.id,
            p.best_score
        ),
    )?;
    println!("Export    : {}", out.display());
    println!("Horodatage: {}", fmt_ts(p.start_ts));
    println!("Camera    : {}", p.camera);
    println!("Fiche     : {}", sidecar.display());
    Ok(())
}

// ---------- mesures ----------

fn cmd_bench(args: &[String]) -> Result<()> {
    let flags = ["--video", "--frames", "--width", "--model"];
    let pos = positionals(args, &flags);
    let video_arg = value(args, "--video")
        .or_else(|| pos.first().cloned())
        .context("indique une video: camera-archive bench <fichier.mp4>")?;
    let video_path = PathBuf::from(video_arg);
    let model_path = PathBuf::from(text(args, "--model", DEFAULT_MODEL));
    let frames_wanted: usize = number(args, "--frames", 30usize);
    let width: u32 = number(args, "--width", 320u32);
    if !model_path.is_file() {
        bail!("modele introuvable: {}", model_path.display());
    }
    let info = video::probe(&video_path)?;

    let t0 = Instant::now();
    let mut reader = video::FrameReader::spawn(&video_path, 0.0, 2.0, width, &info)?;
    let fw = reader.width;
    let fh = reader.height;
    let mut frames: Vec<Vec<u8>> = Vec::new();
    while frames.len() < frames_wanted {
        match reader.next_frame()? {
            Some(f) => frames.push(f),
            None => break,
        }
    }
    let decode_s = t0.elapsed().as_secs_f64();
    drop(reader);
    if frames.is_empty() {
        bail!("aucune image lue dans {}", video_path.display());
    }

    let t1 = Instant::now();
    let mut detector = detect::Detector::load(&model_path, width as usize, 0.35, 0.45)?;
    let load_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let mut dets = 0usize;
    for f in &frames {
        dets += detector.detect(f, fw, fh)?.len();
    }
    let detect_s = t2.elapsed().as_secs_f64();

    let n = frames.len() as f64;
    println!("Modele      : {} ({} octets, entree {} px)", model_path.display(), std::fs::metadata(&model_path)?.len(), detector.size);
    println!("Images      : {:.0} images de {}x{}", n, fw, fh);
    println!(
        "Decodage    : {:.1} img/s ({:.1} ms par image)",
        n / decode_s,
        1000.0 * decode_s / n
    );
    println!("Chargement  : {:.2} s (une seule fois)", load_s);
    println!(
        "Detection   : {:.1} ms par image, soit {:.1} img/s",
        1000.0 * detect_s / n,
        n / detect_s
    );
    println!("Detections  : {} sur {} images", dets, frames.len());
    println!(
        "Projection  : 1 h de video a 2 img/s = 7200 images -> {:.0} min de calcul",
        (7200.0 / (n / detect_s)) / 60.0
    );
    Ok(())
}

fn cmd_group(args: &[String]) -> Result<()> {
    let flags = ["--db", "--threshold", "--validate"];
    let _ = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let mut st = Store::open(&db_path)?;
    if let Some(v) = value(args, "--validate") {
        let id: i64 = v.parse().context("--validate doit etre un numero de groupe")?;
        if st.validate_group(id)? {
            println!("Groupe {} valide a la main.", id);
        } else {
            bail!("aucun groupe numero {}", id);
        }
        return Ok(());
    }
    let threshold: f32 = number(args, "--threshold", 0.75f32);
    let items = st.passages_with_embeddings()?;
    if items.is_empty() {
        println!("Aucune signature d'apparence en base: relance l'indexation avec le modele OSNet present.");
        return Ok(());
    }
    let paires: Vec<(i64, Vec<f32>)> = items.iter().map(|(p, v)| (p.id, v.clone())).collect();
    let exclusions = st.exclusions()?;
    let groupes = engine::group_passages(&paires, threshold, &exclusions);
    println!(
        "{} passage(s) avec signature, {} groupe(s) au seuil {:.2} :",
        items.len(),
        groupes.len(),
        threshold
    );
    for (gi, (ids, moyenne)) in groupes.iter().enumerate() {
        println!(
            "\nGroupe {} - {} passage(s), similarite moyenne {:.2}",
            gi + 1,
            ids.len(),
            moyenne
        );
        for pid in ids {
            if let Some(p) = st.passage(*pid)? {
                println!(
                    "   #{:<4} {} -> {}  {}  duree {} s",
                    p.id,
                    fmt_ts(p.start_ts),
                    fmt_heure(p.end_ts),
                    p.camera,
                    (p.end_ts - p.start_ts).max(1)
                );
            }
        }
    }
    if args.iter().any(|a| a == "--save") {
        let liste: Vec<Vec<i64>> = groupes.iter().map(|(ids, _)| ids.clone()).collect();
        let ids = st.replace_groups(&liste, threshold)?;
        println!("\nGroupes enregistres en base: {:?}. Valider a la main: camera-archive group --validate <numero>", ids);
    }
    Ok(())
}

fn cmd_doctor(_args: &[String]) -> Result<()> {
    println!("camera-archive {}", env!("CARGO_PKG_VERSION"));
    println!("dossier courant : {}", std::env::current_dir()?.display());
    println!("executable      : {}", std::env::current_exe()?.display());
    let ff = video::ffmpeg();
    let fp = video::ffprobe();
    println!("ffmpeg          : {}", ff.display());
    println!("ffprobe         : {}", fp.display());
    for (nom, chemin) in [("ffmpeg", &ff), ("ffprobe", &fp)] {
        match std::process::Command::new(chemin).arg("-version").output() {
            Ok(o) if o.status.success() => {
                let v = String::from_utf8_lossy(&o.stdout);
                println!("  {} repond: {}", nom, v.lines().next().unwrap_or("").trim());
            }
            Ok(o) => println!("  {} sort avec le code {:?}", nom, o.status.code()),
            Err(e) => println!("  {} ne se lance pas: {}", nom, e),
        }
    }
    for m in ["models/yolov8n.onnx", "models/osnet_ain_x1_0.onnx"] {
        println!(
            "modele          : {} ({})",
            m,
            if std::path::Path::new(m).is_file() { "present" } else { "ABSENT" }
        );
    }
    let dll = if cfg!(windows) { "onnxruntime.dll" } else { "libonnxruntime.so" };
    println!("runtime         : {} ({})", dll, if std::path::Path::new(dll).is_file() { "present" } else { "ABSENT" });
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<()> {
    let flags = ["--db"];
    let _ = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let st = Store::open(&db_path)?;
    let (sources, passages, dets, seconds) = st.stats()?;
    println!(
        "verification: {} source(s), {:.1} s indexees, {} detections, {} passages",
        sources, seconds, dets, passages
    );
    if sources == 0 || passages == 0 || dets == 0 {
        bail!("index incomplet: aucune personne trouvee");
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<()> {
    let flags = ["--db"];
    let _ = positionals(args, &flags);
    let db_path = PathBuf::from(text(args, "--db", DEFAULT_DB));
    let st = Store::open(&db_path)?;
    let (sources, passages, dets, seconds) = st.stats()?;
    println!("Base      : {}", db_path.display());
    println!("Sources   : {}", sources);
    println!("Duree     : {:.1} min de video indexee", seconds / 60.0);
    println!("Detections: {}", dets);
    println!("Passages  : {}", passages);
    Ok(())
}

fn print_help() {
    println!(
        "camera-archive {} - archive horodatee de camera, hors ligne

USAGE
  camera-archive index <video> [options]     indexe une video
  camera-archive search [options]            liste les passages d'une plage horaire
  camera-archive timeline [options]          frise par heure et par camera
  camera-archive export --passage <id> --out <fichier.mp4>
  camera-archive bench <video>               mesure la vitesse reelle sur ce PC
  camera-archive info                        resume de la base
  camera-archive doctor                      verifie ffmpeg, ffprobe, modeles et runtime

OPTIONS DE INDEX
  --db <fichier>        base SQLite (defaut: index.db)
  --camera <nom>        nom de la camera (defaut: camera-1)
  --start \"2026-12-30 18:00:00\"  heure reelle de la premiere image
  --fps <n>             images analysees par seconde (defaut: 3)
  --width <n>           largeur d'analyse en pixels (defaut: 320)
  --conf <0..1>         seuil de detection (defaut: 0.35)
  --model <fichier>     modele ONNX (defaut: models/yolov8n.onnx)
  --thumbs <dossier>    dossier des vignettes (defaut: vignettes)
  --limit-seconds <n>   n'indexe que les n premieres secondes

OPTIONS DE SEARCH
  --from / --to \"2026-12-30 18:00:00\"   plage horaire
  --camera <nom>        filtre une camera
  --min-duration <s>    duree minimale du passage

OPTIONS DE EXPORT
  --passage <id>        numero du passage
  --out <fichier.mp4>   fichier de sortie (copie du flux, sans reencodage)
  --pad <s>             secondes de marge autour du passage (defaut: 3)",
        env!("CARGO_PKG_VERSION")
    );
}
