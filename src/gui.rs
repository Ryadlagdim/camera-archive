//! Interface graphique de l'archive: ouvrir des videos, suivre l'indexation,
//! chercher par date et heure, voir les groupes d'apparence, exporter un clip.
//! Tout est en francais et tout reste sur la machine.

use crate::engine::{self, IndexOptions, IndexProgress, IndexSummary};
use crate::store::{PassageRow, Store};
use crate::video;
use anyhow::Result;
use eframe::egui;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

// Palette: chaque couleur de texte garde au moins 4,5 pour 1 sur son fond.
const FOND: egui::Color32 = egui::Color32::from_rgb(0x14, 0x16, 0x1A);
const SURFACE: egui::Color32 = egui::Color32::from_rgb(0x1C, 0x20, 0x27);
const BORD: egui::Color32 = egui::Color32::from_rgb(0x33, 0x3A, 0x46);
const TEXTE: egui::Color32 = egui::Color32::from_rgb(0xF2, 0xF4, 0xF8);
const DOUX: egui::Color32 = egui::Color32::from_rgb(0xAB, 0xB4, 0xC2);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(0x74, 0xB7, 0xFF);
const ALERTE: egui::Color32 = egui::Color32::from_rgb(0xFF, 0x8F, 0x86);
const REUSSITE: egui::Color32 = egui::Color32::from_rgb(0x84, 0xD8, 0x9E);

#[derive(PartialEq, Clone, Copy)]
enum Onglet {
    Archive,
    Recherche,
    Groupes,
    Reglages,
    Diagnostic,
}

#[derive(Clone)]
struct FichierVu {
    chemin: PathBuf,
    duree: f64,
    fait: bool,
    avance: f64,
}

struct Travail {
    fichier: PathBuf,
    progression: Arc<Mutex<IndexProgress>>,
    resultat: Arc<Mutex<Option<std::result::Result<IndexSummary, String>>>>,
}

pub struct App {
    onglet: Onglet,
    dossier: String,
    db: String,
    seuil: f32,
    fps: f64,
    largeur: u32,
    fichiers: Vec<FichierVu>,
    passages: Vec<PassageRow>,
    date: String,
    heure_debut: String,
    heure_fin: String,
    groupes: Vec<(Vec<i64>, f32)>,
    groupe_valide: Vec<i64>,
    diagnostic: Vec<(String, bool, String)>,
    travail: Option<Travail>,
    message: Option<(String, bool)>,
    recalcul: bool,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        Self::appliquer_style(&cc.egui_ctx);
        Self::new_base()
    }

    fn appliquer_style(ctx: &egui::Context) {
        let mut style = (*ctx.style()).clone();
        // Rythme de 8 et 4 pixels, deux graisses au maximum, animations courtes.
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 8.0);
        style.spacing.interact_size.y = 32.0;
        style.animation_time = 0.08;
        style.visuals.dark_mode = true;
        style.visuals.panel_fill = FOND;
        style.visuals.window_fill = SURFACE;
        style.visuals.override_text_color = Some(TEXTE);
        style.visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, BORD);
        style.visuals.selection.bg_fill = ACCENT.linear_multiply(0.35);
        style.visuals.selection.stroke = egui::Stroke::new(1.0, ACCENT);
        ctx.set_style(style);
    }

    fn new_base() -> Self {
        let db = "index.db".to_string();
        let mut app = App {
            onglet: Onglet::Archive,
            dossier: String::new(),
            db,
            seuil: 0.75,
            fps: 3.0,
            largeur: 320,
            fichiers: Vec::new(),
            passages: Vec::new(),
            date: chrono::Local::now().format("%Y-%m-%d").to_string(),
            heure_debut: "00:00".to_string(),
            heure_fin: "23:59".to_string(),
            groupes: Vec::new(),
            groupe_valide: Vec::new(),
            diagnostic: Vec::new(),
            travail: None,
            message: None,
            recalcul: true,
        };
        app.charger_reglages();
        app
    }

    fn store(&self) -> Result<Store> {
        Store::open(&PathBuf::from(&self.db))
    }

    fn charger_reglages(&mut self) {
        if let Ok(st) = self.store() {
            for (cle, champ) in [
                ("dossier", &mut self.dossier),
                ("date", &mut self.date),
            ] {
                if let Ok(v) = st.meta(cle) {
                    if !v.is_empty() {
                        *champ = v;
                    }
                }
            }
            if let Ok(v) = st.meta("seuil") {
                if let Ok(f) = v.parse() {
                    self.seuil = f;
                }
            }
            if let Ok(v) = st.meta("fps") {
                if let Ok(f) = v.parse() {
                    self.fps = f;
                }
            }
        }
    }

    fn enregistrer_reglages(&mut self) {
        if let Ok(mut st) = self.store() {
            let _ = st.set_meta("dossier", &self.dossier);
            let _ = st.set_meta("seuil", &format!("{:.2}", self.seuil));
            let _ = st.set_meta("fps", &format!("{:.1}", self.fps));
            self.message = Some(("Réglages enregistrés.".to_string(), false));
        }
    }

    fn rafraichir_passages(&mut self) {
        let Ok(st) = self.store() else { return };
        let from = self.debut_journee();
        let to = from + 86_400;
        self.passages = st.search(from, to, None, 0.0).unwrap_or_default();
    }

    fn debut_journee(&self) -> i64 {
        let texte = format!("{} 00:00:00", self.date);
        chrono::NaiveDateTime::parse_from_str(&texte, "%Y-%m-%d %H:%M:%S")
            .ok()
            .and_then(|n| {
                use chrono::TimeZone;
                chrono::Local.from_local_datetime(&n).earliest()
            })
            .map(|d| d.timestamp())
            .unwrap_or_else(|| chrono::Local::now().timestamp())
    }

    fn heure_en_epoch(&self, heure: &str) -> i64 {
        let texte = format!("{} {}", self.date, heure);
        for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"] {
            if let Ok(n) = chrono::NaiveDateTime::parse_from_str(&texte, fmt) {
                use chrono::TimeZone;
                if let Some(d) = chrono::Local.from_local_datetime(&n).earliest() {
                    return d.timestamp();
                }
            }
        }
        self.debut_journee()
    }

    fn lancer_indexation(&mut self, chemin: PathBuf) {
        if self.travail.is_some() {
            return;
        }
        let db = self.db.clone();
        let opts = IndexOptions {
            camera: chemin
                .file_stem()
                .map(|s| engine::sanitize(&s.to_string_lossy()))
                .unwrap_or_else(|| "camera-1".to_string()),
            fps: self.fps,
            width: self.largeur,
            conf: 0.35,
            iou: 0.45,
            model: PathBuf::from("models/yolov8n.onnx"),
            embed: Some(PathBuf::from("models/osnet_ain_x1_0.onnx")),
            thumbs: PathBuf::from("vignettes"),
            limit_seconds: 0.0,
        };
        let start = std::fs::metadata(&chemin)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or_else(|| chrono::Local::now().timestamp());
        let progression = Arc::new(Mutex::new(IndexProgress::default()));
        let resultat = Arc::new(Mutex::new(None));
        let prog = progression.clone();
        let res = resultat.clone();
        let chemin_thread = chemin.clone();
        std::thread::spawn(move || {
            let issue = (|| -> Result<IndexSummary> {
                let chemin_base = PathBuf::from(db);
                let _verrou = crate::store::Verrou::prendre(&chemin_base)?;
                let mut st = Store::open(&chemin_base)?;
                engine::index_video(&mut st, &chemin_thread, start, &opts, &|p| {
                    if let Ok(mut g) = prog.lock() {
                        *g = p;
                    }
                })
            })();
            if let Ok(mut slot) = res.lock() {
                *slot = Some(match issue {
                    Ok(s) => Ok(s),
                    Err(e) => Err(format!("{:#}", e)),
                });
            }
        });
        self.travail = Some(Travail {
            fichier: chemin,
            progression,
            resultat,
        });
    }

    fn suivre_travail(&mut self, ctx: &egui::Context) {
        let Some(t) = &self.travail else { return };
        let fini = t
            .resultat
            .lock()
            .map(|r| r.is_some())
            .unwrap_or(false);
        if !fini {
            ctx.request_repaint_after(std::time::Duration::from_millis(300));
            return;
        }
        let issue = t.resultat.lock().ok().and_then(|mut r| r.take());
        let fichier = t.fichier.clone();
        self.travail = None;
        match issue {
            Some(Ok(s)) => {
                self.message = Some((
                    format!(
                        "{} : {} passages, {} images analysées en {:.0} s.",
                        fichier
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default(),
                        s.passages,
                        s.frames,
                        s.elapsed_s
                    ),
                    false,
                ));
                if let Some(f) = self.fichiers.iter_mut().find(|f| f.chemin == fichier) {
                    f.fait = true;
                    f.avance = 1.0;
                }
                self.recalcul = true;
                self.rafraichir_passages();
            }
            Some(Err(e)) => self.message = Some((e, true)),
            None => {}
        }
    }

    fn exporter(&mut self, p: &PassageRow) {
        let Ok(st) = self.store() else { return };
        let Ok(Some(src)) = st.source(p.source_id) else {
            self.message = Some(("Fichier source introuvable.".to_string(), true));
            return;
        };
        let dossier = if self.dossier.trim().is_empty() {
            PathBuf::from(".")
        } else {
            PathBuf::from(&self.dossier)
        };
        let horodatage = chrono::DateTime::from_timestamp(p.start_ts, 0)
            .map(|d| d.with_timezone(&chrono::Local).format("%Y-%m-%d_%H-%M-%S").to_string())
            .unwrap_or_else(|| format!("{}", p.start_ts));
        let nom = format!("{}_{}.mp4", horodatage, engine::sanitize(&p.camera));
        let out = dossier.join(nom);
        let pad = 3.0;
        let start = (p.start_s - pad).max(0.0);
        let duree = ((p.end_s + pad).min(src.duration_s) - start).max(0.5);
        let issue = std::process::Command::new(video::ffmpeg())
            .arg("-hide_banner")
            .arg("-loglevel")
            .arg("error")
            .arg("-nostdin")
            .arg("-ss")
            .arg(format!("{:.3}", start))
            .arg("-i")
            .arg(&src.path)
            .arg("-t")
            .arg(format!("{:.3}", duree))
            .arg("-c")
            .arg("copy")
            .arg("-map")
            .arg("0")
            .arg("-movflags")
            .arg("+faststart")
            .arg("-y")
            .arg(&out)
            .output();
        match issue {
            Ok(o) if o.status.success() => {
                let _ = std::fs::write(
                    out.with_extension("txt"),
                    format!(
                        "Caméra : {}\nDébut  : {}\nSource : {}\nCopie du flux original, sans réencodage.\n",
                        p.camera,
                        chrono::DateTime::from_timestamp(p.start_ts, 0)
                            .map(|d| d
                                .with_timezone(&chrono::Local)
                                .format("%d/%m/%Y %H:%M:%S")
                                .to_string())
                            .unwrap_or_default(),
                        src.path
                    ),
                );
                self.message = Some((format!("Clip exporté : {}", out.display()), false));
            }
            Ok(o) => {
                self.message = Some((
                    format!("Export impossible : {}", String::from_utf8_lossy(&o.stderr).trim()),
                    true,
                ))
            }
            Err(e) => self.message = Some((format!("Export impossible : {}", e), true)),
        }
    }

    fn lancer_diagnostic(&mut self) {
        let mut lignes = Vec::new();
        let ff = video::ffmpeg();
        let fp = video::ffprobe();
        for (nom, chemin) in [("FFmpeg", &ff), ("ffprobe", &fp)] {
            let ok = std::process::Command::new(chemin)
                .arg("-version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            lignes.push((
                nom.to_string(),
                ok,
                if ok {
                    format!("trouvé : {}", chemin.display())
                } else {
                    "introuvable. Placez ffmpeg.exe et ffprobe.exe à côté de l'application.".to_string()
                },
            ));
        }
        for (nom, chemin) in [
            ("Modèle de détection", "models/yolov8n.onnx"),
            ("Modèle d'apparence", "models/osnet_ain_x1_0.onnx"),
        ] {
            let ok = std::path::Path::new(chemin).is_file();
            lignes.push((
                nom.to_string(),
                ok,
                if ok {
                    chemin.to_string()
                } else {
                    format!("{} manquant. Réinstallez l'application.", chemin)
                },
            ));
        }
        let runtime = if cfg!(windows) {
            "onnxruntime.dll"
        } else {
            "libonnxruntime.so"
        };
        let ok = std::path::Path::new(runtime).is_file();
        lignes.push((
            "Moteur d'analyse".to_string(),
            ok,
            if ok {
                runtime.to_string()
            } else {
                format!("{} manquant. Réinstallez l'application.", runtime)
            },
        ));
        let base = self.store().is_ok();
        lignes.push((
            "Base de données".to_string(),
            base,
            if base {
                self.db.clone()
            } else {
                "Impossible d'ouvrir la base.".to_string()
            },
        ));
        self.diagnostic = lignes;
    }

    fn recalculer_groupes(&mut self) {
        let Ok(st) = self.store() else { return };
        let Ok(items) = st.passages_with_embeddings() else {
            return;
        };
        let paires: Vec<(i64, Vec<f32>)> = items.iter().map(|(p, v)| (p.id, v.clone())).collect();
        let exclusions = st.exclusions().unwrap_or_default();
        self.groupes = engine::group_passages(&paires, self.seuil, &exclusions);
        self.recalcul = false;
    }

    fn bouton_principal(ui: &mut egui::Ui, texte: &str) -> bool {
        ui.add(
            egui::Button::new(egui::RichText::new(texte).color(FOND).size(15.0))
                .fill(ACCENT)
                .min_size(egui::vec2(180.0, 36.0)),
        )
        .clicked()
    }

    fn carte(ui: &mut egui::Ui, contenu: impl FnOnce(&mut egui::Ui)) {
        egui::Frame::default()
            .fill(SURFACE)
            .stroke(egui::Stroke::new(1.0, BORD))
            .show(ui, |ui| {
                ui.add_space(4.0);
                contenu(ui);
                ui.add_space(4.0);
            });
    }

    fn onglet_archive(&mut self, ui: &mut egui::Ui) {
        ui.heading(egui::RichText::new("Archive").size(22.0));
        ui.label(egui::RichText::new("Ouvrez des vidéos, puis lancez l'indexation.").color(DOUX));
        ui.add_space(8.0);
        // Boutons empiles: sur une fenetre etroite ils restent tous visibles,
        // jamais coupes ni replies a l'interieur du bouton.
        ui.vertical(|ui| {
            if Self::bouton_principal(ui, "Ouvrir des vidéos…") {
                if let Some(choix) = rfd::FileDialog::new()
                    .add_filter("Vidéos", &["mp4", "mkv", "avi", "mov", "ts", "m4v"])
                    .pick_files()
                {
                    for c in choix {
                        let duree = video::probe(&c).map(|i| i.duration_s).unwrap_or(0.0);
                        self.fichiers.push(FichierVu {
                            chemin: c,
                            duree,
                            fait: false,
                            avance: 0.0,
                        });
                    }
                }
            }
            let actif = self.travail.is_none();
            ui.add_enabled_ui(actif, |ui| {
                if ui
                    .add_sized([150.0, 36.0], egui::Button::new("Tout indexer"))
                    .clicked()
                {
                    if let Some(f) = self.fichiers.iter().find(|f| !f.fait).cloned() {
                        self.lancer_indexation(f.chemin);
                    }
                }
            });
        });
        ui.add_space(8.0);
        if let Some(t) = &self.travail {
            let p = t.progression.lock().map(|p| p.clone()).unwrap_or_default();
            let fraction = if p.total_s > 0.0 {
                (p.t_s / p.total_s).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            Self::carte(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Indexation en cours : {}",
                        t.fichier
                            .file_name()
                            .map(|n| n.to_string_lossy().to_string())
                            .unwrap_or_default()
                    ))
                    .color(TEXTE),
                );
                ui.add(egui::ProgressBar::new(fraction).text(p.message.clone()));
                ui.label(
                    egui::RichText::new(format!(
                        "{} images · {} détections · {} passages",
                        p.frames, p.detections, p.passages
                    ))
                    .color(DOUX),
                );
            });
        }
        ui.add_space(8.0);
        if self.fichiers.is_empty() {
            ui.label(egui::RichText::new("Aucune vidéo ouverte pour l'instant.").color(DOUX));
        }
        let mut lancer: Option<PathBuf> = None;
        for f in &self.fichiers {
            Self::carte(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(
                            f.chemin
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_default(),
                        )
                        .size(15.0)
                        .color(TEXTE),
                    );
                    ui.label(
                        egui::RichText::new(format!("{:.0} s", f.duree)).color(DOUX),
                    );
                });
                ui.label(
                    egui::RichText::new(f.chemin.display().to_string())
                        .color(DOUX)
                        .size(12.0),
                );
                if f.fait {
                    ui.label(egui::RichText::new("Indexée").color(REUSSITE));
                } else if self.travail.is_none() {
                    if ui.button("Indexer ce fichier").clicked() {
                        lancer = Some(f.chemin.clone());
                    }
                }
            });
            ui.add_space(4.0);
        }
        if let Some(c) = lancer {
            self.lancer_indexation(c);
        }
    }

    fn onglet_recherche(&mut self, ui: &mut egui::Ui) {
        ui.heading(egui::RichText::new("Recherche").size(22.0));
        ui.label(
            egui::RichText::new("Choisissez une date et une plage horaire, puis exportez le clip.")
                .color(DOUX),
        );
        ui.add_space(8.0);
        Self::carte(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Date");
                ui.add(egui::TextEdit::singleline(&mut self.date).desired_width(120.0));
                ui.label("De");
                ui.add(egui::TextEdit::singleline(&mut self.heure_debut).desired_width(70.0));
                ui.label("à");
                ui.add(egui::TextEdit::singleline(&mut self.heure_fin).desired_width(70.0));
            });
            ui.horizontal_wrapped(|ui| {
                if ui.button("Aujourd'hui").clicked() {
                    self.date = chrono::Local::now().format("%Y-%m-%d").to_string();
                }
                if ui.button("Hier").clicked() {
                    let h = chrono::Local::now() - chrono::Duration::days(1);
                    self.date = h.format("%Y-%m-%d").to_string();
                }
                if ui.button("Chercher").clicked() {
                    self.rafraichir_passages();
                }
            });
        });
        ui.add_space(8.0);
        let from = self.heure_en_epoch(&self.heure_debut);
        let to = self.heure_en_epoch(&self.heure_fin);
        let liste: Vec<PassageRow> = self
            .passages
            .iter()
            .filter(|p| p.end_ts >= from && p.start_ts <= to)
            .cloned()
            .collect();
        if liste.is_empty() {
            ui.label(egui::RichText::new("Aucun passage sur cette plage.").color(DOUX));
        } else {
            ui.label(
                egui::RichText::new(format!("{} passage(s)", liste.len())).color(DOUX),
            );
        }
        let mut export: Option<PassageRow> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for p in &liste {
                Self::carte(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if let Some(t) = &p.thumb {
                            // Les premieres bases contiennent des chemins relatifs:
                            // on les resout ici pour que la vignette s'affiche quand meme.
                            let mut chemin = std::path::PathBuf::from(t);
                            if chemin.is_relative() {
                                if let Ok(cwd) = std::env::current_dir() {
                                    chemin = cwd.join(chemin);
                                }
                            }
                            let uri = format!("file://{}", chemin.display().to_string().replace('\\', "/"));
                            ui.add(egui::Image::new(uri).max_height(88.0));
                        }
                        ui.vertical(|ui| {
                            let debut = chrono::DateTime::from_timestamp(p.start_ts, 0)
                                .map(|d| {
                                    d.with_timezone(&chrono::Local)
                                        .format("%d/%m/%Y  %H:%M:%S")
                                        .to_string()
                                })
                                .unwrap_or_default();
                            ui.label(egui::RichText::new(debut).size(16.0).color(TEXTE));
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {} s · confiance {:.2}",
                                    p.camera,
                                    (p.end_ts - p.start_ts).max(1),
                                    p.best_score
                                ))
                                .color(DOUX),
                            );
                            if ui.button("Exporter ce clip").clicked() {
                                export = Some(p.clone());
                            }
                        });
                    });
                });
                ui.add_space(4.0);
            }
        });
        if let Some(p) = export {
            self.exporter(&p);
        }
    }

    fn onglet_groupes(&mut self, ui: &mut egui::Ui) {
        ui.heading(egui::RichText::new("Groupes d'apparence").size(22.0));
        ui.label(
            egui::RichText::new(
                "Même apparence corporelle, sans visage. L'outil propose, vous validez.",
            )
            .color(DOUX),
        );
        ui.add_space(8.0);
        Self::carte(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Seuil");
                ui.add(
                    egui::Slider::new(&mut self.seuil, 0.55..=0.95)
                        .fixed_decimals(2)

                );
                if ui.button("Recalculer").clicked() {
                    self.recalcul = true;
                }
            });
        });
        if self.recalcul {
            self.recalculer_groupes();
        }
        ui.add_space(8.0);
        let Ok(mut st) = self.store() else { return };
        let mut valider: Option<Vec<i64>> = None;
        let mut separer: Option<(i64, Vec<i64>)> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, (ids, moyenne)) in self.groupes.clone().iter().enumerate() {
                Self::carte(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "Groupe {} · {} passage(s) · similarité {:.2}",
                            i + 1,
                            ids.len(),
                            moyenne
                        ))
                        .size(15.0)
                        .color(TEXTE),
                    );
                    for pid in ids {
                        if let Ok(Some(p)) = st.passage(*pid) {
                            ui.horizontal_wrapped(|ui| {
                                let debut = chrono::DateTime::from_timestamp(p.start_ts, 0)
                                    .map(|d| {
                                        d.with_timezone(&chrono::Local)
                                            .format("%d/%m %H:%M:%S")
                                            .to_string()
                                    })
                                    .unwrap_or_default();
                                ui.label(egui::RichText::new(debut).color(DOUX));
                                ui.label(egui::RichText::new(&p.camera).color(DOUX));
                                if ui.button("Pas la même personne").clicked() {
                                    separer = Some((*pid, ids.clone()));
                                }
                            });
                        }
                    }
                    if ids.len() > 1 && ui.button("Valider ce groupe").clicked() {
                        valider = Some(ids.clone());
                    }
                });
                ui.add_space(4.0);
            }
        });
        if let Some((pid, ids)) = separer {
            for autre in ids {
                if autre != pid {
                    let _ = st.add_exclusion(pid, autre);
                }
            }
            self.message = Some((
                "Passage séparé : il ne sera plus regroupé avec ces passages.".to_string(),
                false,
            ));
            self.recalcul = true;
        }
        if let Some(ids) = valider {
            match st.replace_groups(&[ids], self.seuil) {
                Ok(_) => {
                    self.message = Some(("Groupe validé et enregistré.".to_string(), false))
                }
                Err(e) => self.message = Some((format!("{:#}", e), true)),
            }
        }
    }

    fn onglet_reglages(&mut self, ui: &mut egui::Ui) {
        ui.heading(egui::RichText::new("Réglages").size(22.0));
        ui.add_space(8.0);
        Self::carte(ui, |ui| {
            ui.label(egui::RichText::new("Dossier de l'archive").color(DOUX));
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.dossier)
                        .desired_width(f32::INFINITY),
                );
                if ui.button("Choisir…").clicked() {
                    if let Some(d) = rfd::FileDialog::new().pick_folder() {
                        self.dossier = d.display().to_string();
                    }
                }
            });
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Seuil de regroupement").color(DOUX));
            ui.add(egui::Slider::new(&mut self.seuil, 0.55..=0.95).fixed_decimals(2));
            ui.label(
                egui::RichText::new("Plus haut : moins de rapprochements, moins d'erreurs.")
                    .color(DOUX)
                    .size(12.0),
            );
            ui.add_space(8.0);
            ui.label(egui::RichText::new("Images analysées par seconde").color(DOUX));
            ui.add(egui::Slider::new(&mut self.fps, 1.0..=6.0).fixed_decimals(0));
            ui.add_space(8.0);
            if Self::bouton_principal(ui, "Enregistrer les réglages") {
                self.enregistrer_reglages();
            }
        });
    }

    fn onglet_diagnostic(&mut self, ui: &mut egui::Ui) {
        ui.heading(egui::RichText::new("Diagnostic").size(22.0));
        ui.label(
            egui::RichText::new("Vérifiez ce qui manque avant de filmer un incident.")
                .color(DOUX),
        );
        ui.add_space(8.0);
        if Self::bouton_principal(ui, "Vérifier l'installation") {
            self.lancer_diagnostic();
        }
        ui.add_space(8.0);
        if self.diagnostic.is_empty() {
            ui.label(egui::RichText::new("Pas encore vérifié.").color(DOUX));
        }
        for (nom, ok, detail) in &self.diagnostic {
            Self::carte(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(if *ok { "OK" } else { "À CORRIGER" })
                            .color(if *ok { REUSSITE } else { ALERTE })
                            .size(13.0),
                    );
                    ui.label(egui::RichText::new(nom).size(15.0).color(TEXTE));
                });
                ui.label(egui::RichText::new(detail).color(DOUX).size(13.0));
            });
            ui.add_space(4.0);
        }
    }
}

impl App {
    fn dessiner(&mut self, ctx: &egui::Context) {
        self.suivre_travail(ctx);

        egui::TopBottomPanel::top("barre")
            .frame(egui::Frame::default().fill(SURFACE).inner_margin(12.0))
            .show(ctx, |ui| {
                let large = ui.available_width() >= 520.0;
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Archive caméra").size(18.0).color(TEXTE));
                    if large {
                        ui.label(
                            egui::RichText::new("hors ligne · sans visage")
                                .size(12.0)
                                .color(DOUX),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Vérifier l'installation").clicked() {
                            self.lancer_diagnostic();
                            self.onglet = Onglet::Diagnostic;
                        }
                    });
                });
            });

        let etroit = ctx.screen_rect().width() < 620.0;
        egui::SidePanel::left("navigation")
            .resizable(false)
            .exact_width(if etroit { 148.0 } else { 200.0 })
            .frame(egui::Frame::default().fill(FOND).inner_margin(12.0))
            .show(ctx, |ui| {
                for (onglet, texte) in [
                    (Onglet::Archive, "Archive"),
                    (Onglet::Recherche, "Recherche"),
                    (Onglet::Groupes, "Groupes"),
                    (Onglet::Reglages, "Réglages"),
                    (Onglet::Diagnostic, "Diagnostic"),
                ] {
                    if ui
                        .selectable_label(self.onglet == onglet, egui::RichText::new(texte).size(15.0))
                        .clicked()
                    {
                        self.onglet = onglet;
                    }
                }
            });

        egui::TopBottomPanel::bottom("pied")
            .frame(egui::Frame::default().fill(SURFACE).inner_margin(8.0))
            .show(ctx, |ui| {
                if let Some((texte, erreur)) = &self.message {
                    ui.label(
                        egui::RichText::new(texte)
                            .color(if *erreur { ALERTE } else { DOUX })
                            .size(13.0),
                    );
                } else {
                    ui.label(
                        egui::RichText::new("Prêt.").color(DOUX).size(13.0),
                    );
                }
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(FOND).inner_margin(16.0))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    match self.onglet {
                        Onglet::Archive => self.onglet_archive(ui),
                        Onglet::Recherche => self.onglet_recherche(ui),
                        Onglet::Groupes => self.onglet_groupes(ui),
                        Onglet::Reglages => self.onglet_reglages(ui),
                        Onglet::Diagnostic => self.onglet_diagnostic(ui),
                    }
                });
            });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.dessiner(ctx);
    }
}

/// Verification sans ecran: construit les cinq ecrans et les met en page une fois.
/// C'est ce que la chaine d'integration lance sur un serveur sans affichage.
pub fn self_test() -> Result<()> {
    let ctx = egui::Context::default();
    App::appliquer_style(&ctx);
    let mut app = App::new_base();
    let ecrans = [
        Onglet::Archive,
        Onglet::Recherche,
        Onglet::Groupes,
        Onglet::Reglages,
        Onglet::Diagnostic,
    ];
    for onglet in ecrans {
        app.onglet = onglet;
        let sortie = ctx.run(egui::RawInput::default(), |ctx| {
            app.dessiner(ctx);
        });
        let formes = sortie.shapes.len();
        if formes == 0 {
            anyhow::bail!("ecran {:?} vide: rien n'a ete dessine", onglet as u8);
        }
        println!("ecran {:?} : {} formes dessinees", onglet as u8, formes);
    }
    app.lancer_diagnostic();
    println!("diagnostic : {} lignes", app.diagnostic.len());
    println!("interface prete: cinq ecrans construits sans erreur");
    Ok(())
}

pub fn run() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1080.0, 760.0])
            .with_min_inner_size([360.0, 520.0])
            .with_title("Archive caméra"),
        ..Default::default()
    };
    eframe::run_native(
        "Archive caméra",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
    .map_err(|e| anyhow::anyhow!("{}", e))
}
