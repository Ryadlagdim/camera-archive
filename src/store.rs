//! Index SQLite: sources, detections brutes, passages.
//! Une base = un fichier .db, lisible avec n'importe quel outil SQLite.

use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

pub struct Store {
    pub conn: Connection,
}

#[derive(Debug, Clone)]
pub struct SourceRow {
    pub id: i64,
    pub path: String,
    pub camera: String,
    pub width: i64,
    pub height: i64,
    pub fps: f64,
    pub duration_s: f64,
    pub start_epoch: i64,
    pub indexed_until_s: f64,
    pub finished: bool,
}

#[derive(Debug, Clone)]
pub struct DetRow {
    pub t_s: f64,
    pub ts: i64,
    pub score: f32,
    pub bbox: [f32; 4],
    pub track: i64,
}

#[derive(Debug, Clone)]
pub struct PassageRow {
    pub id: i64,
    pub source_id: i64,
    pub camera: String,
    pub start_ts: i64,
    pub end_ts: i64,
    pub start_s: f64,
    pub end_s: f64,
    pub best_score: f32,
    pub best_ts: i64,
    pub bbox: [f32; 4],
    pub thumb: Option<String>,
    pub frames: i64,
}

/// Verrou d'indexation: un seul travail d'ecriture a la fois sur une base.
/// Le verrou est tenu par le systeme et relache tout seul si le programme meurt.
pub struct Verrou {
    _fichier: std::fs::File,
}

impl Verrou {
    pub fn prendre(db: &Path) -> Result<Self> {
        let chemin = db.with_extension("lock");
        let fichier = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&chemin)
            .with_context(|| format!("impossible de creer le verrou {}", chemin.display()))?;
        match fichier.try_lock() {
            Ok(()) => Ok(Verrou { _fichier: fichier }),
            Err(_) => bail!(
                "Une indexation est deja en cours sur cette base ({}).\nAttends qu'elle se termine, ou choisis une autre base avec --db.",
                db.display()
            ),
        }
    }
}

/// Les premieres bases n'avaient qu'une cle sur le chemin: on reconstruit la table
/// pour que deux cameras sur le meme fichier restent deux sources distinctes.
fn migrer_sources(conn: &Connection) -> Result<()> {
    let sql: String = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'sources'",
            [],
            |r| r.get(0),
        )
        .unwrap_or_default();
    if sql.contains("UNIQUE(path, camera)") || sql.is_empty() {
        return Ok(());
    }
    conn.execute_batch(
        "PRAGMA foreign_keys = OFF;
         BEGIN;
         CREATE TABLE sources_neuf (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            camera TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            fps REAL NOT NULL,
            duration_s REAL NOT NULL,
            codec TEXT NOT NULL,
            start_epoch INTEGER NOT NULL,
            indexed_until_s REAL NOT NULL DEFAULT 0,
            frames_done INTEGER NOT NULL DEFAULT 0,
            detections INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL,
            finished INTEGER NOT NULL DEFAULT 0,
            UNIQUE(path, camera)
         );
         INSERT INTO sources_neuf SELECT id, path, camera, width, height, fps, duration_s, codec,
            start_epoch, indexed_until_s, frames_done, detections, created_at, finished FROM sources;
         DROP TABLE sources;
         ALTER TABLE sources_neuf RENAME TO sources;
         COMMIT;
         PRAGMA foreign_keys = ON;",
    )?;
    Ok(())
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("ouverture de la base {}", path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL,
                camera TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps REAL NOT NULL,
                duration_s REAL NOT NULL,
                codec TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                indexed_until_s REAL NOT NULL DEFAULT 0,
                frames_done INTEGER NOT NULL DEFAULT 0,
                detections INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                finished INTEGER NOT NULL DEFAULT 0,
                UNIQUE(path, camera)
            );
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY,
                source_id INTEGER NOT NULL,
                t_s REAL NOT NULL,
                ts INTEGER NOT NULL,
                score REAL NOT NULL,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                track INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_det_source ON detections(source_id, t_s);
            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY,
                source_id INTEGER NOT NULL,
                camera TEXT NOT NULL,
                start_ts INTEGER NOT NULL,
                end_ts INTEGER NOT NULL,
                start_s REAL NOT NULL,
                end_s REAL NOT NULL,
                best_score REAL NOT NULL,
                best_ts INTEGER NOT NULL,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                thumb TEXT,
                frames INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_pass_start ON passages(start_ts);
            CREATE INDEX IF NOT EXISTS idx_pass_camera ON passages(camera, start_ts);
            CREATE TABLE IF NOT EXISTS embeddings (
                passage_id INTEGER PRIMARY KEY,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS passage_groups (
                id INTEGER PRIMARY KEY,
                threshold REAL NOT NULL,
                validated INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS exclusions (
                a INTEGER NOT NULL,
                b INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (a, b)
            );
            CREATE TABLE IF NOT EXISTS passage_group_members (
                group_id INTEGER NOT NULL,
                passage_id INTEGER NOT NULL,
                PRIMARY KEY (group_id, passage_id)
            );
            "#,
        )?;
        migrer_sources(&conn)?;
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('schema', '2') ON CONFLICT(key) DO NOTHING",
            [],
        )?;
        Ok(Store { conn })
    }

    pub fn meta(&self, key: &str) -> Result<String> {
        Ok(self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| r.get(0))
            .optional()?
            .unwrap_or_default())
    }

    pub fn set_meta(&mut self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn upsert_source(
        &mut self,
        path: &str,
        camera: &str,
        width: i64,
        height: i64,
        fps: f64,
        duration_s: f64,
        codec: &str,
        start_epoch: i64,
    ) -> Result<i64> {
        let existing: Option<i64> = self
            .conn
            .query_row(
                "SELECT id FROM sources WHERE path = ?1 AND camera = ?2",
                params![path, camera],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(id) = existing {
            return Ok(id);
        }
        self.conn.execute(
            "INSERT INTO sources(path, camera, width, height, fps, duration_s, codec, start_epoch, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                path,
                camera,
                width,
                height,
                fps,
                duration_s,
                codec,
                start_epoch,
                chrono::Utc::now().timestamp()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn source(&self, id: i64) -> Result<Option<SourceRow>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, path, camera, width, height, fps, duration_s, start_epoch, indexed_until_s, finished
                 FROM sources WHERE id = ?1",
                params![id],
                |r| {
                    Ok(SourceRow {
                        id: r.get(0)?,
                        path: r.get(1)?,
                        camera: r.get(2)?,
                        width: r.get(3)?,
                        height: r.get(4)?,
                        fps: r.get(5)?,
                        duration_s: r.get(6)?,
                        start_epoch: r.get(7)?,
                        indexed_until_s: r.get(8)?,
                        finished: r.get::<_, i64>(9)? != 0,
                    })
                },
            )
            .optional()?)
    }

    pub fn source_by_path(&self, path: &str) -> Result<Option<SourceRow>> {
        let id: Option<i64> = self
            .conn
            .query_row("SELECT id FROM sources WHERE path = ?1", params![path], |r| r.get(0))
            .optional()?;
        match id {
            Some(id) => self.source(id),
            None => Ok(None),
        }
    }

    /// Deux cameras sur le meme fichier sont deux sources distinctes: sans cela,
    /// deux indexations simultanees se melangent et les detections sont comptees deux fois.

    pub fn set_progress(
        &mut self,
        id: i64,
        until_s: f64,
        frames_done: i64,
        detections: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE sources SET indexed_until_s = ?2, frames_done = ?3, detections = ?4 WHERE id = ?1",
            params![id, until_s, frames_done, detections],
        )?;
        Ok(())
    }

    pub fn mark_finished(&mut self, id: i64) -> Result<()> {
        self.conn
            .execute("UPDATE sources SET finished = 1 WHERE id = ?1", params![id])?;
        Ok(())
    }

    pub fn insert_detections(&mut self, source_id: i64, rows: &[DetRow]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO detections(source_id, t_s, ts, score, x1, y1, x2, y2, track)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )?;
            for d in rows {
                stmt.execute(params![
                    source_id, d.t_s, d.ts, d.score, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3],
                    d.track
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_passage(
        &mut self,
        source_id: i64,
        camera: &str,
        start_ts: i64,
        end_ts: i64,
        start_s: f64,
        end_s: f64,
        best_score: f32,
        best_ts: i64,
        bbox: [f32; 4],
        thumb: Option<&str>,
        frames: i64,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO passages(source_id, camera, start_ts, end_ts, start_s, end_s, best_score, best_ts, x1, y1, x2, y2, thumb, frames)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                source_id, camera, start_ts, end_ts, start_s, end_s, best_score, best_ts,
                bbox[0], bbox[1], bbox[2], bbox[3], thumb, frames
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    fn row_to_passage(r: &rusqlite::Row<'_>) -> rusqlite::Result<PassageRow> {
        Ok(PassageRow {
            id: r.get(0)?,
            source_id: r.get(1)?,
            camera: r.get(2)?,
            start_ts: r.get(3)?,
            end_ts: r.get(4)?,
            start_s: r.get(5)?,
            end_s: r.get(6)?,
            best_score: r.get(7)?,
            best_ts: r.get(8)?,
            bbox: [r.get(9)?, r.get(10)?, r.get(11)?, r.get(12)?],
            thumb: r.get(13)?,
            frames: r.get(14)?,
        })
    }

    pub fn passage(&self, id: i64) -> Result<Option<PassageRow>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, source_id, camera, start_ts, end_ts, start_s, end_s, best_score, best_ts,
                        x1, y1, x2, y2, thumb, frames
                 FROM passages WHERE id = ?1",
                params![id],
                Self::row_to_passage,
            )
            .optional()?)
    }

    pub fn search(
        &self,
        from_ts: i64,
        to_ts: i64,
        camera: Option<&str>,
        min_duration_s: f64,
    ) -> Result<Vec<PassageRow>> {
        let mut sql = String::from(
            "SELECT id, source_id, camera, start_ts, end_ts, start_s, end_s, best_score, best_ts,
                    x1, y1, x2, y2, thumb, frames
             FROM passages
             WHERE end_ts >= ?1 AND start_ts <= ?2 AND (end_ts - start_ts) >= ?3
               AND (?4 = '' OR camera = ?4)",
        );
        sql.push_str(" ORDER BY start_ts ASC");
        let mut stmt = self.conn.prepare(&sql)?;
        let cam = camera.unwrap_or("");
        let rows = stmt.query_map(params![from_ts, to_ts, min_duration_s, cam], Self::row_to_passage)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Compte les passages par camera et par heure pleine.
    pub fn timeline(&self, from_ts: i64, to_ts: i64) -> Result<Vec<(String, i64, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT camera, (start_ts / 3600) * 3600 AS heure, COUNT(*)
             FROM passages WHERE start_ts >= ?1 AND start_ts < ?2
             GROUP BY camera, heure ORDER BY heure ASC, camera ASC",
        )?;
        let rows = stmt.query_map(params![from_ts, to_ts], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn insert_embedding(&mut self, passage_id: i64, v: &[f32]) -> Result<()> {
        let mut blob = Vec::with_capacity(v.len() * 4);
        for x in v {
            blob.extend_from_slice(&x.to_le_bytes());
        }
        self.conn.execute(
            "INSERT INTO embeddings(passage_id, dim, vec) VALUES (?1, ?2, ?3)
             ON CONFLICT(passage_id) DO UPDATE SET dim = excluded.dim, vec = excluded.vec",
            params![passage_id, v.len() as i64, blob],
        )?;
        Ok(())
    }

    /// Tous les passages qui ont une signature d'apparence, dans l'ordre du temps.
    pub fn passages_with_embeddings(&self) -> Result<Vec<(PassageRow, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT p.id, p.source_id, p.camera, p.start_ts, p.end_ts, p.start_s, p.end_s,
                    p.best_score, p.best_ts, p.x1, p.y1, p.x2, p.y2, p.thumb, p.frames, e.vec
             FROM passages p JOIN embeddings e ON e.passage_id = p.id
             ORDER BY p.start_ts ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            let p = Self::row_to_passage(r)?;
            let blob: Vec<u8> = r.get(15)?;
            let v: Vec<f32> = blob
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((p, v))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn replace_groups(&mut self, groups: &[Vec<i64>], threshold: f32) -> Result<Vec<i64>> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM passage_group_members", [])?;
        tx.execute("DELETE FROM passage_groups", [])?;
        let mut ids = Vec::new();
        for g in groups {
            tx.execute(
                "INSERT INTO passage_groups(threshold, validated, created_at) VALUES (?1, 0, ?2)",
                params![threshold, chrono::Utc::now().timestamp()],
            )?;
            let gid = tx.last_insert_rowid();
            for pid in g {
                tx.execute(
                    "INSERT INTO passage_group_members(group_id, passage_id) VALUES (?1, ?2)",
                    params![gid, pid],
                )?;
            }
            ids.push(gid);
        }
        tx.commit()?;
        Ok(ids)
    }

    pub fn add_exclusion(&mut self, a: i64, b: i64) -> Result<()> {
        let (x, y) = if a < b { (a, b) } else { (b, a) };
        self.conn.execute(
            "INSERT INTO exclusions(a, b, created_at) VALUES (?1, ?2, ?3) ON CONFLICT(a, b) DO NOTHING",
            params![x, y, chrono::Utc::now().timestamp()],
        )?;
        Ok(())
    }

    pub fn exclusions(&self) -> Result<Vec<(i64, i64)>> {
        let mut stmt = self.conn.prepare("SELECT a, b FROM exclusions")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn validate_group(&mut self, id: i64) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE passage_groups SET validated = 1 WHERE id = ?1",
            params![id],
        )?;
        Ok(n > 0)
    }

    pub fn stats(&self) -> Result<(i64, i64, i64, f64)> {
        let sources: i64 = self.conn.query_row("SELECT COUNT(*) FROM sources", [], |r| r.get(0))?;
        let passages: i64 = self.conn.query_row("SELECT COUNT(*) FROM passages", [], |r| r.get(0))?;
        let dets: i64 = self.conn.query_row("SELECT COUNT(*) FROM detections", [], |r| r.get(0))?;
        let seconds: f64 = self
            .conn
            .query_row("SELECT COALESCE(SUM(indexed_until_s), 0) FROM sources", [], |r| r.get(0))?;
        Ok((sources, passages, dets, seconds))
    }
}
