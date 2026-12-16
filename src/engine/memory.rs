use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::provider::cache::short_sha256;

/// `claude-mem` + Hermes-inspired automatic persistent memory store with SQLite FTS5
/// BM25 ranked full-text recall.
///
/// Design rule (avoiding Trace's ledger-thrashing failure):
/// Memory observations are captured *automatically* by the Rust runtime when
/// findings are verified, fixes are queued, or sessions conclude — NEVER by
/// nagging the LLM to spend turns updating a manual memory file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryObservation {
    pub id: String,
    pub category: String,
    pub title: String,
    pub detail: String,
    pub tags: String,
    pub relevance_hits: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

pub struct MemoryStore {
    conn: Mutex<Connection>,
    fts5_available: bool,
}

impl MemoryStore {
    pub fn open(db_path: &std::path::Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS memory_observations (
                id TEXT PRIMARY KEY,
                dedup_hash TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                detail TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '',
                relevance_hits INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_mem_updated
                ON memory_observations(updated_at DESC);
            ",
        )?;

        // Hermes pattern: enable FTS5 BM25 ranked search if compiled into SQLite (bundled rusqlite has it).
        let fts5_available = conn
            .execute_batch(
                "
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
                USING fts5(id UNINDEXED, category, title, detail, tags);
                ",
            )
            .is_ok();

        Ok(Self {
            conn: Mutex::new(conn),
            fts5_available,
        })
    }

    pub fn has_fts5(&self) -> bool {
        self.fts5_available
    }

    /// Upserts an observation with automatic deduplication so repeated facts
    /// strengthen relevance instead of polluting memory with duplicates.
    pub fn observe(
        &self,
        category: &str,
        title: &str,
        detail: &str,
        tags: &[&str],
    ) -> Result<MemoryObservation> {
        let norm_title = title.trim().chars().take(120).collect::<String>();
        let norm_detail = detail.trim().chars().take(600).collect::<String>();
        let tag_str = tags.join(",");
        let dedup = short_sha256(
            format!(
                "{}:{}",
                category.to_ascii_lowercase(),
                norm_title.to_ascii_lowercase()
            )
            .as_bytes(),
        );
        let id = format!("mem_{}", &dedup[..10]);
        let ts = Utc::now().timestamp_millis();

        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO memory_observations(id,dedup_hash,category,title,detail,tags,relevance_hits,created_at,updated_at)
             VALUES(?1,?2,?3,?4,?5,?6,1,?7,?7)
             ON CONFLICT(dedup_hash) DO UPDATE SET
               detail=excluded.detail,
               tags=excluded.tags,
               relevance_hits=memory_observations.relevance_hits + 1,
               updated_at=excluded.updated_at",
            params![id, dedup, category, norm_title, norm_detail, tag_str, ts],
        )?;

        if self.fts5_available {
            let _ = conn.execute("DELETE FROM memory_fts WHERE id=?1", params![id]);
            let _ = conn.execute(
                "INSERT INTO memory_fts(id, category, title, detail, tags) VALUES(?1,?2,?3,?4,?5)",
                params![id, category, norm_title, norm_detail, tag_str],
            );
        }

        Ok(MemoryObservation {
            id,
            category: category.to_string(),
            title: norm_title,
            detail: norm_detail,
            tags: tag_str,
            relevance_hits: 1,
            created_at: ts,
            updated_at: ts,
        })
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<MemoryObservation>> {
        let q = query.trim();
        let conn = self.conn.lock().expect("memory mutex poisoned");
        if q.is_empty() {
            let mut stmt = conn.prepare(
                "SELECT id,category,title,detail,tags,relevance_hits,created_at,updated_at
                 FROM memory_observations
                 ORDER BY relevance_hits DESC, updated_at DESC
                 LIMIT ?1",
            )?;
            let rows = stmt
                .query_map(params![limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            return Ok(rows);
        }

        // Try FTS5 BM25 ranked search first when available.
        if self.fts5_available
            && let Some(fts_query) = sanitize_fts5_query(q)
            && let Ok(mut stmt) = conn.prepare(
                "SELECT m.id,m.category,m.title,m.detail,m.tags,m.relevance_hits,m.created_at,m.updated_at
                 FROM memory_fts f
                 JOIN memory_observations m ON m.id = f.id
                 WHERE memory_fts MATCH ?2
                 ORDER BY bm25(memory_fts), m.relevance_hits DESC
                 LIMIT ?1",
            )
            && let Ok(iter) = stmt.query_map(params![limit as i64, fts_query], map_row)
            && let Ok(rows) = iter.collect::<std::result::Result<Vec<_>, _>>()
            && !rows.is_empty()
        {
            return Ok(rows);
        }

        // Substring LIKE fallback (handles exact paths/punctuation like `/api/orders`)
        let like = format!("%{}%", q.to_ascii_lowercase());
        let mut stmt = conn.prepare(
            "SELECT id,category,title,detail,tags,relevance_hits,created_at,updated_at
             FROM memory_observations
             WHERE lower(title) LIKE ?2 OR lower(detail) LIKE ?2 OR lower(tags) LIKE ?2 OR lower(category) LIKE ?2
             ORDER BY relevance_hits DESC, updated_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64, like], map_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn delete(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        if self.fts5_available {
            let _ = conn.execute("DELETE FROM memory_fts WHERE id=?1", params![id]);
        }
        let changed = conn.execute("DELETE FROM memory_observations WHERE id=?1", params![id])?;
        Ok(changed > 0)
    }

    /// Formats a bounded, deterministic digest for sealing into the prompt prefix
    /// once at session start (never mutated mid-epoch).
    pub fn build_prefix_digest(&self, max_items: usize, max_chars: usize) -> String {
        let items = self.search("", max_items).unwrap_or_default();
        if items.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for obs in items {
            let line = format!("- [{}] {}: {}\n", obs.category, obs.title, obs.detail);
            if out.len() + line.len() > max_chars {
                break;
            }
            out.push_str(&line);
        }
        out
    }
}

fn sanitize_fts5_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .map(|t| format!("\"{t}\"*"))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

fn map_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryObservation> {
    Ok(MemoryObservation {
        id: row.get(0)?,
        category: row.get(1)?,
        title: row.get(2)?,
        detail: row.get(3)?,
        tags: row.get(4)?,
        relevance_hits: row.get(5)?,
        created_at: row.get(6)?,
        updated_at: row.get(7)?,
    })
}
