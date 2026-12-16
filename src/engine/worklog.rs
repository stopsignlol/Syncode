use std::fs;
use std::path::Path;
use std::sync::Mutex;

use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::config::WorkspaceSettings;
use crate::error::Result;
use crate::provider::cache::short_sha256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub id: String,
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub location: String,
    pub summary: String,
    pub proof: String,
    pub evidence_hash: String,
    pub branch_name: Option<String>,
    pub status: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedFixRecord {
    pub id: String,
    pub finding_id: Option<String>,
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub summary: String,
    pub branch_name: String,
    pub base_branch: String,
    pub commit_sha: String,
    pub diff_preview: String,
    pub verification_log: String,
    pub status: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMetric {
    pub session_id: String,
    pub mode: String,
    pub model: String,
    pub prefix_hash: String,
    pub turns: u32,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub charged_micro_usd: u64,
    pub updated_at: i64,
}

/// Full UI chat transcript row persisted in SQLite so the UI shows complete
/// history without forcing the LLM context window to carry old chat turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatTurnRecord {
    pub id: i64,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub meta: String,
    pub created_at: i64,
}

/// Decepticon-inspired lightweight OPPLAN milestone row synced live to the UI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStepRecord {
    pub id: String,
    pub phase: String,
    pub title: String,
    pub status: String,
    pub evidence: String,
    pub updated_at: i64,
}

pub struct WorklogStore {
    conn: Mutex<Connection>,
}

impl WorklogStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;

            CREATE TABLE IF NOT EXISTS findings (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                location TEXT NOT NULL,
                summary TEXT NOT NULL,
                proof TEXT NOT NULL,
                evidence_hash TEXT NOT NULL,
                branch_name TEXT,
                status TEXT NOT NULL DEFAULT 'verified',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS queued_fixes (
                id TEXT PRIMARY KEY,
                finding_id TEXT,
                kind TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                branch_name TEXT NOT NULL,
                base_branch TEXT NOT NULL,
                commit_sha TEXT NOT NULL,
                diff_preview TEXT NOT NULL,
                verification_log TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS probe_negatives (
                key_hash TEXT PRIMARY KEY,
                tool_name TEXT NOT NULL,
                args_summary TEXT NOT NULL,
                outcome TEXT NOT NULL,
                recorded_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_metrics (
                session_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                model TEXT NOT NULL,
                prefix_hash TEXT NOT NULL,
                turns INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                charged_micro_usd INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS workspace_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                settings_json TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS opplan_steps (
                id TEXT PRIMARY KEY,
                phase TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                evidence TEXT NOT NULL DEFAULT '',
                updated_at INTEGER NOT NULL
            );
            ",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn load_settings(&self) -> Result<WorkspaceSettings> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt =
            conn.prepare("SELECT settings_json FROM workspace_settings WHERE id = 1")?;
        let mut rows = stmt.query([])?;
        if let Some(row) = rows.next()? {
            let raw: String = row.get(0)?;
            if let Ok(parsed) = serde_json::from_str::<WorkspaceSettings>(&raw) {
                return Ok(parsed);
            }
        }
        Ok(WorkspaceSettings::default())
    }

    pub fn save_settings(&self, settings: &WorkspaceSettings) -> Result<()> {
        let raw = serde_json::to_string(settings)?;
        let ts = Utc::now().timestamp_millis();
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO workspace_settings(id, settings_json, updated_at)
             VALUES(1, ?1, ?2)
             ON CONFLICT(id) DO UPDATE SET
               settings_json = excluded.settings_json,
               updated_at = excluded.updated_at",
            params![raw, ts],
        )?;
        Ok(())
    }

    pub fn append_chat_turn(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        meta: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO chat_turns(session_id, role, content, meta, created_at)
             VALUES(?1, ?2, ?3, ?4, ?5)",
            params![session_id, role, content, meta, Utc::now().timestamp_millis()],
        )?;
        Ok(())
    }

    pub fn list_chat_turns(&self, limit: usize) -> Result<Vec<ChatTurnRecord>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, session_id, role, content, meta, created_at
             FROM chat_turns ORDER BY id DESC LIMIT ?1",
        )?;
        let mut rows = stmt
            .query_map(params![limit as i64], |row| {
                Ok(ChatTurnRecord {
                    id: row.get(0)?,
                    session_id: row.get(1)?,
                    role: row.get(2)?,
                    content: row.get(3)?,
                    meta: row.get(4)?,
                    created_at: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.reverse();
        Ok(rows)
    }

    pub fn insert_finding(&self, finding: &Finding) -> Result<()> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO findings(id,kind,severity,title,location,summary,proof,evidence_hash,branch_name,status,created_at)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
            params![
                finding.id,
                finding.kind,
                finding.severity,
                finding.title,
                finding.location,
                finding.summary,
                finding.proof,
                finding.evidence_hash,
                finding.branch_name,
                finding.status,
                finding.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_finding(&self, id: &str) -> Result<Option<Finding>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id,kind,severity,title,location,summary,proof,evidence_hash,branch_name,status,created_at
             FROM findings WHERE id=?1",
        )?;
        let mut rows = stmt.query_map(params![id], map_finding)?;
        match rows.next() {
            Some(Ok(f)) => Ok(Some(f)),
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }

    pub fn update_finding_status(&self, id: &str, status: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let changed = conn.execute(
            "UPDATE findings SET status=?1 WHERE id=?2",
            params![status, id],
        )?;
        Ok(changed > 0)
    }

    pub fn upsert_plan_step(
        &self,
        id: &str,
        phase: &str,
        title: &str,
        status: &str,
        evidence: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO opplan_steps(id, phase, title, status, evidence, updated_at)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
               phase = excluded.phase,
               title = excluded.title,
               status = excluded.status,
               evidence = excluded.evidence,
               updated_at = excluded.updated_at",
            params![id, phase, title, status, evidence, Utc::now().timestamp_millis()],
        )?;
        Ok(())
    }

    pub fn list_plan_steps(&self) -> Result<Vec<PlanStepRecord>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, phase, title, status, evidence, updated_at
             FROM opplan_steps ORDER BY updated_at ASC LIMIT 80",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(PlanStepRecord {
                    id: row.get(0)?,
                    phase: row.get(1)?,
                    title: row.get(2)?,
                    status: row.get(3)?,
                    evidence: row.get(4)?,
                    updated_at: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_findings(&self) -> Result<Vec<Finding>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id,kind,severity,title,location,summary,proof,evidence_hash,branch_name,status,created_at
             FROM findings ORDER BY created_at DESC LIMIT 200",
        )?;
        let rows = stmt
            .query_map([], map_finding)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn insert_queued_fix(&self, fix: &QueuedFixRecord) -> Result<()> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO queued_fixes(id,finding_id,kind,severity,title,summary,branch_name,base_branch,commit_sha,diff_preview,verification_log,status,created_at)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                fix.id,
                fix.finding_id,
                fix.kind,
                fix.severity,
                fix.title,
                fix.summary,
                fix.branch_name,
                fix.base_branch,
                fix.commit_sha,
                fix.diff_preview,
                fix.verification_log,
                fix.status,
                fix.created_at,
            ],
        )?;
        if let Some(fid) = &fix.finding_id {
            let _ = conn.execute(
                "UPDATE findings SET branch_name=?1 WHERE id=?2",
                params![fix.branch_name, fid],
            );
        }
        Ok(())
    }

    pub fn find_fix_for_finding(&self, finding_id: &str) -> Result<Option<QueuedFixRecord>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id,finding_id,kind,severity,title,summary,branch_name,base_branch,commit_sha,diff_preview,verification_log,status,created_at
             FROM queued_fixes WHERE finding_id=?1 ORDER BY created_at DESC LIMIT 1",
        )?;
        let mut rows = stmt.query_map(params![finding_id], map_fix)?;
        match rows.next() {
            Some(Ok(rec)) => Ok(Some(rec)),
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }

    pub fn list_queued_fixes(&self) -> Result<Vec<QueuedFixRecord>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id,finding_id,kind,severity,title,summary,branch_name,base_branch,commit_sha,diff_preview,verification_log,status,created_at
             FROM queued_fixes ORDER BY created_at DESC LIMIT 200",
        )?;
        let rows = stmt
            .query_map([], map_fix)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn update_fix_status(&self, id: &str, status: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let changed = conn.execute(
            "UPDATE queued_fixes SET status=?1 WHERE id=?2",
            params![status, id],
        )?;
        Ok(changed > 0)
    }

    pub fn get_fix(&self, id: &str) -> Result<Option<QueuedFixRecord>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id,finding_id,kind,severity,title,summary,branch_name,base_branch,commit_sha,diff_preview,verification_log,status,created_at
             FROM queued_fixes WHERE id=?1",
        )?;
        let mut rows = stmt.query_map(params![id], map_fix)?;
        match rows.next() {
            Some(Ok(rec)) => Ok(Some(rec)),
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }

    /// Automatically logs negative / cleared checks without asking the LLM to do bookkeeping.
    pub fn record_probe(&self, tool_name: &str, args_canonical: &str, outcome: &str) -> Result<()> {
        let hash = short_sha256(format!("{tool_name}:{args_canonical}").as_bytes());
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO probe_negatives(key_hash,tool_name,args_summary,outcome,recorded_at)
             VALUES(?1,?2,?3,?4,?5)",
            params![
                hash,
                tool_name,
                args_canonical.chars().take(240).collect::<String>(),
                outcome.chars().take(240).collect::<String>(),
                Utc::now().timestamp_millis(),
            ],
        )?;
        Ok(())
    }

    pub fn upsert_run_metric(&self, m: &RunMetric) -> Result<()> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        conn.execute(
            "INSERT INTO run_metrics(session_id,mode,model,prefix_hash,turns,prompt_tokens,cached_tokens,completion_tokens,charged_micro_usd,updated_at)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
             ON CONFLICT(session_id) DO UPDATE SET
               prefix_hash=excluded.prefix_hash,
               turns=excluded.turns,
               prompt_tokens=excluded.prompt_tokens,
               cached_tokens=excluded.cached_tokens,
               completion_tokens=excluded.completion_tokens,
               charged_micro_usd=excluded.charged_micro_usd,
               updated_at=excluded.updated_at",
            params![
                m.session_id,
                m.mode,
                m.model,
                m.prefix_hash,
                m.turns,
                m.prompt_tokens,
                m.cached_tokens,
                m.completion_tokens,
                m.charged_micro_usd,
                m.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn latest_metrics(&self) -> Result<Vec<RunMetric>> {
        let conn = self.conn.lock().expect("worklog mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT session_id,mode,model,prefix_hash,turns,prompt_tokens,cached_tokens,completion_tokens,charged_micro_usd,updated_at
             FROM run_metrics ORDER BY updated_at DESC LIMIT 25",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(RunMetric {
                    session_id: row.get(0)?,
                    mode: row.get(1)?,
                    model: row.get(2)?,
                    prefix_hash: row.get(3)?,
                    turns: row.get(4)?,
                    prompt_tokens: row.get(5)?,
                    cached_tokens: row.get(6)?,
                    completion_tokens: row.get(7)?,
                    charged_micro_usd: row.get(8)?,
                    updated_at: row.get(9)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

fn map_finding(row: &rusqlite::Row<'_>) -> rusqlite::Result<Finding> {
    Ok(Finding {
        id: row.get(0)?,
        kind: row.get(1)?,
        severity: row.get(2)?,
        title: row.get(3)?,
        location: row.get(4)?,
        summary: row.get(5)?,
        proof: row.get(6)?,
        evidence_hash: row.get(7)?,
        branch_name: row.get(8)?,
        status: row.get(9)?,
        created_at: row.get(10)?,
    })
}

fn map_fix(row: &rusqlite::Row<'_>) -> rusqlite::Result<QueuedFixRecord> {
    Ok(QueuedFixRecord {
        id: row.get(0)?,
        finding_id: row.get(1)?,
        kind: row.get(2)?,
        severity: row.get(3)?,
        title: row.get(4)?,
        summary: row.get(5)?,
        branch_name: row.get(6)?,
        base_branch: row.get(7)?,
        commit_sha: row.get(8)?,
        diff_preview: row.get(9)?,
        verification_log: row.get(10)?,
        status: row.get(11)?,
        created_at: row.get(12)?,
    })
}
