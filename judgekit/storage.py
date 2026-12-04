from __future__ import annotations

import hashlib
import base64
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class Store:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, job_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("无效运行编号")
        return self.root / job_id

    def create(self, dataset, plan, documents, settings, selected, anchor,
               batch_name="", description="", tags=None, qc_required=True,
               source_batch_id="", test_case_set_id=""):
        job_id = uuid.uuid4().hex
        path = self.path(job_id)
        path.mkdir(mode=0o700)
        (path / "source.bin").write_bytes(dataset.content)
        now = time.time()
        meta = {"id": job_id, "filename": dataset.filename, "sheet": dataset.sheet,
                "sheets": dataset.selected_sheets or [dataset.sheet],
                "header_row": dataset.header_row, "json_root": dataset.json_root,
                "dataset_hash": dataset.fingerprint, "plan": plan.model_dump(),
                "references": documents, "settings": settings, "selected": selected,
                "anchor": anchor, "created": now, "updated": now,
                "batch_name": (batch_name or plan.name).strip(),
                "description": description.strip(), "tags": tags or [],
                "archived": False, "credential_saved": False,
                "qc_required": bool(qc_required), "source_batch_id": source_batch_id,
                "test_case_set_id": test_case_set_id}
        meta["execution_hash"] = digest({"dataset": dataset.fingerprint, "plan": plan.model_dump(),
                                         "references": documents, "settings": settings})
        self.write_meta(job_id, meta)
        with self.connect(job_id) as db:
            db.execute("CREATE TABLE results (row_index INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("""CREATE TABLE qc (
                row_index INTEGER PRIMARY KEY,
                decision TEXT NOT NULL,
                issue_type TEXT NOT NULL DEFAULT '',
                score REAL,
                comment TEXT NOT NULL DEFAULT '',
                reviewer TEXT NOT NULL DEFAULT '',
                updated REAL NOT NULL
            )""")
        return job_id

    @contextmanager
    def connect(self, job_id):
        db = sqlite3.connect(self.path(job_id)/"results.sqlite", timeout=30)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def write_meta(self, job_id, value):
        path = self.path(job_id)
        temp = path / "meta.tmp"
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temp, path / "meta.json")

    def meta(self, job_id):
        return json.loads((self.path(job_id)/"meta.json").read_text(encoding="utf-8"))

    def list(self):
        out = []
        for path in self.root.glob("*/meta.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                out.append({"id": data["id"], "filename": data["filename"], "created": data["created"],
                            "updated": data.get("updated", data["created"]),
                            "name": data.get("batch_name") or data["plan"]["name"],
                            "plan_name": data["plan"]["name"],
                            "archived": bool(data.get("archived", False)),
                            "credential_saved": bool(data.get("credential_saved", False))})
            except (ValueError, KeyError, OSError):
                continue
        return sorted(out, key=lambda x: -x["created"])

    def save_result(self, job_id, index: int, payload):
        with self.connect(job_id) as db:
            db.execute("INSERT OR REPLACE INTO results VALUES (?,?)",
                       (index, json.dumps(payload, ensure_ascii=False, default=str)))

    def results(self, job_id):
        with self.connect(job_id) as db:
            return {i: json.loads(p) for i, p in db.execute("SELECT row_index,payload FROM results ORDER BY row_index")}

    def update_batch(self, job_id: str, *, name=None, description=None, tags=None, archived=None,
                     manual_status=..., test_case_set_id=...):
        meta = self.meta(job_id)
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("批次名称不能为空")
            meta["batch_name"] = name[:80]
        if description is not None:
            meta["description"] = description.strip()[:500]
        if tags is not None:
            meta["tags"] = [str(tag).strip()[:30] for tag in tags if str(tag).strip()][:10]
        if archived is not None:
            meta["archived"] = bool(archived)
        if manual_status is not ...:
            if manual_status not in {None, "llm_done", "qc", "done"}:
                raise ValueError("无效的批次状态")
            if manual_status is None:
                meta.pop("manual_status", None)
            else:
                meta["manual_status"] = manual_status
        if test_case_set_id is not ...:
            if test_case_set_id and not re.fullmatch(r"[a-f0-9]{32}", test_case_set_id):
                raise ValueError("无效的测试用例集编号")
            meta["test_case_set_id"] = test_case_set_id or ""
        meta["updated"] = time.time()
        self.write_meta(job_id, meta)

    def delete_batch(self, job_id: str):
        """Permanently remove one validated job directory."""
        path = self.path(job_id)
        # Reading metadata first prevents deleting an arbitrary empty directory.
        self.meta(job_id)
        shutil.rmtree(path)

    def _credential_cipher(self):
        configured = os.environ.get("JUDGE_SECRET_KEY", "").encode("utf-8")
        key_path = self.root.parent / ".judge_credential_key"
        if configured:
            key = base64.urlsafe_b64encode(hashlib.sha256(configured).digest())
        else:
            if not key_path.exists():
                key_path.write_bytes(Fernet.generate_key())
                try:
                    key_path.chmod(0o600)
                except OSError:
                    pass
            key = key_path.read_bytes().strip()
        return Fernet(key)

    def save_api_key(self, job_id: str, api_key: str):
        if not api_key:
            return False
        path = self.path(job_id) / "credential.bin"
        path.write_bytes(self._credential_cipher().encrypt(api_key.encode("utf-8")))
        meta = self.meta(job_id)
        meta["credential_saved"] = True
        meta["updated"] = time.time()
        self.write_meta(job_id, meta)
        return True

    def load_api_key(self, job_id: str):
        path = self.path(job_id) / "credential.bin"
        if not path.exists():
            return ""
        try:
            return self._credential_cipher().decrypt(path.read_bytes()).decode("utf-8")
        except (InvalidToken, ValueError, OSError):
            raise ValueError("批次凭据无法解密；请重新输入 API Key")

    def save_qc(self, job_id: str, row_index: int, decision: str, issue_type="",
                score=None, comment="", reviewer=""):
        if decision not in {"通过", "不通过", "无法判断"}:
            raise ValueError("无效的 QC 结论")
        with self.connect(job_id) as db:
            db.execute("""INSERT OR REPLACE INTO qc
                (row_index,decision,issue_type,score,comment,reviewer,updated)
                VALUES (?,?,?,?,?,?,?)""",
                (row_index, decision, issue_type, score, comment, reviewer, time.time()))
        meta = self.meta(job_id)
        meta["updated"] = time.time()
        self.write_meta(job_id, meta)

    def qc_results(self, job_id: str):
        with self.connect(job_id) as db:
            columns = ["decision", "issue_type", "score", "comment", "reviewer", "updated"]
            try:
                return {row[0]: dict(zip(columns, row[1:])) for row in db.execute(
                    "SELECT row_index,decision,issue_type,score,comment,reviewer,updated FROM qc ORDER BY row_index")}
            except sqlite3.OperationalError:
                # Backward compatibility for batches created before QC was introduced.
                db.execute("""CREATE TABLE IF NOT EXISTS qc (
                    row_index INTEGER PRIMARY KEY, decision TEXT NOT NULL,
                    issue_type TEXT NOT NULL DEFAULT '', score REAL,
                    comment TEXT NOT NULL DEFAULT '', reviewer TEXT NOT NULL DEFAULT '',
                    updated REAL NOT NULL)""")
                return {}
