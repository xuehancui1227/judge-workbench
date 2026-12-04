from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from cryptography.fernet import InvalidToken
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from .files import Dataset, display, load_dataset
from .models import APIConfig


PURPOSES = {
    "test_case_generation", "plan_generation", "natural_language_edit",
    "plan_trial", "llm_judge",
}


def guess_field_map(labels: list[str]) -> dict[str, str]:
    patterns = {
        "query": r"^(query|input|prompt|request|问题|用户问题|用户输入|输入)$",
        "expected_answer": r"^(gt|ground.?truth|expected.?answer|标准答案|参考答案|期望答案)$",
        "test_goal": r"^(goal|target|objective|测试目标|评测目标|目标)$",
        "reference": r"^(reference|context|evidence|source|参考|参考资料|依据|来源)$",
        "category": r"^(category|type|标签|分类|场景)$",
        "difficulty": r"^(difficulty|level|难度)$",
    }
    found = {}
    for role, pattern in patterns.items():
        match = next((label for label in labels if re.search(pattern, str(label).strip(), re.I)), None)
        if match:
            found[role] = match
    if "query" not in found and labels:
        found["query"] = labels[0]
    return found


def dataset_records(dataset: Dataset) -> list[dict]:
    return [{dataset.columns[key]: value for key, value in row.items()} for row in dataset.rows]


def records_csv(name: str, rows: list[dict], fields: list[str]) -> tuple[bytes, Dataset]:
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(fields)
    for row in rows:
        values = [display(row.get(field)) for field in fields]
        writer.writerow(["'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
                         for value in values])
    content = out.getvalue().encode("utf-8-sig")
    filename = re.sub(r"[\\/:*?\"<>|]+", "_", name).strip()[:80] or "测试用例"
    return content, load_dataset(content, filename + ".csv")


class WorkspaceStore:
    def __init__(self, root: Path, cipher_factory):
        self.root = root
        self.case_root = root / "test_cases"
        self.config_root = root / "api_configs"
        self.case_root.mkdir(parents=True, exist_ok=True)
        self.config_root.mkdir(parents=True, exist_ok=True)
        self._cipher_factory = cipher_factory

    @staticmethod
    def _safe_id(value: str) -> str:
        if not re.fullmatch(r"[a-f0-9]{32}", value or ""):
            raise ValueError("无效编号")
        return value

    @staticmethod
    def _write_json(path: Path, value):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(temp, path)

    def _case_path(self, case_id: str) -> Path:
        return self.case_root / self._safe_id(case_id)

    def create_case_set(self, name: str, rows: list[dict], *, source="upload", filename="",
                        sheets=None, field_map=None, status="draft", requirements="") -> str:
        clean_rows = [{str(key)[:100]: value for key, value in row.items()} for row in rows]
        if not clean_rows:
            raise ValueError("测试用例不能为空")
        fields = list(dict.fromkeys(key for row in clean_rows for key in row))
        if not fields:
            raise ValueError("测试用例没有可用字段")
        case_id = uuid.uuid4().hex
        path = self._case_path(case_id)
        path.mkdir(mode=0o700)
        now = time.time()
        meta = {
            "id": case_id, "name": name.strip()[:80] or "未命名用例集",
            "source": source, "filename": filename, "sheets": sheets or [],
            "fields": fields, "field_map": field_map or guess_field_map(fields),
            "status": status if status in {"draft", "ready", "archived"} else "draft",
            "requirements": requirements[:20000], "version": 1,
            "created": now, "updated": now,
        }
        self._write_json(path / "meta.json", meta)
        self._write_json(path / "rows.json", clean_rows)
        return case_id

    def get_case_set(self, case_id: str) -> dict:
        path = self._case_path(case_id)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        rows = json.loads((path / "rows.json").read_text(encoding="utf-8"))
        return {**meta, "rows": rows}

    def list_case_sets(self) -> list[dict]:
        items = []
        for path in self.case_root.glob("*/meta.json"):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                rows = json.loads((path.parent / "rows.json").read_text(encoding="utf-8"))
                items.append({**meta, "count": len(rows)})
            except (OSError, ValueError, KeyError):
                continue
        return sorted(items, key=lambda item: -item.get("updated", item.get("created", 0)))

    def update_case_set(self, case_id: str, *, name=None, rows=None, field_map=None, status=None):
        current = self.get_case_set(case_id)
        path = self._case_path(case_id)
        meta = {key: value for key, value in current.items() if key != "rows"}
        if name is not None:
            if not name.strip():
                raise ValueError("用例集名称不能为空")
            meta["name"] = name.strip()[:80]
        if rows is not None:
            if not rows:
                raise ValueError("测试用例不能为空")
            clean_rows = [{str(key)[:100]: value for key, value in row.items()} for row in rows]
            fields = list(dict.fromkeys(key for row in clean_rows for key in row))
            meta["fields"] = fields
            self._write_json(path / "rows.json", clean_rows)
        if field_map is not None:
            fields = set(meta["fields"])
            meta["field_map"] = {role: field for role, field in field_map.items() if field in fields}
        if status is not None:
            if status not in {"draft", "ready", "archived"}:
                raise ValueError("无效的用例集状态")
            meta["status"] = status
        meta["version"] = int(meta.get("version", 1)) + 1
        meta["updated"] = time.time()
        self._write_json(path / "meta.json", meta)
        return meta

    def delete_case_set(self, case_id: str):
        path = self._case_path(case_id)
        self.get_case_set(case_id)
        shutil.rmtree(path)

    def case_dataset(self, case_id: str) -> tuple[dict, bytes, Dataset]:
        case_set = self.get_case_set(case_id)
        content, dataset = records_csv(case_set["name"], case_set["rows"], case_set["fields"])
        return case_set, content, dataset

    def export_case_set(self, case_id: str, fmt: str, indices: list[int] | None = None):
        case_set = self.get_case_set(case_id)
        rows = case_set["rows"]
        if indices is not None:
            rows = [rows[index] for index in indices if 0 <= index < len(rows)]
        fields = case_set["fields"]
        safe_name = re.sub(r"[\\/:*?\"<>|]+", "_", case_set["name"])[:80]
        if fmt == "jsonl":
            content = "\n".join(json.dumps(row, ensure_ascii=False, default=str) for row in rows)
            return content.encode("utf-8"), safe_name + ".jsonl", "application/x-ndjson"
        if fmt == "csv":
            out = io.StringIO(newline="")
            writer = csv.writer(out)
            writer.writerow(fields)
            for row in rows:
                values = [display(row.get(field)) for field in fields]
                writer.writerow(["'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value
                                 for value in values])
            return out.getvalue().encode("utf-8-sig"), safe_name + ".csv", "text/csv"
        if fmt != "xlsx":
            raise ValueError("不支持的导出格式")
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "测试用例"
        sheet.append(fields)
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="243B53")
            cell.fill = PatternFill("solid", fgColor="EAF0F5")
        for row in rows:
            sheet.append([row.get(field) for field in fields])
        for column in sheet.columns:
            width = min(50, max(12, max(len(display(cell.value)) for cell in column) + 2))
            sheet.column_dimensions[column[0].column_letter].width = width
            for cell in column:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        out = io.BytesIO()
        workbook.save(out)
        return out.getvalue(), safe_name + ".xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    def create_api_config(self, name: str, display_name: str, purposes: list[str], config: APIConfig,
                          api_key: str, defaults=None) -> str:
        config_id = uuid.uuid4().hex
        path = self.config_root / config_id
        path.mkdir(mode=0o700)
        now = time.time()
        meta = {
            "id": config_id, "name": name.strip()[:80] or display_name or config.model,
            "display_name": display_name.strip()[:80] or config.model,
            "purposes": [value for value in dict.fromkeys(purposes) if value in PURPOSES],
            "defaults": [value for value in dict.fromkeys(defaults or []) if value in PURPOSES],
            "config": config.model_dump(), "credential_saved": bool(api_key),
            "created": now, "updated": now,
        }
        if not meta["purposes"]:
            raise ValueError("至少选择一种配置用途")
        self._write_json(path / "meta.json", meta)
        if api_key:
            (path / "credential.bin").write_bytes(self._cipher_factory().encrypt(api_key.encode("utf-8")))
        self._clear_other_defaults(config_id, meta["defaults"])
        return config_id

    def _config_path(self, config_id: str) -> Path:
        return self.config_root / self._safe_id(config_id)

    def _clear_other_defaults(self, current_id: str, purposes: list[str]):
        if not purposes:
            return
        for item in self.list_api_configs():
            if item["id"] == current_id or not set(item.get("defaults", [])) & set(purposes):
                continue
            path = self._config_path(item["id"])
            item["defaults"] = [value for value in item.get("defaults", []) if value not in purposes]
            self._write_json(path / "meta.json", item)

    def list_api_configs(self, purpose: str = "") -> list[dict]:
        items = []
        for path in self.config_root.glob("*/meta.json"):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                if purpose and purpose not in meta.get("purposes", []):
                    continue
                items.append(meta)
            except (OSError, ValueError, KeyError):
                continue
        return sorted(items, key=lambda item: (purpose not in item.get("defaults", []), -item.get("updated", 0)))

    def get_api_config(self, config_id: str, include_key=False) -> tuple[dict, str]:
        path = self._config_path(config_id)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        key = ""
        if include_key and (path / "credential.bin").exists():
            try:
                key = self._cipher_factory().decrypt((path / "credential.bin").read_bytes()).decode("utf-8")
            except (InvalidToken, OSError, ValueError) as error:
                raise ValueError("API 配置凭据无法解密，请重新保存") from error
        return meta, key

    def update_api_config(self, config_id: str, *, name: str, display_name: str,
                          purposes: list[str], config: APIConfig, api_key: str = "", defaults=None):
        current, _ = self.get_api_config(config_id)
        path = self._config_path(config_id)
        current.update({
            "name": name.strip()[:80] or display_name or config.model,
            "display_name": display_name.strip()[:80] or config.model,
            "purposes": [value for value in dict.fromkeys(purposes) if value in PURPOSES],
            "defaults": [value for value in dict.fromkeys(defaults or []) if value in PURPOSES],
            "config": config.model_dump(), "updated": time.time(),
        })
        if not current["purposes"]:
            raise ValueError("至少选择一种配置用途")
        if api_key:
            (path / "credential.bin").write_bytes(self._cipher_factory().encrypt(api_key.encode("utf-8")))
            current["credential_saved"] = True
        self._write_json(path / "meta.json", current)
        self._clear_other_defaults(config_id, current["defaults"])

    def delete_api_config(self, config_id: str):
        path = self._config_path(config_id)
        self.get_api_config(config_id)
        shutil.rmtree(path)
