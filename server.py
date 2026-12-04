from __future__ import annotations

import json
import os
import re
import time
import uuid
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from judgekit.engine import Registry, run_one
from judgekit.connection import probe_connection
from judgekit.files import (display, export_dataset, load_dataset, load_job_dataset,
                            load_multi_sheet_dataset, workbook_sheets)
from judgekit.llm import CallFailure, Client, redact
from judgekit.models import APIConfig, Plan, output_columns
from judgekit.plans import propose_plan, remap_plan, revise_plan, validate_mapping
from judgekit.references import parse_reference
from judgekit.references import ReferenceIndex
from judgekit.storage import Store
from judgekit.workspace import WorkspaceStore, dataset_records, guess_field_map
from launcher import load_local_env

load_local_env()
ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("JUDGE_DATA_DIR", str(ROOT / "data")))
DRAFT_ROOT = DATA_ROOT / "drafts"
DRAFT_ROOT.mkdir(parents=True, exist_ok=True)
store = Store(DATA_ROOT / "jobs")
workspace = WorkspaceStore(DATA_ROOT, store._credential_cipher)
registry = Registry()
app = FastAPI(title="Judge Workbench API", version="2.0")
summary_cache: dict[str, tuple[tuple[int, ...], dict]] = {}


@app.middleware("http")
async def disable_api_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


class BatchPatch(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = None
    archived: bool | None = None
    manual_status: Literal["llm_done", "qc", "done"] | None = None


class PlanRequest(BaseModel):
    draft_id: str
    rules: str
    api: APIConfig
    api_key: str = ""
    api_config_id: str = ""


class PlanOperationRequest(BaseModel):
    draft_id: str
    plan: dict
    api: APIConfig | None = None
    api_key: str = ""
    instruction: str = ""
    api_config_id: str = ""


class TrialRequest(PlanOperationRequest):
    count: int = Field(default=10, ge=1, le=20)
    retrieval_columns: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=30)
    reference_chars: int = Field(default=10000, ge=1000, le=100000)
    source_batch_id: str = ""


class ConnectionRequest(BaseModel):
    api: APIConfig
    api_key: str = ""
    api_config_id: str = ""


class BatchRequest(BaseModel):
    draft_id: str
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list)
    plan: dict
    api: APIConfig
    api_key: str = ""
    save_credential: bool = True
    anchor: str = ""
    retrieval_columns: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=30)
    reference_chars: int = Field(default=10000, ge=1000, le=100000)
    reference_settings: list[dict] = Field(default_factory=list)
    begin: int = Field(default=1, ge=1)
    end: int | None = Field(default=None, ge=1)
    selection: str = ""
    suffix: str = ""
    collision: Literal["new", "overwrite", "skip"] = "new"
    qc_required: bool = False
    source_batch_id: str = ""
    test_case_set_id: str = ""
    api_config_id: str = ""


class TestCaseSetPatch(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    rows: list[dict] | None = None
    field_map: dict[str, str] | None = None
    status: Literal["draft", "ready", "archived"] | None = None


class TestCaseExportRequest(BaseModel):
    format: Literal["xlsx", "csv", "jsonl"] = "xlsx"
    indices: list[int] | None = None


class APIConfigRecord(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    display_name: str = Field(default="", max_length=80)
    purposes: list[str]
    defaults: list[str] = Field(default_factory=list)
    config: APIConfig
    api_key: str = ""


class SavedConnectionRequest(BaseModel):
    api_key: str = ""


class RerunRequest(BaseModel):
    api_key: str = ""
    retry_mode: Literal["pending", "failed", "review", "all"] = "all"
    save_credential: bool = False


class CloneRequest(BaseModel):
    name: str | None = Field(default=None, max_length=80)


class ControlRequest(BaseModel):
    action: Literal["pause", "resume", "stop", "restart"]
    retry_mode: Literal["pending", "failed", "review", "all"] = "pending"
    api_key: str = ""
    save_credential: bool = False


class QCRequest(BaseModel):
    decision: str
    issue_type: str = ""
    score: float | None = None
    comment: str = ""
    reviewer: str = "当前用户"


def safe_job(job_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(404, "批次不存在")
    try:
        store.meta(job_id)
    except (OSError, ValueError):
        raise HTTPException(404, "批次不存在")
    return job_id


def draft_path(draft_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", draft_id):
        raise HTTPException(404, "草稿不存在")
    path = DRAFT_ROOT / draft_id
    if not path.is_dir():
        raise HTTPException(404, "草稿不存在")
    return path


def read_draft(draft_id: str):
    path = draft_path(draft_id)
    return path, json.loads((path / "draft.json").read_text(encoding="utf-8"))


def dimension_scores(flat: dict) -> list[float]:
    technical = {"judge_input_tokens", "judge_output_tokens", "judge_cost"}
    return [value for key, value in flat.items()
            if key.startswith("judge_") and key not in technical
            and isinstance(value, (int, float)) and not isinstance(value, bool)]


def is_qc_candidate(flat: dict) -> bool:
    return bool(flat.get("judge_needs_review") or flat.get("judge_overall_pass") is False
                or flat.get("judge_status") not in {"completed", "mock"}
                or any(value <= 2 for value in dimension_scores(flat)))


def qc_reason(flat: dict) -> str:
    reasons = []
    if flat.get("judge_needs_review"):
        reasons.append("Judge 标记复核")
    if flat.get("judge_overall_pass") is False:
        reasons.append("Judge 不通过")
    if flat.get("judge_status") not in {"completed", "mock"}:
        reasons.append("运行异常或证据不足")
    if any(value <= 2 for value in dimension_scores(flat)):
        reasons.append("维度异常低分")
    return " / ".join(dict.fromkeys(reasons)) or "抽样复核"


def status_for(job_id: str, meta: dict, results: dict, qc: dict) -> str:
    worker = registry.workers.get(job_id)
    if worker and worker.thread.is_alive():
        return {"paused": "paused", "stopping": "stopping"}.get(worker.state, "running")
    if meta.get("manual_status") in {"llm_done", "qc", "done"}:
        return meta["manual_status"]
    if len(results) < len(meta.get("selected", [])):
        return "recoverable"
    if not meta.get("qc_required", True):
        return "llm_done"
    candidates = [i for i, value in results.items() if is_qc_candidate(value["flat"])]
    if any(i not in qc for i in candidates):
        return "qc"
    return "done" if candidates else "qc"


def public_api(meta: dict) -> dict:
    return {key: value for key, value in meta.get("settings", {}).get("api", {}).items()
            if key != "api_key"}


def resolve_api_config(config: APIConfig, api_key: str = "", config_id: str = "") -> APIConfig:
    cfg = config.model_copy(deep=True)
    if config_id:
        try:
            meta, saved_key = workspace.get_api_config(config_id, include_key=True)
            cfg = APIConfig.model_validate(meta["config"])
            cfg.api_key = api_key or saved_key
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(400, str(error))
    else:
        cfg.api_key = api_key
    return cfg


def batch_summary(item: dict) -> dict:
    job_id = item["id"]
    job_path = store.path(job_id)
    watched = [job_path / "meta.json", job_path / "results.sqlite", job_path / "results.sqlite-wal"]
    stamp = tuple(path.stat().st_mtime_ns if path.exists() else 0 for path in watched)
    cached = summary_cache.get(job_id)
    if cached and cached[0] == stamp:
        return cached[1]
    meta = store.meta(job_id)
    results = store.results(job_id)
    qc = store.qc_results(job_id)
    candidates = [i for i, value in results.items() if is_qc_candidate(value["flat"])]
    status = status_for(job_id, meta, results, qc)
    qc_active = status == "qc"
    summary = {
        "id": job_id, "name": item["name"], "description": meta.get("description", ""),
        "tags": meta.get("tags", []), "archived": item["archived"],
        "filename": meta["filename"], "sheet": meta.get("sheet") or "默认数据单元",
        "model": public_api(meta).get("model") or "演示模式",
        "status": status,
        "completed": len(results), "total": len(meta.get("selected", [])),
        "qc_completed": sum(i in qc for i in candidates) if qc_active else 0,
        "qc_total": len(candidates) if qc_active else 0,
        "qc_raw_completed": sum(i in qc for i in candidates), "qc_raw_total": len(candidates),
        "created": meta["created"], "updated": meta.get("updated", meta["created"]),
        "credential_saved": bool(meta.get("credential_saved")),
        "manual_status": meta.get("manual_status"),
        "qc_required": bool(meta.get("qc_required", True)),
    }
    summary_cache[job_id] = (stamp, summary)
    return summary


@app.get("/api/health")
def health():
    return {"status": "ok"}


def case_bindings(case_id: str) -> list[dict]:
    bindings = []
    for item in store.list():
        try:
            meta = store.meta(item["id"])
        except (OSError, ValueError):
            continue
        if meta.get("test_case_set_id") == case_id:
            bindings.append({"id": item["id"], "name": item["name"],
                             "created": item["created"], "archived": item["archived"]})
    return bindings


@app.get("/api/test-case-sets")
def list_test_case_sets(include_archived: bool = False):
    items = []
    for item in workspace.list_case_sets():
        if item.get("status") == "archived" and not include_archived:
            continue
        bindings = case_bindings(item["id"])
        items.append({**item, "bound_batches": len(bindings)})
    return {"items": items}


@app.post("/api/test-case-sets/import")
async def import_test_case_set(source: UploadFile = File(...), name: str = Form(default=""),
                               header_row: int = Form(default=1),
                               sheets_json: str = Form(default="")):
    content = await source.read()
    if not content:
        raise HTTPException(400, "测试用例文件为空")
    filename = source.filename or "测试用例"
    try:
        sheets = json.loads(sheets_json) if sheets_json else []
        if filename.lower().endswith(".xlsx") and not sheets:
            sheets = [workbook_sheets(content)[0]]
        dataset = (load_multi_sheet_dataset(content, filename, sheets, header_row)
                   if len(sheets) > 1 else
                   load_dataset(content, filename, sheets[0] if sheets else "", header_row))
        rows = dataset_records(dataset)
        field_map = guess_field_map(dataset.labels)
        case_id = workspace.create_case_set(
            name or Path(filename).stem, rows, source="upload", filename=filename,
            sheets=dataset.selected_sheets or [dataset.sheet], field_map=field_map, status="ready")
    except (ValueError, IndexError, json.JSONDecodeError) as error:
        raise HTTPException(400, str(error))
    return workspace.get_case_set(case_id)


@app.post("/api/test-case-sets/generate")
async def generate_test_case_set(name: str = Form(...), requirements: str = Form(...),
                                 count: int = Form(default=20),
                                 api_config_id: str = Form(default=""),
                                 documents: list[UploadFile] = File(default=[])):
    if not requirements.strip():
        raise HTTPException(400, "请填写测试用例生成要求")
    if not 1 <= count <= 100:
        raise HTTPException(400, "单次生成数量需在 1 到 100 之间")
    excerpts = []
    for upload in documents:
        content = await upload.read()
        try:
            chunks = parse_reference(content, upload.filename or "requirements")
        except ValueError as error:
            raise HTTPException(400, f"要求文档 {upload.filename}：{error}")
        excerpts.append({"name": upload.filename, "text": "\n".join(chunk.text for chunk in chunks)[:20000]})
    if api_config_id:
        try:
            meta, key = workspace.get_api_config(api_config_id, include_key=True)
            cfg = APIConfig.model_validate(meta["config"])
            cfg.api_key = key
        except (OSError, ValueError, KeyError) as error:
            raise HTTPException(400, str(error))
    else:
        cfg = APIConfig(mock=True)
    if cfg.mock:
        rows = [{
            "query": f"请根据要求处理测试场景 {index + 1}",
            "expected_answer": "待人工补充或使用真实模型生成",
            "test_goal": requirements.strip()[:300],
            "reference": excerpts[0]["name"] if excerpts else "",
            "category": "正常" if index % 5 < 3 else "边界" if index % 5 == 3 else "异常",
            "difficulty": ["低", "中", "高"][index % 3],
        } for index in range(count)]
    else:
        schema = {
            "type": "object", "additionalProperties": False,
            "properties": {"cases": {"type": "array", "minItems": count, "maxItems": count,
                "items": {"type": "object", "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string"}, "expected_answer": {"type": "string"},
                        "test_goal": {"type": "string"}, "reference": {"type": "string"},
                        "category": {"type": "string"}, "difficulty": {"type": "string"},
                    },
                    "required": ["query", "expected_answer", "test_goal", "reference", "category", "difficulty"]}},
            }, "required": ["cases"],
        }
        system = ("你是测试用例设计专家。根据要求生成互不重复、可执行的测试用例，覆盖正常、边界和异常场景。"
                  "query 是实际输入，expected_answer 是可核验 GT，test_goal 说明验证目标，reference 只引用已提供依据。"
                  "只返回符合 schema 的 JSON。")
        try:
            result, _ = Client(cfg).complete(system, {
                "requirements": requirements, "count": count, "documents": excerpts,
            }, schema)
            rows = result["cases"]
        except CallFailure as error:
            return JSONResponse(status_code=400, content={"detail": str(error), "diagnostics": error.details})
        except Exception as error:
            raise HTTPException(400, str(error) if isinstance(error, ValueError) else "测试用例生成失败")
    case_id = workspace.create_case_set(
        name, rows, source="ai", field_map=guess_field_map(list(rows[0])),
        status="draft", requirements=requirements)
    return workspace.get_case_set(case_id)


@app.get("/api/test-case-sets/{case_id}")
def get_test_case_set(case_id: str):
    try:
        item = workspace.get_case_set(case_id)
    except (OSError, ValueError):
        raise HTTPException(404, "测试用例集不存在")
    return {**item, "bindings": case_bindings(case_id)}


@app.patch("/api/test-case-sets/{case_id}")
def update_test_case_set(case_id: str, body: TestCaseSetPatch):
    try:
        workspace.update_case_set(case_id, name=body.name, rows=body.rows,
                                  field_map=body.field_map, status=body.status)
        item = workspace.get_case_set(case_id)
        return {**item, "bindings": case_bindings(case_id)}
    except OSError:
        raise HTTPException(404, "测试用例集不存在")
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.delete("/api/test-case-sets/{case_id}")
def delete_test_case_set(case_id: str):
    if case_bindings(case_id):
        raise HTTPException(409, "该用例集已绑定评测批次，请先归档；不能直接清除")
    try:
        workspace.delete_case_set(case_id)
    except (OSError, ValueError):
        raise HTTPException(404, "测试用例集不存在")
    return {"ok": True}


@app.post("/api/test-case-sets/{case_id}/export")
def export_test_case_set(case_id: str, body: TestCaseExportRequest):
    try:
        content, filename, media = workspace.export_case_set(case_id, body.format, body.indices)
    except OSError:
        raise HTTPException(404, "测试用例集不存在")
    except ValueError as error:
        raise HTTPException(400, str(error))
    encoded = __import__("urllib.parse").parse.quote(filename)
    return Response(content, media_type=media,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"})


@app.post("/api/test-case-sets/{case_id}/draft")
def create_draft_from_test_case_set(case_id: str):
    try:
        case_set, content, dataset = workspace.case_dataset(case_id)
    except (OSError, ValueError):
        raise HTTPException(404, "测试用例集不存在")
    draft_id = uuid.uuid4().hex
    path = DRAFT_ROOT / draft_id
    path.mkdir(mode=0o700)
    (path / "source.bin").write_bytes(content)
    draft = {"id": draft_id, "filename": dataset.filename, "sheet": dataset.sheet,
             "sheets": [dataset.sheet], "header_row": 1, "json_root": "",
             "documents": [], "created": time.time(), "test_case_set_id": case_id}
    (path / "draft.json").write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
    preview = [{dataset.columns.get(key, key): display(value)[:500] for key, value in row.items()}
               for row in dataset.rows[:5]]
    return {"id": draft_id, "filename": dataset.filename, "sheet": dataset.sheet,
            "sheets": [dataset.sheet], "rows": len(dataset.rows), "columns": dataset.columns,
            "profile": dataset.profile(), "preview": preview, "references": [],
            "test_case_set_id": case_id, "name": case_set["name"],
            "field_map": case_set.get("field_map", {})}


@app.post("/api/test-case-sets/{case_id}/bind/{job_id}")
def bind_test_case_set_to_batch(case_id: str, job_id: str):
    try:
        workspace.get_case_set(case_id)
    except (OSError, ValueError):
        raise HTTPException(404, "测试用例集不存在")
    safe_job(job_id)
    worker = registry.workers.get(job_id)
    if worker and worker.thread.is_alive():
        raise HTTPException(409, "运行中的批次不能修改绑定关系")
    try:
        store.update_batch(job_id, test_case_set_id=case_id)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"ok": True, "note": "已建立追溯关系；不会修改该批次已经冻结的输入快照"}


def public_model_config(meta: dict) -> dict:
    return {**meta, "config": APIConfig.model_validate(meta["config"]).model_dump(),
            "credential_saved": bool(meta.get("credential_saved"))}


@app.get("/api/model-configs")
def list_model_configs(purpose: str = ""):
    return {"items": [public_model_config(item) for item in workspace.list_api_configs(purpose)]}


@app.post("/api/model-configs")
def create_model_config(body: APIConfigRecord):
    try:
        config_id = workspace.create_api_config(body.name, body.display_name, body.purposes,
                                                body.config, body.api_key, body.defaults)
        meta, _ = workspace.get_api_config(config_id)
        return public_model_config(meta)
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.put("/api/model-configs/{config_id}")
def update_model_config(config_id: str, body: APIConfigRecord):
    try:
        workspace.update_api_config(config_id, name=body.name, display_name=body.display_name,
                                    purposes=body.purposes, config=body.config,
                                    api_key=body.api_key, defaults=body.defaults)
        meta, _ = workspace.get_api_config(config_id)
        return public_model_config(meta)
    except OSError:
        raise HTTPException(404, "API 配置不存在")
    except ValueError as error:
        raise HTTPException(400, str(error))


@app.delete("/api/model-configs/{config_id}")
def delete_model_config(config_id: str):
    try:
        workspace.delete_api_config(config_id)
    except (OSError, ValueError):
        raise HTTPException(404, "API 配置不存在")
    return {"ok": True}


@app.post("/api/model-configs/{config_id}/probe")
def probe_saved_model_config(config_id: str, body: SavedConnectionRequest):
    try:
        meta, key = workspace.get_api_config(config_id, include_key=True)
        cfg = APIConfig.model_validate(meta["config"])
        cfg.api_key = body.api_key or key
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(400, str(error))
    return asdict(probe_connection(cfg))


@app.get("/api/batches")
def list_batches(include_archived: bool = False):
    items = [item for item in store.list() if include_archived or not item["archived"]]
    with ThreadPoolExecutor(max_workers=min(8, max(len(items), 1))) as pool:
        values = list(pool.map(batch_summary, items))
    return {"items": values}


@app.get("/api/batches/{job_id}")
def get_batch(job_id: str):
    safe_job(job_id)
    meta = store.meta(job_id)
    results = store.results(job_id)
    qc = store.qc_results(job_id)
    dataset = load_job_dataset((store.path(job_id) / "source.bin").read_bytes(), meta)
    summary = batch_summary(next(item for item in store.list() if item["id"] == job_id))
    rows = [{"row": i, "reason": qc_reason(payload["flat"]), "flat": payload["flat"],
             "qc": qc.get(i)} for i, payload in results.items()]
    snapshot = {
        "filename": meta["filename"], "sheet": meta.get("sheet"),
        "dataset_hash": meta.get("dataset_hash"), "selected": meta.get("selected", []),
        "plan": meta["plan"],
        "references": [{"name": ref.get("name"), "mode": ref.get("mode"),
                        "required": bool(ref.get("required")), "chunks": len(ref.get("chunks", []))}
                       for ref in meta.get("references", [])],
        "api": public_api(meta), "credential_saved": bool(meta.get("credential_saved")),
        "settings": {key: value for key, value in meta.get("settings", {}).items() if key != "api"},
        "columns": dataset.columns, "anchor": meta.get("anchor", ""),
        "created": meta["created"], "updated": meta.get("updated", meta["created"]),
        "qc_required": bool(meta.get("qc_required", True)),
        "source_batch_id": meta.get("source_batch_id", ""),
        "test_case_set_id": meta.get("test_case_set_id", ""),
    }
    return {"summary": summary, "snapshot": snapshot, "rows": rows}


@app.get("/api/batches/{job_id}/rows/{row_index}")
def get_batch_row(job_id: str, row_index: int):
    safe_job(job_id)
    meta = store.meta(job_id)
    results = store.results(job_id)
    if row_index not in results:
        raise HTTPException(404, "结果不存在")
    dataset = load_job_dataset((store.path(job_id) / "source.bin").read_bytes(), meta)
    source = {dataset.columns.get(key, key): value for key, value in dataset.rows[row_index].items()}
    return {"source": source, "result": results[row_index], "qc": store.qc_results(job_id).get(row_index)}


@app.patch("/api/batches/{job_id}")
def patch_batch(job_id: str, body: BatchPatch):
    safe_job(job_id)
    kwargs = {"name": body.name, "description": body.description,
              "tags": body.tags, "archived": body.archived}
    if "manual_status" in body.model_fields_set:
        kwargs["manual_status"] = body.manual_status
    try:
        store.update_batch(job_id, **kwargs)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"ok": True}


@app.delete("/api/batches/{job_id}")
def delete_batch(job_id: str):
    safe_job(job_id)
    worker = registry.workers.get(job_id)
    if worker and worker.thread.is_alive():
        raise HTTPException(409, "运行中的批次不能删除，请先停止")
    store.delete_batch(job_id)
    summary_cache.pop(job_id, None)
    return {"ok": True}


@app.post("/api/batches/{job_id}/clone")
def clone_batch(job_id: str, body: CloneRequest | None = None):
    safe_job(job_id)
    meta = store.meta(job_id)
    dataset = load_job_dataset((store.path(job_id) / "source.bin").read_bytes(), meta)
    cloned = store.create(dataset, Plan.model_validate(meta["plan"]), meta.get("references", []),
                          meta["settings"], meta["selected"], meta["anchor"],
                          batch_name=(body.name.strip() if body and body.name and body.name.strip()
                                      else (meta.get("batch_name") or meta["plan"]["name"]) + " · 副本"),
                          description=meta.get("description", ""), tags=meta.get("tags", []),
                          qc_required=bool(meta.get("qc_required", True)), source_batch_id=job_id,
                          test_case_set_id=meta.get("test_case_set_id", ""))
    if meta.get("credential_saved"):
        key = store.load_api_key(job_id)
        if key:
            store.save_api_key(cloned, key)
    return {"id": cloned}


@app.post("/api/batches/{job_id}/rerun")
def rerun_batch(job_id: str, body: RerunRequest):
    safe_job(job_id)
    meta = store.meta(job_id)
    cfg = APIConfig.model_validate(meta["settings"]["api"])
    cfg.api_key = store.load_api_key(job_id) or body.api_key
    if not cfg.mock and not cfg.api_key:
        raise HTTPException(400, "没有可复用的历史 Key，请重新输入")
    if body.save_credential and body.api_key:
        store.save_api_key(job_id, body.api_key)
    try:
        registry.launch(store, job_id, cfg, body.retry_mode)
    except ValueError as error:
        raise HTTPException(409, str(error))
    return {"ok": True}


@app.post("/api/batches/{job_id}/control")
def control_batch(job_id: str, body: ControlRequest):
    safe_job(job_id)
    worker = registry.workers.get(job_id)
    if body.action in {"pause", "resume", "stop"}:
        if not worker or not worker.thread.is_alive():
            raise HTTPException(409, "当前批次没有正在运行的任务")
        getattr(worker, body.action)()
        return {"ok": True, "state": worker.state}
    meta = store.meta(job_id)
    cfg = APIConfig.model_validate(meta["settings"]["api"])
    cfg.api_key = store.load_api_key(job_id) or body.api_key
    if not cfg.mock and not cfg.api_key:
        raise HTTPException(400, "没有可复用的历史 Key，请重新输入")
    if body.save_credential and body.api_key:
        store.save_api_key(job_id, body.api_key)
    try:
        registry.launch(store, job_id, cfg, body.retry_mode)
    except ValueError as error:
        raise HTTPException(409, str(error))
    return {"ok": True, "state": "running"}


def qc_export_fields(item: dict | None) -> dict:
    if not item:
        return {}
    return {
        "qc_decision": item["decision"], "qc_issue_type": item["issue_type"],
        "qc_score": item["score"], "qc_comment": item["comment"],
        "qc_reviewer": item["reviewer"],
        "qc_updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(item["updated"])),
    }


@app.get("/api/batches/{job_id}/run-details")
def run_details(job_id: str):
    safe_job(job_id)
    return store.results(job_id)


@app.get("/api/batches/{job_id}/export")
def export_batch(job_id: str, kind: Literal["full", "review"] = "full",
                 anchor: str = "", suffix: str = ""):
    safe_job(job_id)
    meta = store.meta(job_id)
    dataset = load_job_dataset((store.path(job_id) / "source.bin").read_bytes(), meta)
    if anchor not in dataset.columns:
        anchor = meta.get("anchor") if meta.get("anchor") in dataset.columns else list(dataset.columns)[-1]
    if suffix and not re.fullmatch(r"[\w.-]{1,40}", suffix):
        raise HTTPException(400, "结果列后缀格式不正确")
    qc = store.qc_results(job_id)
    flat = {i: {**payload["flat"], **qc_export_fields(qc.get(i))}
            for i, payload in store.results(job_id).items()}
    only_rows = ([i for i, value in flat.items()
                  if value.get("judge_needs_review") or value.get("judge_overall_pass") is False]
                 if kind == "review" else None)
    try:
        content, filename = export_dataset(
            dataset, flat, anchor, suffix or meta.get("settings", {}).get("suffix", ""),
            only_rows=only_rows,
            collision="overwrite" if kind == "review" else meta.get("settings", {}).get("collision", "new"),
        )
    except ValueError as error:
        raise HTTPException(400, str(error))
    media = "text/csv" if filename.lower().endswith(".csv") else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    encoded = __import__("urllib.parse").parse.quote(filename)
    return Response(content, media_type=media,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded}"})


@app.get("/api/qc")
def qc_workspace():
    pending, history, progress = [], [], []
    for item in store.list():
        if item["archived"]:
            continue
        results = store.results(item["id"])
        qc = store.qc_results(item["id"])
        meta = store.meta(item["id"])
        status = status_for(item["id"], meta, results, qc)
        qc_active = status == "qc"
        candidates = [i for i, value in results.items() if is_qc_candidate(value["flat"])]
        for i in candidates:
            if i in qc:
                target = history
            elif qc_active:
                target = pending
            else:
                continue
            target.append({"batch_id": item["id"], "batch": item["name"], "row": i,
                           "reason": qc_reason(results[i]["flat"]),
                           "qc": qc.get(i)})
        progress.append({"batch_id": item["id"], "batch": item["name"],
                         "completed": sum(i in qc for i in candidates) if qc_active else 0,
                         "total": len(candidates) if qc_active else 0})
    return {"pending": pending, "history": history, "progress": progress}


@app.post("/api/qc/{job_id}/{row_index}")
def submit_qc(job_id: str, row_index: int, body: QCRequest):
    safe_job(job_id)
    if row_index not in store.results(job_id):
        raise HTTPException(404, "结果不存在")
    try:
        store.save_qc(job_id, row_index, body.decision, body.issue_type,
                      body.score, body.comment, body.reviewer)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"ok": True}


@app.get("/api/references")
def references():
    items = []
    for batch in store.list():
        for ref in store.meta(batch["id"]).get("references", []):
            items.append({"name": ref.get("name"), "batch": batch["name"],
                          "mode": ref.get("mode"), "required": bool(ref.get("required")),
                          "chunks": len(ref.get("chunks", []))})
    return {"items": items}


@app.post("/api/datasets/inspect")
async def inspect_dataset(source: UploadFile = File(...)):
    content = await source.read()
    filename = source.filename or "dataset"
    if not content:
        raise HTTPException(400, "提测文件为空")
    try:
        sheets = workbook_sheets(content) if filename.lower().endswith(".xlsx") else []
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"filename": filename, "sheets": sheets}


@app.post("/api/rules/parse")
async def parse_rule_file(rule: UploadFile = File(...)):
    data = await rule.read()
    if not data:
        raise HTTPException(400, "规则文件为空")
    try:
        chunks = parse_reference(data, rule.filename or "rules.txt")
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"filename": rule.filename, "text": "\n\n".join(chunk.text for chunk in chunks)}


@app.post("/api/connection/probe")
def test_connection(body: ConnectionRequest):
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    report = probe_connection(cfg)
    return asdict(report)


@app.post("/api/drafts")
async def create_draft(source: UploadFile = File(...), references: list[UploadFile] = File(default=[]),
                       sheet: str = Form(default=""), header_row: int = Form(default=1),
                       json_root: str = Form(default=""), sheets_json: str = Form(default="")):
    content = await source.read()
    if not content:
        raise HTTPException(400, "提测文件为空")
    filename = source.filename or "dataset"
    try:
        requested_sheets = json.loads(sheets_json) if sheets_json else ([sheet] if sheet else [])
        if filename.lower().endswith(".xlsx") and not requested_sheets:
            requested_sheets = [workbook_sheets(content)[0]]
        dataset = (load_multi_sheet_dataset(content, filename, requested_sheets, header_row)
                   if len(requested_sheets) > 1 else
                   load_dataset(content, filename, requested_sheets[0] if requested_sheets else sheet,
                                header_row, json_root))
    except (ValueError, IndexError) as error:
        raise HTTPException(400, str(error))
    documents = []
    for upload in references:
        data = await upload.read()
        try:
            chunks = [chunk.model_dump() if hasattr(chunk, "model_dump") else chunk.__dict__
                      for chunk in parse_reference(data, upload.filename or "reference")]
        except ValueError as error:
            raise HTTPException(400, f"参考资料 {upload.filename}：{error}")
        documents.append({"name": upload.filename or "reference", "chunks": chunks,
                          "required": False, "mode": "auto"})
    draft_id = uuid.uuid4().hex
    path = DRAFT_ROOT / draft_id
    path.mkdir(mode=0o700)
    (path / "source.bin").write_bytes(content)
    draft = {"id": draft_id, "filename": filename, "sheet": dataset.sheet,
             "sheets": dataset.selected_sheets or [dataset.sheet],
             "header_row": header_row, "json_root": json_root,
             "documents": documents, "created": time.time()}
    (path / "draft.json").write_text(json.dumps(draft, ensure_ascii=False), encoding="utf-8")
    preview = [{dataset.columns.get(key, key): display(value)[:500] for key, value in row.items()}
               for row in dataset.rows[:5]]
    return {"id": draft_id, "filename": filename, "sheet": dataset.sheet,
            "sheets": draft["sheets"],
            "rows": len(dataset.rows), "columns": dataset.columns,
            "profile": dataset.profile(), "preview": preview,
            "references": [{"name": item["name"], "chunks": len(item["chunks"]),
                            "fields": list(dict.fromkeys(key for chunk in item["chunks"]
                                                         for key in chunk.get("fields", {})))}
                           for item in documents]}


@app.post("/api/plans/propose")
def make_plan(body: PlanRequest):
    path, draft = read_draft(body.draft_id)
    dataset = load_job_dataset((path / "source.bin").read_bytes(), draft)
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    if not cfg.mock and (not cfg.api_key or not cfg.model):
        raise HTTPException(400, "真实模式需要模型 ID 和 API Key")
    try:
        plan = propose_plan(body.rules, dataset.profile(), Client(cfg))
    except CallFailure as error:
        return JSONResponse(status_code=400, content={"detail": str(error), "diagnostics": error.details})
    except Exception as error:
        message = str(error) if isinstance(error, ValueError) else "方案生成失败，请检查模型连接"
        raise HTTPException(400, message)
    return {"plan": plan.model_dump()}


def plan_context(body: PlanOperationRequest):
    path, draft = read_draft(body.draft_id)
    dataset = load_job_dataset((path / "source.bin").read_bytes(), draft)
    try:
        plan = Plan.model_validate(body.plan)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return dataset, plan


@app.post("/api/plans/validate")
def validate_plan(body: PlanOperationRequest):
    dataset, plan = plan_context(body)
    try:
        warnings = validate_mapping(plan, dataset.columns)
    except ValueError as error:
        raise HTTPException(400, str(error))
    return {"plan": plan.model_dump(), "warnings": warnings,
            "output_columns": output_columns(plan), "columns": dataset.columns}


@app.post("/api/plans/remap")
def remap_existing_plan(body: PlanOperationRequest):
    dataset, plan = plan_context(body)
    if body.api is None:
        raise HTTPException(400, "缺少模型配置")
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    try:
        updated = remap_plan(plan, dataset.profile(), Client(cfg))
    except Exception as error:
        raise HTTPException(400, str(error) if isinstance(error, ValueError) else "重新匹配失败")
    return {"plan": updated.model_dump()}


@app.post("/api/plans/revise")
def revise_existing_plan(body: PlanOperationRequest):
    dataset, plan = plan_context(body)
    if body.api is None:
        raise HTTPException(400, "缺少模型配置")
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    try:
        updated = revise_plan(plan, body.instruction, dataset.profile(), Client(cfg))
    except CallFailure as error:
        return JSONResponse(status_code=400, content={"detail": str(error), "diagnostics": error.details})
    except Exception as error:
        raise HTTPException(400, str(error) if isinstance(error, ValueError) else "方案修改失败")
    return {"plan": updated.model_dump()}


@app.post("/api/plans/trial")
def trial_plan(body: TrialRequest):
    dataset, plan = plan_context(body)
    try:
        validate_mapping(plan, dataset.columns)
    except ValueError as error:
        raise HTTPException(400, str(error))
    if body.api is None:
        raise HTTPException(400, "缺少模型配置")
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    if body.source_batch_id:
        safe_job(body.source_batch_id)
    if not cfg.api_key:
        cfg.api_key = (store.load_api_key(body.source_batch_id)
                       if body.source_batch_id and store.meta(body.source_batch_id).get("credential_saved") else "")
    if not cfg.mock and (not cfg.api_key or not cfg.model):
        raise HTTPException(400, "真实模式试跑需要模型 ID 和 API Key")
    _, draft = read_draft(body.draft_id)
    documents = draft.get("documents", [])
    if not documents and body.source_batch_id:
        documents = store.meta(body.source_batch_id).get("references", [])
    references = ReferenceIndex(documents)
    options = {"retrieval_columns": body.retrieval_columns, "top_k": body.top_k,
               "reference_chars": body.reference_chars}
    client = Client(cfg)
    rows = []
    for index, row in enumerate(dataset.rows[:body.count]):
        try:
            payload = run_one(row, plan, references, client, options)
        except Exception as error:
            raise HTTPException(400, str(error) if isinstance(error, ValueError) else "小规模试跑失败")
        rows.append({"row": index, "flat": payload["flat"]})
    return {"count": len(rows), "review": sum(bool(x["flat"].get("judge_needs_review")) for x in rows),
            "failed": sum(x["flat"].get("judge_overall_pass") is False for x in rows), "rows": rows}


@app.post("/api/batches")
def create_batch(body: BatchRequest):
    path, draft = read_draft(body.draft_id)
    dataset = load_job_dataset((path / "source.bin").read_bytes(), draft)
    try:
        plan = Plan.model_validate(body.plan)
        warnings = validate_mapping(plan, dataset.columns)
    except ValueError as error:
        raise HTTPException(400, str(error))
    cfg = resolve_api_config(body.api, body.api_key, body.api_config_id)
    template_meta = None
    if body.source_batch_id:
        safe_job(body.source_batch_id)
        template_meta = store.meta(body.source_batch_id)
    if not cfg.api_key:
        cfg.api_key = (store.load_api_key(body.source_batch_id)
                       if template_meta and template_meta.get("credential_saved") else "")
    if not cfg.mock and (not cfg.api_key or not cfg.model):
        raise HTTPException(400, "真实模式需要模型 ID 和 API Key")
    if body.suffix and not re.fullmatch(r"[\w.-]{1,40}", body.suffix):
        raise HTTPException(400, "结果列后缀格式不正确")
    if cfg.api_key and cfg.api_key in json.dumps(dataset.rows, ensure_ascii=False, default=str):
        raise HTTPException(400, "上传的数据中包含当前 API Key，请移除后再运行")
    if body.collision == "new" and any(name + body.suffix in dataset.labels for name in output_columns(plan)):
        raise HTTPException(400, "本版本结果列已存在，请使用新的后缀，或选择跳过/覆盖已有评测列")
    if body.selection.strip():
        try:
            selected = sorted(set(int(value.strip()) - 1 for value in body.selection.split(",") if value.strip()))
        except ValueError:
            raise HTTPException(400, "指定数据行只能填写逗号分隔的数字")
    else:
        end = body.end or len(dataset.rows)
        selected = list(range(body.begin - 1, end))
    if not selected or any(index < 0 or index >= len(dataset.rows) for index in selected):
        raise HTTPException(400, "选择的数据行超出范围")
    anchor = body.anchor if body.anchor in dataset.columns else list(dataset.columns)[-1]
    settings = {"api": cfg.model_dump(), "top_k": body.top_k,
                "reference_chars": body.reference_chars,
                "retrieval_columns": body.retrieval_columns,
                "suffix": body.suffix,
                "collision": "overwrite" if body.collision in {"overwrite", "skip"} else "new"}
    safe_plan = Plan.model_validate(redact(plan.model_dump(), cfg.api_key))
    documents = deepcopy(draft.get("documents", []) or
                         (template_meta.get("references", []) if template_meta else []))
    for index, values in enumerate(body.reference_settings):
        if index >= len(documents):
            break
        mode = values.get("mode", "auto")
        if mode not in {"auto", "global", "match"}:
            raise HTTPException(400, "参考资料使用方式无效")
        documents[index]["mode"] = mode
        documents[index]["required"] = bool(values.get("required"))
        if mode == "match":
            column_id = values.get("column_id", "")
            reference_field = values.get("reference_field", "")
            if column_id not in dataset.columns or not reference_field:
                raise HTTPException(400, f"参考资料 {documents[index]['name']} 缺少匹配字段")
            documents[index]["column_id"] = column_id
            documents[index]["reference_field"] = reference_field
    if any(item.get("mode") == "auto" for item in documents) and not body.retrieval_columns:
        raise HTTPException(400, "自动检索需要指定至少一个检索输入列")
    if body.collision == "skip":
        status_id = next((key for key, label in dataset.columns.items()
                          if label == "judge_status" + body.suffix), None)
        if status_id:
            selected = [index for index in selected if not dataset.rows[index].get(status_id)]
    if not selected:
        raise HTTPException(400, "没有剩余的待评数据")
    safe_documents = redact(documents, cfg.api_key)
    job_id = store.create(dataset, safe_plan, safe_documents, redact(settings, cfg.api_key),
                          selected, anchor, batch_name=body.name,
                          description=body.description, tags=body.tags,
                          qc_required=body.qc_required, source_batch_id=body.source_batch_id,
                          test_case_set_id=body.test_case_set_id or draft.get("test_case_set_id", ""))
    if body.save_credential and cfg.api_key:
        store.save_api_key(job_id, cfg.api_key)
    registry.launch(store, job_id, cfg)
    return {"id": job_id, "warnings": warnings}


DIST = ROOT / "web" / "dist"
if DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        target = DIST / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(DIST / "index.html")
else:
    @app.get("/")
    def missing_frontend():
        return {"error": "前端尚未构建，请在 web 目录运行 npm install && npm run build"}
