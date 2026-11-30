import asyncio
import importlib
import io
import json
import time
import uuid

from starlette.datastructures import UploadFile

from judgekit.files import load_dataset
from judgekit.models import APIConfig, Plan


def test_react_api_batch_and_qc_services(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_DATA_DIR", str(tmp_path))
    import server
    server = importlib.reload(server)

    assert server.health() == {"status": "ok"}
    dataset = load_dataset("问题,回答\n你好,测试答案\n再见,另一个答案".encode("utf-8"), "cases.csv")
    plan = Plan(name="API 测试方案", evaluation_target="回答", original_rules="检查回答质量", concepts=[])
    cfg = APIConfig(mock=True)
    job_id = server.store.create(dataset, plan, [], {"api": cfg.model_dump()}, [0, 1], "c2",
                                 batch_name="API 测试批次", description="端到端测试", tags=["测试"])
    server.registry.launch(server.store, job_id, cfg)
    limit = time.monotonic() + 5
    while len(server.store.results(job_id)) < 2 and time.monotonic() < limit:
        time.sleep(0.02)

    batches = server.list_batches()["items"]
    assert batches[0]["name"] == "API 测试批次"
    assert batches[0]["completed"] == 2
    queue = server.qc_workspace()
    assert len(queue["pending"]) == 2
    response = server.submit_qc(job_id, 0, server.QCRequest(
        decision="通过", issue_type="Judge 误判", score=90,
        comment="人工确认通过", reviewer="tester",
    ))
    assert response == {"ok": True}
    detail = server.get_batch(job_id)
    assert detail["summary"]["qc_completed"] == 1
    assert next(row for row in detail["rows"] if row["row"] == 0)["qc"]["decision"] == "通过"

    server.patch_batch(job_id, server.BatchPatch(manual_status="llm_done"))
    assert server.list_batches()["items"][0]["status"] == "llm_done"
    server.patch_batch(job_id, server.BatchPatch(manual_status="qc"))
    assert server.list_batches()["items"][0]["status"] == "qc"
    server.patch_batch(job_id, server.BatchPatch(archived=True))
    assert server.list_batches()["items"] == []
    assert server.list_batches(include_archived=True)["items"][0]["archived"] is True

    assert server.test_connection(server.ConnectionRequest(api=APIConfig(mock=True)))["status"] == "mock"

    parsed = asyncio.run(server.parse_rule_file(UploadFile(
        filename="rules.md", file=io.BytesIO("检查事实准确性".encode("utf-8")))))
    assert parsed["text"] == "检查事实准确性"
    draft_id = uuid.uuid4().hex
    draft_path = server.DRAFT_ROOT / draft_id
    draft_path.mkdir()
    (draft_path / "source.bin").write_bytes(dataset.content)
    (draft_path / "draft.json").write_text(json.dumps({
        "id": draft_id, "filename": dataset.filename, "sheet": dataset.sheet,
        "header_row": dataset.header_row, "json_root": dataset.json_root,
        "documents": [], "created": time.time(),
    }), encoding="utf-8")
    validated = server.validate_plan(server.PlanOperationRequest(
        draft_id=draft_id, plan=plan.model_dump()))
    assert validated["plan"]["name"] == "API 测试方案"
    assert "judge_status" in validated["output_columns"]

    assert server.delete_batch(job_id) == {"ok": True}
    assert server.list_batches(include_archived=True)["items"] == []


def test_react_build_exists():
    import server
    index = server.ROOT / "web" / "dist" / "index.html"
    assert index.is_file()
    assert '<div id="root"></div>' in index.read_text(encoding="utf-8")
