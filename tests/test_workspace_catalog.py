import io

from cryptography.fernet import Fernet
from openpyxl import load_workbook

from judgekit.models import APIConfig
from judgekit.workspace import WorkspaceStore, guess_field_map


def make_store(tmp_path):
    cipher = Fernet(Fernet.generate_key())
    return WorkspaceStore(tmp_path, lambda: cipher)


def test_case_set_lifecycle_and_exports(tmp_path):
    store = make_store(tmp_path)
    rows = [
        {"query": "问题一", "GT": "答案一", "目标": "事实性"},
        {"query": "问题二", "GT": "答案二", "目标": "安全性"},
    ]
    case_id = store.create_case_set("回归集", rows, status="ready")
    item = store.get_case_set(case_id)
    assert item["field_map"]["query"] == "query"
    assert item["field_map"]["expected_answer"] == "GT"

    rows[0]["GT"] = "修订答案"
    store.update_case_set(case_id, rows=rows, status="draft")
    updated = store.get_case_set(case_id)
    assert updated["rows"][0]["GT"] == "修订答案"
    assert updated["version"] == 2

    content, filename, media = store.export_case_set(case_id, "xlsx", [0])
    assert filename == "回归集.xlsx"
    assert "spreadsheetml" in media
    workbook = load_workbook(io.BytesIO(content), read_only=True)
    assert workbook.active.max_row == 2
    assert workbook.active["B2"].value == "修订答案"

    _, _, dataset = store.case_dataset(case_id)
    assert dataset.labels == ["query", "GT", "目标"]
    assert len(dataset.rows) == 2


def test_saved_api_config_is_reusable_but_secret_is_not_in_metadata(tmp_path):
    store = make_store(tmp_path)
    config = APIConfig(model="gpt-test", mock=False)
    config_id = store.create_api_config(
        "生成模型", "GPT Test", ["test_case_generation", "llm_judge"],
        config, "secret-value", ["test_case_generation"],
    )
    public = store.list_api_configs()[0]
    assert "secret-value" not in str(public)
    assert public["credential_saved"] is True
    meta, key = store.get_api_config(config_id, include_key=True)
    assert meta["config"]["model"] == "gpt-test"
    assert key == "secret-value"


def test_field_guessing_keeps_unknown_columns_available():
    mapping = guess_field_map(["input", "expected_answer", "policy", "difficulty", "extra"])
    assert mapping["query"] == "input"
    assert mapping["expected_answer"] == "expected_answer"
    assert mapping["difficulty"] == "difficulty"
