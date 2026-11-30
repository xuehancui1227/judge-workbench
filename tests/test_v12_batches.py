import io

from openpyxl import Workbook, load_workbook

from judgekit.files import export_dataset, load_multi_sheet_dataset
from server import status_for


def workbook_bytes(headers=("问题", "回答")):
    wb = Workbook()
    first = wb.active
    first.title = "一月"
    first.append(headers)
    first.append(["1+1", "2"])
    second = wb.create_sheet("二月")
    second.append(headers)
    second.append(["2+2", "4"])
    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def test_multi_sheet_load_and_export_returns_results_to_each_sheet():
    data = workbook_bytes()
    dataset = load_multi_sheet_dataset(data, "cases.xlsx", ["一月", "二月"], 1)
    assert len(dataset.rows) == 2
    assert dataset.row_sheets == ["一月", "二月"]

    exported, _ = export_dataset(
        dataset,
        {0: {"judge_status": "completed"}, 1: {"judge_status": "completed"}},
        "c2",
    )
    wb = load_workbook(io.BytesIO(exported), data_only=False)
    for sheet in ("一月", "二月"):
        assert wb[sheet].cell(1, 3).value == "judge_status"
        assert wb[sheet].cell(2, 3).value == "completed"


def test_multi_sheet_requires_identical_headers():
    data = workbook_bytes()
    wb = load_workbook(io.BytesIO(data))
    wb["二月"].cell(1, 2).value = "不同回答列"
    output = io.BytesIO()
    wb.save(output)
    try:
        load_multi_sheet_dataset(output.getvalue(), "cases.xlsx", ["一月", "二月"], 1)
    except ValueError as error:
        assert "表头一致" in str(error)
    else:
        raise AssertionError("mismatched sheet headers must be rejected")


def test_qc_switch_controls_post_llm_status():
    results = {0: {"flat": {"judge_status": "completed", "judge_needs_review": True,
                             "judge_overall_pass": None}}}
    assert status_for("not-a-worker", {"selected": [0], "qc_required": False}, results, {}) == "llm_done"
    assert status_for("not-a-worker", {"selected": [0], "qc_required": True}, results, {}) == "qc"
    assert status_for("not-a-worker", {"selected": [0], "qc_required": True,
                                        "manual_status": "done"}, results, {}) == "done"
