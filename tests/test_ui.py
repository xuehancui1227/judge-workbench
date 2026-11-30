from pathlib import Path
import time
import json

from streamlit.testing.v1 import AppTest

from judgekit.files import load_dataset
from judgekit.models import APIConfig, Plan
from judgekit.storage import Store


def test_ui_demo(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_DATA_DIR", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    next(c for c in app.checkbox if c.label == "加载内置演示数据").check().run()
    assert not app.exception
    next(b for b in app.button if b.label == "理解规则并推荐字段").click().run()
    assert not app.exception
    assert any(b.label == "确认此方案" for b in app.button)
    next(b for b in app.button if b.label == "确认此方案").click().run()
    assert not app.exception
    next(c for c in app.checkbox if c.label.startswith("确认：所选证据")).check().run()
    next(b for b in app.button if b.label == "创建并开始评测").click().run()
    assert not app.exception
    assert any("已启动" in x.value for x in app.success)
    from judgekit.storage import Store
    store = Store(tmp_path/"jobs")
    jobs = store.list()
    assert len(jobs) == 1
    limit = time.monotonic()+10
    while len(store.results(jobs[0]["id"])) < 3 and time.monotonic() < limit:
        time.sleep(0.05)
    assert len(store.results(jobs[0]["id"])) == 3
    app.run()
    next(b for b in app.button if b.label == "生成结果文件").click().run()
    assert not app.exception
    assert any(b.label == "下载完整结果文件" for b in app.get("download_button"))


def test_batch_center_and_qc_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("JUDGE_DATA_DIR", str(tmp_path))
    store = Store(tmp_path / "jobs")
    dataset = load_dataset("问题,回答\n你好,错误答案".encode(), "qc.csv")
    plan = Plan(name="QC测试方案", evaluation_target="回答", original_rules="答案需正确", concepts=[])
    job = store.create(dataset, plan, [], {"api": APIConfig(mock=True).model_dump()}, [0], "c2",
                       batch_name="QC测试批次")
    store.save_result(job, 0, {"flat": {"judge_status": "completed", "judge_overall_pass": False,
                                        "judge_needs_review": True, "judge_reason": "答案错误",
                                        "judge_error_type": ["wrong_answer"]}})
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert any(metric.label == "待人工 QC" and metric.value == "1" for metric in app.metric)
    next(radio for radio in app.radio if radio.label == "工作区").set_value("人工 QC").run()
    assert not app.exception
    assert any(metric.label == "我的待处理" and metric.value == "1" for metric in app.metric)
    next(button for button in app.button if button.label == "提交并进入下一条").click().run()
    assert not app.exception
    assert store.qc_results(job)[0]["decision"] == "通过"
