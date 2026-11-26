"""回归测试：使用临时合成数据，不访问真实数据库或外部 API。"""

import numpy as np
import pandas as pd
import pytest

from magiclib.general import Function, Magic, Manager
from magiclib.learny import Preprocessor


def test_txt_default_roundtrip_and_append(tmp_path):
    data = pd.DataFrame([[1.25, 2.5, 3.75], [-4.5, 5.25, 6.5]])
    Manager().save_txt(data_dic={"样品.v2": data}, save_path=str(tmp_path), show_result=False)
    path = tmp_path / "样品.v2.txt"
    reader = Manager()
    result = reader.read_txt(path, columns_txt=[0, 1, 2], update_to=True)
    pd.testing.assert_frame_equal(result["样品.v2"], data)
    (tmp_path / "other.TXT").write_text("+.5\t1e2\n", encoding="utf-8")
    (tmp_path / "ignored.txt").mkdir()
    batch = reader.read_txt(tmp_path, file_pattern=r"other|ignored", update_to=True)
    assert batch["other"].iloc[0].tolist() == [0.5, 100.0]
    assert set(reader.data_dic) == {"样品.v2", "other"}


def test_txt_configured_columns_without_custom_delimiter(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("3 1 8 clay\n2 4 9 sand\n", encoding="utf-8")
    reader = Manager()
    reader.columns_txt = [2, 0, 3]
    result = reader.read_txt(str(path), x_label="X", y_label="Y", swap_column=True, increasing_order=0)
    expected = pd.DataFrame({"Y": [2.0, 3.0], "X": [9.0, 8.0], 3: ["sand", "clay"]})
    pd.testing.assert_frame_equal(result["sample"], expected)


def test_excel_file_and_directory_apply_same_options(tmp_path):
    path = tmp_path / "sample.v2.xlsx"
    pd.DataFrame({"B": [4, 2], "A": [20, 10]}).to_excel(path, sheet_name="data", index=False)
    (tmp_path / "ignored.xlsx").mkdir()
    reader = Manager()
    reader.sheet = "data"
    result = reader.read_excel(path, sheet=None, increasing_order=0, update_to=True)
    batch = reader.read_excel(tmp_path, sheet=None, increasing_order=0)
    expected = pd.DataFrame({"B": [2.0, 4.0], "A": [10.0, 20.0]})
    pd.testing.assert_frame_equal(result["sample.v2"], expected)
    pd.testing.assert_frame_equal(batch["sample.v2"], expected)


def test_copy_files_invalid_path_reports_value_error(tmp_path):
    with pytest.raises(ValueError):
        Function.copy_files(tmp_path / "missing", tmp_path)


def test_weighted_smoothing_checks_weights_by_sample_name():
    frame = pd.DataFrame({"X": [0.0, 1.0, 2.0, 3.0], "Y": [1.0, 3.0, 5.0, 7.0]})
    processor = Magic(data_dic={"curve": frame})
    with pytest.raises(ValueError, match=r"curve.*2.*4"):
        processor.smooth_curve(weight_dic={"curve": [1, 1]})
    fit = processor.smooth_curve(weight_dic={"curve": [1, 2, 2, 1]})["curve"]
    assert fit(1.5) == pytest.approx(4.0)


def test_spectral_preprocessing_preserves_labels_and_row_index(tmp_path):
    frame = pd.DataFrame({"样号": ["A", "B"], "p1": [1, 3], "p2": [3, 8], "p3": [5, 13]}, index=[5, 9])
    processor = Preprocessor(data_dic={"sample.v2": frame}, save_path=tmp_path)
    original = frame.copy()
    sg = processor.sg_smooth(window_length=3, polyorder=1)["sg_smooth"]
    snv = processor.snv()["snv"]
    msc = processor.msc()["msc"]
    for result in (sg, snv, msc):
        pd.testing.assert_series_equal(result["样号"], frame["样号"])
    np.testing.assert_allclose(sg.iloc[:, 1:], [[1, 3, 5], [3, 8, 13]])
    np.testing.assert_allclose(snv.iloc[:, 1:], [[-1, 0, 1], [-1, 0, 1]])
    np.testing.assert_allclose(msc.iloc[:, 1:], [[2, 5.5, 9], [2, 5.5, 9]])
    assert (tmp_path / "sample.v2_msc.xlsx").is_file()
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("method", ["snv", "msc"])
def test_degenerate_spectrum_does_not_silently_return_nan(method):
    processor = Preprocessor(data_dic={"constant": pd.DataFrame({"id": ["a"], "a": [1], "b": [1]})})
    with pytest.raises(ValueError, match="SNV|MSC"):
        getattr(processor, method)()
    assert set(processor.data_dic) == {"constant"}


def test_txt_explicit_delimiter_and_utf16_bom(tmp_path):
    path = tmp_path / "old.TxT"
    path.write_text("仪器导出\n+.5;2;1\n-1e-2;3;2\n", encoding="utf-16")
    result = Manager().read_txt(path, delimiter=";", columns_txt=[0, 2])
    np.testing.assert_allclose(result["old"], [[0.5, 1], [-0.01, 2]])


def test_failed_txt_batch_does_not_modify_existing_data(tmp_path):
    (tmp_path / "ok.txt").write_text("1 2\n", encoding="utf-8")
    (tmp_path / "broken.txt").write_text("这里只有标题\n", encoding="utf-8")
    reader = Manager(x_list=[1], y_list=[2], title="original")
    with pytest.raises(ValueError, match="broken.txt"):
        reader.read_txt(tmp_path, update_to=True)
    assert set(reader.data_dic) == {"original"}


def test_excel_preset_still_moves_column_name_and_values_together(tmp_path):
    path = tmp_path / "legacy.xlsx"
    pd.DataFrame({"force": [10, 20], "extension": [2, 1]}).to_excel(path, index=False)
    result = Manager().read_excel(path, x_label="X", y_label="Y", swap_column=True, increasing_order=0)
    pd.testing.assert_frame_equal(result["legacy"], pd.DataFrame({"Y": [1.0, 2.0], "X": [20.0, 10.0]}))


def test_json_can_append_on_first_read(tmp_path):
    import json

    reader = Manager()
    expected = pd.DataFrame({"X": [1.25], "Y": [2.5]})
    for step, title in enumerate(("first", "second"), start=1):
        source = tmp_path / f"{title}.json"
        source.write_text(json.dumps({"title": title, "data_df": expected.to_json(),
                                      "key_dic": {"max": expected.to_json()},
                                      "rule_dic": {"scale": 1.5}, "interval": 0.1}), encoding="utf-8")
        data, points, records = reader.read_json(json_path=source, update_to=True)
        pd.testing.assert_frame_equal(data[title], expected)
        pd.testing.assert_frame_equal(points[title]["max"], expected)
        assert records[title]["interval"] == 0.1
        assert len(reader.data_dic) == len(reader.key_point_dic) == len(reader.sampled_dic) == step


def test_normal_distribution_plot_branches(monkeypatch):
    from matplotlib import pyplot as plt
    from magiclib import general

    pauses = []
    monkeypatch.setattr(general, "interval_time", 0)
    monkeypatch.setattr(plt, "show", lambda: pauses.append(True))
    try:
        assert len(Function.get_point_normal(0, 1, 20, show=True)) == 20
        std = Function.calculate_std((-1, 1), 0.8, show=True)
        assert Function.calculate_probability(0, (-1, 1), std, show=True) == pytest.approx(0.8)
        assert len(pauses) == 3
    finally:
        plt.close("all")


def test_function_plot_saves_png_without_overwriting(tmp_path, monkeypatch):
    from PIL import Image
    from matplotlib import pyplot as plt
    from magiclib.grapher import Plotter

    class Square:
        def __call__(self, x):
            return x**2

    plotter = Plotter(english_font="DejaVu Serif")
    monkeypatch.setattr(plotter, "interval_time", 0)
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        for _ in range(2):
            plotter.plot_function(Square(), (-1, 1), save_path=tmp_path, dpi=40)
        for name in ("plot_function.png", "plot_function_1.png"):
            with Image.open(tmp_path / name) as output:
                assert output.format == "PNG"
                assert output.width > 100
    finally:
        plt.close("all")


def test_optional_features_do_not_block_core_imports_or_change_warning_filters():
    import subprocess
    import sys

    # 子进程隔离导入缓存，模拟没有地图、翻译、播放依赖的 Python 环境。
    script = """
import sys
import warnings

for name in ("geopandas", "rasterio", "argostranslate", "simpleaudio", "pydub", "pytesseract", "tabulate"):
    sys.modules[name] = None

before = warnings.filters.copy()
import magiclib
assert warnings.filters == before
from magiclib import general, author, grapher, generator, inspector, learny, potter, projector

assert general.Magic(english_font="DejaVu Serif").english_font == "DejaVu Serif"
assert potter.Pottery and projector.Raman and inspector.Observer
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_revise_manuscript_http_failure_has_status_instead_of_name_error(monkeypatch):
    from magiclib import generator
    from requests import Response
    from requests.exceptions import HTTPError

    response = Response()
    response.status_code = 429
    monkeypatch.setattr(generator.requests, "post", lambda **kwargs: response)
    assistant = generator.Assist(api_key="test", base_url="https://example.invalid", tool_methods={})
    with pytest.raises(HTTPError, match="429") as exc:
        assistant.revise_manuscript(manuscript="Draft.", to_chat=False)
    assert exc.value.response is response
    assert not any(msg["role"] == "assistant" for msg in assistant.messages)


def test_speech_save_without_decoder(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from magiclib import generator

    fake_mp3 = b"mock audio bytes"
    response = SimpleNamespace(status_code=200, content=fake_mp3, headers={})
    monkeypatch.setitem(sys.modules, "pydub", None)
    monkeypatch.setattr(generator.requests, "post", lambda **kwargs: response)
    tool = generator.Tools(api_key="test", base_url="https://example.invalid")
    status = tool.text_to_speech("test", save_path=tmp_path)
    assert "saved" in status and "played" not in status
    assert (tmp_path / "Generate_voice.mp3").read_bytes() == fake_mp3


def test_preprocessor_accepts_path_and_validates_csv_features(tmp_path):
    source = tmp_path / "sample.v2.csv"
    source.write_text("标签,p1,p2\nA,1,2\n", encoding="utf-8")
    processor = Preprocessor(csv_path=source)
    assert processor.title == "sample.v2"
    assert processor.labels.tolist() == ["A"]
    source.write_text("标签,p1,p2\nA,坏数据,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="光谱列必须是数值"):
        Preprocessor(csv_path=source)


def test_preprocessor_target_uses_that_frames_labels(tmp_path):
    source = {"default": pd.DataFrame({"class": ["A"], "p1": [0], "p2": [2]}),
              "other": pd.DataFrame({"样号": ["B"], "p1": [2], "p2": [4]}, index=[7])}
    processor = Preprocessor(data_dic=source, save_path=tmp_path)
    result = processor.snv(target_key="other", save_key="custom")["custom"]
    pd.testing.assert_series_equal(result["样号"], source["other"]["样号"])
    assert set(source) == {"default", "other"}
