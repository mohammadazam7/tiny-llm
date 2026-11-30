import itertools
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tiny_llm.chart import HEIGHT, WIDTH, ChartError, Curve, loss_chart
from tiny_llm.cli import main

NS = "{http://www.w3.org/2000/svg}"
FALLING = Curve("falling", (100, 200, 300, 400), (4.0, 3.6, 3.4, 3.3))
TURNING = Curve("turning <b>", (100, 200, 300, 400), (3.9, 3.5, 3.7, 4.1))


def test_the_chart_is_well_formed_svg_with_one_line_and_one_label_per_run() -> None:
    root = ET.fromstring(loss_chart([FALLING, TURNING]))
    assert root.tag == f"{NS}svg" and root.get("viewBox") == f"0 0 {WIDTH} {HEIGHT}"
    lines = root.findall(f"{NS}polyline")
    assert len(lines) == 2 and lines[0].get("stroke") != lines[1].get("stroke")
    labels = [t.text for t in root.findall(f"{NS}text")]
    assert "falling (3.300)" in labels and "turning <b> (3.500)" in labels


def test_every_point_is_inside_the_drawing_and_lower_loss_is_drawn_lower() -> None:
    root = ET.fromstring(loss_chart([FALLING, TURNING]))
    falling = root.findall(f"{NS}polyline")[0].get("points", "")
    points = [tuple(map(float, pair.split(","))) for pair in falling.split()]
    assert len(points) == 4
    assert all(0 < px < WIDTH and 0 < py < HEIGHT for px, py in points)
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    assert xs == sorted(xs) and ys == sorted(ys)  # loss falls, so y (measured downward) grows


def test_the_dot_marks_the_best_evaluation_not_the_last() -> None:
    root = ET.fromstring(loss_chart([TURNING]))
    line = root.find(f"{NS}polyline")
    dot = root.find(f"{NS}circle")
    assert line is not None and dot is not None
    second = line.get("points", "").split()[1]
    assert f"{dot.get('cx')},{dot.get('cy')}" == second
    hint = dot.find(f"{NS}title")
    assert hint is not None and hint.text == "turning <b>: best 3.500 at step 200"


def test_labels_of_lines_that_end_together_do_not_overlap() -> None:
    close = [Curve(f"run{i}", (1, 2), (4.0, 3.5 + i * 0.001)) for i in range(4)]
    svg = loss_chart(close)
    ys = sorted(float(y) for y in re.findall(r'y="([\d.]+)" fill="#[0-9A-Fa-f]{6}">run\d', svg))
    assert len(ys) == 4 and all(b - a >= 14 for a, b in itertools.pairwise(ys))


def test_what_cannot_be_drawn_is_refused() -> None:
    with pytest.raises(ChartError, match="nothing to draw"):
        loss_chart([])
    with pytest.raises(ChartError, match="at least two evaluations"):
        loss_chart([Curve("one", (100,), (4.0,))])
    with pytest.raises(ChartError, match="at most 7 runs"):
        loss_chart([FALLING] * 8)


def test_compare_writes_the_chart(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from test_compare import write_run

    a = write_run(tmp_path, "a", [(4.0, 4.1), (3.0, 3.5)])
    b = write_run(tmp_path, "b", [(4.0, 4.0), (3.0, 3.4)], parameters=2000)
    out = tmp_path / "charts" / "loss.svg"
    assert main(["compare", str(b), str(a), "--chart", str(out)]) == 0
    assert f"chart written to {out}" in capsys.readouterr().out
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    labels = [t.text for t in root.findall(f"{NS}text")]
    assert labels.index("a (3.500)") < labels.index("b (3.400)")  # the table's order
    c = write_run(tmp_path, "c", [(4.0, 4.1)])
    assert main(["compare", str(c), "--chart", str(out)]) == 1
    assert "at least two evaluations" in capsys.readouterr().out
