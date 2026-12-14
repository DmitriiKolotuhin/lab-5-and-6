import csv
import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

METRICS = ("rmse", "mae", "f1", "accuracy", "roc_auc")


def read(directory, name):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def table(directory, name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(directory):
    training = read(directory, "training")["detail"]
    quality = [
        {"stage": "normal", **read(directory, "normal-quality")},
        {"stage": "old-holdout", **training["active"]},
        {"stage": "new-holdout", **training["candidate"]},
        {"stage": "after-training", **read(directory, "quality-after-training")},
    ]
    observed = read(directory, "observed-concept-shift")
    if "rmse" in observed:
        quality.insert(1, {"stage": "concept-drift", **observed})
    table(directory, "quality", [
        {key: row.get(key) for key in ("stage", "size", *METRICS)} for row in quality
    ])
    load = [{"target_rate": rate, **read(directory, f"load-{rate}")} for rate in (20, 50, 100)]
    table(directory, "load", [
        {key: row[key] for key in ("target_rate", "requests", "success", "errors",
                                  "throughput_per_second", "mean_ms", "median_ms",
                                  "p95_ms", "p99_ms")}
        for row in load
    ])
    drift = [read(directory, name)["columns"] for name in ("normal-drift", "data-drift")]
    table(directory, "distributions", [
        {"feature": key, "normal_score": drift[0][key].get("score"),
         "shifted_score": drift[1][key].get("score"),
         "method": drift[1][key].get("method")}
        for key in drift[0]
    ])
    figure = make_subplots(rows=2, cols=2, subplot_titles=("RMSE", "F1", "Нагрузка", "Задержка"))
    for column, metric in enumerate(("rmse", "f1"), 1):
        figure.add_bar(
            x=[row["stage"] for row in quality], y=[row[metric] for row in quality],
            row=1, col=column, name=metric,
        )
    for metric, column in (("throughput_per_second", 1), ("p95_ms", 2), ("p99_ms", 2)):
        figure.add_scatter(
            x=[row["target_rate"] for row in load], y=[row[metric] for row in load],
            row=2, col=column, name=metric,
        )
    figure.write_html(str(directory / "summary.html"))
