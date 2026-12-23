"""Local Evidently reports. Only aggregated reports are retained."""
import json
import os
from pathlib import Path
import sys

os.environ["DO_NOT_TRACK"] = "1"
os.environ["EVIDENTLY_DO_NOT_TRACK"] = "1"

import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.metrics import ValueDrift

NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges", "churn_score"]
LIMIT = 0.10
SHARE = 0.20


def main(folder, names):
    summary = json.loads((folder / "stats.json").read_text())
    reference = pd.read_csv(folder / "reference.csv")
    columns = list(reference.columns)
    definition = DataDefinition(numerical_columns=NUMBERS,
                                categorical_columns=[c for c in columns if c not in NUMBERS])
    ref = Dataset.from_pandas(reference, data_definition=definition)
    metrics = [ValueDrift(column=c, method="jensenshannon", threshold=LIMIT) for c in columns]
    for name in names:
        current = pd.read_csv(folder / f"{name}.csv")
        batch = Dataset.from_pandas(current, data_definition=definition)
        report = Report(metrics).run(reference_data=ref, current_data=batch)
        report.save_html(str(folder.parent / f"{name}.html"))
        values = report.dict()["metrics"]
        distances = {item["config"]["column"]: float(item["value"]) for item in values}
        features = [c for c in columns if c != "churn_score"]
        changed = [c for c in features if distances[c] >= LIMIT]
        summary[name].update(drifted_features=changed, data_drift=len(changed)/len(features) >= SHARE,
                             score_drift=distances["churn_score"] >= LIMIT, distances=distances)
        print(name, {k:v for k,v in summary[name].items() if k != "distances"})
    target = "current" if "current" in names else "demo"
    (folder.parent / f"{target}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
