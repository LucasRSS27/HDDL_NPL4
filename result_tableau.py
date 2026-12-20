import json
import pandas as pd

with open("baseline_results.json") as f:
    data = json.load(f)

rows = {}
for key, val in data.items():
    model, task = key.split("|")
    if isinstance(val, dict):
        rows.setdefault(model, {})[task] = f"{val['mean']:.4f} ± {val['std']:.4f}"
    else:
        rows.setdefault(model, {})[task] = f"{val:.2f}"

df = pd.DataFrame.from_dict(rows, orient="index").fillna("—")
df.to_latex("sans_perturb_tab.tex")  