"""Per-record metadata: subject, night, age, sex, and the temazepam/placebo condition for Sleep-EDFx telemetry.

    python metadata.py   # downloads SC-subjects.xls and ST-subjects.xls, writes subjects.csv
CAP records get their diagnosis group from the record name (n = no pathology, ins, narco, nfle, plm, rbd, sdb, brux).
"""
import csv
import os
import re
import subprocess

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0"


def main(tmp="/tmp/rd"):
    os.makedirs(tmp, exist_ok=True)
    for f in ("SC-subjects.xls", "ST-subjects.xls"):
        subprocess.run(["curl", "-sSL", "--retry", "5", "-o", f"{tmp}/{f}", f"{S3}/{f}"], check=True)
    rows = []
    sc = pd.read_excel(f"{tmp}/SC-subjects.xls")
    for _, r in sc.iterrows():
        rows.append({"record": f"SC4{int(r['subject']):02d}{int(r['night'])}", "dataset": "edfx_sc",
                     "subject": f"SC{int(r['subject']):02d}", "night": int(r["night"]), "age": int(r["age"]),
                     "sex": "F" if int(r["sex (F=1)"]) == 1 else "M", "condition": "home", "group": "healthy"})
    st = pd.read_excel(f"{tmp}/ST-subjects.xls", header=None).iloc[2:]
    for _, r in st.iterrows():
        s, age, sex, n_pl, n_tz = int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[5])
        for night, cond in ((n_pl, "placebo"), (n_tz, "temazepam")):
            rows.append({"record": f"ST7{s:02d}{night}", "dataset": "edfx_st", "subject": f"ST{s:02d}",
                         "night": night, "age": age, "sex": "M" if sex == 1 else "F", "condition": cond,
                         "group": "mild insomnia"})
    recs = list(csv.DictReader(open(os.path.join(HERE, "records.csv"))))
    for r in recs:
        if r["dataset"] == "cap":
            g = re.match(r"[a-z]+", r["record"]).group()
            rows.append({"record": r["record"], "dataset": "cap", "subject": r["record"], "night": 1, "age": "",
                         "sex": "", "condition": "lab", "group": {"n": "no pathology"}.get(g, g)})
    with open(os.path.join(HERE, "subjects.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
