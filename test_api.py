import json
from urllib.request import Request, urlopen
import pandas as pd

df = pd.read_csv("creditcard.csv")
for label in (0, 1):
    row = df[df["Class"] == label].iloc[0].drop("Class").to_dict()
    req = Request("http://127.0.0.1:8000/score", json.dumps(row).encode(),
                  {"Content-Type": "application/json"})
    print("Actual class:", label, "->", urlopen(req).read().decode())
