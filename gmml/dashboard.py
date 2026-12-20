import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from gmml.analysis import analyze, records
from gmml.evaluation import DB, ROOT
from gmml.research_db import database
from gmml.semantics import dot

st.title("GPU Memory Model Lab")
if any(Path("results").rglob("*.json")):
    data = pd.DataFrame([analyze(d) for d in records(Path("results"))])
    backend = st.multiselect(
        "Backend", data.backend.unique(), default=list(data.backend.unique())
    )
    df = data[data.backend.isin(backend)]
    st.scatter_chart(df, x="throughput", y="rate", color="backend")
    st.dataframe(
        df[
            [
                "name",
                "backend",
                "harness",
                "hits",
                "n",
                "rate",
                "classification",
                "trial_sd",
            ]
        ]
    )
else:
    st.info("Run gmml benchmark to collect results.")

if DB.exists():
    st.header("Semantic verification")
    with database(DB) as db:
        totals = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
        st.json(totals)
        if totals:
            kind = st.selectbox("Research dataset", sorted(totals))
            choices = [
                key
                for (key,) in db.execute(
                    "SELECT id FROM records WHERE kind=? ORDER BY id", (kind,)
                )
            ]
            choice = st.selectbox("Record", choices)
            record = json.loads(
                db.execute(
                    "SELECT data FROM records WHERE kind=? AND id=?", (kind, choice)
                ).fetchone()[0]
            )
            if kind == "coverage":
                st.line_chart(record["growth"])
            if kind == "campaign":
                st.json(record["summary"])
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                for k, v in row.items()
                            }
                            for row in record["rows"]
                        ]
                    )
                )
            if kind in ("verification", "compiler"):
                st.write(record["status"])
                if "source_code" in record:
                    st.code(record["source_code"], language="cpp")
                if "ptx" in record:
                    st.code(record["ptx"], language="text")
                identity = record.get("build", {}).get("key", "")
                if re.fullmatch("[0-9a-f]{64}", identity):
                    sass = Path("build/translation") / identity / "roles.sass"
                    if sass.exists():
                        st.code(sass.read_text(), language="text")
                if "target" in record:
                    graphs = record["target"]["states"]
                    state = st.selectbox("Modeled observation", sorted(graphs))
                    st.graphviz_chart(dot(graphs[state]))
            st.json(record, expanded=False)
    if (ROOT / "evaluation.json").exists():
        st.subheader("Evaluation including synthetic mutations")
        evaluation = json.loads((ROOT / "evaluation.json").read_text())
        if "mutations" in evaluation:
            st.dataframe(pd.DataFrame(evaluation["mutations"]["rows"]))
        st.json(evaluation, expanded=False)
