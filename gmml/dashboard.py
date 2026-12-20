from pathlib import Path

import pandas as pd
import streamlit as st

from gmml.analysis import analyze, records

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
