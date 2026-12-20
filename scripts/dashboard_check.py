from pathlib import Path

from streamlit.testing.v1 import AppTest

app = AppTest.from_file(
    str(Path(__file__).resolve().parents[1] / "gmml/dashboard.py")
).run(timeout=90)
assert not app.exception, app.exception
print(len(app.dataframe[0].value), "records loaded")
