# run_viz

Interactive HTML report for a running FIT file (built for COROS PACE 4 exports, works with any FIT run).

```bash
pip install -r requirements.txt
python make_report.py path/to/Lunch_Run.fit --name "Lunch Run" -o out/lunch_run.html   # miles/feet; add --units metric for km/m
```

Open the HTML in a browser (needs internet for the Plotly script).

- `fitrun.py` – parses the FIT file, smooths altitude, computes grade, Minetti GAP, lap stats (60 s HR-lag trim after lap start and after pauses), lap types.
- `make_report.py` – builds findings and injects the data into `template.html`.
- `template.html` – the page: stacked traces, route shape (metres from start, no coordinates), rep-by-rep chart, HR-vs-effort scatter, lap table.
