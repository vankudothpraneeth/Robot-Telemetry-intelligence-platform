# Contributing

Thanks for your interest. This is a portfolio project, but issues and pull
requests are welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
streamlit run app.py
```

## Ground rules

- **Detection changes must report measured metrics.** Run
  `python scripts/run_pipeline.py` before/after and paste precision /
  recall / F1 in the PR. A detector change without numbers will be asked
  for numbers.
- **Keep the core light.** No GPU/heavy dependencies in
  `requirements.txt`; optional integrations (like the ROS 2 adapter) must
  import lazily and fail with a clear message when unavailable.
- **Never claim untested paths work.** If you could not run something
  (ROS 2, Docker, hardware), say so in the PR and in the README limits.
- Sample data is generated, never hand-edited:
  `python scripts/generate_sample_data.py` (seeded, deterministic).
