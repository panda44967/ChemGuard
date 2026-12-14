# ChemGuard

A prototype exploring how chemical-substance regulations (RoHS, REACH, PFAS)
evolve over time, and what that could mean for an electronics bill of
materials (BOM) a few years from now.

**Status: prototype in development.** This is a coursework project, not a
finished product. The dataset is small seed data assembled by hand, the
models are not independently validated, and there is no live regulatory
data feed. Treat the outputs as exploration, not compliance advice.

## What is here

- `chem_guard/data_manager.py` — seed dataset: 65 substances, 33 regulation
  lifecycle records, 18 PFAS entries, EPEAT criteria, and 13 sample BOMs,
  searchable by CAS number.
- `chem_guard/ml_engine.py` — scikit-learn models (random forest / gradient
  boosting) over molecular descriptors (RDKit) and regulation-lifecycle
  features, estimating how soon a substance may face restriction.
- `chem_guard/bom_scanner.py` — scans a sample BOM against the substance
  data and flags items that may become a compliance risk.
- `chem_guard/app.py` — Streamlit dashboard simulating how BOM compliance
  could change over 2026–2030.
- `chem_guard/test_chem.py` — unit tests.

## Run

```bash
pip install -r requirements.txt
streamlit run chem_guard/app.py
```

## Background

Built by Wan-Ting (Caroline) Chang, drawing on eight years of environmental
regulatory compliance work (RoHS/REACH) in the electronics industry, as a
coursework prototype at National Taipei University of Business.
