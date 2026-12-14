# 🛡️ ChemGuard — Chemical Regulation Lifecycle & BOM Risk Prototype

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)

> **Status: prototype in development.** This is a coursework project, not a
> finished product. The dataset is small seed data assembled by hand, the
> models are not independently validated, and there is no live regulatory
> data feed. Outputs are exploratory estimates, not compliance advice.

**Live demo:** https://chemgu-qfdnax9p34kvjcjjvecpui.streamlit.app/

## Overview

Chemical compliance in electronics is usually reactive: a substance is
used in a product for years, then a regulation such as EU RoHS, REACH SVHC,
or a PFAS restriction is announced, and every affected part has to be
re-qualified under time pressure.

ChemGuard explores the earlier signals. Restrictions rarely appear
overnight — they move through public consultations, committee review, and
transition periods, while substitutes mature and voluntary standards such
as EPEAT start phasing substances out ahead of mandatory rules. This
prototype models that lifecycle and asks a practical question:

*For a laptop bill of materials (BOM) that is compliant today, which
substances may become a risk over the next few years, and roughly when?*

Every substance in the dataset is keyed to its **CAS number**, so similar
substances are not confused with each other.

## What the dashboard does

The Streamlit app has seven modules:

| Module | What it shows |
| --- | --- |
| 🌐 Regulatory Intelligence Radar | Ongoing consultations and the average regulatory lifecycle, from first proposal to restriction |
| ⏳ Time-to-Restriction Estimate | Pick a substance by CAS number and explore an estimated restriction horizon from molecular and lifecycle features |
| 🔥 PFAS Regulatory Universe | PFAS entries from short-chain to long-chain compounds and their transition periods |
| 🏆 EPEAT Standards & Impact | How a sample BOM scores against EPEAT criteria, and which substances block a higher tier |
| 📋 BOM Audit & 5-Year Simulation | Audit a sample BOM against substance thresholds, then simulate compliance status year by year, 2026–2030 |
| 🌱 Green Alternatives | Substitute options grouped by substance category |
| 📊 Model Features & Architecture | The features and structure behind the estimates |

## Data included

The seed dataset lives in `chem_guard/data_manager.py`:

- **65 substances** with CAS numbers and SMILES structures
- **33 regulation lifecycle records** (consultation stage, timeline, notes)
- **18 PFAS entries**, from C3 to C14 compounds
- **EPEAT criteria** across 6 categories
- **13 sample BOM items** for a laptop (connectors, motherboard, fan,
  battery, thermal paste, keyboard membrane, coatings, and more)

This is hand-assembled seed data for exploration. It is not a complete or
authoritative regulatory database.

## How it works

```mermaid
flowchart TD
    Data["Seed data (data_manager.py)<br/>substances · lifecycles · PFAS · EPEAT · sample BOM"]
    Engine["Models (ml_engine.py)<br/>RDKit descriptors · random forest · gradient boosting"]
    Service["BOM logic (bom_scanner.py)<br/>threshold audit · 2026–2030 simulation · annual matrix"]
    UI["Dashboard (app.py)<br/>Streamlit modules"]

    Data --> Engine --> Service --> UI
```

- `chem_guard/data_manager.py` — the seed dataset and lookup helpers,
  searchable by CAS number.
- `chem_guard/ml_engine.py` — RDKit molecular descriptors (such as
  molecular weight, LogP, and fluorine count) combined with
  regulation-lifecycle features. A random forest classifier estimates
  regulatory risk, a gradient boosting classifier plus random forest
  regressor estimate a time-to-restriction horizon, and an EPEAT scorer
  flags substances that block a higher tier.
- `chem_guard/bom_scanner.py` — audits a BOM against substance
  thresholds, simulates how each item's status may change from 2026 to
  2030, and builds an annual action matrix that can be exported as CSV.
- `chem_guard/app.py` — the Streamlit dashboard tying the modules
  together.
- `chem_guard/test_chem.py` — 9 unit tests covering feature extraction,
  the classifier, the horizon estimate, EPEAT scoring, and BOM simulation.

## Quick start

Run these commands from the repository root (the folder containing
`requirements.txt`). Python 3.11 or 3.12 is recommended, since RDKit
wheels are not available for every Python version.

```bash
pip install -r requirements.txt
streamlit run chem_guard/app.py
```

Then open the local address Streamlit prints (usually
`http://localhost:8501`).

Run the tests with:

```bash
python -m unittest chem_guard.test_chem
```

## Project structure

```text
ChemGuard/
├── README.md
├── requirements.txt
└── chem_guard/
    ├── app.py            # Streamlit dashboard (7 modules)
    ├── data_manager.py   # Seed dataset and CAS lookups
    ├── ml_engine.py      # RDKit features and scikit-learn models
    ├── bom_scanner.py    # BOM audit and 2026–2030 simulation
    └── test_chem.py      # Unit tests
```

## Limitations and next steps

Known limitations of the current prototype:

- The models are trained on the same small seed dataset they are
  demonstrated on, so their outputs are **not independently validated**
  and should not be read as predictions.
- There is no live feed from ECHA, EPA, or other regulators; lifecycle
  records are a static snapshot.
- EPEAT scoring thresholds are simplified and not yet modelled in full.
- The sample BOM is illustrative, not a real product BOM.

Planned directions include a larger, sourced substance dataset, validation
against held-out historical restrictions, and keeping the regulatory
records up to date.
