# TON IoT Explainable IDS

## Explainable Intrusion Detection for IoT and IIoT Network Traffic

This project was developed by **Vidhi Hemal Doshi** and **Rishikesh Pechetti** for the IS 665 Cybersecurity Analytics class.

Our project focuses on building an explainable Intrusion Detection System (IDS) for Internet of Things (IoT) and Industrial Internet of Things (IIoT) network traffic. The system identifies whether a network flow is normal or malicious, classify the type of attack, and explain which network features influenced the prediction.

**Final report deliverables:** model card in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), monitoring and response workflow in [`docs/figures/workflow_diagram.png`](docs/figures/workflow_diagram.png).

## Project Goals

- Detect normal and malicious network traffic.
- Classify malicious traffic into attack categories.
- Compare baseline, supervised, and anomaly-detection models.
- Address class imbalance, especially for the smaller MITM category.
- Analyze possible data leakage from IP addresses and other identifiers.
- Provide understandable feature-importance explanations for model predictions.

## Dataset

We are using the **TON_IoT Network Dataset**, developed by UNSW Canberra. TON_IoT was collected in a cyber-range environment designed to represent IoT, IIoT, cloud, edge, and fog systems. The complete TON_IoT collection includes network traffic, IoT/IIoT telemetry, Windows activity, and Linux activity.

For this project, we are focusing on the processed network-flow dataset. Each record represents one labeled network flow or connection.

The downloaded network file contains:

- Approximately **211,043 records**
- **44 columns/features**
- **50,000 normal records**
- **161,043 attack records**
- Normal traffic and nine attack categories: backdoor, DDoS, DoS, injection, password, scanning, ransomware, XSS, and MITM

The dataset includes connection, protocol, packet, byte, DNS, HTTP, TLS, and connection-state information. The `label` column represents the binary target, where `0` means normal and `1` means attack. The `type` column identifies the specific traffic or attack category.

### Dataset access

The official dataset can be downloaded from the UNSW TON_IoT page:

<https://research.unsw.edu.au/projects/toniot-datasets>

The dataset is provided for academic research with proper citation. The CSV data is kept locally and is not uploaded to this repository. The repository contains documentation and code for obtaining and analyzing the dataset.

## Final Results (test machines never seen in training)

| System (host-grouped 5-fold, pooled) | Attacks caught | False alarms | Macro-F1 | MITM F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.0% | 0.0% | 0.06 | — |
| Random Forest, default threshold | 99.9% | 15.2% | 0.64 | 0.53 |
| Spoofing rules only | 3.2% | 1.7% | 0.07 | 0.28 |
| **Final: Random Forest + spoofing detectors, calibrated threshold** | **96.2%** | **1.4%** | **0.65** | **0.59** |
| Two-stage detector (tested, not adopted) | 93.8% | 1.6% | 0.59 | 0.49 |
| Final without privacy-sensitive fields | 90.8% | 1.4% | 0.65 | 0.56 |

* **Leakage:** random splits overstate performance (macro-F1 0.95 vs 0.70 on unseen machines); IP addresses look perfect on random splits (0.99) and collapse on unseen machines (0.17), so the final model uses no IPs or ports.
* **Generalization:** on UNSW-NB15 the model is no better than chance without retraining (ROC-AUC 0.47) and recovers to 0.97 with 5% labelled local data.
* **Adaptive evasion:** an attacker mimicking normal traffic evades 71.6% of caught attacks; adversarial training cuts this to 6.1% (false alarms 1.4% → 1.6%).
* **Fairness across traffic types:** normal web (HTTP) traffic gets 57% false alarms vs 0.1% for DNS — the main bias found.
* **Errors:** backdoor and DoS are alerted on but mostly labelled *scanning*; XSS is often labelled *ransomware*; 29% of MITM flows are missed. Details in the model card.

## Repository Structure

```text
ton-iot-explainable-ids/
├── README.md
├── requirements.txt              # Python packages
├── configs/status_report_config.json   # seed, paths, hyperparameters
├── data/README.md                # how to download the datasets (data files are NOT committed)
├── docs/
│   ├── MODEL_CARD.md             # intended / inappropriate uses, results, limitations, privacy, AI-use disclosure
│   ├── figures/workflow_diagram.png    # monitoring, feedback and response workflow
│   └── dataset_reference/        # TON_IoT feature descriptions and record statistics
├── notebooks/
│   ├── 01_data_audit_eda.ipynb             # data quality, leakage checks, EDA
│   ├── 02_preprocessing.ipynb              # stratified split + preprocessing pipeline
│   ├── 03_preliminary_baseline_models.ipynb # Logistic Regression and Random Forest baselines
│   ├── 04_supplementary_checks.ipynb       # duplicates, de-duplicated retraining, port ablation
│   ├── 05_status_report_experiments.ipynb  # host-grouped CV, model comparison, tuning, fingerprint ablation,
│   │                                        # error analysis, SHAP, evasion, UNSW-NB15 transfer, drift (PSI)
│   ├── 06_spoofing_and_calibration.ipynb   # MITM spoofing detectors, rules vs ML vs hybrid, threshold calibration
│   ├── 07_final_system_and_robustness.ipynb # two-stage test, per-class results, privacy test, mimicry evasion,
│   │                                        # adversarial training, SHAP, master table, subgroup test, 80/20 split
│   └── 08_live_demo.ipynb                  # live demo: new traffic → detection → alert queue → explanation →
│                                            # analyst feedback → monitoring (runs in under a minute)
├── src/                          # same code as notebooks 05–07 as plain scripts, plus shared helpers
│   ├── ids_common.py             # de-duplication, spoofing detectors, model, decide(), PSI
│   ├── status_report_experiments.py / spoofing_and_calibration.py / final_model_experiments.py / live_demo.py
│   └── make_workflow_diagram.py  # redraws docs/figures/workflow_diagram.png (needs Graphviz)
├── tests/                        # pytest checks (see "Validation checks")
├── results/
│   ├── metrics/, figures/        # notebooks 01–04
│   ├── status_report/            # notebook 05
│   ├── spoofing/                 # notebook 06
│   └── final/                    # notebook 07: metrics/ (incl. master_table_*.csv) and figures/
└── app/                          # optional Streamlit demo (not required for the analysis)
```

Not committed: dataset files, trained models (`models/`) and experiment caches. All are recreated by running the notebooks.

## How to Run

1. Install Python 3.11+ and the packages: `python -m pip install -r requirements.txt` (on Windows: `py -m pip install -r requirements.txt`).
2. Download `train_test_network.csv` into `data/` and UNSW-NB15 into `data/external/unsw_nb15/` (see [`data/README.md`](data/README.md)).
3. Run the notebooks in order from `notebooks/`: 01 → 08. Runtimes on a laptop: 05 about 50 min, 06 about 4 min, 07 about 30 min. Finished steps are cached, so re-runs are fast.
4. Run the validation checks: `python -m pytest -q`

The scripts in `src/` are the same code as notebooks 05–07 and can be run directly (e.g. `python src/final_model_experiments.py`). Set `SMOKE=1` for a quick run on a small sample.

## Live Demo

Open `notebooks/08_live_demo.ipynb` and choose **Kernel → Restart & Run All**. It takes one batch of 760 flows from
11 machines the model never trained on and walks through detection, the alert queue with recommended actions, a SHAP
explanation of one MITM alert, analyst feedback (saved to `results/demo/feedback_log.csv`) and monitoring checks
(drift, false-alarm rate, latency). Run it once before presenting: the first run trains and saves the demo model.

## Validation Checks

`python -m pytest -q` runs 17 checks:

* **Spoofing detectors and helpers** — each rule fires on the right flows and not on look-alikes; PSI and the padding attack behave as expected.
* **Data and splits** (skipped if the dataset is missing) — dataset checksum, de-duplication to 183,570 flows with no conflicting labels, no IPs or ports in the model inputs, host folds share no machines and cover every machine.
* **Saved results** — the numbers in the report match the saved CSVs (host-grouped scores lower than random, calibrated system under 2% false alarms with over 95% recall, two-stage rejected for a reason, adversarial training at least halves mimicry evasion).

## Responsible Use

The model is a decision-support tool for analysts and must not block traffic automatically, be used on another network without re-training, or be used to monitor individuals. See the [model card](docs/MODEL_CARD.md) for intended and inappropriate uses, limitations, privacy and governance. No restricted, private or sensitive data is stored in this repository.

## Team Contributions

| Member | Contributions |
|---|---|
| Vidhi Hemal Doshi | |
| Rishikesh Pechetti | |

## AI-Use Disclosure

We used Claude (Anthropic), an AI assistant, to help understand concepts, write and debug code, and edit report text. We ran every experiment, checked the results and are responsible for all code, numbers and conclusions.

## Citation

UNSW Canberra. *The TON_IoT Datasets*. Available at: <https://research.unsw.edu.au/projects/toniot-datasets>.

Alsaedi, A., Moustafa, N., Tari, Z., Mahmood, A., and Anwar, A. “TON_IoT telemetry dataset: a new generation dataset of IoT and IIoT for data-driven Intrusion Detection Systems.” *IEEE Access*, 2020.

Moustafa, N. “A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets.” *Sustainable Cities and Society*, 2021.

Moustafa, N., and Slay, J. “UNSW-NB15: A comprehensive data set for network intrusion detection systems.” *MilCIS*, 2015.
