# Explainable Intrusion Detection for IoT Networks Using TON_IoT Network Flows

**IS 665 Cybersecurity Analytics · California State University, Long Beach · Fall 2026**
**Group 11:** Vidhi Hemal Doshi, Rishikesh Pechetti

An explainable intrusion detection system for IoT/IIoT network traffic. For each network flow it decides whether the
flow is an attack, names the attack type, flags man-in-the-middle (MITM) spoofing, and explains every alert, so a
security analyst can decide what to do. It is designed as **decision support for an analyst**, not an automatic
blocker.

**Key documents:** [Model card](docs/MODEL_CARD.md) (intended and inappropriate uses, limitations, privacy,
governance) · [Monitoring and response workflow](docs/figures/workflow_diagram.png) · [Data access](data/README.md)

## Final Results

All results are on **machines the model never saw in training** (host-grouped 5-fold cross-validation on the course
sample), unless stated otherwise.

| System | Attacks caught | False alarms | Macro-F1 | MITM F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.0% | 0.0% | 0.06 | — |
| Random Forest, default threshold | 99.9% | 15.2% | 0.64 | 0.53 |
| Spoofing rules only | 3.2% | 1.7% | 0.07 | 0.28 |
| **Final: Random Forest + spoofing detectors, calibrated threshold** | **96.2%** | **1.4%** | **0.65** | **0.59** |
| Two-stage detector (tested, not adopted) | 93.8% | 1.6% | 0.59 | 0.49 |
| Final without privacy-sensitive fields | 90.8% | 1.4% | 0.65 | 0.56 |

**What we learned**

* **Leakage control matters.** Random splits overstate performance (macro-F1 0.95 vs 0.70 on unseen machines). With IP addresses the model looks perfect on random splits (0.99) and collapses on unseen machines (0.17), so the final model uses no IPs or ports.
* **Calibration matters more than the algorithm.** Setting the alert threshold on held-out machines cut false alarms from 15.2% to 1.4% while still catching 96% of attacks.
* **Spoofing detectors help MITM.** Four protocol rules (ICMP redirect, TTL-exceeded, rogue DNS responder, TLS stripping) combined with the model raise MITM F1 from 0.53 to 0.59.
* **Errors.** Backdoor and DoS raise alerts but are mostly labelled *scanning*; XSS is often labelled *ransomware*; 29% of MITM flows are missed. Each of these families comes from only one or two attacker machines.
* **Bias across traffic types.** Normal web (HTTP) traffic gets 57% false alarms vs 0.1% for DNS.
* **Adversarial robustness.** An attacker who disguises traffic as normal evades 71.6% of caught attacks; adversarial training cuts this to 6.1% (false alarms 1.4% → 1.6%).

**Generalization**

| Test | Attacks caught | False alarms | Notes |
|---|---|---|---|
| Course sample, unseen machines (5-fold CV) | 96.2% | 1.4% | headline result |
| **Larger dataset:** full TON_IoT capture, 3.9M new flows (no retraining) | 93.6% | 37.5% | 0.2–2.9% in three time windows, 68% in the last one |
| **External dataset:** UNSW-NB15, no retraining | 38.6% | 50.2% | ROC-AUC 0.47 (chance) |
| UNSW-NB15 + 5% local labels | 75.7% | 1.2% | ROC-AUC 0.97 |

On the larger dataset attacks are still caught at scale, but false alarms explode in the last time window: single-packet, mid-stream TCP flows that look identical to ransomware in the flow statistics. Adding the destination port and a little local data lifts ROC-AUC to 0.99, but the threshold has to be re-checked over time. **The model needs local retraining and continuous threshold monitoring before deployment.**

## Repository Structure

```text
ton-iot-explainable-ids/
├── README.md
├── requirements.txt                 # Python packages
├── requirements-lock.txt            # exact package versions behind the saved results
├── configs/                         # random seed, data paths, hyperparameters; demo machines
├── data/README.md                   # how to download the three datasets (no data files are committed)
├── docs/
│   ├── MODEL_CARD.md                # uses, results, limitations, privacy, governance, AI-use disclosure
│   └── figures/workflow_diagram.png # monitoring, alert, response and feedback workflow (+ .dot source)
├── notebooks/
│   ├── 01_data_audit_eda.ipynb             # data quality, class balance, leakage checks, EDA
│   ├── 02_preprocessing.ipynb              # stratified split and preprocessing pipeline
│   ├── 03_preliminary_baseline_models.ipynb # Logistic Regression and Random Forest baselines
│   ├── 04_supplementary_checks.ipynb       # duplicates, de-duplicated retraining, port ablation
│   ├── 05_status_report_experiments.ipynb  # host-grouped CV, model comparison, tuning, IP/port ablation,
│   │                                        # error analysis, SHAP, evasion, UNSW-NB15 transfer, drift (PSI)
│   ├── 06_spoofing_and_calibration.ipynb   # MITM spoofing detectors, rules vs ML vs hybrid, threshold calibration
│   ├── 07_final_system_and_robustness.ipynb # two-stage test, per-class results, privacy test, mimicry evasion,
│   │                                        # adversarial training, SHAP, master tables, subgroup test, 80/20 split
│   ├── 08_live_demo.ipynb                  # live demo: new traffic → detection → alert queue → explanation →
│   │                                        # analyst feedback → monitoring (under a minute)
│   └── 09_larger_dataset_generalization.ipynb # course sample → 3.9M new flows of the full TON_IoT capture
├── src/
│   ├── ids_common.py                # shared code: de-duplication, spoofing detectors, model, decide(), PSI, evasion
│   ├── status_report_experiments.py # notebook 05 as a script   ┐
│   ├── spoofing_and_calibration.py  # notebook 06               │ same code as the notebooks
│   ├── final_model_experiments.py   # notebook 07               │ ("# %%" cells, run in VS Code
│   ├── live_demo.py                 # notebook 08               │  or with `python src/<file>.py`)
│   ├── larger_dataset_test.py       # notebook 09               ┘
│   └── make_workflow_diagram.py     # redraws the workflow diagram (needs Graphviz)
├── tests/                           # 18 pytest validation checks
└── results/                         # saved metrics (CSV) and figures from every notebook
    ├── metrics/, figures/           # notebooks 01–04
    ├── status_report/               # notebook 05
    ├── spoofing/                    # notebook 06
    ├── final/                       # notebook 07 (master_table_*.csv = all results in one place)
    └── larger_dataset/              # notebook 09
```

Not committed: dataset files, trained models (`models/`) and experiment caches. The notebooks recreate all of them.

## How to Run

1. Install Python 3.11 or newer, then the packages: `python -m pip install -r requirements.txt` (Windows: `py -m pip install -r requirements.txt`).
2. Download the datasets as described in [`data/README.md`](data/README.md).
3. Run the notebooks in order from `notebooks/` (01 → 09). Approximate runtimes on a laptop: 05 about 50 min, 06 about 4 min, 07 about 30 min, 08 under 1 min, 09 about 10 min. Finished steps are cached, so re-runs are fast.
4. Run the validation checks: `python -m pytest -q`

Every random step uses seed 42 (`configs/status_report_config.json`). The saved results were produced with Python 3.13 and the exact package versions in `requirements-lock.txt` (`python -m pip install -r requirements-lock.txt` in a fresh environment reproduces them). Other scikit-learn versions can shuffle machines into folds differently, so re-runs with other versions give slightly different numbers. The live demo lists its machines in `configs/demo_config.json`, so it is identical on every version. The scripts in `src/` contain the same code as notebooks 05–09; set `SMOKE=1` to run notebook 07 on a small sample.

## Live Demo

Open `notebooks/08_live_demo.ipynb` and choose **Restart & Run All**. A batch of 760 flows from 11 machines the model never trained on goes through detection, an alert queue with severity and first response, a SHAP explanation of one MITM alert, analyst feedback (logged to `results/demo/feedback_log.csv`) and monitoring checks (drift, false-alarm rate, latency). Run it once before presenting: the first run trains and saves the demo model.

## Validation Checks

`python -m pytest -q` runs 18 checks:

* **Spoofing detectors and helpers:** each rule fires on the right flows and not on look-alikes; PSI and the traffic-padding function behave as expected.
* **Data and splits** (skipped if the dataset is missing): dataset checksum, de-duplication to 183,570 flows with no conflicting labels, no IPs or ports in model inputs, host folds share no machines and cover every machine.
* **Saved results:** the headline numbers match the saved CSVs (host-grouped scores below random-split scores, calibrated system under 2% false alarms with over 95% recall, two-stage design rejected for a reason, adversarial training at least halves mimicry evasion, larger-dataset result reported as measured).

## Responsible Use, Privacy and Data

* **Intended use:** decision support for analysts monitoring an IoT/IIoT network. **Not for:** automatic blocking, use on a different network without retraining, monitoring individuals, or as proof of an attack. Details in the [model card](docs/MODEL_CARD.md).
* **Privacy:** no IP addresses or ports are model inputs. IP addresses (lab testbed addresses from the public dataset) are used only to group flows by machine for evaluation. Dropping fields that can carry personal data (`dns_query`, `http_uri`, `http_user_agent`) costs 5 points of attack recall.
* **Data:** no restricted, private or sensitive data is stored in this repository. The datasets are downloaded from UNSW (academic use, citation required).

## Team Contributions

| Member | Contributions |
|---|---|
| **Vidhi Hemal Doshi** (lead) | Problem definition and research question; data audit, data-quality and leakage analysis; preprocessing; baselines, model comparison, host-grouped evaluation and tuning; MITM spoofing detectors and hybrid system; threshold calibration; two-stage detector test; error, privacy and bias analysis; SHAP explanations; adversarial robustness; UNSW-NB15 and larger-dataset generalization; monitoring and response design; live demo; tests, model card and repository |
| Rishikesh Pechetti | Assisted with background research and problem definition, dataset download and checks, data audit and exploratory analysis, baseline models, and the reproducibility check (re-ran notebooks and validation tests); compiled the reference list and reviewed the reports |

## AI-Use Disclosure

We used Claude (Anthropic), an AI assistant, to help understand concepts, write and debug code, and edit report text. We ran every experiment, checked the results and are responsible for all code, numbers and conclusions.

## Citation

UNSW Canberra. *The TON_IoT Datasets*. <https://research.unsw.edu.au/projects/toniot-datasets>.

Alsaedi, A., Moustafa, N., Tari, Z., Mahmood, A., and Anwar, A. "TON_IoT telemetry dataset: a new generation dataset of IoT and IIoT for data-driven Intrusion Detection Systems." *IEEE Access*, 2020.

Moustafa, N. "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets." *Sustainable Cities and Society*, 2021.

Moustafa, N., and Slay, J. "UNSW-NB15: A comprehensive data set for network intrusion detection systems." *MilCIS*, 2015.
