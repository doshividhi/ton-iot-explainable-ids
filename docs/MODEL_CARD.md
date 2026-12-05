# Model Card — Explainable IoT Intrusion Detector (TON_IoT network flows)

IS 665 Cybersecurity Analytics, CSULB · Group 11: Vidhi Hemal Doshi, Rishikesh Pechetti · December 2026

## 1. What the model does

It reads one network flow (a Zeek connection record: protocol, service, bytes, packets, duration, connection state,
DNS/HTTP/TLS fields) and answers two questions:

1. **Is this flow an attack?** (yes / no, with an attack score from 0 to 1)
2. **If so, which kind?** (backdoor, DDoS, DoS, injection, MITM, password, ransomware, scanning, XSS)

Each alert comes with the features that pushed the decision (SHAP), so an analyst can see *why* it was raised.

## 2. How it is built

| Part | Detail |
|---|---|
| Classifier | Random Forest, 200 trees, max depth 20, min 2 samples per leaf, `sqrt` features, balanced class weights, seed 42 |
| Inputs | 38 flow features + 4 spoofing-detector flags = 42 features. **No IP addresses and no port numbers** (they let the model memorise machines instead of learning behaviour) |
| Spoofing detectors | ICMP redirect, ICMP TTL-exceeded, rogue DNS responder, TLS stripping. The two ICMP detectors raise a MITM alert by themselves; the other two are inputs to the forest |
| Alert threshold | 0.960 on the attack score, chosen so that about 1% of normal traffic from *unseen* machines raises an alert |
| Code | `src/ids_common.py` (`decide()`), notebooks 06 and 07. Saved model: `models/final/final_model.joblib` (re-created by notebook 07, not committed) |

A two-stage design (separate "attack?" and "which family?" models) was tested in notebook 07 and **not adopted**:
it scored lower on macro-F1 (0.59 vs 0.65) and MITM F1 (0.49 vs 0.59).

## 3. Data

* **TON_IoT** `train_test_network.csv` (UNSW Canberra), 211,043 flows × 44 columns,
  SHA-256 `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974`.
* Exact duplicates and conflicting duplicates removed → **183,570 flows**.
* The attack counts match the official release; the normal class is a 50,000-flow sample (the full release has
  300,000), so real-world precision will be lower than measured here (see §6).
* Data is lab-generated in a cyber range, not captured from real users. It is not stored in the repository.

## 4. How it was evaluated

Host-grouped 5-fold cross-validation: flows are grouped by source machine, so **every test fold contains only
machines the model never saw in training**. Thresholds are picked on held-out machines *inside* the training fold.
Ordinary random splits give much higher scores (macro-F1 0.95 vs 0.70) because the same machines appear on both
sides; we report the harder, more honest number.

## 5. Results (unseen machines, pooled over 5 folds)

| System | Attacks caught | False alarms | Macro-F1 | MITM F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.0% | 0.0% | 0.06 | — |
| Random Forest, default threshold 0.5 | 99.9% | 15.2% | 0.64 | 0.53 |
| Spoofing rules only | 3.2% | 1.7% | 0.07 | 0.28 |
| **Final: hybrid, calibrated** | **96.2%** | **1.4%** | **0.65** | **0.59** |
| Final without privacy-sensitive fields | 90.8% | 1.4% | 0.65 | 0.56 |

Per class (final system): password, ransomware, scanning, injection and DDoS are named correctly 92–99% of the time.
**Backdoor and DoS are almost always alerted on but labelled as scanning** (backdoor 99.7% alerted, 0.7% named
correctly; DoS 80% alerted, 8% named correctly). **XSS is often labelled as ransomware** (46% correct). MITM: 64%
recall, 55% precision; 29% of MITM flows are missed. For backdoor, DoS and XSS, over 90% of flows come from a single attacker machine
in the data, so a model tested on new machines has very few examples of what they look like elsewhere.

**Single 80/20 split (notebook 07):** random 20% of flows → 95.0% caught, 0.0% false alarms, macro-F1 0.93;
20% of machines held out → 93.6% caught, 0.2% false alarms, macro-F1 0.73 (only 5 of 9 families appear in that test
set, which is why the headline numbers use 5-fold cross-validation).

**Subgroup (bias / proxy-risk) test (notebook 07):** false alarms are not spread evenly. Normal DNS traffic: 0.1%
false alarms; normal **web (HTTP) traffic: 57%** (738 flows) and **TLS: 14%** (280 flows), because most web traffic
in the data is attack traffic. Across 23 normal machines the median false-alarm rate is 0%, but one machine gets 11%.
A deployment should set per-service thresholds or add more normal web traffic before relying on web alerts.

**Generalization to the larger TON_IoT capture (notebook 09):** trained on the course sample and tested, unchanged,
on 3.9 million new flows from four files of the full capture (start, middle and end). 93.6% of attacks are caught and
the family is right for 91% of alerts, but false alarms rise to 37.5% overall: 0.2%, 0.9% and 2.9% in three time
windows and **68% in the last one**. The cause is single-packet, mid-stream TCP flows (Zeek state `OTH`) that look
identical to ransomware in every feature the model uses; in the course sample 68% of such flows are ransomware.
Retraining with local data and adding the destination port raises ROC-AUC to 0.99 and cuts false alarms to 44%, but
a threshold set on early traffic does not hold later in the day.

**Generalization to another network (UNSW-NB15, shared features):** ROC-AUC 0.47 with no retraining (no better than
chance); 0.97 after retraining with 5% of the new network's labelled flows. **The model must be re-trained on local
traffic before use on a different network.**

**Robustness (notebook 07):** an attacker who pads and slows their side of each flow to look like normal traffic
for the same service evades 71.6% of the attacks the standard model catches. Adversarial training with padded and
mimicked attack copies cuts this to 6.1%, with false alarms moving from 1.4% to 1.6%.

**Most influential features (SHAP):** protocol, packet counts in each direction, bytes on the wire, connection state
and duration.

## 6. Intended use

* **Decision support for a security analyst** monitoring an IoT/IIoT network: ranks and explains suspicious flows
  for a human to review.
* Teaching and research on explainable, leakage-aware intrusion detection.

## 7. Not intended for (inappropriate uses)

* **Automatic blocking** of traffic or devices without human review — 1.4% false alarms is still many alerts on a
  busy network, and the family label is wrong for some families.
* **Deployment on a different network, or on new traffic, without re-training** — zero-shot transfer to UNSW-NB15
  was no better than chance, and false alarms rose from 1.4% to 37.5% on the full TON_IoT capture.
* **Identifying, profiling or monitoring individual people**, or reading DNS/HTTP content for anything other than
  attack detection.
* **Proof of an attack** in disciplinary or legal settings — an alert is a lead, not evidence.
* Encrypted-payload inspection or host-level (endpoint) detection — it only sees flow metadata.

## 8. Limitations

* Lab data with a down-sampled normal class; real traffic is more varied and normal traffic is far more common.
* Each attack family comes from only 2–6 source machines (often dominated by one), which limits family naming on new machines.
* MITM detection is the weakest point (1,039 flows; F1 0.59).
* Defended against the evasion styles we tested (padding, slowing down, mimicry); not against every possible attacker.
* False alarms measured on the course sample (1.4%) do not hold on the full capture (37.5%); the alert threshold
  must be re-checked continuously and the model retrained on local traffic.
* Ports were excluded to stop machine memorisation, but on the full capture the destination port is the only
  feature that separates some normal traffic from ransomware; this trade-off needs local testing.

## 9. Privacy and governance

* No people are in the data, so fairness is checked across services, protocols and machines (§5): web and TLS users
  would bear most false alarms. IP addresses in the data are lab testbed addresses and are used only to group flows
  by machine for evaluation.
* No IP addresses or ports are used as model inputs. The repository contains no dataset files and no model files.
* `dns_query`, `http_uri` and `http_user_agent` can hold personal information. Dropping them costs about 5 points of
  attack recall at the same false-alarm rate; a deployment can choose this trade-off.
* Alerts should be stored with access control, kept only as long as needed for investigation, and every analyst
  decision (confirm / false alarm) logged so the model can be re-trained and audited.
* Monitoring: input drift (PSI per feature), false-alarm rate and analyst feedback are checked on a schedule; the
  model is re-trained when drift or false alarms exceed set limits (see `docs/figures/workflow_diagram.png`).

## 10. AI-use disclosure

We used Claude (Anthropic), an AI assistant, to help understand concepts, write and debug code, and edit report
text. We ran every experiment, checked the results and are responsible for all code, numbers and conclusions.
