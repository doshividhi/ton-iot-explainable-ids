# Data

No dataset files are stored in this repository. All three datasets are distributed by UNSW Canberra for academic
use with citation; download them and place them as shown below.

```text
data/
├── train_test_network.csv            # 1. course sample (notebooks 01–08)
├── full_network/                     # 2. larger dataset (notebook 09)
│   ├── Network_dataset_1.csv
│   ├── Network_dataset_10.csv
│   ├── Network_dataset_15.csv
│   └── Network_dataset_22.csv
└── external/unsw_nb15/               # 3. external dataset (notebook 05)
    ├── UNSW_NB15_training-set.csv
    ├── UNSW_NB15_testing-set.csv
    └── feature_coding.txt            # (included) decoding table for protocol/service/state codes
```

## 1. Course sample — TON_IoT `train_test_network.csv`

1. Go to <https://research.unsw.edu.au/projects/toniot-datasets> and open the dataset link.
2. Open the `Train_Test_datasets` folder and download the network file `train_test_network.csv`.
3. Place it at `data/train_test_network.csv`.

Expected: **211,043 rows × 44 columns** (50,000 normal, 161,043 attack; MITM = 1,043 rows).
SHA-256 `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974` (checked by `tests/test_data_and_splits.py`).

## 2. Larger dataset — full TON_IoT processed network data

1. Same dataset link → `Processed_datasets` → `Processed_Network_dataset` (23 files of 1,000,000 flows each).
2. Download `Network_dataset_1.csv`, `Network_dataset_10.csv`, `Network_dataset_15.csv` and `Network_dataset_22.csv`
   (start, middle and end of the capture; about 140–150 MB each) into `data/full_network/`.
   An `.xlsx` copy also works (notebook 09 reads either).

These four files hold about 4 million flows (scanning, DoS, DDoS, XSS, backdoor, ransomware and normal traffic).
They have two columns the sample lacks (`ts`, `http_referrer`); notebook 09 aligns them automatically.

## 3. External dataset — UNSW-NB15

Download the partitioned training and testing CSVs (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`) from
<https://research.unsw.edu.au/projects/unsw-nb15-dataset> and place them in `data/external/unsw_nb15/`.
That release stores protocol, service and state as numeric codes; `feature_coding.txt` decodes them.

## Feature descriptions

UNSW's feature descriptions for the network data (`Network Features-Description`) are on the TON_IoT dataset page.
