# Dataset Preprocessing and Experimental Environment

Fine-Grain Dominance Approximation (FGDA) — experimental reproducibility

This document describes dataset input formats, preprocessing and the experimental environment.

## Dataset availability and local file organization

Datasets are not distributed with this repository. Obtain CBC Information from [Kaggle](https://www.kaggle.com/), using the dataset reference cited in the manuscript. Obtain the remaining eleven benchmark datasets from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/). Search using the dataset names below and select the specified version or subset. Create a local `Dataset/` directory in the repository root. Apply the transformations in Section 2 before saving files that are expected in processed form. Preserve the specified header and delimiter settings.

The following paths are relative to the repository root. Directory and file names are case-sensitive on some operating systems.

| Dataset | Expected local input path |
| --- | --- |
| CBC Information | `Dataset/cbcInformation/cbcInformation.csv` |
| Breast Cancer Wisconsin | `Dataset/breastcancer/breastcancer1.csv` |
| Car Evaluation | `Dataset/car/car_processed.csv` |
| Abalone | `Dataset/abalone/abalone.data` |
| White Wine Quality | `Dataset/wine/winequality-white.csv` |
| Mushroom | `Dataset/mushroom/processed_mushroom_preference.csv` |
| Internet Advertisements | `Dataset/internetAdvertisements/ad.data` |
| EEG Eye State | `Dataset/EEGEyeState/EEGEyeState.csv` |
| MUSK2 | `Dataset/MUSK2/clean2.data` |
| P53 Mutants (K8 subset) | `Dataset/p53+mutants/p53_old_2010/p53_old_2010/K8.data` |
| Connect-4 | `Dataset/connect4/connect4_processed.csv` |
| Sensorless Drive Diagnosis | `Dataset/sensorless_drive_diagnosis/sensorless_drive_diagnosis.txt` |

For Mushroom preprocessing, place the raw `agaricus-lepiota.data` in `Dataset/mushroom/` as well. The Breast Cancer and EEG loaders expect CSV files with the headers specified below; convert the downloaded format as necessary. Do not add a header to files specified as headerless. For CBC Information, use the Kaggle dataset cited in the manuscript and verify the matching 500-object input. The `Dataset/` directory is excluded from version control by `.gitignore`.

## 1. Common preprocessing

- Preserve row order and duplicate objects. Convert conditional attributes to numeric and apply the dataset-specific encodings below.
- FGDA applies min–max normalization to the numerical conditional attributes before approximation computation.

## 2. Dataset-specific preprocessing

### 2.1 CBC Information
- Source: Kaggle (dataset reference provided in the manuscript).
- Input: `cbcInformation.csv`, comma-separated, header present.
- Select `C1`–`C21`; decision `D`. Map `No` to 0 and `Yes` to 1.
- Coerce conditional attributes to numeric. The dataset contains no missing values.
- Expected benchmark: 500 objects, 21 conditional attributes, two classes.

### 2.2 Breast Cancer Wisconsin
- Input: `breastcancer1.csv`, comma-separated, header present; select `q1`–`q9`, decision `d` (2, 4).
- Convert conditional values to numeric, retaining missing values as NaN without deleting objects.
- During dominance evaluation, criteria with missing values in either object do not establish a dominance violation. This convention is shared across the six implementations.
- Rule induction separately replaces missing values with zero in the original unnormalized attributes for both algorithms.
- Benchmark: 699 objects, 9 conditional attributes; classes 2:458, 4:241.

### 2.3 Car Evaluation
- Input: `car_processed.csv`, comma-separated, no header; six criteria followed by decision. Do not treat the first object as a header.
- Preference mapping: buying and maintenance: v-high=1, high=2, med=3, low=4; doors: 2=1, 3=2, 4=3, 5-more=4; persons: 2=1, 4=2, more=3; lug_boot: small=1, med=2, big=3; safety: low=1, med=2, high=3. Decisions: unacc=1, acc=2, good=3, vgood=4.
- Convert to numeric; ensure the input contains no invalid values.
- Benchmark: 1,728 objects, six criteria; class counts 1,210 / 384 / 69 / 65.

### 2.4 Abalone
- Input: `abalone.data`, comma-separated, no header.
- Remove the first column (Sex). Retain seven numeric measurements; final column (Rings) is the decision. Convert to numeric and use integer decision values.
- Expected benchmark: 4,177 objects, seven criteria.

### 2.5 White Wine Quality
- Input: `winequality-white.csv`, semicolon-separated, header present.
- Retain 11 physicochemical measurements; final column `quality` is the decision. Convert criteria to numeric; retain quality scores without remapping.
- Expected benchmark: 4,898 objects, 11 criteria; observed scores 3–9.

### 2.6 Mushroom
- Raw input: `agaricus-lepiota.data`, comma-separated, no header. First column is decision: p=0 (poisonous), e=1 (edible).
- Remove original zero-based column 11 (`stalk-root`) because it contains `?`. Retain original columns 1–10 and 12–22 (21 criteria).
- For each retained categorical criterion, calculate the mean of the binary edible decision for each category. Sort categories by increasing edible ratio, breaking ties by ascending original category code. Assign consecutive integer ranks starting at 1. Append decision as the final column.
- Save headerless `processed_mushroom_preference.csv` and `mushroom_preference_mappings.json` (decision mapping, criterion mappings and edible ratios).
- Expected benchmark: 8,124 objects, 21 criteria; 3,916 poisonous and 4,208 edible.
- Encoding is supervised and fitted to the full dataset in these experiments.

### 2.7 Internet Advertisements (ADV)
- Input: `ad.data`, comma-separated, no header.
- Convert to strings; strip whitespace and a trailing period from the final decision column. Map ad=1 and nonad=0; coerce decision to numeric and drop invalid decision rows.
- Convert all preceding columns to numeric
- Expected benchmark: 3,279 objects, 1,558 criteria.

### 2.8 EEG Eye State
- Input: `EEGEyeState.csv`, comma-separated, header present.
- Select C1–C14, final decision D (0,1); convert criteria to numeric.
- Expected benchmark: 14,980 objects, 14 criteria.

### 2.9 MUSK Version 2
- Input: `clean2.data`, comma-separated, no header.
- Remove first two columns (molecule name and conformation name). Retain all remaining columns except the last as criteria; final decision already encoded 0/1. Coerce criteria to numeric
- Expected benchmark: 6,598 objects, 166 criteria.

### 2.10 P53 Mutants (K8 subset)
- Input: `K8.data` under `p53_old_2010`, comma-separated, no header.
- Use the second-last column as decision; map active=0, inactive=1. Exclude the last two columns from criteria. Coerce conditional values to numeric.

### 2.11 Connect-4
- Input: `connect4_processed.csv`, comma-separated, no header.
- Recorded encoding: x=3, b=2, o=1; win=3, draw=2, loss=1. Final column is decision.
- Expected benchmark: 67,557 objects, 42 criteria.

### 2.12 Sensorless Drive Diagnosis
- Input: `sensorless_drive_diagnosis.txt`, whitespace-separated (`sep=r'\s+'`), no header.
- All columns except the last are numeric criteria; final column is decision (1–11). Coerce criteria to numeric.
- Expected benchmark: 58,509 objects, 48 criteria (49 total columns).

## 3. Experimental environment

The hardware and software configuration used for the experiments is listed below.

| Hardware / Software | Specification |
| --- | --- |
| Operating system | Windows 11 Pro, 64-bit |
| CPU | AMD Ryzen 7 @ 2.00 GHz (16 logical CPUs), approximately 2.0 GHz |
| Memory | 16 GB |
| Programming language | Python 3.10.10 (64-bit) |
| Development environment | PyCharm |
| NumPy | 2.1.2 |
| pandas | 2.2.3 |

### Python dependencies

```bash
python -m pip install numpy==2.1.2 pandas==2.2.3
```
