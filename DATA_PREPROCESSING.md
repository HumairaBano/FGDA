# Dataset Preprocessing and Experimental Environment

Fine-Grain Dominance Approximation (FGDA) — experimental reproducibility

This document describes the input formats, dataset-specific transformations and method-specific preprocessing used in the experimental implementations.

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

For the Mushroom preprocessing and rule-validation workflow, place the raw `agaricus-lepiota.data` in `Dataset/mushroom/` as well. The Breast Cancer and EEG loaders expect CSV files with the headers specified below; convert the downloaded format as necessary. Do not add a header to files specified as headerless. For CBC Information, use the Kaggle dataset cited in the manuscript and verify the matching 500-object input. The `Dataset/` directory is excluded from version control by `.gitignore`.

## 1. Common procedure

1. Load the dataset using its specified delimiter and header setting. Preserve row order and duplicate objects.
2. Identify conditional attributes and the ordered decision attribute. Exclude identifiers and unused columns as specified below.
3. Convert conditional values to numeric using `pd.to_numeric(..., errors='coerce')`. Apply dataset-specific mappings and missing-value handling before computing approximations.
4. Record object count, conditional-attribute count, observed decision classes, class frequencies, missing values and constant columns. Check that every method uses the same objects and decision encoding.
5. For the  FGDA scripts, normalize conditional attributes (not decisions) using `(X - X.min()) / (X.max() - X.min())`. Classical DRSA uses original numeric values in the available validation scripts. Normalization preserves within-criterion ordering for finite, nonconstant columns but changes horizontal criterion ordering. Constant columns require explicit attention: the original formula produces NaN; a safe denominator of one produces zero. These choices can change FGDA comparison counts, so record the actual policy rather than silently substituting one.
6. Use original numeric values or preference ranks for rule induction, with the Breast Cancer exception documented below. Preserve object indices for exact approximation validation.

## 2. Dataset-specific preprocessing

### 2.1 CBC Information
- Source: Kaggle (dataset reference provided in the manuscript).
- Input: `cbcInformation.csv`, comma-separated, header present.
- Select `C1`–`C21`; decision `D`. Map `No` to 0 and `Yes` to 1.
- Coerce conditional attributes to numeric. Available DIGAC script drops rows with missing conditional or decision values and casts decisions to integers.
- Expected benchmark: 500 objects, 21 conditional attributes, two classes. Row filtering must be checked when comparing implementations.

### 2.2 Breast Cancer Wisconsin
- Input: `breastcancer1.csv`, comma-separated, header present; select `q1`–`q9`, decision `d` (2, 4).
- Coerce conditional values to numeric. Latest combined DRSA/FGDA validation retains missing values as NaN during approximation computation; no row deletion. FGDA uses min-max normalization.
- The violation-based comparison treats a comparison involving NaN as not establishing a violation. This is an implementation convention, not a general missing-data DRSA model.
- Rule induction separately replaces missing values with zero in the original unnormalized attributes for both algorithms.
- Benchmark: 699 objects, 9 conditional attributes; classes 2:458, 4:241. Reference comparison counts: DRSA 4,397,409; FGDA 230,340.
- **Implementation difference:** the available `DIGAC_Breast_Cancer_FGDA_output.py` drops missing rows. This loader therefore must not be assumed equivalent to the 699-object validation input.

### 2.3 Car Evaluation
- Input: `car_processed.csv`, comma-separated, no header; six criteria followed by decision. Do not treat the first object as a header.
- Preference mapping used in the readable-rule validation: buying and maintenance: v-high=1, high=2, med=3, low=4; doors: 2=1, 3=2, 4=3, 5-more=4; persons: 2=1, 4=2, more=3; lug_boot: small=1, med=2, big=3; safety: low=1, med=2, high=3. Decisions: unacc=1, acc=2, good=3, vgood=4.
- Convert to numeric; validation rejects invalid values. Available DIGAC version drops missing rows instead. The input must contain no invalid rows for these policies to be equivalent.
- Benchmark: 1,728 objects, six criteria; class counts 1,210 / 384 / 69 / 65. FGDA normalizes criteria and uses default `np.argsort`, not stable sorting. Reference comparisons: DRSA 53,747,712; FGDA 2,325,004.

### 2.4 Abalone
- Input: `abalone.data`, comma-separated, no header.
- Remove the first column (Sex). Retain seven numeric measurements; final column (Rings) is the decision. Convert to numeric; available DIGAC version drops missing rows and casts decision to integer.
- Expected benchmark: 4,177 objects, seven criteria. Derive observed decision classes from the loaded data; use the same threshold list for comparative runs.

### 2.5 White Wine Quality
- Input: `winequality-white.csv`, semicolon-separated, header present.
- Retain 11 physicochemical measurements; final column `quality` is the decision. Convert criteria to numeric; retain quality scores without remapping.
- Expected benchmark: 4,898 objects, 11 criteria; observed scores 3–9. Distinguish observed classes from the theoretical quality scale. Use identical class-union thresholds across methods.

### 2.6 Mushroom
- Raw input: `agaricus-lepiota.data`, comma-separated, no header. First column is decision: p=0 (poisonous), e=1 (edible).
- Remove original zero-based column 11 (`stalk-root`) because it contains `?`. Retain original columns 1–10 and 12–22 (21 criteria).
- For each retained categorical criterion, calculate the mean of the binary edible decision for each category. Sort categories by increasing edible ratio, breaking ties by ascending original category code. Assign consecutive integer ranks starting at 1. Append decision as the final column.
- Save headerless `processed_mushroom_preference.csv` and `mushroom_preference_mappings.json` (decision mapping, criterion mappings and edible ratios). Reload and verify exact equality. 
- Expected benchmark: 8,124 objects, 21 criteria; 3,916 poisonous and 4,208 edible. Latest FGDA normalizes ranks using the original min-max formula, including its constant-column behavior; DRSA and rule induction use original ranks. Generate representative rules for down_0 and up_1 only; validate all four unions.
- Encoding is supervised and fitted to the full dataset in these experiments. 

### 2.7 Internet Advertisements (ADV)
- Input: `ad.data`, comma-separated, no header, `low_memory=False`.
- Convert to strings; strip whitespace and a trailing period from the final decision column. Map ad=1 and nonad=0; coerce decision to numeric and drop invalid decision rows.
- Convert all preceding columns to numeric, coercing invalid values to NaN, then fill conditional NaN with zero. Available DIGAC script applies min-max normalization with zero ranges replaced by one.
- Expected benchmark: 3,279 objects, 1,558 criteria. 

### 2.8 EEG Eye State
- Input: `EEGEyeState.csv`, comma-separated, header present.
- Select C1–C14, final decision D (0,1); convert criteria to numeric. 
- Expected benchmark: 14,980 objects, 14 criteria.

### 2.9 MUSK Version 2
- Input: `clean2.data`, comma-separated, no header.
- Remove first two columns (molecule name and conformation name). Retain all remaining columns except the last as criteria; final decision already encoded 0/1. Coerce criteria to numeric
- Expected benchmark: 6,598 objects, 166 criteria. Use these dimensions to check the loaded input.

### 2.10 P53 Mutants (K8 subset)
- Input: `K8.data` under `p53_old_2010`, comma-separated, no header, `low_memory=False`.
- Use the second-last column as decision; map active=0, inactive=1. Exclude the last two columns from criteria. Coerce conditional values to numeric.

### 2.11 Connect-4
- Input: `connect4_processed.csv`, comma-separated, no header, `low_memory=False`.
- Recorded encoding: x=3, b=2, o=1; win=3, draw=2, loss=1. Final column is decision.
- Expected benchmark: 67,557 objects, 42 criteria. The available loader starts from the encoded CSV rather than reconstructing it from raw data.

### 2.12 Sensorless Drive Diagnosis
- Input: `sensorless_drive_diagnosis.txt`, whitespace-separated (`sep=r'\s+'`), no header.
- All columns except the last are numeric criteria; final column is decision (1–11). Coerce criteria to numeric. 
- Expected benchmark: 58,509 objects, 48 criteria (49 total columns). Check dimensions and record the normalization policy for each run.

## 3. Reproducing the experiments

- Use the exact input datasets and recorded categorical mappings. Record file checksums and row counts.
- Reconcile missing-value handling and normalization differences, particularly Breast Cancer, P53 and ADV. Record constant-column policy and actual NumPy sorting behavior.
- When running the algorithm implementations and timing/comparison-count scripts, use the same input objects and class-union definitions; document method-specific transformations and timing boundaries.
- Run exact approximation-index and rule validation for the case-study datasets. Do not equate identical approximation sizes with identical sets.
- Use the hardware and software configuration specified in Section 4 when reproducing the reported execution times.

## 4. Experimental environment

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
