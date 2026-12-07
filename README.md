# FGDA
Fine-Grain Dominance Approximation for Dominance-Based Rough Set Approach (DRSA)
# FGDA and Comparative DRSA Approximation Algorithms

This repository contains the Python implementation of Fine-Grain Dominance Approximation (FGDA) and the comparative algorithms used to evaluate lower and upper approximation computation in the Dominance-based Rough Set Approach (DRSA).

## Dataset availability

The CBC Information dataset is obtained from [Kaggle](https://www.kaggle.com/), as cited in the manuscript. The remaining eleven benchmark datasets are obtained from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/). Dataset files are not included in this repository. See [DATA_PREPROCESSING.md](DATA_PREPROCESSING.md) for dataset-specific formats, preprocessing, expected dimensions and local file locations. Download the matching dataset versions, create the local `Dataset/` directory and prepare the required files. The `.gitignore` file excludes this directory from version control.

## Early termination

Early termination stops the criterion-level dominance evaluation as soon as the dominance condition under examination is violated. The following table describes how early termination is enabled in the repository implementations.

| Algorithm | Early termination configuration |
| --- | --- |
| FGDA | Built into the implementation and enabled by default. |
| DIGAC | Built into the implementation and enabled by default. |
| OPAC | Built into the implementation provided in the `OPAC` folder. |
| Classical DRSA | Enable by uncommenting the existing `break` statements in both the downward and upward approximation computation sections. |
| CEAC | Enable by uncommenting the existing `break` statements in both the downward and upward approximation computation sections. |
| RPDA | Use the dataset-specific scripts in `RPDA/RPDA_EarlyTermination`. Early termination is enabled by default. |

### Running DRSA and CEAC with early termination

1. Open the Python script for the required dataset.
2. Locate the criterion-level dominance evaluation loops in the downward and upward approximation computation sections.
3. Uncomment the existing `break` statements immediately following the detection of a violated dominance condition.
4. Run the modified script. To run without early termination, leave these statements commented out.

Only the criterion-level `break` statements should be changed. The remaining approximation computation logic should be preserved.

### Running OPAC with early termination

Use the dataset-specific scripts provided in the `OPAC` folder. These scripts include explicit early termination in the dominance evaluation loops. No manual activation is required.

### Running RPDA with early termination

Use the dataset-specific scripts in `RPDA/RPDA_EarlyTermination`. These scripts stop criterion-level evaluation at the first violated condition. No manual activation is required. Use the scripts directly in the `RPDA` folder for experiments without criterion-level early termination.

### Running FGDA and DIGAC

Run the corresponding dataset-specific scripts directly. Early termination is already incorporated into their dominance evaluation procedures.

## Experimental environment

| Hardware / Software | Specification |
| --- | --- |
| Operating system | Windows 11 Pro, 64-bit |
| Processor | AMD Ryzen 7 @ 2.00 GHz (16 logical CPUs) |
| Memory | 16 GB |
| Programming language | Python 3.10.10 (64-bit) |
| Development environment | PyCharm |
| NumPy | 2.1.2 |
| pandas | 2.2.3 |

Install the required libraries using:

```bash
python -m pip install numpy==2.1.2 pandas==2.2.3
```

## Running the experiments

1. Clone or download the repository.
2. Install the Python dependencies listed above.
3. Download and prepare the datasets following [DATA_PREPROCESSING.md](DATA_PREPROCESSING.md).
4. Check the dataset path in the selected script. Replace any machine-specific absolute path with the corresponding local path.
5. Select the early-termination configuration and execute the dataset-specific Python script.
6. Record execution times, comparison counts and approximation results under identical experimental conditions.
7. For case studies, run the approximation and rule-validation scripts.

### Portable dataset paths

For a script located one directory below the repository root, use the following pattern (Connect-4 example):

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "connect4" / "connect4_processed.csv"
```

Pass `DATA_PATH` to the existing `pd.read_csv()` call without changing its delimiter, header or other preprocessing options. For scripts located deeper in the repository, adjust the parent-directory reference to point to the repository root. This pattern is independent of the working directory. The local dataset paths are listed in `DATA_PREPROCESSING.md`.

Run the selected script with Python, for example `python path/to/script.py`, replacing the example path with the actual script location.
