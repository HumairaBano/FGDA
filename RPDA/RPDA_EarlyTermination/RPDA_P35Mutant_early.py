import pandas as pd
import numpy as np
import time
from pathlib import Path

# Global variable to track total comparisons
total_comparisons = 0


# ============================================================
# COMPARE OBJECTS WITH EARLY TERMINATION
# ============================================================

def compare_objects(i, j, data, total_attributes, comparison_type):

    global total_comparisons

    Xi = data[i, :-2]
    Xj = data[j, :-2]

    comparisons = {}
    comparison_counts = {}

    # Greater than
    result = True
    count = 0

    for k in range(total_attributes):

        count += 1

        if not (Xi[k] > Xj[k]):
            result = False
            break

    comparisons["greater_than"] = result
    comparison_counts["greater_than"] = count

    # Less than
    result = True
    count = 0

    for k in range(total_attributes):

        count += 1

        if not (Xi[k] < Xj[k]):
            result = False
            break

    comparisons["less_than"] = result
    comparison_counts["less_than"] = count

    # Greater than or equal
    # Same violation-based condition as FGDA
    result = True
    count = 0

    for k in range(total_attributes):

        count += 1

        if Xi[k] < Xj[k]:
            result = False
            break

    comparisons["greater_than_or_equal"] = result
    comparison_counts["greater_than_or_equal"] = count

    # Less than or equal
    # Same violation-based condition as FGDA
    result = True
    count = 0

    for k in range(total_attributes):

        count += 1

        if Xi[k] > Xj[k]:
            result = False
            break

    comparisons["less_than_or_equal"] = result
    comparison_counts["less_than_or_equal"] = count

    # Equality
    result = True
    count = 0

    for k in range(total_attributes):

        count += 1

        if Xi[k] != Xj[k]:
            result = False
            break

    comparisons["equal"] = result
    comparison_counts["equal"] = count

    if comparison_type not in comparisons:

        raise ValueError(
            f"Invalid comparison type: {comparison_type}"
        )

    # Count comparisons for the requested operator
    total_comparisons += comparison_counts[comparison_type]

    return comparisons[comparison_type]


# ============================================================
# CLASSIFY OBJECTS INTO S, U, L
# ============================================================

def classify_objects_from_df(data, decision_column):

    S = {
        t: np.where(data[:, decision_column] == t)[0].tolist()
        for t in [0, 1]
    }

    U = {
        t: np.where(data[:, decision_column] > t)[0].tolist()
        for t in [0, 1]
    }

    L = {
        t: np.where(data[:, decision_column] < t)[0].tolist()
        for t in [0, 1]
    }

    return S, U, L


# ============================================================
# CALCULATE DOWNWARD APPROXIMATIONS
# ============================================================

def calculate_approximations(S, U, L, data, total_attributes):

    LD_dict, UD_dict = {}, {}

    for t in [0, 1]:

        # Lower approximation down
        LD = {
            i for i in S[t]
            if not any(
                compare_objects(
                    i, j, data, total_attributes,
                    "greater_than_or_equal"
                )
                for j in U[t]
            )
        }

        LD.update(
            r for r in L[t]
            if not any(
                compare_objects(
                    r, j, data, total_attributes,
                    "greater_than_or_equal"
                )
                for j in U[t]
            )
        )

        if t > 0:

            LD.update(LD_dict[t - 1])

        LD_dict[t] = LD

        # Upper approximation down
        UD = set(S[t] + L[t])

        for i in S[t] + L[t]:

            UD.update(
                j for j in U[t]
                if compare_objects(
                    i, j, data, total_attributes,
                    "greater_than_or_equal"
                )
            )

        UD_dict[t] = UD

    return LD_dict, UD_dict


# ============================================================
# CALCULATE UPWARD APPROXIMATIONS
# ============================================================

def calculate_up_approximations(
        S, U, L, UD_dict, total_attributes, data):

    LU_dict, UU_dict = {}, {}

    for t in [0, 1]:

        # Lower approximation up
        LU = set(
            i for i in S[t] + U[t] + L[t]
            if t == 0 or i not in UD_dict[t - 1]
        )

        LU_dict[t] = LU

        # Upper approximation up
        UU = set(S[t] + U[t])

        for i in L[t]:

            UU.update(
                i for r in S[t] + U[t]
                if compare_objects(
                    r, i, data, total_attributes,
                    "less_than_or_equal"
                )
            )

        UU_dict[t] = UU

    return LU_dict, UU_dict


# ============================================================
# MAIN SCRIPT
# ============================================================

print("RPDA with Early Termination: P53 Mutants (K8)")

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "p53+mutants" / "p53_old_2010" / "p53_old_2010" / "K8.data"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, low_memory=False)
# Map decision values
df.iloc[:, -2] = df.iloc[:, -2].map({
    'active': 0,
    'inactive': 1
})

# Decision attribute is in the second-last column
decision_values = df[df.columns[-2]].values

# Exclude the last two columns from conditional attributes
cols_to_convert = df.columns[:-2].tolist()

# Convert conditional attributes to numeric
df[cols_to_convert] = df[cols_to_convert].apply(
    pd.to_numeric,
    errors='coerce'
)

# Retain missing values, as in FGDA
# df.fillna(0, inplace=True)


# ============================================================
# START TIMER
# ============================================================

start_time = time.time()


# ============================================================
# NORMALIZATION — SAME AS FGDA
# ============================================================

df[cols_to_convert] = (
    (df[cols_to_convert] - df[cols_to_convert].min()) /
    (df[cols_to_convert].max() - df[cols_to_convert].min())
)

# Convert dataframe to NumPy array
data = df.to_numpy()

total_attributes = len(cols_to_convert)

# Decision column index
decision_column_index = len(data[0]) - 2


# ============================================================
# STEP 1: CLASSIFY OBJECTS
# ============================================================

S, U, L = classify_objects_from_df(
    data,
    decision_column_index
)


# ============================================================
# STEP 2: COMPUTE APPROXIMATIONS
# ============================================================

LD, UD = calculate_approximations(
    S, U, L,
    data,
    total_attributes
)

LU, UU = calculate_up_approximations(
    S, U, L,
    UD,
    total_attributes,
    data
)


# ============================================================
# END TIMER
# ============================================================

elapsed_time = time.time() - start_time

print(f"Total comparisons: {total_comparisons}")
print(f"Time taken: {elapsed_time:.6f} seconds")


# ============================================================
# CLASSIFICATION RESULTS
# ============================================================

print("Classification Results (for each t):")

for t in [0, 1]:

    print(f"\nt = {t}")
    print(f"Total objects S({t}): {len(S[t])}")
    print(f"Total objects U({t}): {len(U[t])}")
    print(f"Total objects L({t}): {len(L[t])}")


# ============================================================
# FINAL APPROXIMATION RESULTS
# ============================================================

print("\nLower Approximations Down:")

for t, LD_set in LD.items():

    print(f"Class {t}: {len(LD_set)}")


print("\nUpper Approximations Down:")

for t, UD_set in UD.items():

    print(f"Class {t}: {len(UD_set)}")


print("\nLower Approximations Up:")

for t, LU_set in LU.items():

    print(f"Class {t}: {len(LU_set)}")


print("\nUpper Approximations Up:")

for t, UU_set in UU.items():

    print(f"Class {t}: {len(UU_set)}")
