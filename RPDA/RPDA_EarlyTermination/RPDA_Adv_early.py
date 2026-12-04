import pandas as pd
import numpy as np
import time
from pathlib import Path

# Global variable to track total comparisons
total_comparisons = 0

# Compare objects with early termination
def compare_objects(i, j, data, total_attributes, comparison_type):
    global total_comparisons

    Xi = data[i, :-1]
    Xj = data[j, :-1]

    comparisons = {}
    counts = {}

    # Greater than
    result = True
    count = 0

    for k in range(total_attributes):
        count += 1
        if not (Xi[k] > Xj[k]):
            result = False
            break

    comparisons["greater_than"] = result
    counts["greater_than"] = count

    # Less than
    result = True
    count = 0

    for k in range(total_attributes):
        count += 1
        if not (Xi[k] < Xj[k]):
            result = False
            break

    comparisons["less_than"] = result
    counts["less_than"] = count

    # Greater than or equal
    result = True
    count = 0

    for k in range(total_attributes):
        count += 1
        if Xi[k] < Xj[k]:
            result = False
            break

    comparisons["greater_than_or_equal"] = result
    counts["greater_than_or_equal"] = count

    # Less than or equal
    result = True
    count = 0

    for k in range(total_attributes):
        count += 1
        if Xi[k] > Xj[k]:
            result = False
            break

    comparisons["less_than_or_equal"] = result
    counts["less_than_or_equal"] = count

    # Equal
    result = True
    count = 0

    for k in range(total_attributes):
        count += 1
        if not (Xi[k] == Xj[k]):
            result = False
            break

    comparisons["equal"] = result
    counts["equal"] = count

    if comparison_type not in comparisons:
        raise ValueError(
            f"Invalid comparison type: {comparison_type}"
        )

    # Count only the requested operator
    total_comparisons += counts[comparison_type]

    return comparisons[comparison_type]


# Classify objects into S, U, L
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


# Calculate Approximations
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


# Calculate Upper and Lower Approximations Up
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


# Main script
print("RPDA: Internet Advertisements")

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "internetAdvertisements" / "ad.data"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, low_memory=False)

# Convert all columns to string to avoid mixed types
df = df.astype(str)

# Remove trailing dots in the decision column
df.iloc[:, -1] = (
    df.iloc[:, -1]
    .str.strip()
    .str.replace(r'\.$', '', regex=True)
)

# Map decision values
# ad = 1, nonad = 0
df.iloc[:, -1] = df.iloc[:, -1].map({
    'ad': 1,
    'nonad': 0
})

# Convert decision column to numeric
df.iloc[:, -1] = pd.to_numeric(
    df.iloc[:, -1],
    errors='coerce'
)

# Drop rows with missing decision values
df.dropna(subset=[df.columns[-1]], inplace=True)

# Convert conditional attributes to numeric
df.iloc[:, :-1] = df.iloc[:, :-1].apply(
    pd.to_numeric,
    errors='coerce'
)

# Replace NaN values with 0
df.iloc[:, :-1] = df.iloc[:, :-1].fillna(0)

# Define the decision column name
decision_column_name = df.columns[-1]

decision_values = df[decision_column_name].values

# Convert relevant columns to numeric
cols_to_convert = df.columns[:-1].tolist()

df[cols_to_convert] = df[cols_to_convert].apply(
    pd.to_numeric,
    errors='coerce'
)

data = df.to_numpy(dtype=float)

total_attributes = len(cols_to_convert)

decision_column_index = len(data[0]) - 1


# Start the timer
start_time = time.time()


# Step 1: Classify
S, U, L = classify_objects_from_df(
    data, decision_column_index
)


# Step 2: Compute Approximations
LD, UD = calculate_approximations(
    S, U, L, data, total_attributes
)

LU, UU = calculate_up_approximations(
    S, U, L, UD, total_attributes, data
)


# End the timer
elapsed_time = time.time() - start_time

print(f"Total comparisons: {total_comparisons}")
print(f"Time taken: {elapsed_time:.6f} seconds")


# Classification Results
print("Classification Results (for each t):")

for t in [0, 1]:

    print(f"\nt = {t}")
    print(f"Total objects S({t}): {len(S[t])}")
    print(f"Total objects U({t}): {len(U[t])}")
    print(f"Total objects L({t}): {len(L[t])}")


# Print final results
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
