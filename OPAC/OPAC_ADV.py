import numpy as np
import pandas as pd
import time
from pathlib import Path

print("OPAC-ET: Internet Advertisements")

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "internetAdvertisements" / "ad.data"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, low_memory=False)
original_count = len(df)

# Convert all columns to string to avoid mixed types
df = df.astype(str)

# Remove trailing dots in the decision column
df.iloc[:, -1] = df.iloc[:, -1].str.strip().str.replace(r'\.$', '', regex=True)
print("Unique values in decision column after cleaning:", df.iloc[:, -1].unique())

# Map decision values
df.iloc[:, -1] = df.iloc[:, -1].map({'ad': 1, 'nonad': 0})
df.iloc[:, -1] = pd.to_numeric(df.iloc[:, -1], errors='coerce')
print("NaN values in decision column:", df.iloc[:, -1].isna().sum())
df.dropna(subset=[df.columns[-1]], inplace=True)

# Convert attributes to numeric
condition_cols = df.columns[:-1].tolist()
decision_col = df.columns[-1]
df[condition_cols] = df[condition_cols].apply(pd.to_numeric, errors='coerce')
df[condition_cols] = df[condition_cols].fillna(0)

# Min-max normalization, with constant columns assigned zero
minimum = df[condition_cols].min()
span = df[condition_cols].max() - minimum
df[condition_cols] = (df[condition_cols] - minimum) / span.replace(0, 1)

decision_values = df[decision_col].values

# Extract conditional and decision attributes
Cl = df[decision_col].to_numpy()
data_array = df[condition_cols].to_numpy()
n = len(df)
total_attributes = len(condition_cols)
if pd.isna(Cl).any():
    raise ValueError("Missing decision labels: check preprocessing.")
classes = sorted(np.unique(Cl).tolist())
print("Number of instances in each class:")
print(df[decision_col].value_counts())
# Preserve the Breast Cancer missing-value convention if needed.
has_missing = bool(df[condition_cols].isna().any().any())
start_time = time.time()
attribute_comparisons = 0
cl_comparisons = 0

def find_class_unions(U, Cl, t):
    n = len(U)
    upward_union_count = downward_union_count = 0
    ArrayCl = {'up_no': np.zeros(n, dtype=int),
               'low_no': np.zeros(n, dtype=int)}
    for i in range(n):
        if Cl[i] >= t:
            upward_union_count += 1
            ArrayCl['up_no'][i] = 1
        if t >= Cl[i]:
            downward_union_count += 1
            ArrayCl['low_no'][i] = 1
    return upward_union_count, downward_union_count, ArrayCl['up_no'], ArrayCl['low_no']

results = {}
ArrayCl_low, ArrayCl_up = {}, {}
for t in classes:
    up, down, ArrayCl_up[t], ArrayCl_low[t] = find_class_unions(data_array, Cl, t)
    results[t] = {'Upward Union Count': up, 'Downward Union Count': down}
print("\nNumber of instances for upward and downward unions:")
for t, counts in results.items():
    print(f"Class {t}: {counts}")

ArrayCl_lowerup, ArrayCl_upperup = {}, {}
ArrayCl_lowerdown, ArrayCl_upperdown = {}, {}
for t in classes:
    ArrayCl_lowerup[t] = np.copy(ArrayCl_up[t])
    ArrayCl_upperup[t] = np.copy(ArrayCl_up[t])
    ArrayCl_lowerdown[t] = np.copy(ArrayCl_low[t])
    ArrayCl_upperdown[t] = np.copy(ArrayCl_low[t])

# Xi <= Xj
def positive_dominance(i, j, Cl, t, ArrayCl, d):
    global cl_comparisons
    cl_comparisons += 1
    if Cl[i] >= t:
        cl_comparisons += 1
        if Cl[j] < t:
            ArrayCl_lowerup[t][i] = 0
            ArrayCl_upperup[t][j] = 1
    cl_comparisons += 1
    if Cl[j] <= t:
        cl_comparisons += 1
        if Cl[i] > t:
            ArrayCl_lowerdown[t][j] = 0
            ArrayCl_upperdown[t][i] = 1

# Xi >= Xj
def negative_dominance(i, j, Cl, t, ArrayCl, d):
    global cl_comparisons
    cl_comparisons += 1
    if Cl[i] <= t:
        cl_comparisons += 1
        if Cl[j] > t:
            ArrayCl_lowerdown[t][i] = 0
            ArrayCl_upperdown[t][j] = 1
    cl_comparisons += 1
    if Cl[j] >= t:
        cl_comparisons += 1
        if Cl[i] < t:
            ArrayCl_lowerup[t][j] = 0
            ArrayCl_upperup[t][i] = 1

# Three separate checks with early termination.
def find_dominance(Xi, Xj):
    global attribute_comparisons
    equal = True
    for k in range(len(Xi)):
        attribute_comparisons += 1
        if Xi[k] != Xj[k]:
            equal = False
            break
    if equal:
        return 3
    positive = True
    for k in range(len(Xi)):
        attribute_comparisons += 1
        if Xi[k] > Xj[k]:
            positive = False
            break
    if positive and not has_missing:
        return 1
    negative = True
    for k in range(len(Xi)):
        attribute_comparisons += 1
        if Xi[k] < Xj[k]:
            negative = False
            break
    if positive and negative:
        return 3
    if positive:
        return 1
    if negative:
        return 2
    return 4

# Upper triangular traversal and one-dimensional dominance storage.
total_pairs = n * (n + 1) // 2
ID_array = np.empty(total_pairs, dtype=np.int8)
idx = 0
for i in range(n):
    for j in range(i, n):
        if i == j:
            ID_array[idx] = 3
            idx += 1
            continue
        Xi = data_array[i]
        Xj = data_array[j]
        Dominance = find_dominance(Xi, Xj)
        ID_array[idx] = Dominance
        idx += 1
        for t in classes:
            if Dominance == 1:
                positive_dominance(i, j, Cl, t, ArrayCl_up[t], 1)
            elif Dominance == 2:
                negative_dominance(i, j, Cl, t, ArrayCl_low[t], 2)
            elif Dominance == 3:
                positive_dominance(i, j, Cl, t, ArrayCl_up[t], 3)
                negative_dominance(i, j, Cl, t, ArrayCl_low[t], 3)

elapsed_time = time.time() - start_time
print(f"\nTime taken: {elapsed_time:.6f} seconds")
print("\nSummary of Comparisons:")
print(f"Total Objects: {n:,}")
print(f"Conditional Attributes: {total_attributes}")
print(f"Decision Classes: {classes}")
print(f"Total Attribute Comparisons: {attribute_comparisons:,}")
print(f"Total Class Attribute Comparisons: {cl_comparisons:,}")
print(f"Sum of All Comparisons: {attribute_comparisons + cl_comparisons:,}")
print(f"ID Array Size: {len(ID_array):,}")

print("\nDOWNWARD CLASS UNIONS")
for t in classes:
    K = np.count_nonzero(ArrayCl_low[t])
    print(f"\nDecision Class: {t}\nK: {K}\nS: {n-K}")
    print(f"Lower Approximation Size: {np.count_nonzero(ArrayCl_lowerdown[t])}")
    print(f"Upper Approximation Size: {np.count_nonzero(ArrayCl_upperdown[t])}")
print("\nUPWARD CLASS UNIONS")
for t in classes:
    K = np.count_nonzero(ArrayCl_up[t])
    print(f"\nDecision Class: {t}\nK: {K}\nS: {n-K}")
    print(f"Lower Approximation Size: {np.count_nonzero(ArrayCl_lowerup[t])}")
    print(f"Upper Approximation Size: {np.count_nonzero(ArrayCl_upperup[t])}")
