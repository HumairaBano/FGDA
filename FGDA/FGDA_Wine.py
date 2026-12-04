import pandas as pd
import numpy as np
import time
from pathlib import Path
print('Fine Grain:  White Wine')

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "wine" / "winequality-white.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, delimiter=';')
decision_values = df[df.columns[-1]].values

# Debug: Check final decision values
unique, counts = np.unique(decision_values, return_counts=True)
print("Final Decision Class Distribution:", dict(zip(unique, counts)))
num_classes = len(np.unique(decision_values))
print("Number of decision classes:", num_classes)

# Convert relevant columns to numeric, coerce errors to NaN
# Exclude the last column (decision attribute)
cols_to_convert = df.columns[:-1].tolist()
df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors='coerce')
# Start the timer
start_time = time.time()

# Normalize the relevant columns to the range [0, 1]
df[cols_to_convert] = (
    (df[cols_to_convert] - df[cols_to_convert].min()) /
    (df[cols_to_convert].max() - df[cols_to_convert].min())
)

df_values = df[cols_to_convert].values
num_classes = len(np.unique(decision_values))

# Initialize the total comparison counter
total_comparisons = 0


# ============================================================
# DOWNWARD CLASS UNIONS
# ============================================================

for decision_class in [1,2,3,4,5,6,7,8,9,10]:

    # Step 1: Assign downward class union to k
    k_mask = decision_values <= decision_class
    k = df_values[k_mask]
    k_indices = np.where(k_mask)[0]

    res_low = k.copy()
    res_up = k.copy()
    k_indices_l = k_indices.copy()
    k_indices_u = k_indices.copy()

    # Print the number of objects in k
    num_objects_k = len(k)

    print(
        f"Number of objects in k for class "
        f"{decision_class}: {num_objects_k}"
    )

    # Step 2: Assign total objects minus k to s
    s = df_values[~k_mask]
    s_indices = np.where(~k_mask)[0]
    num_objects_s = len(s)

    # Initialize comparison counter for this class
    comparisons_for_class = 0

    if num_objects_k > 0 and num_objects_s > 0:

        to_remove = np.zeros(num_objects_k, dtype=bool)
        to_add = np.zeros(num_objects_s, dtype=bool)

        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            # Compute ascending attribute indices once
            # Convert NumPy indices to Python integers
            k_sorted_indices = np.argsort(k_row).tolist()

            for j in range(num_objects_s):

                # Access complementary object once per pair
                s_row = s[j]

                all_attributes_valid = True

                # Index-based dominance evaluation
                # No physical attribute rearrangement
                for attribute_index in k_sorted_indices:

                    comparisons_for_class += 1
                    total_comparisons += 1

                    if k_row[attribute_index] < s_row[attribute_index]:

                        all_attributes_valid = False

                        # Early termination
                        break

                if all_attributes_valid:

                    to_add[j] = True
                    to_remove[i] = True

        # Append rows from s where conditions are met
        res_up = np.vstack([res_up, s[to_add]])

        k_indices_u = np.concatenate([
            k_indices_u,
            np.where(~k_mask)[0][to_add]
        ])

        # Remove rows from k where conditions are met
        res_low = res_low[~to_remove]

        # Apply to_remove to indices
        k_indices_l = k_indices_l[~to_remove]

    # Print the number of comparisons for this class
    print(
        f"Number of comparisons for class "
        f"{decision_class}: {comparisons_for_class}"
    )

    print(
        f"k length lower Approx for Downward Union of Class: "
        f"{len(res_low)} "
    )

    # indices_str = ", ".join(map(str, k_indices_l))
    # print(f"Lower Approx for Downward Union of Class: "
    #       f"{len(res_low)} | Indices: {indices_str}")

    print(
        f"k length Upper Approx for Downward Union of Class: "
        f"{len(res_up)} "
    )

    # indices_str_u = ", ".join(map(str, k_indices_u))
    # print(f"Upper Approx for Downward Union of Class: "
    #       f"{len(res_up)} | Indices: {indices_str_u}")


# ============================================================
# UPWARD CLASS UNIONS
# ============================================================

for decision_class in [1,2,3,4,5,6,7,8,9,10]:

    # Step 1: Assign upward class union to k
    k_mask = decision_values >= decision_class
    k = df_values[k_mask]
    k_indices = np.where(k_mask)[0]

    res_low = k.copy()
    res_up = k.copy()
    k_indices_l = k_indices.copy()
    k_indices_u = k_indices.copy()

    # Print the number of objects in k
    num_objects_k = len(k)

    print(
        f"Number of objects in k for class "
        f"{decision_class}: {num_objects_k}"
    )

    # Step 2: Assign total objects minus k to s
    s = df_values[~k_mask]
    s_indices = np.where(~k_mask)[0]
    num_objects_s = len(s)

    # Initialize comparison counter for this class
    comparisons_for_class = 0

    if num_objects_k > 0 and num_objects_s > 0:

        to_remove = np.zeros(num_objects_k, dtype=bool)
        to_add = np.zeros(num_objects_s, dtype=bool)

        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            # Compute descending attribute indices once
            # Convert NumPy indices to Python integers
            k_sorted_indices = np.argsort(k_row)[::-1].tolist()

            for j in range(num_objects_s):

                # Access complementary object once per pair
                s_row = s[j]

                all_attributes_valid = True

                # Index-based dominance evaluation
                # No physical attribute rearrangement
                for attribute_index in k_sorted_indices:

                    comparisons_for_class += 1
                    total_comparisons += 1

                    if s_row[attribute_index] < k_row[attribute_index]:

                        all_attributes_valid = False

                        # Early termination
                        break

                if all_attributes_valid:

                    to_add[j] = True
                    to_remove[i] = True

        # Append rows from s where conditions are met
        res_up = np.vstack([res_up, s[to_add]])

        k_indices_u = np.concatenate([
            k_indices_u,
            np.where(~k_mask)[0][to_add]
        ])

        # Remove rows from k where conditions are met
        res_low = res_low[~to_remove]

        # Apply to_remove to indices
        k_indices_l = k_indices_l[~to_remove]

    # Print the number of comparisons for this class
    print(
        f"Number of comparisons for class "
        f"{decision_class}: {comparisons_for_class}"
    )

    print(
        f"k length lower Approx for Upward Union of Class: "
        f"{len(res_low)} "
    )

    # indices_str = ", ".join(map(str, k_indices_l))
    # print(f"Lower Approx for Upward Union of Class: "
    #       f"{len(res_low)} | Indices: {indices_str}")

    print(
        f"k length Upper Approx for Upward Union of Class: "
        f"{len(res_up)} "
    )

    # indices_str_u = ", ".join(map(str, k_indices_u))
    # print(f"Upper Approx for Upward Union of Class: "
    #       f"{len(res_up)} | Indices: {indices_str_u}")


# ============================================================
# FINAL RESULTS
# ============================================================

# End the timer
end_time = time.time()

# Calculate the total time taken
elapsed_time = end_time - start_time

print(f"Total comparisons: {total_comparisons}")
print(f"Time taken: {elapsed_time:.6f} seconds")
