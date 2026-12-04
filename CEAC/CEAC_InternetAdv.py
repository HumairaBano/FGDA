import pandas as pd
import numpy as np
import time
from pathlib import Path

print('Qamar 2023:  ADV ')

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "internetAdvertisements" / "ad.data"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, low_memory=False)
# Convert all columns to string to avoid mixed types
df = df.astype(str)

# Remove trailing dots in the decision column
df.iloc[:, -1] = df.iloc[:, -1].str.strip().str.replace(r'\.$', '', regex=True)

# Debug: Check unique values after fixing
print("Unique values in decision column after cleaning:", df.iloc[:, -1].unique())

# Map decision values ('ad' -> 1, 'nonad' -> 0)
df.iloc[:, -1] = df.iloc[:, -1].map({'ad': 1, 'nonad': 0})

# Convert decision column to numeric, handling errors
df.iloc[:, -1] = pd.to_numeric(df.iloc[:, -1], errors='coerce')

# Debug: Check for NaN values after mapping
print("NaN values in decision column:", df.iloc[:, -1].isna().sum())

# Drop rows with missing decision values
df.dropna(subset=[df.columns[-1]], inplace=True)

# Convert attributes to numeric
df.iloc[:, :-1] = df.iloc[:, :-1].apply(pd.to_numeric, errors='coerce')

# Replace NaN values (from zero-division) with 0
df.iloc[:, :-1] = df.iloc[:, :-1].fillna(0)

df.iloc[:, :-1] = (df.iloc[:, :-1] - df.iloc[:, :-1].min()) / (df.iloc[:, :-1].max() - df.iloc[:, :-1].min())

# Convert decision column to a NumPy array
decision_values = df.iloc[:, -1].values
# Start the timer
start_time = time.time()

# Define columns to convert (all except the last column)
cols_to_convert = df.columns[:-1]
# Convert to NumPy arrays for faster processing
df_values = df[cols_to_convert].values

# Initialize the total comparison counter
total_comparisons = 0


# ============================================================
# DOWNWARD CLASS UNIONS
# ============================================================

for decision_class in [0,1]:

    # Step 1: Assign downward class union to k
    k_mask = decision_values <= decision_class
    k = df_values[k_mask]

    res_low = k.copy()
    res_up = k.copy()

    # Get the original indices of rows in k
    k_indices_l = np.where(k_mask)[0]
    k_indices_u = np.where(k_mask)[0]

    # Print the number of objects in k
    num_objects_k = len(k)

    print(
        f"Number of objects in k for class "
        f"{decision_class}: {num_objects_k}"
    )

    # Step 2: Assign total objects minus k to s
    s = df_values[~k_mask]
    num_objects_s = len(s)

    # Initialize comparison counter for this class
    comparisons_for_class = 0

    # Proceed only if both k and s have rows
    if num_objects_k > 0 and num_objects_s > 0:

        to_remove = np.zeros(num_objects_k, dtype=bool)
        to_add = np.zeros(num_objects_s, dtype=bool)

        valid_comparison_found = False

        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            for j in range(num_objects_s):

                # Access complementary object once per pair
                s_row = s[j]

                all_attributes_valid = True

                # Compare attributes in their original order
                for attribute_index in range(k_row.size):

                    comparisons_for_class += 1
                    total_comparisons += 1

                    if k_row[attribute_index] < s_row[attribute_index]:

                        all_attributes_valid = False

                        # No early termination
                        # All attributes are evaluated
                        #break;
                if all_attributes_valid:

                    to_remove[i] = True
                    to_add[j] = True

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

    # Print lower approximation size and indices
    indices_str = ", ".join(map(str, k_indices_l))

    print(
        #f"Lower Approx for Downward Union of Class: "
        #f"{len(res_low)} | Indices: {indices_str}"
        f"Lower Approx for Downward Union of Class: {len(res_low)}"
    )

    # Print upper approximation size and indices
    indices_str_u = ", ".join(map(str, k_indices_u))

    print(
        #f"Upper Approx for Downward Union of Class: "
        #f"{len(res_up)} | Indices: {indices_str_u}"
        f"Upper Approx for Downward Union of Class: {len(res_up)}"
    )


# ============================================================
# UPWARD CLASS UNIONS
# ============================================================

for decision_class in [0,1]:

    # Step 1: Assign upward class union to k
    k_mask = decision_values >= decision_class
    k = df_values[k_mask]

    res_low = k.copy()
    res_up = k.copy()

    # Get the original indices of rows in k
    k_indices_l = np.where(k_mask)[0]
    k_indices_u = np.where(k_mask)[0]

    # Print the number of objects in k
    num_objects_k = len(k)

    print(
        f"Number of objects in k for class "
        f"{decision_class}: {num_objects_k}"
    )

    # Step 2: Assign total objects minus k to s
    s = df_values[~k_mask]
    num_objects_s = len(s)

    # Initialize comparison counter for this class
    comparisons_for_class = 0

    # Proceed only if both k and s have rows
    if num_objects_k > 0 and num_objects_s > 0:

        to_remove = np.zeros(num_objects_k, dtype=bool)
        to_add = np.zeros(num_objects_s, dtype=bool)

        valid_comparison_found = False

        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            for j in range(num_objects_s):

                # Access complementary object once per pair
                s_row = s[j]

                all_attributes_valid = True

                # Compare attributes in their original order
                for attribute_index in range(k_row.size):

                    comparisons_for_class += 1
                    total_comparisons += 1

                    if s_row[attribute_index] < k_row[attribute_index]:

                        all_attributes_valid = False

                        # No early termination
                        # All attributes are evaluated
                        #break;
                if all_attributes_valid:

                    to_remove[i] = True
                    to_add[j] = True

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

    # Print lower approximation size and indices
    indices_str = ", ".join(map(str, k_indices_l))

    print(
        #f"Lower Approx for Upward Union of Class: "
        #f"{len(res_low)} | Indices: {indices_str}"
        f"Lower Approx for Upward Union of Class:{len(res_low)} "
         )

    # Print upper approximation size and indices
    indices_str_u = ", ".join(map(str, k_indices_u))

    print(
        #f"Upper Approx for Upward Union of Class: "
        #f"{len(res_up)} | Indices: {indices_str_u}"
        f"Upper Approx for Upward Union of Class:{len(res_up)}  "
         )


# ============================================================
# FINAL RESULTS
# ============================================================

# End the timer
end_time = time.time()

# Calculate the total time taken
elapsed_time = end_time - start_time

print(f"Total comparisons: {total_comparisons}")
print(f"Time taken: {elapsed_time:.6f} seconds")
