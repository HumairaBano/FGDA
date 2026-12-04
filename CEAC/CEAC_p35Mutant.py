import pandas as pd
import numpy as np
import time
from pathlib import Path

print('Qamar 2023:  P53 Mutant')
# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "p53+mutants" / "p53_old_2010" / "p53_old_2010" / "K8.data"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None, low_memory=False)
df.iloc[:, -2] = df.iloc[:, -2].map({'active': 0, 'inactive': 1})
# The last column is the decision attribute "D"
decision_values = df[df.columns[-2]].values

# Adjusting the columns to exclude the last one which is now "D"
cols_to_convert = df.columns[:-2].tolist()  # Exclude the last column 'D'
df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors='coerce')
#df.fillna(0,inplace=True)
# Start the timer
# Convert decision column to a NumPy array
decision_values = df.iloc[:, -2].values
# Start the timer
start_time = time.time()

# Define columns to convert (all except the last column)
cols_to_convert = df.columns[:-2]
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
