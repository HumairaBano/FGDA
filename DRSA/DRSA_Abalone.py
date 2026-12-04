import pandas as pd
import numpy as np
import time
from pathlib import Path

print('DRSA Classic:  Abalone')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "abalone" / "abalone.data"
# Load dataset
df = pd.read_csv(DATA_PATH, header=None)
df = df.iloc[:, 1:]  # Drop the first column
#df.iloc[:, 0] = df.iloc[:, 0].map({'F': 0, 'M': 1, 'I': 2})  # Convert categorical to numeric
# Extract the decision values directly (1–26)
decision_values = df[df.columns[-1]].values

# Convert relevant columns to numeric, coerce errors to NaN
# Exclude the last column (decision attribute)
cols_to_convert = df.columns[:-1].tolist()
df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors='coerce')

# Start the timer
start_time = time.time()

# Convert to NumPy arrays for faster processing
df_values = df[cols_to_convert].values
total_objects = len(df)
# Initialize the total comparison counter
total_comparisons = 0
# ============================================================
# DOWNWARD CLASS UNIONS
# ============================================================

for decision_class in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29]:

    # Step 1: Assign downward class union to k
    k_mask = decision_values <= decision_class
    k_indices = np.where(k_mask)[0]
    k = df_values[k_mask]

    # Assign all objects of U to s
    s = df_values
    s_indices = np.arange(len(s))

    num_objects_k = len(k)
    num_objects_s = len(s)

    if num_objects_k < total_objects:

        print(
            f"Number of objects in k for class "
            f"{decision_class}: {num_objects_k}"
        )

        # Initialize comparison counter for this class
        comparisons_for_class = 0

        # Initialize approximation sets
        final_LA = set()
        final_UA = set()

        # For each object in k, compare with all objects in s
        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            # Store indices of objects satisfying dominance
            res = set()

            for j in range(num_objects_s):

                # Access comparison object once per pair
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

                # Add object satisfying dominance
                if all_attributes_valid:

                    res.add(j)

            # Update upper approximation
            final_UA.update(res)

            # Check if dominance set is a subset of k
            is_subset = res.issubset(set(k_indices))

            # Update lower approximation
            if is_subset:

                final_LA.update(res)

        # Print the number of comparisons for this class
        print(
            f"Number of comparisons for class "
            f"{decision_class}: {comparisons_for_class}"
        )

        # Print approximation sets
        print(
            f"Lower Approximation for Downward Union of Class:{len(final_LA)} "
            #f"{final_LA}"
        )

        print(
            f"Upper Approximation for Downward Union of Class: {len(final_UA)}"
            #f"{final_UA}"
        )

    else:

        print(f"Length of k: {num_objects_k}")
        print(f"total Objects: {total_objects}")


# ============================================================
# UPWARD CLASS UNIONS
# ============================================================

for decision_class in [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29]:

    # Step 1: Assign upward class union to k
    k_mask = decision_values >= decision_class
    k_indices = np.where(k_mask)[0]
    k = df_values[k_mask]

    # Assign all objects of U to s
    s = df_values
    s_indices = np.arange(len(s))

    num_objects_k = len(k)
    num_objects_s = len(s)

    if num_objects_k < total_objects:

        print(
            f"Number of objects in k for class "
            f"{decision_class}: {num_objects_k}"
        )

        # Initialize comparison counter for this class
        comparisons_for_class = 0

        # Initialize approximation sets
        final_LA = set()
        final_UA = set()

        # For each object in k, compare with all objects in s
        for i in range(num_objects_k):

            # Access reference object once
            k_row = k[i]

            # Store indices of objects satisfying dominance
            res = set()

            for j in range(num_objects_s):

                # Access comparison object once per pair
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

                # Add object satisfying dominance
                if all_attributes_valid:

                    res.add(j)

            # Update upper approximation
            final_UA.update(res)

            # Check if dominance set is a subset of k
            is_subset = res.issubset(set(k_indices))

            # Update lower approximation
            if is_subset:

                final_LA.update(res)

        # Print the number of comparisons for this class
        print(
            f"Number of comparisons for class "
            f"{decision_class}: {comparisons_for_class}"
        )

        # Print approximation sets
        print(
            f"Lower Approximation for Upward Union of Class: {len(final_LA)}"
            #f"{final_LA}"
        )

        print(
            f"Upper Approximation for Upward Union of Class: {len(final_UA)}"
            #f"{final_UA}"
        )

    else:

        print(f"Length of k: {num_objects_k}")
        print(f"total Objects: {total_objects}")


# ============================================================
# FINAL RESULTS
# ============================================================

# End the timer
end_time = time.time()

# Calculate the total time taken
elapsed_time = end_time - start_time

print(f"Total comparisons: {total_comparisons}")
print(f"Time taken: {elapsed_time:.6f} seconds")

