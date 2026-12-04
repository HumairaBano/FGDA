import pandas as pd
import numpy as np
import time
from pathlib import Path

print(' DRSA: ADV ')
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


# Convert decision column to a NumPy array
decision_values = df.iloc[:, -1].values

# Debug: Check final decision values
print("Decision values after processing:", np.unique(decision_values, return_counts=True))
# Start the timer
start_time = time.time()

# Define columns to convert (all except the last column)
cols_to_convert = df.columns[:-1]

# Convert to NumPy arrays for faster processing
df_values = df[cols_to_convert].values
total_objects = len(df)
# Initialize the total comparison counter
total_comparisons = 0
# ============================================================
# DOWNWARD CLASS UNIONS
# ============================================================

for decision_class in [0,1]:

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
                        #break;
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

for decision_class in [0,1]:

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
                        #break;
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

