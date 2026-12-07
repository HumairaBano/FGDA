import pandas as pd
import numpy as np
import time
from pathlib import Path

def counted_dominance(a, b, greater_equal):
    global attribute_comparisons
    for key in a:
        attribute_comparisons += 1
        if greater_equal:
            if a[key] < b[key]:
                return False
        else:
            if a[key] > b[key]:
                return False
    return True

def compute_DIGC(df, condition_cols, decision_col):
    global cl_comparisons, attribute_comparisons

    # Group identical observed values and identical missing-value patterns.
    grouped = df.groupby(condition_cols, as_index=False, dropna=False).agg(
        D_min=(decision_col, 'min'),
        D_max=(decision_col, 'max')
    ).copy()  # Avoid fragmentation warning

    # Vectorized group_id assignment
    grouped['group_id'] = ['g' + str(i+1) for i in range(len(grouped))]

    # Store group attributes efficiently
    group_attributes = grouped.set_index('group_id')[condition_cols].to_dict(orient='index')
    group_objects = {}
    remaining_indices = set(df.index.tolist())

    # Ensure numerical comparison consistency
    df_values = df[condition_cols].to_numpy()
    grouped_values = grouped[condition_cols].to_numpy()

    for i, row in enumerate(grouped_values):
        group_id = grouped.at[i, 'group_id']

        # Ensure the mask has correct shape using NumPy vectorization
        mask = ((df_values == row) | (np.isnan(df_values) & np.isnan(row))).all(axis=1)
        matched_indices = set(df.index[mask])

        # Avoid IndexError by ensuring mask length matches df index
        if len(matched_indices) > 0:
            group_objects[group_id] = list(matched_indices)
            remaining_indices -= matched_indices

        # Count one logical criterion-equality test per object and criterion.
        attribute_comparisons += df_values.size

    if remaining_indices:
        raise RuntimeError("Some objects were not assigned to granules.")

    D_values = sorted(df[decision_col].unique())
    DIG_result = {}

    for t in D_values:
        dig_entry = {}
        if t != max(D_values):
            aG_leq_t = set(grouped[grouped['D_max'] <= t]['group_id'])
            nG_leq_t = set(grouped[grouped['D_min'] > t]['group_id'])
            pG_leq_t = set(grouped['group_id']) - (aG_leq_t | nG_leq_t)
            dig_entry.update({'aG_leq_t': sorted(aG_leq_t), 'nG_leq_t': sorted(nG_leq_t), 'pG_leq_t': sorted(pG_leq_t)})
            cl_comparisons += 2 * len(grouped)

        if t != min(D_values):
            aG_geq_t = set(grouped[grouped['D_min'] >= t]['group_id'])
            nG_geq_t = set(grouped[grouped['D_max'] < t]['group_id'])
            pG_geq_t = set(grouped['group_id']) - (aG_geq_t | nG_geq_t)
            dig_entry.update({'aG_geq_t': sorted(aG_geq_t), 'nG_geq_t': sorted(nG_geq_t), 'pG_geq_t': sorted(pG_geq_t)})
            cl_comparisons += 2 * len(grouped)

        DIG_result[t] = dig_entry

    return DIG_result, group_attributes, group_objects

def compute_LALE_DIG(DIG_result, group_attributes, decision_values):
    global attribute_comparisons
    lower_approx_leq = {}

    for t in decision_values[:-1]:
        lower_approx_leq[t] = set()
        for g in DIG_result[t]['aG_leq_t']:
            flag = True
            for g_prime in DIG_result[t]['pG_leq_t'] + DIG_result[t]['nG_leq_t']:

                 #print(f"Comparing {g}: {dict(group_attributes[g])} with {g_prime}: {dict(group_attributes[g_prime])}")
                 if counted_dominance(group_attributes[g], group_attributes[g_prime], True):
                   flag = False
                   #print(f"Comparing {g}: {group_attributes[g].items()} with {g_prime}: {group_attributes[g_prime].items()}")

            if flag:
                lower_approx_leq[t].add(g)
    return lower_approx_leq

def compute_LAGE_DIG(DIG_result, group_attributes, decision_values):
    global attribute_comparisons
    lower_approx_geq = {}  # Initialize the storage

    for t in reversed(decision_values[1:]):
        lower_approx_geq[t] = set()

        # Ensure 'aG_geq_t' exists before accessing it
        if t not in DIG_result or 'aG_geq_t' not in DIG_result[t]:
            continue  # Skip this iteration if key is missing

        for g in DIG_result[t]['aG_geq_t']:
            flag = True
            for g_prime in DIG_result[t].get('pG_geq_t', []) + DIG_result[t].get('nG_geq_t', []):

                if counted_dominance(group_attributes[g], group_attributes[g_prime], False):
                    flag = False
            if flag:
                lower_approx_geq[t].add(g)

    return lower_approx_geq

# Upper approximation for downward
def compute_UALE_DIG(DIG_result, group_attributes, decision_values):
    global attribute_comparisons
    global cl_comparisons
    Upper_approx_ng = {}

    # Process the first decision value
    t = decision_values[0]
    Upper_approx_ng[t] = set(DIG_result[t].get('pG_leq_t', []) + DIG_result[t].get('aG_leq_t', []))

    if t in DIG_result:  # Ensure t exists in DIG_result to avoid KeyError
        for g in DIG_result[t].get('nG_leq_t', []):
            for g_prime in DIG_result[t].get('pG_leq_t', []) + DIG_result[t].get('aG_leq_t', []):
                Upper_approx_ng[t].add(g_prime)

                if counted_dominance(group_attributes[g], group_attributes[g_prime], False):
                    #print(f"Comparing {g}: {group_attributes[g].items()} with {g_prime}: {group_attributes[g_prime].items()}")
                    Upper_approx_ng[t].add(g)

    # Step 6-9: Process further decision values (skipping the first)
    for t in decision_values[1:-1]:
        Upper_approx_ng[t] = set(DIG_result[t].get('pG_leq_t', []) + DIG_result[t].get('aG_leq_t', []))  # Initialize for t

        if t in DIG_result:  # Ensure t exists in DIG_result
            for g in DIG_result[t].get('nG_leq_t', []):
                for g_prime in DIG_result[t].get('pG_leq_t', []) + DIG_result[t].get('aG_leq_t', []):
                    Upper_approx_ng[t].add(g_prime)

                    if counted_dominance(group_attributes[g], group_attributes[g_prime], False):
                        #print(f"Comparing {g}: {group_attributes[g].items()} with {g_prime}: {group_attributes[g_prime].items()}")
                        Upper_approx_ng[t].add(g)
                cl_comparisons+=len(Upper_approx_ng.get(decision_values[decision_values.index(t)-1], set()))
                if g in Upper_approx_ng.get(decision_values[decision_values.index(t)-1], set()):  # Checking membership safely
                    Upper_approx_ng[t].add(g)

    return Upper_approx_ng
# Upper approximation for upward
def compute_UAGE_DIG(DIG_result, group_attributes, decision_values):
    global attribute_comparisons
    global cl_comparisons
    Upper_approx_up = {}

    # Process the first decision value
    t = decision_values[-1]
    Upper_approx_up[t] = set(DIG_result[t].get('pG_geq_t', []) + DIG_result[t].get('aG_geq_t', []))

    if t in DIG_result:  # Ensure t exists in DIG_result to avoid KeyError
        for g in DIG_result[t].get('nG_geq_t', []):
            for g_prime in DIG_result[t].get('pG_geq_t', []) + DIG_result[t].get('aG_geq_t', []):
                Upper_approx_up[t].add(g_prime)

                if counted_dominance(group_attributes[g], group_attributes[g_prime], True):
                    #print(f"Comparing {g}: {group_attributes[g].items()} with {g_prime}: {group_attributes[g_prime].items()}")
                    Upper_approx_up[t].add(g)

    # Step 6-9: Process further decision values (skipping the first)
    for t in reversed(decision_values[1:-1]):
        Upper_approx_up[t] = set(DIG_result[t].get('pG_geq_t', []) + DIG_result[t].get('aG_geq_t', []))  # Initialize for t

        if t in DIG_result:  # Ensure t exists in DIG_result
            for g in DIG_result[t].get('nG_geq_t', []):
                for g_prime in DIG_result[t].get('pG_geq_t', []) + DIG_result[t].get('aG_geq_t', []):
                    Upper_approx_up[t].add(g_prime)

                    if counted_dominance(group_attributes[g], group_attributes[g_prime], True):
                        #print(f"Comparing {g}: {group_attributes[g].items()} with {g_prime}: {group_attributes[g_prime].items()}")
                        Upper_approx_up[t].add(g)
                cl_comparisons+=len(Upper_approx_up.get(decision_values[decision_values.index(t)+1], set()))
                if g in Upper_approx_up.get(decision_values[decision_values.index(t)+1], set()):  # Checking membership safely
                    Upper_approx_up[t].add(g)

    return Upper_approx_up
def print_DIGC_results(DIG, group_attributes):
    """
    Print the DIGC results along with group attribute values.
    """
    print("Results of DIGC algorithm.")
    print("Group Details:")
    for g, attributes in group_attributes.items():
        attr_values = ', '.join(f"{k}={v}" for k, v in attributes.items())
        print(f"{g}: {attr_values}")

    print("\nC  |  aG  |  nG  |  pG")
    print("-" * 40)

    for t, values in DIG.items():
        if 'aG_leq_t' in values:
            print(f"≤{t}  {', '.join(values['aG_leq_t'])}  {', '.join(values['nG_leq_t'])}  {', '.join(values['pG_leq_t'])}")
        if 'aG_geq_t' in values:
            print(f"≥{t}  {', '.join(values['aG_geq_t'])}  {', '.join(values['nG_geq_t'])}  {', '.join(values['pG_geq_t'])}")

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "breastcancer" / "breastcancer1.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)
original_count = len(df)
condition_cols = [f'q{i}' for i in range(1, 10)]
decision_col = 'd'
df[condition_cols] = df[condition_cols].apply(pd.to_numeric, errors='coerce')
# Retain all objects; missing conditional values do not refute dominance.
df = df[condition_cols + [decision_col]].copy()
if df[decision_col].isna().any():
    raise ValueError('Missing decision labels: check preprocessing.')


attribute_comparisons = 0
cl_comparisons = 0

start_time = time.time()
DIG, group_attributes, group_objects = compute_DIGC(df, condition_cols, decision_col)
decision_values = sorted(df[decision_col].unique())  # Use df, not pd.read_csv(csv_file
#print("Decision values list:", decision_values)
lower_approx_down = compute_LALE_DIG(DIG, group_attributes, decision_values)
lower_approx_up = compute_LAGE_DIG(DIG, group_attributes, decision_values)
Upper_approx_down=compute_UALE_DIG(DIG, group_attributes, decision_values)
Upper_approx_up=compute_UAGE_DIG(DIG, group_attributes, decision_values)


# Complete trivial unions and expand granules to object indices.
all_groups = set(group_objects)
lower_approx_down[decision_values[-1]] = all_groups.copy()
Upper_approx_down[decision_values[-1]] = all_groups.copy()
lower_approx_up[decision_values[0]] = all_groups.copy()
Upper_approx_up[decision_values[0]] = all_groups.copy()

def expand(approx):
    return {t: {i for g in gs for i in group_objects[g]}
            for t, gs in approx.items()}

lower_approx_down = expand(lower_approx_down)
Upper_approx_down = expand(Upper_approx_down)
lower_approx_up = expand(lower_approx_up)
Upper_approx_up = expand(Upper_approx_up)
end_time = time.time()

print('DIGAC: Breast Cancer')
print('Total objects:', len(df))
print('Dropped rows:', original_count - len(df))
print('Objects with missing conditional values:', df[condition_cols].isna().any(axis=1).sum())
print('Conditional attributes:', len(condition_cols))
print('Decision classes:', decision_values)
print('Total granules:', len(group_objects))
for label, lower, upper in [('DOWNWARD', lower_approx_down, Upper_approx_down),
                            ('UPWARD', lower_approx_up, Upper_approx_up)]:
    print('\n' + label + ' CLASS UNIONS')
    for t in sorted(lower):
        print(f'\nDecision Class: {t}')
        print(f'Lower Approximation Size: {len(lower[t])}')
        print(f'Upper Approximation Size: {len(upper[t])}')
print(f'\nTime taken: {end_time-start_time:.6f} seconds')
print(f'Total Attribute Comparisons: {attribute_comparisons}')
print(f'Total Class Attribute Comparisons: {cl_comparisons}')
print(f'Sum of All Comparisons: {attribute_comparisons+cl_comparisons}')
