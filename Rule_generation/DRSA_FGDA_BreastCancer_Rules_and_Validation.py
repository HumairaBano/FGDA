"""Compare classical DRSA and FGDA approximations and induced rules."""
import pandas as pd
import numpy as np
import time
from collections import Counter
from pathlib import Path

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "breastcancer" / "breastcancer1.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

def run_drsa():
    print('DRSA: Breast Cancer (Generalized Rules with Original Values)')

    # ===============================================================
    # Step 1 – Load original data
    # ===============================================================
    df = pd.read_csv(DATA_PATH)

    cols_to_convert = ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9']

    df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors='coerce')

    start_time = time.time()
    decision_values = df["d"].values
    df_values = df[cols_to_convert].values
    total_objects = len(df)

    # containers for approximations
    lower_approx = {}
    upper_approx = {}

    total_comparisons = 0

    # ===============================================================
    # Step 2 – Compute DRSA approximations
    # ===============================================================

    # ---------- Downward unions ----------
    for decision_class in [2, 4]:
        k_mask = decision_values <= decision_class
        k_indices = np.where(k_mask)[0]
        k = df_values[k_mask]
        s = df_values

        num_objects_k = len(k)
        final_LA = set()
        final_UA = set()

        if num_objects_k < total_objects:
            comparisons_for_class = 0

            for i in range(len(k)):
                k_row = k[i]
                res = set()

                for j in range(len(s)):
                    s_row = s[j]
                    valid = True

                    for a in range(k_row.size):
                        comparisons_for_class += 1
                        total_comparisons += 1

                        if k_row[a] < s_row[a]:
                            valid = False

                    if valid:
                        res.add(j)

                final_UA.update(res)

                if res.issubset(set(k_indices)):
                    final_LA.update(res)

            lower_approx[f"down_{decision_class}"] = np.array(sorted(final_LA))
            upper_approx[f"down_{decision_class}"] = np.array(sorted(final_UA))

            print(f"Class comparisons: {comparisons_for_class}")
            print(
                f"[Down] Class {decision_class}  "
                f"LA={len(final_LA)}  UA={len(final_UA)}"
            )

        else:
            lower_approx[f"down_{decision_class}"] = np.array(sorted(k_indices))
            upper_approx[f"down_{decision_class}"] = np.array(sorted(k_indices))

            print(
                f"[Down] Class {decision_class}  "
                f"LA={len(k_indices)}  UA={len(k_indices)}"
            )

    # ---------- Upward unions ----------
    for decision_class in [2, 4]:
        k_mask = decision_values >= decision_class
        k_indices = np.where(k_mask)[0]
        k = df_values[k_mask]
        s = df_values

        num_objects_k = len(k)
        final_LA = set()
        final_UA = set()

        if num_objects_k < total_objects:
            comparisons_for_class = 0

            for i in range(len(k)):
                k_row = k[i]
                res = set()

                for j in range(len(s)):
                    s_row = s[j]
                    valid = True

                    for a in range(k_row.size):
                        comparisons_for_class += 1
                        total_comparisons += 1

                        if s_row[a] < k_row[a]:
                            valid = False

                    if valid:
                        res.add(j)

                final_UA.update(res)

                if res.issubset(set(k_indices)):
                    final_LA.update(res)

            lower_approx[f"up_{decision_class}"] = np.array(sorted(final_LA))
            upper_approx[f"up_{decision_class}"] = np.array(sorted(final_UA))

            print(f"Class comparisons: {comparisons_for_class}")
            print(
                f"[Up] Class {decision_class}  "
                f"LA={len(final_LA)}  UA={len(final_UA)}"
            )

        else:
            lower_approx[f"up_{decision_class}"] = np.array(sorted(k_indices))
            upper_approx[f"up_{decision_class}"] = np.array(sorted(k_indices))

            print(
                f"[Up] Class {decision_class}  "
                f"LA={len(k_indices)}  UA={len(k_indices)}"
            )

    print(f"\nTotal comparisons: {total_comparisons}")
    print(f"Approximation Time: {time.time() - start_time:.6f} sec")

    # ===============================================================
    # Step 3 – Generalized Rule Generation using original values
    # ===============================================================
    # ===============================================================
    # Step 3 – Sequential Covering Rule Induction from Lower Approximation
    # ===============================================================
    print("\n--- Rule Induction from Lower Approximations ---")

    # Works for both FGDA and Classic DRSA codes
    X = df[cols_to_convert].fillna(0).values

    y = decision_values
    all_rules = []


    def covers_objects(X, conditions):
        mask = np.ones(len(X), dtype=bool)

        for attr_idx, op, val in conditions:
            if op == "<=":
                mask &= X[:, attr_idx] <= val
            elif op == ">=":
                mask &= X[:, attr_idx] >= val
            elif op == "=":
                mask &= X[:, attr_idx] == val

        return mask


    def format_conditions(conditions, attr_names):
        return " AND ".join(
            [f"{attr_names[a]} {op} {int(v)}" for a, op, v in conditions]
        )


    def induce_rules(X, y, lower_indices, class_val, direction, attr_names, max_rules=5):
        """
        Sequential-covering rule induction.
        Rules are induced only from lower approximation objects.
        A rule is accepted only if it does not cover objects outside the target class union.
        """

        if len(lower_indices) == 0:
            return []

        if direction == "down":
            target_mask = y <= class_val
            decision_text = f"decision <= {class_val}"
            op = "<="
        else:
            target_mask = y >= class_val
            decision_text = f"decision >= {class_val}"
            op = ">="

        target_set = set(np.where(target_mask)[0])
        lower_set = set(lower_indices)
        uncovered = set(lower_indices)

        rules = []

        while uncovered and len(rules) < max_rules:

            current_conditions = []
            current_covered = set(range(len(X)))

            while True:
                best_condition = None
                best_score = -10**9
                best_covered = None

                for attr_idx in range(X.shape[1]):
                    candidate_values = sorted(np.unique(X[list(uncovered), attr_idx]))

                    for val in candidate_values:
                        candidate = (attr_idx, op, val)
                        trial_conditions = current_conditions + [candidate]

                        covered_mask = covers_objects(X, trial_conditions)
                        covered = set(np.where(covered_mask)[0])

                        covered_lower = covered & uncovered
                        covered_wrong = covered - target_set

                        if len(covered_lower) == 0:
                            continue

                        # Prefer rules that cover more lower objects and fewer wrong objects
                        score = (
                            100 * len(covered_lower)
                            - 500 * len(covered_wrong)
                            - 5 * len(trial_conditions)
                            - len(covered)
                        )

                        if score > best_score:
                            best_score = score
                            best_condition = candidate
                            best_covered = covered

                if best_condition is None:
                    break

                current_conditions.append(best_condition)
                current_covered = best_covered

                wrong_covered = current_covered - target_set

                # Stop when rule becomes consistent
                if len(wrong_covered) == 0:
                    break

                # safety limit
                if len(current_conditions) >= X.shape[1]:
                    break

            # Accept only consistent rules
            if len(current_covered - target_set) != 0:
                break

            covered_lower = current_covered & uncovered

            if len(covered_lower) == 0:
                break

            # -------------------------------------------------------
            # Condition minimization
            # -------------------------------------------------------
            minimized = current_conditions.copy()

            changed = True
            while changed:
                changed = False

                for cond in minimized.copy():
                    trial = [c for c in minimized if c != cond]

                    if len(trial) == 0:
                        continue

                    trial_covered = set(np.where(covers_objects(X, trial))[0])
                    wrong_covered = trial_covered - target_set
                    still_covers = trial_covered & covered_lower

                    if len(wrong_covered) == 0 and len(still_covers) > 0:
                        minimized = trial
                        changed = True

            final_covered = set(np.where(covers_objects(X, minimized))[0])

            rule_text = (
                f"IF {format_conditions(minimized, attr_names)} "
                f"THEN {decision_text}"
            )

            rules.append({
                "rule": rule_text,
                "support": len(final_covered & lower_set),
                "coverage": len(final_covered & target_set),
                "conditions": len(minimized),
                "direction": direction,
                "class_val": class_val
            })

            uncovered -= covered_lower

        return rules


    # Induce rules from lower approximations only
    decision_classes = sorted(np.unique(y))

    key_order = (
        [f"down_{c}" for c in decision_classes] +
        [f"up_{c}" for c in decision_classes]
    )

    for key in key_order:
        if key not in lower_approx:
            continue

        indices = lower_approx[key]

        if len(indices) == 0:
            continue

        direction = "down" if key.startswith("down") else "up"
        class_val = int(key.split("_")[1])

        rules = induce_rules(
            X=X,
            y=y,
            lower_indices=indices,
            class_val=class_val,
            direction=direction,
            attr_names=cols_to_convert,
            max_rules=3
        )

        all_rules.extend(rules)

    print(f"\nTotal representative rules generated: {len(all_rules)}")

    for i, r in enumerate(all_rules, start=1):
        print(f"\nRule {i}: {r['rule']}")
        print(f"  Support in lower approximation: {r['support']}")
        print(f"  Covered target objects: {r['coverage']}")
        print(f"  Number of conditions: {r['conditions']}")

    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.6f} seconds")
    return lower_approx, upper_approx, all_rules

def run_fgda():
    print('Fine Grain: Breast Cancer (Generalized Rules with Original Values)')

    # ===============================================================
    # Step 1: Load original data
    # ===============================================================
    df_original = pd.read_csv(DATA_PATH)

    cols_to_convert = ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9']

    df_original[cols_to_convert] = df_original[cols_to_convert].apply(
        pd.to_numeric, errors='coerce'
    )


    decision_values = df_original["d"].values

    # Keep a copy for normalization
    df_norm = df_original.copy()

    # ===============================================================
    # Step 2: Fine-Grain Approximation
    # ===============================================================
    start_time = time.time()

    # Normalize only conditional attributes for FGDA comparison
    df_norm[cols_to_convert] = (
        df_norm[cols_to_convert] - df_norm[cols_to_convert].min()
    ) / (
        df_norm[cols_to_convert].max() - df_norm[cols_to_convert].min()
    )


    df_values = df_norm[cols_to_convert].values
    total_comparisons = 0

    lower_approx = {}
    upper_approx = {}

    decision_classes = [2, 4]

    # ===============================================================
    # Downward Approximation
    # ===============================================================
    for decision_class in decision_classes:
        k_mask = decision_values <= decision_class

        k = df_values[k_mask]
        k_indices = np.where(k_mask)[0]

        s = df_values[~k_mask]
        s_indices = np.where(~k_mask)[0]

        res_low = k.copy()
        res_up = k.copy()
        comparisons_for_class = 0
        res_low_idx = k_indices.copy()
        res_up_idx = k_indices.copy()

        if len(k) > 0 and len(s) > 0:
            to_remove = np.zeros(len(k), dtype=bool)
            to_add = np.zeros(len(s), dtype=bool)

            for i in range(len(k)):
                k_row = k[i]
                k_sorted_indices = np.argsort(k_row).tolist()

                for j in range(len(s)):
                    s_row = s[j]
                    all_valid = True

                    for a in k_sorted_indices:
                        comparisons_for_class += 1
                        total_comparisons += 1

                        if k_row[a] < s_row[a]:
                            all_valid = False
                            break

                    if all_valid:
                        to_add[j] = True
                        to_remove[i] = True

            res_up = np.vstack([res_up, s[to_add]])
            res_low = res_low[~to_remove]
            res_up_idx = np.concatenate([res_up_idx, s_indices[to_add]])
            res_low_idx = res_low_idx[~to_remove]

        lower_approx[f"down_{decision_class}"] = res_low_idx
        upper_approx[f"down_{decision_class}"] = res_up_idx

        print(
            f"[Down] Class {decision_class}: "
            f"LA={len(res_low)}, UA={len(res_up)}, comparisons={comparisons_for_class}"
        )

    # ===============================================================
    # Upward Approximation
    # ===============================================================
    for decision_class in decision_classes:
        k_mask = decision_values >= decision_class

        k = df_values[k_mask]
        k_indices = np.where(k_mask)[0]

        s = df_values[~k_mask]
        s_indices = np.where(~k_mask)[0]

        res_low = k.copy()
        res_up = k.copy()
        comparisons_for_class = 0
        res_low_idx = k_indices.copy()
        res_up_idx = k_indices.copy()

        if len(k) > 0 and len(s) > 0:
            to_remove = np.zeros(len(k), dtype=bool)
            to_add = np.zeros(len(s), dtype=bool)

            for i in range(len(k)):
                k_row = k[i]
                k_sorted_indices = np.argsort(k_row)[::-1].tolist()

                for j in range(len(s)):
                    s_row = s[j]
                    all_valid = True

                    for a in k_sorted_indices:
                        comparisons_for_class += 1
                        total_comparisons += 1

                        if s_row[a] < k_row[a]:
                            all_valid = False
                            break

                    if all_valid:
                        to_add[j] = True
                        to_remove[i] = True

            res_up = np.vstack([res_up, s[to_add]])
            res_low = res_low[~to_remove]
            res_up_idx = np.concatenate([res_up_idx, s_indices[to_add]])
            res_low_idx = res_low_idx[~to_remove]

        lower_approx[f"up_{decision_class}"] = res_low_idx
        upper_approx[f"up_{decision_class}"] = res_up_idx

        print(
            f"[Up] Class {decision_class}: "
            f"LA={len(res_low)}, UA={len(res_up)}, comparisons={comparisons_for_class}"
        )

    print(f"\nTotal comparisons: {total_comparisons}")
    print(f"Approximation Time: {time.time() - start_time:.6f} sec")

    # ===============================================================
    # Step 3: Generalized Rule Generation using ORIGINAL values
    # ===============================================================
    # ===============================================================
    # Step 3 – Sequential Covering Rule Induction from Lower Approximation
    # ===============================================================
    print("\n--- Rule Induction from Lower Approximations ---")

    # Works for both FGDA and Classic DRSA codes
    X = df_original[cols_to_convert].fillna(0).values

    y = decision_values
    all_rules = []


    def covers_objects(X, conditions):
        mask = np.ones(len(X), dtype=bool)

        for attr_idx, op, val in conditions:
            if op == "<=":
                mask &= X[:, attr_idx] <= val
            elif op == ">=":
                mask &= X[:, attr_idx] >= val
            elif op == "=":
                mask &= X[:, attr_idx] == val

        return mask


    def format_conditions(conditions, attr_names):
        return " AND ".join(
            [f"{attr_names[a]} {op} {int(v)}" for a, op, v in conditions]
        )


    def induce_rules(X, y, lower_indices, class_val, direction, attr_names, max_rules=5):
        """
        Sequential-covering rule induction.
        Rules are induced only from lower approximation objects.
        A rule is accepted only if it does not cover objects outside the target class union.
        """

        if len(lower_indices) == 0:
            return []

        if direction == "down":
            target_mask = y <= class_val
            decision_text = f"decision <= {class_val}"
            op = "<="
        else:
            target_mask = y >= class_val
            decision_text = f"decision >= {class_val}"
            op = ">="

        target_set = set(np.where(target_mask)[0])
        lower_set = set(lower_indices)
        uncovered = set(lower_indices)

        rules = []

        while uncovered and len(rules) < max_rules:

            current_conditions = []
            current_covered = set(range(len(X)))

            while True:
                best_condition = None
                best_score = -10**9
                best_covered = None

                for attr_idx in range(X.shape[1]):
                    candidate_values = sorted(np.unique(X[list(uncovered), attr_idx]))

                    for val in candidate_values:
                        candidate = (attr_idx, op, val)
                        trial_conditions = current_conditions + [candidate]

                        covered_mask = covers_objects(X, trial_conditions)
                        covered = set(np.where(covered_mask)[0])

                        covered_lower = covered & uncovered
                        covered_wrong = covered - target_set

                        if len(covered_lower) == 0:
                            continue

                        # Prefer rules that cover more lower objects and fewer wrong objects
                        score = (
                            100 * len(covered_lower)
                            - 500 * len(covered_wrong)
                            - 5 * len(trial_conditions)
                            - len(covered)
                        )

                        if score > best_score:
                            best_score = score
                            best_condition = candidate
                            best_covered = covered

                if best_condition is None:
                    break

                current_conditions.append(best_condition)
                current_covered = best_covered

                wrong_covered = current_covered - target_set

                # Stop when rule becomes consistent
                if len(wrong_covered) == 0:
                    break

                # safety limit
                if len(current_conditions) >= X.shape[1]:
                    break

            # Accept only consistent rules
            if len(current_covered - target_set) != 0:
                break

            covered_lower = current_covered & uncovered

            if len(covered_lower) == 0:
                break

            # -------------------------------------------------------
            # Condition minimization
            # -------------------------------------------------------
            minimized = current_conditions.copy()

            changed = True
            while changed:
                changed = False

                for cond in minimized.copy():
                    trial = [c for c in minimized if c != cond]

                    if len(trial) == 0:
                        continue

                    trial_covered = set(np.where(covers_objects(X, trial))[0])
                    wrong_covered = trial_covered - target_set
                    still_covers = trial_covered & covered_lower

                    if len(wrong_covered) == 0 and len(still_covers) > 0:
                        minimized = trial
                        changed = True

            final_covered = set(np.where(covers_objects(X, minimized))[0])

            rule_text = (
                f"IF {format_conditions(minimized, attr_names)} "
                f"THEN {decision_text}"
            )

            rules.append({
                "rule": rule_text,
                "support": len(final_covered & lower_set),
                "coverage": len(final_covered & target_set),
                "conditions": len(minimized),
                "direction": direction,
                "class_val": class_val
            })

            uncovered -= covered_lower

        return rules


    # Induce rules from lower approximations only
    decision_classes = sorted(np.unique(y))

    key_order = (
        [f"down_{c}" for c in decision_classes] +
        [f"up_{c}" for c in decision_classes]
    )

    for key in key_order:
        if key not in lower_approx:
            continue

        indices = lower_approx[key]

        if len(indices) == 0:
            continue

        direction = "down" if key.startswith("down") else "up"
        class_val = int(key.split("_")[1])

        rules = induce_rules(
            X=X,
            y=y,
            lower_indices=indices,
            class_val=class_val,
            direction=direction,
            attr_names=cols_to_convert,
            max_rules=3
        )

        all_rules.extend(rules)

    print(f"\nTotal representative rules generated: {len(all_rules)}")

    for i, r in enumerate(all_rules, start=1):
        print(f"\nRule {i}: {r['rule']}")
        print(f"  Support in lower approximation: {r['support']}")
        print(f"  Covered target objects: {r['coverage']}")
        print(f"  Number of conditions: {r['conditions']}")

    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.6f} seconds")
    return lower_approx, upper_approx, all_rules

def compare_approximations(reference, proposed, label):
    print(f"\n{label}")
    passed = True
    for key in sorted(reference.keys() | proposed.keys()):
        if key not in reference or key not in proposed:
            print(f"{key}: MISSING")
            passed = False
            continue
        a, b = set(reference[key]), set(proposed[key])
        same = a == b
        print(f"{key}: DRSA={len(a)}, FGDA={len(b)}, Identical={same}")
        if not same:
            print("  Only in DRSA:", sorted(a-b))
            print("  Only in FGDA:", sorted(b-a))
        passed &= same
    return passed


def signature(r):
    return tuple(r[k] for k in ("rule", "support", "coverage", "conditions", "direction", "class_val"))


def main():
    drsa_lower, drsa_upper, drsa_rules = run_drsa()
    fgda_lower, fgda_upper, fgda_rules = run_fgda()
    print("\n========== VALIDATION: FGDA VS CLASSICAL DRSA ==========")
    lower_ok = compare_approximations(drsa_lower, fgda_lower, "LOWER APPROXIMATIONS")
    upper_ok = compare_approximations(drsa_upper, fgda_upper, "UPPER APPROXIMATIONS")
    a = Counter(map(signature, drsa_rules))
    b = Counter(map(signature, fgda_rules))
    rules_ok = a == b
    print("\nINDUCED RULES")
    print("DRSA rules:", len(drsa_rules), "FGDA rules:", len(fgda_rules))
    for rule, count in b.items():
        print(rule, "Matches DRSA:", a[rule] >= count)
    if not rules_ok:
        print("Only in DRSA:", list((a-b).elements()))
        print("Only in FGDA:", list((b-a).elements()))
    print("\nFINAL VALIDATION SUMMARY")
    print("Identical lower approximations:", lower_ok)
    print("Identical upper approximations:", upper_ok)
    print("Identical induced rules:", rules_ok)
    print("VALIDATION PASSED" if lower_ok and upper_ok and rules_ok else "VALIDATION FAILED")


if __name__ == "__main__":
    main()
