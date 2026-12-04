import argparse
from collections import Counter
from pathlib import Path
import pandas as pd
import numpy as np
import time
from pathlib import Path

def run_drsa(dataset_path, output_dir, header):
    print(
        "DRSA: Car Evaluation "
        "(Generalized Rules with Readable Categorical Values)"
    )

    # ===============================================================
    # Step 1: Load processed Car Evaluation dataset
    # ===============================================================
    input_path = dataset_path

    df = pd.read_csv(input_path, header=header)

    # The processed file has seven columns:
    # six condition attributes and one decision attribute.
    expected_columns = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety",
        "decision"
    ]

    if df.shape[1] != len(expected_columns):
        raise ValueError(
            f"Expected 7 columns, but the dataset contains "
            f"{df.shape[1]} columns."
        )

    # Assign meaningful column names
    df.columns = expected_columns

    decision_column = "decision"

    cols_to_convert = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

    print("\nDataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Convert all values to numeric form
    df[cols_to_convert] = df[cols_to_convert].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df[decision_column] = pd.to_numeric(
        df[decision_column],
        errors="coerce"
    )

    # Replace invalid infinite values
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Stop if invalid or missing values are present
    if df.isnull().any().any():

        invalid_rows = df[
            df.isnull().any(axis=1)
        ]

        print("\nRows containing invalid values:")
        print(invalid_rows)

        raise ValueError(
            "The processed Car Evaluation dataset contains "
            "missing or non-numeric values."
        )

    # Processed values are integer encoded
    df = df.astype(int)

    decision_values = df[decision_column].values

    total_objects = len(df)

    # Ordered Car Evaluation decision classes
    decision_classes = [1, 2, 3, 4]

    available_classes = sorted(
        np.unique(decision_values)
    )

    print(f"\nAvailable decision classes: {available_classes}")

    if available_classes != decision_classes:
        raise ValueError(
            f"Expected decision classes {decision_classes}, "
            f"but found {available_classes}."
        )

    print("\nDecision-class distribution:")
    print(
        df[decision_column]
        .value_counts()
        .sort_index()
    )

    print("\nFirst five processed records:")
    print(df.head())

    # ===============================================================
    # Original categorical labels
    # ===============================================================
    value_mappings = {
        "buying": {
            1: "v-high",
            2: "high",
            3: "med",
            4: "low"
        },
        "maint": {
            1: "v-high",
            2: "high",
            3: "med",
            4: "low"
        },
        "doors": {
            1: "2",
            2: "3",
            3: "4",
            4: "5-more"
        },
        "persons": {
            1: "2",
            2: "4",
            3: "more"
        },
        "lug_boot": {
            1: "small",
            2: "med",
            3: "big"
        },
        "safety": {
            1: "low",
            2: "med",
            3: "high"
        }
    }

    decision_mapping = {
        1: "unacc",
        2: "acc",
        3: "good",
        4: "v-good"
    }

    # Minimum and maximum encoded values for each attribute
    attribute_min_values = {
        attribute: min(mapping.keys())
        for attribute, mapping in value_mappings.items()
    }

    attribute_max_values = {
        attribute: max(mapping.keys())
        for attribute, mapping in value_mappings.items()
    }

    # Containers for approximations
    lower_approx = {}
    upper_approx = {}

    start_time = time.time()
    df_values = df[cols_to_convert].values
    total_comparisons = 0

    # ===============================================================
    # Step 2: Compute Classic DRSA Approximations
    # ===============================================================

    # ===============================================================
    # Downward class unions
    # Cl_t^<= = {x : decision(x) <= t}
    # ===============================================================
    print("\n--- Downward Approximations ---")

    for decision_class in decision_classes:

        k_mask = decision_values <= decision_class

        k_indices = np.where(k_mask)[0]
        k = df_values[k_mask]

        # Classic DRSA compares class-union objects with all objects
        s = df_values

        num_objects_k = len(k)

        final_LA = set()
        final_UA = set()

        if num_objects_k < total_objects:

            comparisons_for_class = 0
            num_objects_s = len(s)

            for i in range(num_objects_k):

                k_row = k[i]
                res = set()

                for j in range(num_objects_s):

                    s_row = s[j]
                    valid = True

                    for attribute_index in range(k_row.size):

                        comparisons_for_class += 1
                        total_comparisons += 1

                        # Check whether k[i] dominates s[j]
                        if (
                            k_row[attribute_index]
                            < s_row[attribute_index]
                        ):
                            valid = False

                        # No early termination in Classic DRSA

                    if valid:
                        res.add(j)

                final_UA.update(res)

                if res.issubset(set(k_indices)):
                    final_LA.update(res)

            print(f"Attribute comparisons for class {decision_class}: {comparisons_for_class}")

            lower_approx[
                f"down_{decision_class}"
            ] = np.array(
                sorted(final_LA),
                dtype=int
            )

            upper_approx[
                f"down_{decision_class}"
            ] = np.array(
                sorted(final_UA),
                dtype=int
            )

            print(
                f"[Down] Class {decision_class} "
                f"({decision_mapping[decision_class]}): "
                f"LA={len(final_LA)}, "
                f"UA={len(final_UA)}"
            )

        else:

            # Highest downward union contains all objects
            lower_approx[
                f"down_{decision_class}"
            ] = np.array(
                sorted(k_indices),
                dtype=int
            )

            upper_approx[
                f"down_{decision_class}"
            ] = np.array(
                sorted(k_indices),
                dtype=int
            )

            print(
                f"[Down] Class {decision_class} "
                f"({decision_mapping[decision_class]}): "
                f"LA={len(k_indices)}, "
                f"UA={len(k_indices)}"
            )

    # ===============================================================
    # Upward class unions
    # Cl_t^>= = {x : decision(x) >= t}
    # ===============================================================
    print("\n--- Upward Approximations ---")

    for decision_class in decision_classes:

        k_mask = decision_values >= decision_class

        k_indices = np.where(k_mask)[0]
        k = df_values[k_mask]

        s = df_values

        num_objects_k = len(k)

        final_LA = set()
        final_UA = set()

        if num_objects_k < total_objects:

            comparisons_for_class = 0
            num_objects_s = len(s)

            for i in range(num_objects_k):

                k_row = k[i]
                res = set()

                for j in range(num_objects_s):

                    s_row = s[j]
                    valid = True

                    for attribute_index in range(k_row.size):

                        comparisons_for_class += 1
                        total_comparisons += 1

                        # Check whether s[j] dominates k[i]
                        if (
                            s_row[attribute_index]
                            < k_row[attribute_index]
                        ):
                            valid = False

                        # No early termination in Classic DRSA

                    if valid:
                        res.add(j)

                final_UA.update(res)

                if res.issubset(set(k_indices)):
                    final_LA.update(res)

            print(f"Attribute comparisons for class {decision_class}: {comparisons_for_class}")

            lower_approx[
                f"up_{decision_class}"
            ] = np.array(
                sorted(final_LA),
                dtype=int
            )

            upper_approx[
                f"up_{decision_class}"
            ] = np.array(
                sorted(final_UA),
                dtype=int
            )

            print(
                f"[Up] Class {decision_class} "
                f"({decision_mapping[decision_class]}): "
                f"LA={len(final_LA)}, "
                f"UA={len(final_UA)}"
            )

        else:

            # Lowest upward union contains all objects
            lower_approx[
                f"up_{decision_class}"
            ] = np.array(
                sorted(k_indices),
                dtype=int
            )

            upper_approx[
                f"up_{decision_class}"
            ] = np.array(
                sorted(k_indices),
                dtype=int
            )

            print(
                f"[Up] Class {decision_class} "
                f"({decision_mapping[decision_class]}): "
                f"LA={len(k_indices)}, "
                f"UA={len(k_indices)}"
            )

    approximation_time = time.time() - start_time

    print(
        f"\nTotal attribute comparisons: "
        f"{total_comparisons}"
    )

    print(
        f"Approximation time: "
        f"{approximation_time:.6f} seconds"
    )

    # ===============================================================
    # Step 3: Sequential-Covering Rule Induction
    # ===============================================================
    print(
        "\n--- Rule Induction from Lower Approximations ---"
    )

    X = df[cols_to_convert].values
    y = decision_values

    all_rules = []


    def covers_objects(X, conditions):
        """
        Return a Boolean mask indicating which objects satisfy
        all rule conditions.
        """

        mask = np.ones(
            len(X),
            dtype=bool
        )

        for attr_idx, operator, value in conditions:

            if operator == "<=":
                mask &= X[:, attr_idx] <= value

            elif operator == ">=":
                mask &= X[:, attr_idx] >= value

            elif operator == "=":
                mask &= X[:, attr_idx] == value

            else:
                raise ValueError(
                    f"Unsupported operator: {operator}"
                )

        return mask


    def get_original_value(
            attribute_name,
            numerical_value
    ):
        """
        Convert an encoded value to its original categorical label.
        """

        numerical_value = int(numerical_value)

        return value_mappings.get(
            attribute_name,
            {}
        ).get(
            numerical_value,
            str(numerical_value)
        )


    def simplify_operator(
            attribute_name,
            operator,
            numerical_value
    ):
        """
        Simplify boundary conditions.

        Examples:
            buying >= low  becomes buying = low
            safety >= high becomes safety = high
            buying <= v-high becomes buying = v-high
            safety <= low becomes safety = low
        """

        numerical_value = int(numerical_value)

        minimum_value = attribute_min_values[
            attribute_name
        ]

        maximum_value = attribute_max_values[
            attribute_name
        ]

        if (
            operator == ">="
            and numerical_value == maximum_value
        ):
            return "="

        if (
            operator == "<="
            and numerical_value == minimum_value
        ):
            return "="

        return operator


    def format_conditions(
            conditions,
            attribute_names
    ):
        """
        Convert numeric rule conditions into readable conditions
        using original Car Evaluation values.
        """

        formatted_conditions = []

        for attr_idx, operator, value in conditions:

            attribute_name = attribute_names[
                attr_idx
            ]

            readable_operator = simplify_operator(
                attribute_name,
                operator,
                value
            )

            original_value = get_original_value(
                attribute_name,
                value
            )

            formatted_conditions.append(
                f"{attribute_name} "
                f"{readable_operator} "
                f"{original_value}"
            )

        return " AND ".join(
            formatted_conditions
        )


    def format_numeric_conditions(
            conditions,
            attribute_names
    ):
        """
        Create a numeric version of the rule for verification.
        """

        return " AND ".join(
            [
                f"{attribute_names[attr_idx]} "
                f"{operator} {int(value)}"
                for attr_idx, operator, value
                in conditions
            ]
        )


    def induce_rules(
            X,
            y,
            lower_indices,
            class_val,
            direction,
            attr_names,
            max_rules=3
    ):
        """
        Sequential-covering rule induction.

        Rules are induced only from lower-approximation objects.
        A rule is accepted only if it does not cover an object
        outside the target decision-class union.
        """

        lower_indices = np.asarray(
            lower_indices,
            dtype=int
        )

        if len(lower_indices) == 0:
            return []

        decision_label = decision_mapping[
            int(class_val)
        ]

        if direction == "down":

            target_mask = y <= class_val
            decision_operator = "<="
            condition_operator = "<="

        elif direction == "up":

            target_mask = y >= class_val
            decision_operator = ">="
            condition_operator = ">="

        else:

            raise ValueError(
                "Direction must be either 'down' or 'up'."
            )

        # Simplify decision boundary conditions
        if (
            decision_operator == ">="
            and class_val == max(decision_classes)
        ):
            readable_decision_operator = "="

        elif (
            decision_operator == "<="
            and class_val == min(decision_classes)
        ):
            readable_decision_operator = "="

        else:
            readable_decision_operator = (
                decision_operator
            )

        decision_text = (
            f"{decision_column} "
            f"{readable_decision_operator} "
            f"{decision_label}"
        )

        target_set = set(
            np.where(target_mask)[0]
        )

        lower_set = set(lower_indices)
        uncovered = set(lower_indices)

        rules = []

        while uncovered and len(rules) < max_rules:

            current_conditions = []

            current_covered = set(
                range(len(X))
            )

            while True:

                best_condition = None
                best_score = -np.inf
                best_covered = None

                for attr_idx in range(X.shape[1]):

                    candidate_values = sorted(
                        np.unique(
                            X[
                                list(uncovered),
                                attr_idx
                            ]
                        )
                    )

                    for value in candidate_values:

                        candidate = (
                            attr_idx,
                            condition_operator,
                            value
                        )

                        if candidate in current_conditions:
                            continue

                        trial_conditions = (
                            current_conditions
                            + [candidate]
                        )

                        covered_mask = covers_objects(
                            X,
                            trial_conditions
                        )

                        covered = set(
                            np.where(covered_mask)[0]
                        )

                        covered_lower = (
                            covered & uncovered
                        )

                        covered_wrong = (
                            covered - target_set
                        )

                        if len(covered_lower) == 0:
                            continue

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

                current_conditions.append(
                    best_condition
                )

                current_covered = best_covered

                wrong_covered = (
                    current_covered - target_set
                )

                if len(wrong_covered) == 0:
                    break

                if len(current_conditions) >= X.shape[1]:
                    break

            # Accept only consistent rules
            if len(current_covered - target_set) != 0:
                break

            covered_lower = (
                current_covered & uncovered
            )

            if len(covered_lower) == 0:
                break

            # =======================================================
            # Condition minimization
            # =======================================================
            minimized = current_conditions.copy()

            changed = True

            while changed:

                changed = False

                for condition in minimized.copy():

                    trial_conditions = [
                        c
                        for c in minimized
                        if c != condition
                    ]

                    if len(trial_conditions) == 0:
                        continue

                    trial_covered = set(
                        np.where(
                            covers_objects(
                                X,
                                trial_conditions
                            )
                        )[0]
                    )

                    wrong_covered = (
                        trial_covered - target_set
                    )

                    still_covers = (
                        trial_covered & covered_lower
                    )

                    if (
                        len(wrong_covered) == 0
                        and len(still_covers) > 0
                    ):

                        minimized = trial_conditions
                        changed = True
                        break

            final_covered = set(
                np.where(
                    covers_objects(
                        X,
                        minimized
                    )
                )[0]
            )

            readable_condition_text = format_conditions(
                minimized,
                attr_names
            )

            numeric_condition_text = (
                format_numeric_conditions(
                    minimized,
                    attr_names
                )
            )

            rule_text = (
                f"IF {readable_condition_text} "
                f"THEN {decision_text}"
            )

            numeric_rule_text = (
                f"IF {numeric_condition_text} "
                f"THEN {decision_column} "
                f"{decision_operator} {class_val}"
            )

            rules.append({
                "rule": rule_text,
                "numeric_rule": numeric_rule_text,
                "support": len(
                    final_covered & lower_set
                ),
                "coverage": len(
                    final_covered & target_set
                ),
                "conditions": len(minimized),
                "direction": direction,
                "class_val": int(class_val),
                "class_label": decision_label
            })

            # Sequential covering
            uncovered -= covered_lower

        return rules


    # ===============================================================
    # Step 4: Generate rules from lower approximations
    # ===============================================================
    key_order = (
        [f"down_{c}" for c in decision_classes]
        + [f"up_{c}" for c in decision_classes]
    )

    for key in key_order:

        if key not in lower_approx:
            continue

        indices = lower_approx[key]

        if len(indices) == 0:
            continue

        direction = (
            "down"
            if key.startswith("down")
            else "up"
        )

        class_val = int(
            key.split("_")[1]
        )

        generated_rules = induce_rules(
            X=X,
            y=y,
            lower_indices=indices,
            class_val=class_val,
            direction=direction,
            attr_names=cols_to_convert,
            max_rules=3
        )

        all_rules.extend(
            generated_rules
        )

    # ===============================================================
    # Step 5: Display generated rules
    # ===============================================================
    print(
        f"\nTotal representative rules generated: "
        f"{len(all_rules)}"
    )

    for rule_number, rule in enumerate(
            all_rules,
            start=1
    ):

        print(
            f"\nRule {rule_number}: "
            f"{rule['rule']}"
        )

        print(
            f"  Numeric form: "
            f"{rule['numeric_rule']}"
        )

        print(
            f"  Support in lower approximation: "
            f"{rule['support']}"
        )

        print(
            f"  Covered target objects: "
            f"{rule['coverage']}"
        )

        print(
            f"  Number of conditions: "
            f"{rule['conditions']}"
        )

        print(
            f"  Direction: "
            f"{rule['direction']}"
        )

        print(
            f"  Decision class: "
            f"{rule['class_label']}"
        )

    # ===============================================================
    # Step 6: Save generated rules
    # ===============================================================
    rules_output_path = output_dir / "car_drsa_readable_rules.csv"

    if len(all_rules) > 0:

        rules_df = pd.DataFrame(
            all_rules
        )

        rules_df.to_csv(
            rules_output_path,
            index=False
        )

        print(
            f"\nGenerated rules saved to:\n"
            f"{rules_output_path}"
        )

    else:

        print(
            "\nNo consistent representative rules were generated."
        )

    # ===============================================================
    # Final execution time
    # ===============================================================
    end_time = time.time()

    print(
        f"\nTotal execution time: "
        f"{end_time - start_time:.6f} seconds"
    )
    return lower_approx, upper_approx, all_rules, total_comparisons, approximation_time

def run_fgda(dataset_path, output_dir, header):
    print(
        "Fine Grain: Car Evaluation "
        "(Generalized Rules with Readable Categorical Values)"
    )

    # ===============================================================
    # Step 1: Load the processed Car Evaluation dataset
    # ===============================================================
    input_path = dataset_path

    df_original = pd.read_csv(input_path, header=header)

    # The processed file must contain:
    # six conditional attributes and one decision attribute.
    expected_columns = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety",
        "decision"
    ]

    if df_original.shape[1] != len(expected_columns):
        raise ValueError(
            f"Expected 7 columns, but the dataset contains "
            f"{df_original.shape[1]} columns."
        )

    # Assign the original Car Evaluation attribute names
    df_original.columns = expected_columns

    decision_column = "decision"

    cols_to_convert = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

    print("\nDataset loaded successfully.")
    print(f"Dataset shape: {df_original.shape}")
    print(f"Columns: {list(df_original.columns)}")
    print(f"Conditional attributes: {cols_to_convert}")
    print(f"Decision attribute: {decision_column}")

    # Convert all values to numeric form
    df_original[cols_to_convert] = (
        df_original[cols_to_convert]
        .apply(pd.to_numeric, errors="coerce")
    )

    df_original[decision_column] = pd.to_numeric(
        df_original[decision_column],
        errors="coerce"
    )

    # Replace infinite values with missing values
    df_original = df_original.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Check for invalid values
    if df_original.isnull().any().any():

        invalid_rows = df_original[
            df_original.isnull().any(axis=1)
        ]

        print("\nRows containing invalid values:")
        print(invalid_rows)

        raise ValueError(
            "The processed Car Evaluation dataset contains "
            "missing or non-numeric values."
        )

    # The processed dataset contains integer-coded values
    df_original = df_original.astype(int)

    decision_values = df_original[decision_column].values

    # Ordered decision classes
    decision_classes = [1, 2, 3, 4]

    available_classes = sorted(
        np.unique(decision_values)
    )

    print(f"\nAvailable decision classes: {available_classes}")

    if available_classes != decision_classes:
        raise ValueError(
            f"Expected decision classes {decision_classes}, "
            f"but found {available_classes}."
        )

    print("\nDecision-class distribution:")
    print(
        df_original[decision_column]
        .value_counts()
        .sort_index()
    )

    print("\nFirst five processed records:")
    print(df_original.head())

    # ===============================================================
    # Original categorical value mappings
    # ===============================================================
    value_mappings = {
        "buying": {
            1: "v-high",
            2: "high",
            3: "med",
            4: "low"
        },
        "maint": {
            1: "v-high",
            2: "high",
            3: "med",
            4: "low"
        },
        "doors": {
            1: "2",
            2: "3",
            3: "4",
            4: "5-more"
        },
        "persons": {
            1: "2",
            2: "4",
            3: "more"
        },
        "lug_boot": {
            1: "small",
            2: "med",
            3: "big"
        },
        "safety": {
            1: "low",
            2: "med",
            3: "high"
        }
    }

    decision_mapping = {
        1: "unacc",
        2: "acc",
        3: "good",
        4: "v-good"
    }

    # Minimum and maximum encoded values for each attribute
    attribute_min_values = {
        attribute_name: min(mapping.keys())
        for attribute_name, mapping in value_mappings.items()
    }

    attribute_max_values = {
        attribute_name: max(mapping.keys())
        for attribute_name, mapping in value_mappings.items()
    }

    # Keep a separate copy for FGDA normalization
    df_norm = df_original.copy()

    # ===============================================================
    # Step 2: Fine-Grain Dominance Approximation
    # ===============================================================
    start_time = time.time()

    df_norm[cols_to_convert] = (
        (df_norm[cols_to_convert] - df_norm[cols_to_convert].min()) /
        (df_norm[cols_to_convert].max() - df_norm[cols_to_convert].min())
    )
    df_values = df_norm[cols_to_convert].values
    num_classes = len(np.unique(decision_values))
    total_comparisons = 0
    lower_approx = {}
    upper_approx = {}

    print("\n--- Downward Approximations ---")
    for decision_class in decision_classes:
        k_mask = decision_values <= decision_class
        k = df_values[k_mask]
        k_indices = np.where(k_mask)[0]
        res_low = k.copy()
        res_up = k.copy()
        k_indices_l = k_indices.copy()
        k_indices_u = k_indices.copy()
        num_objects_k = len(k)
        s = df_values[~k_mask]
        s_indices = np.where(~k_mask)[0]
        num_objects_s = len(s)
        comparisons_for_class = 0
        if num_objects_k > 0 and num_objects_s > 0:
            to_remove = np.zeros(num_objects_k, dtype=bool)
            to_add = np.zeros(num_objects_s, dtype=bool)
            for i in range(num_objects_k):
                k_row = k[i]
                k_sorted_indices = np.argsort(k_row).tolist()
                for j in range(num_objects_s):
                    s_row = s[j]
                    all_attributes_valid = True
                    for attribute_index in k_sorted_indices:
                        comparisons_for_class += 1
                        total_comparisons += 1
                        if k_row[attribute_index] < s_row[attribute_index]:
                            all_attributes_valid = False
                            break
                    if all_attributes_valid:
                        to_add[j] = True
                        to_remove[i] = True
            res_up = np.vstack([res_up, s[to_add]])
            k_indices_u = np.concatenate([k_indices_u, np.where(~k_mask)[0][to_add]])
            res_low = res_low[~to_remove]
            k_indices_l = k_indices_l[~to_remove]
        lower_approx[f"down_{decision_class}"] = k_indices_l
        upper_approx[f"down_{decision_class}"] = k_indices_u
        print(f"Class {decision_class}: K={num_objects_k}, S={num_objects_s}, comparisons={comparisons_for_class}, LA={len(res_low)}, UA={len(res_up)}")


    print("\n--- Upward Approximations ---")
    for decision_class in decision_classes:
        k_mask = decision_values >= decision_class
        k = df_values[k_mask]
        k_indices = np.where(k_mask)[0]
        res_low = k.copy()
        res_up = k.copy()
        k_indices_l = k_indices.copy()
        k_indices_u = k_indices.copy()
        num_objects_k = len(k)
        s = df_values[~k_mask]
        s_indices = np.where(~k_mask)[0]
        num_objects_s = len(s)
        comparisons_for_class = 0
        if num_objects_k > 0 and num_objects_s > 0:
            to_remove = np.zeros(num_objects_k, dtype=bool)
            to_add = np.zeros(num_objects_s, dtype=bool)
            for i in range(num_objects_k):
                k_row = k[i]
                k_sorted_indices = np.argsort(k_row)[::-1].tolist()
                for j in range(num_objects_s):
                    s_row = s[j]
                    all_attributes_valid = True
                    for attribute_index in k_sorted_indices:
                        comparisons_for_class += 1
                        total_comparisons += 1
                        if s_row[attribute_index] < k_row[attribute_index]:
                            all_attributes_valid = False
                            break
                    if all_attributes_valid:
                        to_add[j] = True
                        to_remove[i] = True
            res_up = np.vstack([res_up, s[to_add]])
            k_indices_u = np.concatenate([k_indices_u, np.where(~k_mask)[0][to_add]])
            res_low = res_low[~to_remove]
            k_indices_l = k_indices_l[~to_remove]
        lower_approx[f"up_{decision_class}"] = k_indices_l
        upper_approx[f"up_{decision_class}"] = k_indices_u
        print(f"Class {decision_class}: K={num_objects_k}, S={num_objects_s}, comparisons={comparisons_for_class}, LA={len(res_low)}, UA={len(res_up)}")

    approximation_time = time.time() - start_time

    print(
        f"\nTotal attribute comparisons: "
        f"{total_comparisons}"
    )

    print(
        f"Approximation time: "
        f"{approximation_time:.6f} seconds"
    )

    # ===============================================================
    # Step 3: Sequential-covering rule induction
    # ===============================================================
    print(
        "\n--- Rule Induction from Lower Approximations ---"
    )

    # Use original processed values for rule generation.
    # The normalized values are used only for FGDA approximation.
    X = df_original[cols_to_convert].values
    y = decision_values

    all_rules = []


    def covers_objects(X, conditions):
        """
        Return a Boolean mask indicating which objects satisfy
        all conditions in a rule.
        """

        mask = np.ones(
            len(X),
            dtype=bool
        )

        for attr_idx, operator, value in conditions:

            if operator == "<=":
                mask &= X[:, attr_idx] <= value

            elif operator == ">=":
                mask &= X[:, attr_idx] >= value

            elif operator == "=":
                mask &= X[:, attr_idx] == value

            else:
                raise ValueError(
                    f"Unsupported operator: {operator}"
                )

        return mask


    def get_original_value(
            attribute_name,
            numerical_value
    ):
        """
        Convert an encoded value to its original categorical label.
        """

        numerical_value = int(numerical_value)

        return value_mappings.get(
            attribute_name,
            {}
        ).get(
            numerical_value,
            str(numerical_value)
        )


    def simplify_operator(
            attribute_name,
            operator,
            numerical_value
    ):
        """
        Simplify conditions at the minimum or maximum boundary.

        Examples:
            buying >= low becomes buying = low
            safety >= high becomes safety = high
            buying <= v-high becomes buying = v-high
            safety <= low becomes safety = low
        """

        numerical_value = int(numerical_value)

        minimum_value = attribute_min_values[
            attribute_name
        ]

        maximum_value = attribute_max_values[
            attribute_name
        ]

        if (
            operator == ">="
            and numerical_value == maximum_value
        ):
            return "="

        if (
            operator == "<="
            and numerical_value == minimum_value
        ):
            return "="

        return operator


    def format_conditions(
            conditions,
            attribute_names
    ):
        """
        Convert numerical conditions into readable conditions
        containing original Car Evaluation values.
        """

        formatted_conditions = []

        for attr_idx, operator, value in conditions:

            attribute_name = attribute_names[
                attr_idx
            ]

            readable_operator = simplify_operator(
                attribute_name,
                operator,
                value
            )

            original_value = get_original_value(
                attribute_name,
                value
            )

            formatted_conditions.append(
                f"{attribute_name} "
                f"{readable_operator} "
                f"{original_value}"
            )

        return " AND ".join(
            formatted_conditions
        )


    def format_numeric_conditions(
            conditions,
            attribute_names
    ):
        """
        Create a numeric version of the condition part
        for verification.
        """

        return " AND ".join(
            [
                f"{attribute_names[attr_idx]} "
                f"{operator} {int(value)}"
                for attr_idx, operator, value
                in conditions
            ]
        )


    def induce_rules(
            X,
            y,
            lower_indices,
            class_val,
            direction,
            attr_names,
            max_rules=3
    ):
        """
        Sequential-covering rule induction.

        Rules are induced only from lower-approximation objects.
        A rule is accepted only if it does not cover objects
        outside the target decision-class union.
        """

        lower_indices = np.asarray(
            lower_indices,
            dtype=int
        )

        if len(lower_indices) == 0:
            return []

        decision_label = decision_mapping[
            int(class_val)
        ]

        if direction == "down":

            target_mask = y <= class_val
            condition_operator = "<="
            decision_operator = "<="

        elif direction == "up":

            target_mask = y >= class_val
            condition_operator = ">="
            decision_operator = ">="

        else:

            raise ValueError(
                "Direction must be either 'down' or 'up'."
            )

        # Simplify decision conditions at boundary classes
        if (
            decision_operator == ">="
            and class_val == max(decision_classes)
        ):
            readable_decision_operator = "="

        elif (
            decision_operator == "<="
            and class_val == min(decision_classes)
        ):
            readable_decision_operator = "="

        else:
            readable_decision_operator = (
                decision_operator
            )

        decision_text = (
            f"{decision_column} "
            f"{readable_decision_operator} "
            f"{decision_label}"
        )

        target_set = set(
            np.where(target_mask)[0]
        )

        lower_set = set(lower_indices)

        # Lower-approximation objects not yet covered
        uncovered = set(lower_indices)

        rules = []

        while uncovered and len(rules) < max_rules:

            current_conditions = []

            current_covered = set(
                range(len(X))
            )

            while True:

                best_condition = None
                best_score = -np.inf
                best_covered = None

                for attr_idx in range(X.shape[1]):

                    candidate_values = sorted(
                        np.unique(
                            X[
                                list(uncovered),
                                attr_idx
                            ]
                        )
                    )

                    for value in candidate_values:

                        candidate = (
                            attr_idx,
                            condition_operator,
                            value
                        )

                        # Avoid adding the same condition twice
                        if candidate in current_conditions:
                            continue

                        trial_conditions = (
                            current_conditions
                            + [candidate]
                        )

                        covered_mask = covers_objects(
                            X,
                            trial_conditions
                        )

                        covered = set(
                            np.where(covered_mask)[0]
                        )

                        covered_lower = (
                            covered & uncovered
                        )

                        covered_wrong = (
                            covered - target_set
                        )

                        if len(covered_lower) == 0:
                            continue

                        # Prefer rules that cover more lower-
                        # approximation objects and fewer wrong objects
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

                current_conditions.append(
                    best_condition
                )

                current_covered = best_covered

                wrong_covered = (
                    current_covered - target_set
                )

                # Stop when the rule becomes consistent
                if len(wrong_covered) == 0:
                    break

                # Safety limit
                if len(current_conditions) >= X.shape[1]:
                    break

            # Accept only consistent rules
            if len(current_covered - target_set) != 0:
                break

            covered_lower = (
                current_covered & uncovered
            )

            if len(covered_lower) == 0:
                break

            # =======================================================
            # Condition minimization
            # =======================================================
            minimized = current_conditions.copy()

            changed = True

            while changed:

                changed = False

                for condition in minimized.copy():

                    trial_conditions = [
                        candidate_condition
                        for candidate_condition in minimized
                        if candidate_condition != condition
                    ]

                    if len(trial_conditions) == 0:
                        continue

                    trial_covered = set(
                        np.where(
                            covers_objects(
                                X,
                                trial_conditions
                            )
                        )[0]
                    )

                    wrong_covered = (
                        trial_covered - target_set
                    )

                    still_covers = (
                        trial_covered & covered_lower
                    )

                    if (
                        len(wrong_covered) == 0
                        and len(still_covers) > 0
                    ):

                        minimized = trial_conditions
                        changed = True
                        break

            final_covered = set(
                np.where(
                    covers_objects(
                        X,
                        minimized
                    )
                )[0]
            )

            support = len(
                final_covered & lower_set
            )

            target_coverage = len(
                final_covered & target_set
            )

            readable_condition_text = format_conditions(
                minimized,
                attr_names
            )

            numeric_condition_text = (
                format_numeric_conditions(
                    minimized,
                    attr_names
                )
            )

            readable_rule_text = (
                f"IF {readable_condition_text} "
                f"THEN {decision_text}"
            )

            numeric_rule_text = (
                f"IF {numeric_condition_text} "
                f"THEN {decision_column} "
                f"{decision_operator} {class_val}"
            )

            rules.append({
                "rule": readable_rule_text,
                "numeric_rule": numeric_rule_text,
                "support": support,
                "coverage": target_coverage,
                "conditions": len(minimized),
                "direction": direction,
                "class_val": int(class_val),
                "class_label": decision_label
            })

            # Remove objects covered by the accepted rule
            uncovered -= covered_lower

        return rules


    # ===============================================================
    # Step 4: Generate rules from all lower approximations
    # ===============================================================
    key_order = (
        [f"down_{decision_class}"
         for decision_class in decision_classes]
        +
        [f"up_{decision_class}"
         for decision_class in decision_classes]
    )

    for key in key_order:

        if key not in lower_approx:
            continue

        lower_indices = lower_approx[key]

        if len(lower_indices) == 0:
            continue

        direction = (
            "down"
            if key.startswith("down")
            else "up"
        )

        class_val = int(
            key.split("_")[1]
        )

        generated_rules = induce_rules(
            X=X,
            y=y,
            lower_indices=lower_indices,
            class_val=class_val,
            direction=direction,
            attr_names=cols_to_convert,
            max_rules=3
        )

        all_rules.extend(
            generated_rules
        )

    # ===============================================================
    # Step 5: Display generated rules
    # ===============================================================
    print(
        f"\nTotal representative rules generated: "
        f"{len(all_rules)}"
    )

    for rule_number, rule in enumerate(
            all_rules,
            start=1
    ):

        print(
            f"\nRule {rule_number}: "
            f"{rule['rule']}"
        )

        print(
            f"  Numeric form: "
            f"{rule['numeric_rule']}"
        )

        print(
            f"  Support in lower approximation: "
            f"{rule['support']}"
        )

        print(
            f"  Covered target objects: "
            f"{rule['coverage']}"
        )

        print(
            f"  Number of conditions: "
            f"{rule['conditions']}"
        )

        print(
            f"  Direction: "
            f"{rule['direction']}"
        )

        print(
            f"  Decision class: "
            f"{rule['class_label']}"
        )

    # ===============================================================
    # Step 6: Save rules to CSV
    # ===============================================================
    rules_output_path = output_dir / "car_fgda_readable_rules.csv"

    if len(all_rules) > 0:

        rules_df = pd.DataFrame(
            all_rules
        )

        rules_df.to_csv(
            rules_output_path,
            index=False
        )

        print(
            f"\nGenerated FGDA rules saved to:\n"
            f"{rules_output_path}"
        )

    else:

        print(
            "\nNo consistent representative rules were generated."
        )

    # ===============================================================
    # Final execution time
    # ===============================================================
    total_execution_time = time.time() - start_time

    print(
        f"\nTotal execution time: "
        f"{total_execution_time:.6f} seconds"
    )
    return lower_approx, upper_approx, all_rules, total_comparisons, approximation_time

def validate(drsa, fgda):
    passed = True
    for index, label in [(0, "Lower"), (1, "Upper")]:
        print(f"\n{label} approximation validation")
        a, b = drsa[index], fgda[index]
        for key in sorted(set(a) | set(b)):
            x, y = set(a.get(key, [])), set(b.get(key, []))
            ok = key in a and key in b and x == y
            passed &= ok
            print(f"{key}: DRSA={len(x)}, FGDA={len(y)}, Identical={ok}")
            if not ok:
                print("Only DRSA:", sorted(x-y), "Only FGDA:", sorted(y-x))
    fields = ("rule", "numeric_rule", "support", "coverage", "conditions", "direction", "class_val", "class_label")
    def signatures(rules):
        return Counter(tuple(r[f] for f in fields) for r in rules)
    a, b = signatures(drsa[2]), signatures(fgda[2])
    ok = a == b
    passed &= ok
    print(f"\nRules: DRSA={len(drsa[2])}, FGDA={len(fgda[2])}, Identical={ok}")
    for sig in sorted(a.keys() | b.keys()):
        print(f"{sig[0]} | support={sig[2]} | coverage={sig[3]} | identical={a[sig] == b[sig]}")
    if not ok:
        print("Only DRSA:", a-b, "Only FGDA:", b-a)
    print(f"\nAttribute comparisons: DRSA={drsa[3]:,}; FGDA={fgda[3]:,}")
    print(f"Approximation time: DRSA={drsa[4]:.6f}s; FGDA={fgda[4]:.6f}s")
    print("VALIDATION PASSED" if passed else "VALIDATION FAILED")
    return passed

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_PATH = BASE_DIR / "Dataset" / "car" / "car_processed.csv"

    parser.add_argument("--dataset", type=Path, default=DATA_PATH)

    parser.add_argument("--has-header", action="store_true", help="Use if CSV contains a header row")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or args.dataset.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    header = 0 if args.has_header else None
    drsa = run_drsa(args.dataset, output_dir, header)
    fgda = run_fgda(args.dataset, output_dir, header)
    raise SystemExit(0 if validate(drsa, fgda) else 1)
