"""Mushroom: preference encoding, classical DRSA, index-based FGDA and rule validation."""
import argparse
import json
import time
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from pathlib import Path

# Relative dataset path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Dataset" / "mushroom" / "processed_mushroom_preference.csv"

# Load dataset
df = pd.read_csv(DATA_PATH, header=None)
ATTRIBUTES = "cap_shape cap_surface cap_color bruises odor gill_attachment gill_spacing gill_size gill_color stalk_shape stalk_surface_above_ring stalk_surface_below_ring stalk_color_above_ring stalk_color_below_ring veil_type veil_color ring_number ring_type spore_print_color population habitat".split()
RAW_COLUMNS = list(range(1,11)) + list(range(12,23))
LABELS = {0: "poisonous", 1: "edible"}
# Original category codes and readable labels, in corresponding order.
CATEGORY_SPECS = [
("bcxfks", "bell conical convex flat knobbed sunken"),
("fgys", "fibrous grooves scaly smooth"),
("nbcgrpuewy", "brown buff cinnamon gray green pink purple red white yellow"),
("tf", "yes no"),
("alcyfmnps", "almond anise creosote fishy foul musty none pungent spicy"),
("adfn", "attached descending free notched"),
("cwd", "close crowded distant"),
("bn", "broad narrow"),
("knbhgropuewy", "black brown buff chocolate gray green orange pink purple red white yellow"),
("et", "enlarging tapering"),
("fyks", "fibrous scaly silky smooth"),
("fyks", "fibrous scaly silky smooth"),
("nbcgop ewy".replace(" ",""), "brown buff cinnamon gray orange pink red white yellow"),
("nbcgop ewy".replace(" ",""), "brown buff cinnamon gray orange pink red white yellow"),
("pu", "partial universal"),
("nowy", "brown orange white yellow"),
("not", "none one two"),
("ceflnpsz", "cobwebby evanescent flaring large none pendant sheathing zone"),
("knbhrouwy", "black brown buff chocolate green orange purple white yellow"),
("acnsvy", "abundant clustered numerous scattered several solitary"),
("glmpuwd", "grasses leaves meadows paths urban waste woods"),
]
CATEGORY_LABELS = {a: dict(zip(codes, names.split())) for a,(codes,names) in zip(ATTRIBUTES,CATEGORY_SPECS)}

def prepare(raw_path, output):
    raw = pd.read_csv(raw_path, header=None)
    if raw.shape[1] != 23:
        raise ValueError("Expected 23 raw columns")
    decision = raw[0].map({"e":1,"p":0})
    if decision.isna().any():
        raise ValueError("Unknown decision value")
    processed = pd.DataFrame(index=raw.index)
    mappings, ratios = {}, {}
    for col, attr in zip(RAW_COLUMNS, ATTRIBUTES):
        ratio = pd.DataFrame({"category":raw[col],"decision":decision}).groupby("category")["decision"].mean()
        order = pd.DataFrame({"category":ratio.index,"edible_ratio":ratio.values}).sort_values(["edible_ratio","category"],kind="stable")
        mapping = {str(c):i+1 for i,c in enumerate(order["category"])}
        processed[attr] = raw[col].map(mapping)
        mappings[attr] = mapping
        ratios[attr] = {str(c):float(v) for c,v in ratio.items()}
        print(attr, mapping)
    processed["decision"] = decision
    if processed.isna().any().any():
        raise ValueError("Unmapped values")
    processed = processed.astype(int)
    output.mkdir(parents=True,exist_ok=True)
    path = output / "processed_mushroom_preference.csv"
    # Do not silently overwrite a different benchmark encoding.
    if path.exists():
        existing = pd.read_csv(path,header=None)
        if not np.array_equal(existing.to_numpy(),processed.to_numpy()):
            raise ValueError(f"Existing benchmark encoding differs: {path}. Use a separate --output-dir to regenerate.")
    processed.to_csv(path,index=False,header=False)
    mapping_path = output / "mushroom_preference_mappings.json"
    mapping_path.write_text(json.dumps({"decision_mapping":{"e":1,"p":0},"attribute_mappings":mappings,"edible_ratios":ratios},indent=4),encoding="utf-8")
    df = pd.read_csv(path,header=None)
    df.columns = ATTRIBUTES + ["decision"]
    if not df.equals(processed):
        raise ValueError("Saved data differ from generated ranks")
    if sorted(df.decision.unique()) != [0,1]:
        raise ValueError("Expected classes 0 and 1")
    print("Objects:",len(df),"Attributes:",len(ATTRIBUTES),"Distribution:",df.decision.value_counts().sort_index().to_dict())
    return df, mappings

def run_drsa(df):
    print('DRSA: Mushroom (Generalized Rules with Original Values)')

    # ===============================================================
    # Step 1 – Load original data
    # ===============================================================
    df = df.copy()

    cols_to_convert = df.columns[:-1].tolist()

    df[cols_to_convert] = df[cols_to_convert].apply(pd.to_numeric, errors='coerce')

    start_time = time.time()
    decision_values = df[df.columns[-1]].values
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
    for decision_class in [0, 1]:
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
    for decision_class in [0, 1]:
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

    return lower_approx, upper_approx, total_comparisons

def run_fgda(df_original):
    print('Fine Grain: Mushroom (Generalized Rules with Original Values)')

    # ===============================================================
    # Step 1: Load original data
    # ===============================================================
    df_original = df_original.copy()

    cols_to_convert = df_original.columns[:-1].tolist()

    df_original[cols_to_convert] = df_original[cols_to_convert].apply(
        pd.to_numeric, errors='coerce'
    )


    decision_values = df_original[df_original.columns[-1]].values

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
    num_classes = len(np.unique(decision_values))
    total_comparisons = 0

    lower_approx = {}
    upper_approx = {}

    decision_classes = [0, 1]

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
            res_up_idx = np.concatenate([res_up_idx, np.where(~k_mask)[0][to_add]])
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
            res_up_idx = np.concatenate([res_up_idx, np.where(~k_mask)[0][to_add]])
            res_low_idx = res_low_idx[~to_remove]

        lower_approx[f"up_{decision_class}"] = res_low_idx
        upper_approx[f"up_{decision_class}"] = res_up_idx

        print(
            f"[Up] Class {decision_class}: "
            f"LA={len(res_low)}, UA={len(res_up)}, comparisons={comparisons_for_class}"
        )

    print(f"\nTotal comparisons: {total_comparisons}")
    print(f"Approximation Time: {time.time() - start_time:.6f} sec")

    return lower_approx, upper_approx, total_comparisons

def generate_rules(df, lower, mappings):
    X = df[ATTRIBUTES].to_numpy()
    y = df.decision.to_numpy()
    reverse = {a:{v:k for k,v in m.items()} for a,m in mappings.items()}
    def covers(conditions):
        mask = np.ones(len(X),dtype=bool)
        for a,op,v in conditions:
            if op == "<=": mask &= X[:,a] <= v
            elif op == ">=": mask &= X[:,a] >= v
            elif op == "=": mask &= X[:,a] == v
            else: raise ValueError(op)
        return set(np.where(mask)[0])
    all_rules = []
    for key in ["down_0","up_1"]:
        direction, cls = key.split("_")
        cls = int(cls)
        op = "<=" if direction == "down" else ">="
        target = set(np.where(y <= cls if direction == "down" else y >= cls)[0])
        lower_set = set(lower[key])
        uncovered = lower_set.copy()
        rules = []
        while uncovered and len(rules) < 3:
            conditions = []
            covered = set(range(len(X)))
            while True:
                best, best_score, best_covered = None, -np.inf, None
                for a in range(X.shape[1]):
                    for v in sorted(np.unique(X[list(uncovered),a])):
                        candidate = (a,op,v)
                        if candidate in conditions: continue
                        trial = conditions + [candidate]
                        cov = covers(trial)
                        good = cov & uncovered
                        if not good: continue
                        score = 100*len(good)-500*len(cov-target)-5*len(trial)-len(cov)
                        if score > best_score:
                            best,best_score,best_covered = candidate,score,cov
                if best is None: break
                conditions.append(best)
                covered = best_covered
                if not covered-target or len(conditions)>=X.shape[1]: break
            if covered-target: break
            covered_lower = covered & uncovered
            if not covered_lower: break
            minimized = conditions.copy()
            changed = True
            while changed:
                changed = False
                for condition in minimized.copy():
                    trial = [c for c in minimized if c != condition]
                    if not trial: continue
                    cov = covers(trial)
                    if not cov-target and cov & covered_lower:
                        minimized = trial
                        changed = True
                        break
            final = covers(minimized)
            readable, numeric = [], []
            for a,operator,v in minimized:
                attr = ATTRIBUTES[a]
                code = reverse[attr].get(int(v),str(v))
                label = CATEGORY_LABELS[attr].get(code,code)
                rop = "=" if (operator == ">=" and v == X[:,a].max()) or (operator == "<=" and v == X[:,a].min()) else operator
                readable.append(f"{attr} {rop} {label}")
                numeric.append(f"{attr} {operator} {int(v)}")
            rules.append(dict(rule="IF "+" AND ".join(readable)+f" THEN decision = {LABELS[cls]}",numeric_rule="IF "+" AND ".join(numeric)+f" THEN decision {op} {cls}",support=len(final & lower_set),coverage=len(final & target),conditions=len(minimized),direction=direction,class_val=cls,class_label=LABELS[cls]))
            uncovered -= covered_lower
        all_rules.extend(rules)
    return all_rules

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=DATA_PATH,help="Raw agaricus-lepiota.data")
    parser.add_argument("--output-dir",type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.dataset.parent
    df,mappings = prepare(args.dataset,output)
    dl,du,dc = run_drsa(df)
    fl,fu,fc = run_fgda(df)
    dr = generate_rules(df,dl,mappings)
    fr = generate_rules(df,fl,mappings)
    columns = ["rule","numeric_rule","support","coverage","conditions","direction","class_val","class_label"]
    for name,rules in [("drsa",dr),("fgda",fr)]:
        print(name.upper(),"representative rules:",len(rules))
        for r in rules: print(r)
        pd.DataFrame(rules,columns=columns).to_csv(output/f"mushroom_{name}_readable_rules.csv",index=False)
    ok = True
    for label,a,b in [("Lower",dl,fl),("Upper",du,fu)]:
        for key in ["down_0","down_1","up_0","up_1"]:
            x,z = set(a[key]),set(b[key])
            match = x==z
            ok &= match
            print(label,key,len(x),len(z),"Identical" if match else f"Different: DRSA-only={sorted(x-z)}, FGDA-only={sorted(z-x)}")
    rule_ok = Counter(tuple(r[c] for c in columns) for r in dr)==Counter(tuple(r[c] for c in columns) for r in fr)
    print("Rules identical:",rule_ok)
    print("DRSA comparisons:",dc,"FGDA comparisons:",fc)
    print("VALIDATION PASSED" if ok and rule_ok else "VALIDATION FAILED")
    if not ok or not rule_ok: raise SystemExit(1)

if __name__ == "__main__":
    main()
