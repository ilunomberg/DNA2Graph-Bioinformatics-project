"""Compare paired candidate predictions against the original whole-crop model."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from .evaluate import load_json, secondary, summarize
from .inputs import eligible, read_csv, write_json, write_rows
from .mask_data import file_hash


COLOR = ("#446ca0","#b05136")


def paired_predictions(benchmark, experiment, split, source):
    arrays = []
    for path in (benchmark/"efficientnet_b0",experiment/"efficientnet_b0"):
        tab = read_csv(path/f"{split}_predictions.csv")
        by_key = {row["key"]:row for row in tab}
        if len(tab)!=len(by_key) or set(by_key)!=set(source):
            raise ValueError(f"{path.name} predictions are not on the original {split} cohort")
        ordered = [by_key[key] for key in source]
        for row, original in zip(ordered,source.values()):
            if not eligible(row) or any(row[k]!=original[k] for k in (
                    "parent_id","sample","split","roi_name","expert_code","expert_label")):
                raise ValueError(f"Prediction metadata differs for {row['key']}")
        arrays.append(ordered)
    return arrays


def f1_macro(matrix):
    support = matrix.sum(-1)
    divisor = support+matrix.sum(-2)
    f1 = np.divide(2*np.diagonal(matrix,axis1=-2,axis2=-1),divisor,
                   out=np.zeros_like(divisor,dtype=float),where=divisor>0)
    observed = support>0
    return (f1*observed).sum(-1)/observed.sum(-1)


def bootstrap_delta(parent_ids, actual, left, right, categories):
    _, parent_group = np.unique(parent_ids,return_inverse=True)
    n = len(np.unique(parent_group))
    both = np.stack([np.bincount((parent_group*categories+actual)*categories+pred,minlength=n*categories**2)
                     for pred in (left,right)]).reshape((2,n,categories,categories))
    rng = np.random.default_rng(20261202)
    counts = rng.multinomial(n,[1/n]*n,3000)
    matrix = np.einsum("bn,knij->kbij",counts,both)
    samples = f1_macro(matrix)
    return {"resampling_unit":"parent TIFF, paired between arms","replicates":len(counts),
            "categories_in_each_draw":"All categories observed in that resample, same for both arms",
            "macro_f1_delta_95_percentile_interval":np.percentile(samples[1]-samples[0],[2.5,97.5]).tolist()}


def policy_table(results, selection, labels):
    overall, details = [], []
    for arm,subsets in results.items():
        validation = subsets["validation"][0]
        for policy in selection["policies"][arm]:
            cutoff = policy["score_strictly_greater_than"]
            protected = [row for row in validation if row["expert_code"]!="1"]
            if sum(float(row["score_1"])>cutoff for row in protected)!=policy["validation_protected_flagged"]:
                raise ValueError("Frozen threshold is inconsistent with validation predictions")
            for split,(rows, actual, _, scores) in subsets.items():
                flags = scores[:,0]>cutoff
                not_real = actual==0
                flagged_protected = int(np.sum(flags & ~not_real))
                flagged_not_real = int(np.sum(flags & not_real))
                fixed = {"arm":arm,"split":split,"target_validation_retention":policy["target_validation_retention"],
                         "score_strictly_greater_than":cutoff}
                overall.append({**fixed,"not_real_candidates":int(not_real.sum()),
                                "protected_candidates":int((~not_real).sum()),"not_real_flagged":flagged_not_real,
                                "not_real_flagged_fraction":flagged_not_real/int(not_real.sum()),
                                "protected_flagged":flagged_protected,
                                "protected_retention":1-flagged_protected/int((~not_real).sum()),
                                "all_flagged_fraction":float(flags.mean())})
                for label in labels:
                    same = actual==label["index"]
                    support = int(same.sum())
                    changed = int((same & flags).sum())
                    details.append({**fixed,"expert_label":label["category"],"support":support,
                                    "flagged":changed,"retained":support-changed,"retention":1-changed/support})
    return overall,details


def matched_retention(results, targets):
    """Describe the test score rankings at a shared review-error budget."""
    records = []
    for arm,subsets in results.items():
        _,actual,_,scores = subsets["test"]
        protected = actual!=0
        ordered = np.sort(scores[protected,0])[::-1]
        for target in targets:
            allowed = len(ordered)-int(np.ceil(target*len(ordered)))
            flags = scores[:,0]>ordered[allowed]
            records.append({"arm":arm,"test_retention_target":target,"allowed_protected_flags":allowed,
                            "protected_retained":int(np.sum(protected & ~flags)),
                            "protected_total":len(ordered),"not_real_flagged":int(np.sum(~protected & flags)),
                            "not_real_total":int(np.sum(~protected))})
    return records


def detail_sampling_results(out, manifest, results, labels):
    """Report where the detail view adds resolution to the whole-crop view."""
    windows = {r["key"]:r for r in read_csv(out/"detail_manifest.csv")}
    ratios = {}
    for row in manifest:
        detail = windows[row["key"]]
        whole_long = max(int(row["native_width"]),int(row["native_height"]))
        detail_long = max(int(detail["detail_x1"])-int(detail["detail_x0"]),
                          int(detail["detail_y1"])-int(detail["detail_y0"]))
        ratios[row["key"]] = .5*whole_long/detail_long
    median = float(np.median([ratios[row["key"]] for row in manifest if row["split"]=="train"]))
    records = []
    for arm,subsets in results.items():
        candidates = subsets["test"][0]
        bands = ((0.,1.,"No extra sampling"),(1.,median,"Up to train median"),(median,np.inf,"Above train median"))
        for low,high,band in bands:
            selected = [r for r in candidates if low<ratios[r["key"]]<=high]
            if not selected:
                continue
            summary,_,_,_ = summarize(selected,labels,arm,"test","all")
            records.append({**summary,"sampling_band":band,"training_median_ratio":median,
                            "not_real":sum(r["expert_code"]=="1" for r in selected)})
    write_rows(out/"detail_sampling_results.csv",records)


def plot(out, class_table, results, policy_rows, variant):
    figure,(recall,retention) = plt.subplots(1,2,figsize=(13.8,5.6),layout="constrained",
                                            gridspec_kw={"width_ratios":[1.,1.15]})
    test = [row for row in class_table if row["split"]=="test"]
    y = np.arange(len(test))
    if variant=="multiscale":
        display_names = ("Whole + 384","Whole + 384 + 1,536")
    elif variant=="mask_only":
        display_names = ("Whole grayscale crop","Trace mask only")
    elif variant=="oversampling":
        display_names = ("Original sampling", "Class-aware oversampling")
    else:
        display_names = ("Whole crop",f"Whole crop + {variant}")
    for i,(arm, display, color) in enumerate(zip(results,display_names,COLOR)):
        recall.barh(y+(.35*i-.175),[100*r[f"{arm}_recall"] for r in test],height=.32,label=display,color=color)
        _,actual,_,score = results[arm]["test"]
        lost,found,_ = roc_curve(actual==0,score[:,0])
        retention.step(100*(1-lost),100*found,where="pre",color=color,label=display)
        for row in policy_rows:
            if row["arm"]==arm and row["split"]=="test":
                marker = "o" if row["target_validation_retention"]==.95 else "s"
                retention.scatter(100*row["protected_retention"],100*row["not_real_flagged_fraction"],
                                  color=color,marker=marker,zorder=3,s=34)
    recall.set(yticks=y,yticklabels=[f"{r['category']} ({r['support']})" for r in test],xlim=(0,100),
               xlabel="Recall (%)",title="Held-out recall by expert category")
    recall.invert_yaxis()
    recall.legend(loc="lower right",frameon=False)
    retention.set(xlim=(90,100.15),ylim=(0,105),xlabel="Other expert categories retained (%)",
                  ylabel="Not-real candidates flagged (%)",title="Tradeoff at high retention",
                  xticks=[90,92,94,96,98,100])
    retention.legend(loc="lower left",frameon=False)
    retention.text(.98,.04,"● 95% validation target   ■ 99% validation target",
                   ha="right",transform=retention.transAxes,color="#495363",fontsize=9)
    for axis in (recall,retention):
        axis.grid(alpha=.22)
        axis.set_axisbelow(True)
    title = "EfficientNet-B0 · "+" vs. ".join(display_names)
    figure.suptitle(title,fontsize=15)
    figure.savefig(out/f"{variant}_effect.png",dpi=150)
    plt.close(figure)


def bubble_review(results, labels):
    bubble, = [label["index"] for label in labels if label["category"] == "Bubble"]
    table = []
    for arm, subsets in results.items():
        for split, (rows, actual, predicted, scores) in subsets.items():
            positive = actual == bubble
            called = predicted == bubble
            correct = int(np.sum(positive & called))
            calls = int(called.sum())
            keys = np.array([r["key"] for r in rows])
            order = np.lexsort((keys, -scores[:, bubble]))
            budget = int(np.ceil(.025 * len(rows)))
            table.append({"arm": arm, "split": split, "bubble_candidates": int(positive.sum()),
                          "correct_calls": correct, "all_bubble_calls": calls, "false_bubble_calls": calls - correct,
                          "bubble_average_precision": average_precision_score(positive, scores[:, bubble]),
                          "review_budget": budget, "bubble_hits_in_review": int(positive[order[:budget]].sum())})
    return table


def run(benchmark, out, variant="mask", reference=None):
    config = load_json(out/"training_config.json")
    selection = load_json(out/"selection.json")
    if file_hash(benchmark/"manifest.csv")!=config["manifest_sha256"] or (
            file_hash(out/"training_config.json")!=selection["training_config_sha256"]):
        raise ValueError("Experiment artifacts changed after freeze")
    if variant=="multiscale" and file_hash(reference/"training_config.json")!=config["tight_training_config_sha256"]:
        raise ValueError("The single-closeup reference configuration changed")
    if variant=="oversampling":
        folders = {"image_only": (reference or benchmark)/"efficientnet_b0", "oversampled": out/"efficientnet_b0"}
        if any(file_hash(folder/"validation_predictions.csv") != selection["validation_predictions_sha256"][arm]
               for arm, folder in folders.items()):
            raise ValueError("Oversampling validation predictions changed after the cutoff freeze")
    manifest = read_csv(benchmark/"manifest.csv")
    labels = load_json(benchmark/"label_mapping.json")
    reference_arm = "image_plus_detail" if variant=="multiscale" else "image_only"
    variant_arm = {"mask_only": "mask_only", "oversampling": "oversampled"}.get(variant, f"image_plus_{variant}")
    arms = (reference_arm,variant_arm)
    results = {arm:{} for arm in arms}
    comparisons,classes, changes = [], [], []
    for split in ("validation","test"):
        source = {r["key"]:r for r in manifest if r["split"]==split}
        tabs = paired_predictions(reference or benchmark,out,split,source)
        sets = {}
        for arm,rows in zip(arms,tabs):
            metrics, per_class, counts, arrays = summarize(rows,labels,arm,split,"all")
            results[arm][split] = (rows,*arrays)
            sets[arm] = per_class
            binary = secondary(arrays,labels,arm,split)
            comparisons.append({**metrics,"not_real_auroc":binary["auroc"],
                                "not_real_average_precision":binary["average_precision"]})
            names = [entry["category"] for entry in labels]
            write_rows(out/f"{arm}_{split}_confusion.csv",
                       [{"expert_label":key,**dict(zip(names,row))} for key,row in zip(names,counts)])
        _,actual,before,before_score = results[arms[0]][split]
        _,_,after,after_score = results[arms[1]][split]
        repaired = (before!=actual)&(after==actual)
        newly_wrong = (before==actual)&(after!=actual)
        for i,(first,last) in enumerate(zip(*sets.values())):
            support = actual==i
            classes.append({"split":split,"category":first["category"],"support":first["support"],
                            "parent_TIFFs":first["parent_TIFFs"],f"{arms[0]}_recall":first["recall"],
                            f"{arms[1]}_recall":last["recall"],f"{arms[0]}_precision":first["precision"],
                            f"{arms[1]}_precision":last["precision"],f"{arms[0]}_f1":first["f1"],
                            f"{arms[1]}_f1":last["f1"],f"{variant}_corrected":int((repaired&support).sum()),
                            f"{variant}_new_errors":int((newly_wrong&support).sum())})
        if split=="test":
            interval = bootstrap_delta([r["parent_id"] for r in tabs[0]],actual,before,after,len(labels))
            for i,(original,baseline,variant_row) in enumerate(zip(source.values(),*tabs)):
                changes.append({"key":original["key"],"expert_label":original["expert_label"],"roi_name":original["roi_name"],
                                f"{arms[0]}_prediction":baseline["predicted_label"],f"{arms[1]}_prediction":variant_row["predicted_label"],
                                f"{arms[0]}_not_real_score":before_score[i,0],f"{arms[1]}_not_real_score":after_score[i,0],
                                f"{variant}_corrected":bool(repaired[i]),f"{variant}_new_error":bool(newly_wrong[i])})
            interval.update(corrected_predictions=int(repaired.sum()),new_errors=int(newly_wrong.sum()))

    policies,by_class = policy_table(results,selection,labels)
    write_rows(out/"comparison.csv",comparisons)
    write_rows(out/"per_class.csv",classes)
    write_rows(out/"retention_policies.csv",policies)
    write_rows(out/"retention_by_class.csv",by_class)
    targets = (selection["retention_targets"] if variant=="oversampling" else config["comparison"]["retention_targets"])
    write_rows(out/"descriptive_matched_retention.csv", matched_retention(results, targets))
    write_rows(out/"paired_test_predictions.csv",changes)
    write_json(out/"paired_uncertainty.json",interval)
    if variant=="detail":
        detail_sampling_results(out,manifest,results,labels)
    if variant=="oversampling":
        write_rows(out/"bubble_review.csv", bubble_review(results, labels))
    plot(out,classes,results,policies,variant)
    for row in comparisons:
        print(row["split"],row["model"],f"macro-F1 {row['macro_f1']:.4f}",f"Not-real AUROC {row['not_real_auroc']:.4f}")
    print(interval)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--variant",choices=("mask","detail","multiscale","mask_only","oversampling"),default="mask")
    parser.add_argument("--reference",type=Path)
    args = parser.parse_args()
    if args.variant=="multiscale" and args.reference is None:
        parser.error("--reference is required for the single-closeup control")
    run(args.benchmark,args.output,args.variant,args.reference)
