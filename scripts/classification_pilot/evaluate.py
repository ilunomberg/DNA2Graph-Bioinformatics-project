"""Verify and summarize the frozen candidate-level predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
import tifffile

from .inputs import eligible, read_csv, write_json, write_rows
from .prepare import read_native


MODEL_NAMES = {"compact_cnn":"Compact CNN", "resnet18":"ResNet-18", "efficientnet_b0":"EfficientNet-B0",
               "majority":"Majority"}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_arrays(rows, labels):
    indices = {str(label["category_id"]):label["index"] for label in labels}
    actual = np.array([indices[r["expert_code"]] for r in rows])
    predicted = np.array([indices[r["predicted_code"]] for r in rows])
    scores = np.array([[float(r[f"score_{label['category_id']}"]) for label in labels] for r in rows])
    if not (np.isfinite(scores).all() and (scores >= 0).all() and np.allclose(scores.sum(1), 1.) and
            np.array_equal(scores.argmax(1), predicted)):
        raise ValueError("Invalid classification scores")
    return actual, predicted, scores


def summarize(rows, labels, model, split, sample):
    actual, predicted, scores = prediction_arrays(rows, labels)
    codes = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(actual, predicted, labels=codes, zero_division=0)
    active = support > 0
    counts = confusion_matrix(actual, predicted, labels=codes)
    metrics = {"model":model, "split":split, "sample":sample, "objects":len(actual),
               "parent_TIFFs":len({r["parent_id"] for r in rows}),
               "macro_class_count":int(active.sum()),
               "macro_classes":" | ".join(label["category"] for label, yes in zip(labels, active) if yes),
               "macro_f1":float(f1[active].mean()), "balanced_accuracy":float(recall[active].mean()),
               "accuracy":float(np.mean(actual==predicted)), "weighted_f1":float(f1@support/sum(support))}
    classes = [{**{k:metrics[k] for k in ("model","split","sample")}, "category_id":label["category_id"],
                "category":label["category"], "support":int(support[i]),
                "parent_TIFFs":len({r["parent_id"] for r, y in zip(rows, actual) if y==i}),
                "predicted_count":int(counts[:,i].sum()), "precision":float(precision[i]) if support[i] else None,
                "recall":float(recall[i]) if support[i] else None, "f1":float(f1[i]) if support[i] else None}
               for i,label in enumerate(labels)]
    return metrics, classes, counts, (actual, predicted, scores)


def export_confusions(path, split, labels, counts):
    names = [entry["category"] for entry in labels]
    normalized = np.divide(counts, counts.sum(1)[:,None], where=counts.sum(1)[:,None]>0,
                           out=np.zeros_like(counts, dtype=float))
    for kind, values in (("counts",counts), ("row_normalized",normalized)):
        write_rows(path/f"{split}_confusion_{kind}.csv",
                   [{"Expert category":label,**dict(zip(names,row))} for label,row in zip(names,values)])
    figure, axes = plt.subplots(1,2,figsize=(14,6.1),layout="constrained")
    for axis, values, title, fmt in zip(axes, (counts,normalized), ("Object counts","Percentage within expert category"), ("d",".0%")):
        colors = np.log1p(values) if fmt=="d" else values
        axis.imshow(colors,cmap="Blues",aspect="equal",vmin=0)
        axis.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)), xticklabels=names,
                 yticklabels=names, title=title, xlabel="Predicted category", ylabel="Expert category")
        for label in axis.get_xticklabels():
            label.set_rotation(40)
            label.set_ha("right")
        for i,j in np.ndindex(values.shape):
            axis.text(j,i,format(values[i,j],fmt),ha="center",va="center",fontsize=9,
                      color="white" if colors[i,j]>.57*colors.max() else "#17324d")
    figure.suptitle(f"{MODEL_NAMES[path.name]} · {split.capitalize()} confusion")
    figure.savefig(path/f"{split}_confusion.png",dpi=145)
    plt.close(figure)


def secondary(arrays, labels, model, split):
    actual, predicted, scores = arrays
    index = next(item["index"] for item in labels if item["category"]=="Not-real")
    binary = actual==index
    return {"model":model, "split":split, "not_real":int(binary.sum()), "other_labels":int((~binary).sum()),
            "auroc":float(roc_auc_score(binary,scores[:,index])),
            "average_precision":float(average_precision_score(binary,scores[:,index])),
            "no_skill_average_precision":float(binary.mean()),
            "argmax_not_real_removed":int(np.sum(binary & (predicted==index))),
            "argmax_other_labels_removed":int(np.sum(~binary & (predicted==index)))}


def plot_learning(path, records):
    learned = [r for r in records if r["model"]!="majority"]
    figure, axes = plt.subplots(2,len(learned),figsize=(13.5,6.3),sharex="col",sharey="row",
                                layout="constrained",squeeze=False)
    for col, record in enumerate(learned):
        arch = record["model"]
        rows = read_csv(path/arch/"history.csv")
        epoch = [int(r["epoch"]) for r in rows]
        for axis, train, val, name in ((axes[0,col],"train_macro_f1","val_macro_f1","Macro-F1"),
                                        (axes[1,col],"train_weighted_loss","val_loss","Cross-entropy")):
            axis.plot(epoch,[float(r[train]) for r in rows],"o-",label="Train" if name=="Macro-F1" else "Train · weighted",ms=3)
            axis.plot(epoch,[float(r[val]) for r in rows],"o-",label="Validation",ms=3)
            axis.axvline(record["selected_epoch"],linestyle="--",color="#666",alpha=.7,label="Selected epoch")
            axis.set(ylabel=name,xticks=epoch)
            axis.grid(alpha=.22)
            axis.legend(frameon=False,fontsize=8)
        axes[0,col].set_title(MODEL_NAMES[arch])
        axes[1,col].set_xlabel("Epoch")
    figure.savefig(path/"training_curves.png",dpi=145)
    plt.close(figure)


def gallery(path, manifest, rows, model):
    ranked = sorted(rows,key=lambda r:-float(r["confidence"]))
    mistakes = [r for r in ranked if r["expert_code"]!=r["predicted_code"]]
    cases = []
    seen = set()

    def add(row, reason):
        if row["key"] not in seen:
            seen.add(row["key"])
            cases.append((row,reason))

    for name in ("wild-card","Bubble","uncertain","other-complex","Y","X","i-loop","Not-real"):
        options = [r for r in mistakes if r["expert_label"]==name]
        if options:
            add(options[0],"Confident error in this category")
        else:
            options = [r for r in ranked if r["expert_label"]==name]
            if options:
                add(options[0],"Observed example in this category")
    for row in mistakes:
        if len(cases)>=12:
            break
        add(row,"Confident error")

    width, height, cols = 315,263,4
    title_height = 73
    board = Image.new("RGB",(cols*width,title_height+((len(cases)+cols-1)//cols)*height),"#172433")
    draw = ImageDraw.Draw(board)
    heading = ImageFont.truetype("arial.ttf",23)
    label = ImageFont.truetype("arial.ttf",17)
    small = ImageFont.truetype("arial.ttf",14)
    draw.text((14,14),f"{MODEL_NAMES[model]} · held-out original NON_LINEAR candidates",font=heading,fill="white")
    draw.text((14,44),"Native crop previews with adjusted display contrast · expert label → prediction",font=small,fill="#c4d2e0")
    exported = []
    for i,(r,reason) in enumerate(cases):
        x,y = i%cols*width,title_height+i//cols*height
        row = manifest[r["key"]]
        source = tifffile.memmap(row["tiff"],mode="r")
        raw = read_native(row,source)
        thumb = Image.fromarray(raw).convert("L")
        thumb.thumbnail((width-20,height-77),Image.Resampling.LANCZOS)
        pixels = np.array(thumb)
        low, high = np.percentile(pixels,[2,98])
        thumb = Image.fromarray(np.rint(np.clip((pixels-low)*255/max(8,high-low),0,255)).astype(np.uint8))
        board.paste(thumb,(x+(width-thumb.width)//2,y+(height-73-thumb.height)//2))
        draw.text((x+10,y+height-70),f"{r['expert_label']} → {r['predicted_label']}  ({float(r['confidence']):.1%})",
                  font=label,fill="#ffd2b8" if r["expert_code"]!=r["predicted_code"] else "#d2f5d9")
        field = r["image_stem"].strip("_").rsplit("_",1)[-1]
        draw.text((x+10,y+height-47),f"{r['sample']} · TIFF {field} · candidate {r['group2_no']}",font=small,fill="#dce8f4")
        draw.text((x+10,y+height-28),f"{row['native_width']} × {row['native_height']} px native",font=small,fill="#c4d2e0")
        exported.append({"tile":i+1,"reason":reason,**r})
    board.save(path/"error_gallery.png")
    write_rows(path/"error_gallery.csv",exported)


def run(path):
    selection = load_json(path/"selection.json")
    labels = load_json(path/"label_mapping.json")
    manifest = {r["key"]:r for r in read_csv(path/"manifest.csv")}
    split_keys = {split:{key for key,row in manifest.items() if row["split"]==split} for split in ("validation","test")}
    multiclass, per_class, binary, comparisons = [], [], [], []
    for record in selection["ranking"]:
        arch = record["model"]
        summary = {"model":arch, "selected_epoch":record["selected_epoch"],"epochs_run":record["epochs_run"],
                   "parameters":record["parameters"], "trainable_parameters":record["trainable_parameters"],
                   "fit_and_validation_seconds":record["fit_and_validation_seconds"],
                   **load_json(path/arch/"inference_cost.json")}
        for split in ("validation","test"):
            rows = read_csv(path/arch/f"{split}_predictions.csv")
            if len(rows) != len(split_keys[split]) or {r["key"] for r in rows} != split_keys[split]:
                raise ValueError(f"{arch} {split} predictions differ from the frozen manifest")
            for row in rows:
                original = manifest[row["key"]]
                if not eligible(row) or any(row[k]!=original[k] for k in
                                            ("split","expert_code","expert_label","roi_name","sample","parent_id")):
                    raise ValueError(f"Prediction metadata differs for {row['key']}")
            total, classes, counts, arrays = summarize(rows, labels, arch, split, "all")
            if split=="validation" and abs(total["macro_f1"]-record["validation_macro_f1"])>1e-8:
                raise RuntimeError(f"Recomputed validation macro-F1 differs for {arch}")
            multiclass.append(total)
            per_class.extend(classes)
            for sample in sorted({r["sample"] for r in rows}):
                group = [r for r in rows if r["sample"]==sample]
                support, details, _, _ = summarize(group, labels, arch, split, sample)
                multiclass.append(support)
                per_class.extend(details)
            summary.update({f"{split}_{k}":total[k] for k in
                            ("macro_f1","balanced_accuracy","accuracy","weighted_f1","macro_class_count","objects","parent_TIFFs")})
            binary.append(secondary(arrays, labels, arch, split))
            export_confusions(path/arch, split, labels, counts)
            if arch==selection["recommended"] and split=="test":
                gallery(path, manifest, rows, arch)
        comparisons.append(summary)
    write_rows(path/"comparison.csv",comparisons)
    write_rows(path/"metrics_by_sample.csv",multiclass)
    write_rows(path/"per_class.csv",per_class)
    write_rows(path/"not_real_vs_rest.csv",binary)
    controls = [{"policy":"retain_all", "split":key, "not_real_removed":0, "not_real_retained":value["Not-real"],
                 "recorded_not_real_retention":1., "other_labels_retained":sum(value.values())-value["Not-real"],
                 "other_labels_retention":1.} for key,value in
                ((name,Counter(manifest[k]["expert_label"] for k in keys)) for name,keys in split_keys.items())]
    write_rows(path/"retain_all_control.csv",controls)
    plot_learning(path, selection["ranking"])
    write_json(path/"evaluation_checks.json",{"all_predictions_match_frozen_manifest":True,
               "validation_scores_match_checkpoint_selection":True,"test_original_prediction":"NON_LINEAR",
               "macro_f1_class_set":"Recorded categories with at least one expert example in the evaluated slice",
               "absent_class_per_class_metrics":"blank","policy":"Not-real score ranking only; no deployment cutoff fitted"})
    for row in comparisons:
        print(f"{row['model']}: val macro-F1 {row['validation_macro_f1']:.4f}, test macro-F1 {row['test_macro_f1']:.4f}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    run(parser.parse_args().experiment)
