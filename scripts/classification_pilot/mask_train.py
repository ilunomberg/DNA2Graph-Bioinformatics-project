"""Fit the image-plus-mask EfficientNet and score the original paired TIFF split."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .inputs import read_csv, write_json, write_rows
from .mask_data import MASK_INPUT, file_hash
from .train import (Benchmark, DEVICE, SEED, cuda_model, freeze_early_features, load_json,
                    predict, prediction_table, seed_training, step, tensor_for, train_one)


MODEL = "efficientnet_b0"
RETENTION_TARGETS = (.95,.99)


class FourChannelStem(nn.Module):
    """Keep the original image kernels and add a trainable zero-initialized trace kernel."""

    def __init__(self, base):
        super().__init__()
        self.image = base
        self.trace = nn.Conv2d(1,base.out_channels,base.kernel_size,stride=base.stride,
                               padding=base.padding,bias=False,device=DEVICE)
        nn.init.zeros_(self.trace.weight)

    def forward(self, x):
        image = x[:,:3].contiguous(memory_format=torch.channels_last)
        trace = x[:,3:].contiguous(memory_format=torch.channels_last)
        return self.image(image)+self.trace(trace)


def build_model(arch, classes, pretrained=False):
    if arch!=MODEL:
        raise ValueError(f"Mask pilot uses only {MODEL}")
    net = cuda_model(arch,classes,pretrained=pretrained)
    net.features[0][0] = FourChannelStem(net.features[0][0])
    return net.to(memory_format=torch.channels_last)


def set_trainable(net, arch):
    freeze_early_features(net,arch)
    net.features[0][0].trace.requires_grad_(True)


def verified_mask_cache(data, folder, mask_path):
    cache = load_json(folder/"mask_cache.json")
    if cache["mask_spec"]!=MASK_INPUT:
        raise ValueError("Unexpected mask preprocessing")
    for key,digest in (("manifest_sha256",data.manifest_digest),("transforms_sha256",data.transforms_digest),
                       ("mask_manifest_sha256",file_hash(folder/"mask_manifest.csv")),("cache_sha256",file_hash(mask_path))):
        if cache[key]!=digest:
            raise ValueError(f"Mask artifacts do not match {key}")
    artifacts = read_csv(folder/"mask_manifest.csv")
    if len(artifacts)!=len(data.rows) or any(row["key"]!=m["key"] or int(m["cache_index"])!=i or
            not int(m["mask_pixels"]) for i,(row,m) in enumerate(zip(data.rows,artifacts))):
        raise ValueError("Mask cohort is incomplete or misaligned")
    masks = np.load(mask_path,mmap_mode="r")
    n,side = len(data.rows),data.spec["side"]
    if masks.dtype!=np.uint8 or masks.shape!=(n,side,(side+7)//8):
        raise ValueError("Unexpected packed mask cache")
    return masks,cache["cache_sha256"]


class MaskBenchmark(Benchmark):
    def __init__(self, benchmark, out, mask_path, image_cache=None):
        super().__init__(benchmark,image_cache)
        self.masks,self.mask_digest = verified_mask_cache(self,out,mask_path)
        self.path = out
        self.spec = {**self.spec,"mask_input":MASK_INPUT,"channels":"standardized grayscale × 3, binary trace × 1"}

    def unpack(self, indices):
        return np.unpackbits(self.masks[indices],axis=-1,count=self.spec["side"])

    def tensors(self, indices, rng=None):
        x = tensor_for(self.cache[indices],self.spec,rng,mask=self.unpack(indices))
        return x,torch.from_numpy(self.targets[indices]).to(DEVICE)


def preflight(data, config):
    rng = seed_training()
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = rng.choice(data.splits["train"],13*bs,replace=False).reshape(13,bs)
    model = build_model(MODEL,data.classes,pretrained=True).eval()
    first = indices[0]
    with torch.inference_mode(), torch.autocast(device_type="cuda",dtype=torch.float16):
        gray = tensor_for(data.cache[first],data.spec)
        four = tensor_for(data.cache[first],data.spec,mask=np.zeros_like(data.cache[first]))
        initial = model(four)
        stem = model.features[0][0]
        model.features[0][0] = stem.image
        baseline = model(gray)
        model.features[0][0] = stem
        torch.testing.assert_close(initial,baseline,atol=0,rtol=0)
        maximum = float((initial-baseline).abs().max())
    images = data.cache[first]
    sample_masks = data.unpack(first)
    # A seeded forward transform must leave the image channels identical to the baseline.
    rgb = tensor_for(images,data.spec,np.random.default_rng(SEED))
    augmented = tensor_for(images,data.spec,np.random.default_rng(SEED),mask=sample_masks)
    torch.testing.assert_close(augmented[:,:3],rgb,atol=0,rtol=0)
    expected_rng = np.random.default_rng(SEED)
    rotated = np.rot90(sample_masks,int(expected_rng.integers(4)),axes=(-2,-1))
    flipped = tuple(axis for axis in (1,2) if expected_rng.random()<.5)
    np.testing.assert_array_equal(augmented[:,3].cpu().numpy(),np.flip(rotated,axis=flipped))
    del gray,four,augmented,rgb
    model.train()
    set_trainable(model,MODEL)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable,lr=1e-4,fused=True)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch in indices[1:]:
        step(model,optimizer,scaler,nn.functional.cross_entropy,*data.tensors(batch,rng))
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    mask_kernel = model.features[0][0].trace.weight
    change = float(mask_kernel.detach().abs().max())
    if not change or model.features[0][0].image.weight.requires_grad:
        raise RuntimeError("The mask weights or original image weights have invalid trainability")
    stats = {"image_only_zero_mask_logit_max_difference":maximum,
             "paired_geometry_augmentation_verified":True,"image_augmentation_matches_original":True,
             "mask_kernel_learned_max_absolute_weight":change,"batch_size":bs,
             "train_images_per_second":12*bs/duration,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
             "peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20}
    print("Preflight",stats,flush=True)
    write_json(data.path/"preflight.json",stats)


def retention_policies(predictions, targets):
    rows = read_csv(predictions)
    protected = sorted((float(r["score_1"]) for r in rows if r["expert_code"]!="1"),reverse=True)
    policies = []
    for target in targets:
        allowed = len(protected)-math.ceil(target*len(protected))
        cutoff = protected[allowed]
        flags = [row for row in rows if float(row["score_1"])>cutoff]
        policies.append({"target_validation_retention":target, "score_strictly_greater_than":cutoff,
                         "validation_protected_candidates":len(protected),
                         "validation_protected_flagged":sum(row["expert_code"]!="1" for row in flags),
                         "validation_not_real_flagged":sum(row["expert_code"]=="1" for row in flags)})
    return policies


def fit(data, baseline):
    data.path.mkdir(parents=True,exist_ok=True)
    original_config = baseline/"training_config.json"
    configuration = data.path/"training_config.json"
    config = load_json(original_config)
    if config["seed"]!=SEED or config["manifest_sha256"]!=data.manifest_digest or config["transforms_sha256"]!=data.transforms_digest:
        raise ValueError("Mask run must match the original seed, split, and transforms")
    if not configuration.exists():
        preflight(data,config)
        config["preprocessing"] = data.spec
        config["original_training_config_sha256"] = file_hash(original_config)
        config["mask_cache_sha256"] = data.mask_digest
        config["model_configs"][MODEL]["trainable_sections"] += " plus a zero-initialized one-channel stem kernel"
        config["comparison"] = {"reference":"Published image-only EfficientNet-B0 fit, equivalent to supplying a zero mask",
                                "primary":"Paired macro-F1 over eight labels",
                                "secondary":["per-label recall","Not-real AUROC","validation-selected structural retention policies"],
                                "retention_targets":list(RETENTION_TARGETS),
                                "protected_expert_categories":"All categories other than Not-real, including uncertain and wild-card",
                                "test_context":"Same published test TIFFs are used for paired exploratory evaluation"}
        write_json(configuration,config)
    config = load_json(configuration)
    if config["mask_cache_sha256"]!=data.mask_digest or config["original_training_config_sha256"]!=file_hash(original_config):
        raise ValueError("Frozen experiment inputs differ")
    record = train_one(data,config,MODEL,build_model=build_model,set_trainable=set_trainable)
    original = baseline/MODEL
    mask_result = data.path/MODEL
    compare = {"image_plus_mask_fit":record,"image_only_fit":load_json(original/"fit.json"),
               "training_config_sha256":file_hash(configuration),
               "policies":{key:retention_policies(folder/"validation_predictions.csv",RETENTION_TARGETS)
                           for key,folder in (("image_only",original),("image_plus_mask",mask_result))}}
    if compare["image_only_fit"]["checkpoint_sha256"]!=file_hash(original/"checkpoint.pth"):
        raise ValueError("Image-only control checkpoint differs from the original run")
    write_json(data.path/"selection.json",compare)


def open_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint["preprocessing"].get("mask_input")!=MASK_INPUT:
        raise ValueError("Checkpoint does not specify the required binary mask input")
    net = build_model(MODEL,len(checkpoint["label_mapping"]))
    net.load_state_dict(checkpoint["state_dict"])
    return net.eval(),checkpoint


def test(data):
    selection = load_json(data.path/"selection.json")
    config = load_json(data.path/"training_config.json")
    checkpoint = data.path/MODEL/"checkpoint.pth"
    if (selection["training_config_sha256"]!=file_hash(data.path/"training_config.json")
            or selection["image_plus_mask_fit"]["checkpoint_sha256"]!=file_hash(checkpoint)
            or config["mask_cache_sha256"]!=data.mask_digest):
        raise ValueError("Test requires a frozen checkpoint and matching configuration")
    model,_ = open_model(checkpoint)
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = data.splits["test"]
    scores,_,elapsed = predict(model,data,indices,bs)
    prediction_table(data.path/MODEL/"test_predictions.csv",data,indices,scores)
    write_json(data.path/MODEL/"inference_cost.json",{"cached_objects":len(indices),"seconds":elapsed,"batch_size":bs,
                                                     "crops_per_second":len(indices)/elapsed})
    print(f"Scored {len(indices)} paired test candidates",flush=True)


@torch.inference_mode()
def replay(data, replacement):
    """Compare archived and regenerated masks on the same development candidates."""
    checkpoint_path = data.path/MODEL/"checkpoint.pth"
    selection = load_json(data.path/"selection.json")
    if selection["image_plus_mask_fit"]["checkpoint_sha256"]!=file_hash(checkpoint_path):
        raise ValueError("Development replay requires the frozen masked model")
    with np.load(replacement) as array:
        indices, packed = array["indices"],array["packed"]
        if array["manifest_sha256"].item()!=data.manifest_digest:
            raise ValueError("Development replay belongs to a different cohort")
    if not len(indices) or len(set(indices))!=len(indices) or not np.isin(indices,np.r_[data.splits["train"],data.splits["validation"]]).all():
        raise ValueError("Only unique development candidates are permitted in this replay")
    if packed.shape!=(len(indices),*data.masks.shape[1:]) or packed.dtype!=np.uint8:
        raise ValueError("Unexpected replay mask format")
    net,checkpoint = open_model(checkpoint_path)
    labels = checkpoint["label_mapping"]
    records = []
    for offset in range(0,len(indices),24):
        group = indices[offset:offset+24]
        original = data.unpack(group)
        alternative = np.unpackbits(packed[offset:offset+24],axis=-1,count=data.spec["side"])
        overlap = (original & alternative).sum((1,2))/(original | alternative).sum((1,2))
        outputs = []
        for masks in (original,alternative):
            x = tensor_for(data.cache[group],data.spec,mask=masks)
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                outputs.append(net(x).float().softmax(1).cpu().numpy())
        before,after = outputs
        for p,index in enumerate(group):
            row = data.rows[index]
            records.append({**{key:row[key] for key in ("key","parent_id","split","expert_label")},
                            "archive_prediction":labels[int(before[p].argmax())]["category"],
                            "automatic_prediction":labels[int(after[p].argmax())]["category"],
                            "archive_not_real_score":before[p,0],"automatic_not_real_score":after[p,0],
                            "mask_IoU":float(overlap[p]),"score_max_absolute_delta":float(np.abs(before[p]-after[p]).max())})
    write_rows(data.path/"automatic_mask_replay.csv",records)
    summary = {}
    for split in ("train","validation"):
        subset = [r for r in records if r["split"]==split]
        if subset:
            summary[split] = {"candidates":len(subset),
                              "same_top_category":sum(r["archive_prediction"]==r["automatic_prediction"] for r in subset),
                              "median_mask_IoU":float(np.median([r["mask_IoU"] for r in subset])),
                              "median_max_score_change":float(np.median([r["score_max_absolute_delta"] for r in subset]))}
    write_json(data.path/"automatic_mask_replay.json",summary)
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","test","replay"))
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mask-cache",type=Path,required=True)
    parser.add_argument("--image-cache",type=Path)
    parser.add_argument("--replay-cache",type=Path)
    args = parser.parse_args()
    if args.stage=="replay" and args.replay_cache is None:
        parser.error("--replay-cache is required for replay")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    data = MaskBenchmark(args.benchmark,args.output,args.mask_cache,args.image_cache)
    if args.stage=="fit":
        fit(data,args.benchmark)
    elif args.stage=="test":
        test(data)
    else:
        replay(data,args.replay_cache)
