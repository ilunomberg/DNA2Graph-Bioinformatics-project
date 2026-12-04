"""Fit the detail-view EfficientNet and score the original paired TIFF split."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .detail_data import DETAIL, WIDE_DETAIL
from .inputs import read_csv, write_json
from .mask_data import file_hash
from .mask_train import MODEL, RETENTION_TARGETS, retention_policies
from .train import (Benchmark, DEVICE, SEED, cuda_model, freeze_early_features, load_json,
                    predict, prediction_table, seed_training, step, tensor_for, train_one)


class DetailEfficientNet(nn.Module):
    """Pool one or two closeups and add their features to the whole crop."""

    def __init__(self, base, wide=False):
        super().__init__()
        self.image = base
        self.detail = nn.Sequential(nn.Conv2d(112,64,3,padding=1,bias=False),nn.BatchNorm2d(64),
                                    nn.SiLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
        self.fuse = nn.Linear(256,base.classifier[1].in_features,bias=False)
        nn.init.zeros_(self.fuse.weight)
        self.wide_fuse = nn.Linear(256,base.classifier[1].in_features,bias=False) if wide else None
        if self.wide_fuse is not None:
            nn.init.zeros_(self.wide_fuse.weight)

    def forward(self, views):
        whole,*closeups = views
        context = self.image.avgpool(self.image.features(whole)).flatten(1)
        if self.wide_fuse is None:
            detail = self.detail(self.image.features[:6](closeups[0]))
            return self.image.classifier(context+self.fuse(detail))
        local = torch.cat(closeups,dim=0)
        detail,wide = self.detail(self.image.features[:6](local)).chunk(2)
        return self.image.classifier(context+self.fuse(detail)+self.wide_fuse(wide))


def build_model(arch, classes, pretrained=False, *, wide=False):
    if arch!=MODEL:
        raise ValueError(f"Detail pilot uses only {MODEL}")
    base = cuda_model(arch,classes,pretrained=pretrained)
    return DetailEfficientNet(base,wide).to(device=DEVICE,memory_format=torch.channels_last)


def set_trainable(model, arch):
    freeze_early_features(model.image,arch)


def tensors_for_views(whole, local, spec, rng=None, *, wide=None):
    """Use the same random orientation and intensity changes for both views."""
    matching_rng = None
    if rng is not None:
        matching_rng = np.random.default_rng()
        matching_rng.bit_generator.state = deepcopy(rng.bit_generator.state)
    wide_rng = deepcopy(matching_rng) if wide is not None else None
    inputs = (tensor_for(whole,spec,rng),tensor_for(local,spec,matching_rng))
    return inputs if wide is None else (*inputs,tensor_for(wide,spec,wide_rng))


class DetailBenchmark(Benchmark):
    def __init__(self, baseline, out, detail_path, image_cache=None, *, tight_study=None, wide_path=None):
        super().__init__(baseline,image_cache)
        self.path = out
        self.reference = baseline if wide_path is None else tight_study
        self.variant = "detail" if wide_path is None else "multiscale"
        self.details,self.detail_digest,tight_rows = self.load_detail_cache(
            out if wide_path is None else tight_study,detail_path,DETAIL)
        self.spec = {**self.spec,"detail_input":DETAIL}
        self.wide_details,self.wide_digest = None,None
        if wide_path is not None:
            self.wide_details,self.wide_digest,wide_rows = self.load_detail_cache(out,wide_path,WIDE_DETAIL)
            for tight,wide in zip(tight_rows,wide_rows,strict=True):
                if any(tight[field]!=wide[field] for field in ("focus_y","focus_x","focus_rule")):
                    raise ValueError(f"Different tight and wide focus for {tight['key']}")
                for axis in "xy":
                    if not (int(wide[f"detail_{axis}0"])<=int(tight[f"detail_{axis}0"]) and
                            int(tight[f"detail_{axis}1"])<=int(wide[f"detail_{axis}1"])):
                        raise ValueError(f"Wide crop does not contain tight crop for {tight['key']}")
            self.spec["wide_input"] = WIDE_DETAIL
            write_json(out/"same_center_checks.json",{"paired_crops":len(wide_rows),
                       "identical_selection_center_and_rule":True,"wide_crops_contain_tight_crops":True})

    def load_detail_cache(self, folder, path, spec):
        cache = load_json(folder/"detail_cache.json")
        if cache["detail_spec"]!=spec:
            raise ValueError(f"Wrong detail crop size in {folder}")
        for key,digest in (("original_manifest_sha256",self.manifest_digest),
                           ("detail_manifest_sha256",file_hash(folder/"detail_manifest.csv")),
                           ("cache_sha256",file_hash(path))):
            if cache[key]!=digest:
                raise ValueError(f"Detail artifacts differ from {key}")
        details = read_csv(folder/"detail_manifest.csv")
        if len(details)!=len(self.rows) or any(row["key"]!=d["key"] or int(d["cache_index"])!=i or
                row["original_prediction"]!=d["original_prediction"] for i,(row,d) in enumerate(zip(self.rows,details))):
            raise ValueError("Detail views are incomplete or misaligned")
        images = np.load(path,mmap_mode="r")
        side = spec["network_side"]
        if images.dtype!=np.uint8 or images.shape!=(len(self.rows),side,side):
            raise ValueError("Unexpected detail cache shape")
        return images,cache["cache_sha256"],details

    def tensors(self, indices, rng=None):
        wide = self.wide_details[indices] if self.wide_details is not None else None
        x = tensors_for_views(self.cache[indices],self.details[indices],self.spec,rng,wide=wide)
        return x,torch.from_numpy(self.targets[indices]).to(DEVICE)


def preflight(data, config):
    rng = seed_training()
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = rng.choice(data.splits["train"],13*bs,replace=False).reshape(13,bs)
    model = build_model(MODEL,data.classes,pretrained=True,wide=data.wide_details is not None).eval()
    initial,_ = data.tensors(indices[0])
    with torch.inference_mode(), torch.autocast(device_type="cuda",dtype=torch.float16):
        torch.testing.assert_close(model(initial),model.image(initial[0]),atol=0,rtol=0)
    paired,_ = data.tensors(indices[0],np.random.default_rng(SEED))
    image_sources = [data.cache,data.details]
    if data.wide_details is not None:
        image_sources.append(data.wide_details)
    for array,result in zip(image_sources,paired,strict=True):
        torch.testing.assert_close(tensor_for(array[indices[0]],data.spec,np.random.default_rng(SEED)),result,atol=0,rtol=0)
    del initial,paired
    model.train()
    set_trainable(model,MODEL)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=1e-4,fused=True)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch in indices[1:]:
        step(model,optimizer,scaler,nn.functional.cross_entropy,*data.tensors(batch,rng))
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    amount = float(model.fuse.weight.detach().abs().max())
    if not amount:
        raise RuntimeError("The detail projection failed to learn")
    stats = {"image_only_logits_equal_before_training":True,"paired_augmentation_verified":True,
             "detail_projection_learned_max_absolute_weight":amount,"batch_size":bs,
             "train_images_per_second":12*bs/elapsed,"peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
             "peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20}
    if model.wide_fuse is not None:
        wide_amount = float(model.wide_fuse.weight.detach().abs().max())
        if not wide_amount:
            raise RuntimeError("The wide detail projection failed to learn")
        stats["wide_projection_learned_max_absolute_weight"] = wide_amount
    write_json(data.path/"preflight.json",stats)
    print("Preflight",stats,flush=True)


def fit(data, baseline):
    original_config = baseline/"training_config.json"
    configuration = data.path/"training_config.json"
    config = load_json(original_config)
    wide = data.wide_details is not None
    reference_arm = "image_plus_detail" if wide else "image_only"
    variant_arm = f"image_plus_{data.variant}"
    reference_config = data.reference/"training_config.json"
    if config["seed"]!=SEED or config["manifest_sha256"]!=data.manifest_digest or config["transforms_sha256"]!=data.transforms_digest:
        raise ValueError("Detail fit must match the original seed, split, and transforms")
    if wide and load_json(reference_config)["detail_cache_sha256"]!=data.detail_digest:
        raise ValueError("The tight view differs from the original single-closeup run")
    if not configuration.exists():
        preflight(data,config)
        config["preprocessing"] = data.spec
        config["original_training_config_sha256"] = file_hash(original_config)
        config["detail_cache_sha256"] = data.detail_digest
        config["model_configs"][MODEL]["trainable_sections"] += " plus a detail encoder and zero-initialized feature fusion"
        if wide:
            config["wide_cache_sha256"] = data.wide_digest
            config["tight_training_config_sha256"] = file_hash(reference_config)
            config["model_configs"][MODEL]["trainable_sections"] += " and a separate wide-view projection"
        config["comparison"] = {"reference":"Published whole crop plus 384-pixel closeup" if wide else "Published image-only EfficientNet-B0 fit",
                                "primary":"Paired macro-F1 over eight labels",
                                "secondary":["Bubble precision, recall and F1","per-label recall","Not-real AUROC","validation-selected structural retention policies"],
                                "retention_targets":list(RETENTION_TARGETS),
                                "protected_expert_categories":"All categories other than Not-real, including uncertain and wild-card",
                                "test_context":"Same published test TIFFs are used for paired exploratory evaluation"}
        write_json(configuration,config)
    config = load_json(configuration)
    if (config["detail_cache_sha256"]!=data.detail_digest
            or config.get("wide_cache_sha256")!=data.wide_digest
            or config["original_training_config_sha256"]!=file_hash(original_config)):
        raise ValueError("Frozen experiment inputs differ")
    if wide and config["tight_training_config_sha256"]!=file_hash(reference_config):
        raise ValueError("The original single-closeup configuration changed")
    record = train_one(data,config,MODEL,build_model=partial(build_model,wide=wide),set_trainable=set_trainable)
    original = data.reference/MODEL
    detail = data.path/MODEL
    arms = ((reference_arm,original),(variant_arm,detail))
    selection = {f"{variant_arm}_fit":record,f"{reference_arm}_fit":load_json(original/"fit.json"),
                 "training_config_sha256":file_hash(configuration),
                 "policies":{key:retention_policies(folder/"validation_predictions.csv",RETENTION_TARGETS)
                             for key,folder in arms}}
    if selection[f"{reference_arm}_fit"]["checkpoint_sha256"]!=file_hash(original/"checkpoint.pth"):
        raise ValueError("Control checkpoint differs from its original run")
    write_json(data.path/"selection.json",selection)


def open_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    spec = checkpoint["preprocessing"]
    if spec.get("detail_input")!=DETAIL or spec.get("wide_input") not in (None,WIDE_DETAIL):
        raise ValueError("Checkpoint does not specify the expected detail input")
    model = build_model(MODEL,len(checkpoint["label_mapping"]),wide=spec.get("wide_input") is not None)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(),checkpoint


def test(data):
    selection = load_json(data.path/"selection.json")
    config = load_json(data.path/"training_config.json")
    checkpoint = data.path/MODEL/"checkpoint.pth"
    if (selection["training_config_sha256"]!=file_hash(data.path/"training_config.json")
            or selection[f"image_plus_{data.variant}_fit"]["checkpoint_sha256"]!=file_hash(checkpoint)
            or config["detail_cache_sha256"]!=data.detail_digest
            or config.get("wide_cache_sha256")!=data.wide_digest):
        raise ValueError("Test requires a frozen checkpoint and matching configuration")
    model,_ = open_model(checkpoint)
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = data.splits["test"]
    scores,_,elapsed = predict(model,data,indices,bs)
    prediction_table(data.path/MODEL/"test_predictions.csv",data,indices,scores)
    write_json(data.path/MODEL/"inference_cost.json",{"cached_objects":len(indices),"seconds":elapsed,"batch_size":bs,
                                                     "crops_per_second":len(indices)/elapsed})
    print(f"Scored {len(indices)} paired test candidates",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","test"))
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--detail-cache",type=Path,required=True)
    parser.add_argument("--image-cache",type=Path)
    parser.add_argument("--tight-study",type=Path)
    parser.add_argument("--wide-cache",type=Path)
    args = parser.parse_args()
    if (args.tight_study is None)!=(args.wide_cache is None):
        parser.error("--tight-study and --wide-cache must be supplied together")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    data = DetailBenchmark(args.benchmark,args.output,args.detail_cache,args.image_cache,
                           tight_study=args.tight_study,wide_path=args.wide_cache)
    if args.stage=="fit":
        fit(data,args.benchmark)
    else:
        test(data)
