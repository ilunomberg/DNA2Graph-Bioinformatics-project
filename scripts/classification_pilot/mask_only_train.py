"""Fit an EfficientNet on binary candidate traces alone."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .inputs import write_json
from .mask_data import MASK_INPUT, file_hash
from .mask_train import MODEL, RETENTION_TARGETS, retention_policies, verified_mask_cache
from .train import (Benchmark, DEVICE, SEED, cuda_model, freeze_early_features, load_json,
                    predict, prediction_table, seed_training, step, tensor_for, train_one)


MASK_LEVELS = {"grayscale_mean":0., "grayscale_std":1.}


def mask_tensor(masks, rng=None):
    """Keep the geometry and binary levels while satisfying EfficientNet's three-channel input."""
    return tensor_for(masks*255,MASK_LEVELS,rng,photometric=False)


class MaskOnlyBenchmark(Benchmark):
    def __init__(self, benchmark, out, mask_study, path):
        super().__init__(benchmark,None,load_images=False)
        self.masks,self.mask_digest = verified_mask_cache(self,mask_study,path)
        self.path = out
        self.spec = {"input":"mask_only","side":self.spec["side"],"native_context_px":self.spec["native_context_px"],
                     "manifest_sha256":self.manifest_digest,"mask_input":MASK_INPUT,
                     "channels":"Binary 0/1 candidate trace repeated three times"}

    def unpack(self, indices):
        return np.unpackbits(self.masks[indices],axis=-1,count=self.spec["side"])

    def tensors(self, indices, rng=None):
        return mask_tensor(self.unpack(indices),rng),torch.from_numpy(self.targets[indices]).to(DEVICE)


def preflight(data, config):
    rng = seed_training()
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = rng.choice(data.splits["train"],13*bs,replace=False).reshape(13,bs)
    model = cuda_model(MODEL,data.classes,pretrained=True).eval()
    actual = data.unpack(indices[0])
    mask = mask_tensor(actual)
    torch.testing.assert_close(mask[:,0],mask[:,1],atol=0,rtol=0)
    torch.testing.assert_close(mask[:,0],mask[:,2],atol=0,rtol=0)
    np.testing.assert_array_equal(mask[:,0].cpu().numpy(),actual)
    transformed = mask_tensor(actual,np.random.default_rng(SEED))
    expected_rng = np.random.default_rng(SEED)
    rotated = np.rot90(actual,int(expected_rng.integers(4)),axes=(-2,-1))
    axes = tuple(axis for axis in (1,2) if expected_rng.random()<.5)
    np.testing.assert_array_equal(transformed[:,0].cpu().numpy(),np.flip(rotated,axis=axes))
    with torch.inference_mode(), torch.autocast(device_type="cuda",dtype=torch.float16):
        variation = float((model(mask)-model(torch.zeros_like(mask))).abs().max())
    if variation<=0:
        raise RuntimeError("Pretrained features do not respond to binary traces")
    del mask,transformed
    model.train()
    freeze_early_features(model,MODEL)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4,fused=True)
    scaler = torch.amp.GradScaler("cuda")
    initial = model.classifier[1].weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for batch in indices[1:]:
        step(model,optimizer,scaler,nn.functional.cross_entropy,*data.tensors(batch,rng))
    torch.cuda.synchronize()
    amount = float((model.classifier[1].weight.detach()-initial).abs().max())
    if not amount or data.cache is not None:
        raise RuntimeError("Mask-only preflight did not preserve the training input")
    stats = {"image_cache_opened":False,"binary_levels_and_channels_verified":True,
             "geometric_augmentation_verified":True,"pretrained_logits_real_vs_blank_mask_max_change":variation,
             "classifier_weight_max_change":amount,"batch_size":bs,
             "train_images_per_second":12*bs/(time.perf_counter()-start),
             "peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20}
    write_json(data.path/"preflight.json",stats)
    print("Preflight",stats,flush=True)


def fit(data, benchmark):
    source = benchmark/"training_config.json"
    configuration = data.path/"training_config.json"
    config = load_json(source)
    if (config["seed"]!=SEED or config["manifest_sha256"]!=data.manifest_digest
            or config["transforms_sha256"]!=data.transforms_digest):
        raise ValueError("Mask-only fit must match the original seed, split, and transforms")
    if not configuration.exists():
        preflight(data,config)
        config["preprocessing"] = data.spec
        config["original_training_config_sha256"] = file_hash(source)
        config["mask_cache_sha256"] = data.mask_digest
        config["augmentation"].pop("brightness_delta")
        config["augmentation"].pop("contrast_factor")
        config["comparison"] = {"reference":"Published image-only EfficientNet-B0 fit",
                                "primary":"Paired macro-F1 over eight labels",
                                "secondary":["per-label recall and precision","Bubble F1","Not-real AUROC",
                                             "validation-selected structural retention policies"],
                                "retention_targets":list(RETENTION_TARGETS),
                                "protected_expert_categories":"All categories other than Not-real, including uncertain and wild-card",
                                "test_context":"Same published test TIFFs are used for paired exploratory evaluation"}
        write_json(configuration,config)
    config = load_json(configuration)
    if config["mask_cache_sha256"]!=data.mask_digest or config["original_training_config_sha256"]!=file_hash(source):
        raise ValueError("Frozen experiment inputs differ")
    record = train_one(data,config,MODEL)
    original = benchmark/MODEL
    masks = data.path/MODEL
    arms = (("image_only",original),("mask_only",masks))
    selection = {"mask_only_fit":record,"image_only_fit":load_json(original/"fit.json"),
                 "training_config_sha256":file_hash(configuration),
                 "policies":{key:retention_policies(folder/"validation_predictions.csv",RETENTION_TARGETS)
                             for key,folder in arms}}
    if selection["image_only_fit"]["checkpoint_sha256"]!=file_hash(original/"checkpoint.pth"):
        raise ValueError("Image-only control checkpoint differs from its original run")
    write_json(data.path/"selection.json",selection)


def open_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    spec = checkpoint["preprocessing"]
    if spec.get("input")!="mask_only" or spec.get("mask_input")!=MASK_INPUT:
        raise ValueError("Checkpoint does not specify the expected mask-only input")
    model = cuda_model(MODEL,len(checkpoint["label_mapping"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(),checkpoint


def test(data):
    selection = load_json(data.path/"selection.json")
    config = load_json(data.path/"training_config.json")
    checkpoint = data.path/MODEL/"checkpoint.pth"
    if (selection["training_config_sha256"]!=file_hash(data.path/"training_config.json")
            or selection["mask_only_fit"]["checkpoint_sha256"]!=file_hash(checkpoint)
            or config["mask_cache_sha256"]!=data.mask_digest):
        raise ValueError("Test requires a frozen checkpoint and matching configuration")
    model,_ = open_model(checkpoint)
    bs = config["model_configs"][MODEL]["batch_size"]
    indices = data.splits["test"]
    scores,_,elapsed = predict(model,data,indices,bs)
    prediction_table(data.path/MODEL/"test_predictions.csv",data,indices,scores)
    write_json(data.path/MODEL/"inference_cost.json",{"cached_objects":len(indices),"seconds":elapsed,"batch_size":bs,
                                                     "crops_per_second":len(indices)/elapsed})
    print(f"Scored {len(indices)} paired test masks",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","test"))
    parser.add_argument("--benchmark",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mask-study",type=Path,required=True)
    parser.add_argument("--mask-cache",type=Path,required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True,exist_ok=True)
    data = MaskOnlyBenchmark(args.benchmark,args.output,args.mask_study,args.mask_cache)
    if args.stage=="fit":
        fit(data,args.benchmark)
    else:
        test(data)
