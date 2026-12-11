"""Extract DINOv2 features, fit the last two blocks locally, and replay timed TIFFs."""

import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .binary_data import Cohort, SEED, fit_sample, leave_sample_out
from .dinov2_config import ADAPTED, BATCH, CHECKPOINT, REVISION, VIEWS, WIDTH
from .inputs import write_json


def load_encoder(work):
    os.environ['XFORMERS_DISABLED'] = '1'
    sys.path.insert(0, str((work / 'source' / f'dinov2-{REVISION}').resolve(strict=True)))
    from dinov2.hub.backbones import dinov2_vits14

    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(work / CHECKPOINT, map_location='cpu', weights_only=True))
    return model.eval().cuda()


def pixels(arr, side):
    x = torch.from_numpy(arr).cuda().float().unsqueeze(1).div_(255)
    x = F.interpolate(x, size=(side, side), mode='bilinear', align_corners=False, antialias=True)
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


def trace_selection(arr, side):
    unpacked = np.unpackbits(arr, axis=-1)
    raster = torch.from_numpy(unpacked).cuda().float().unsqueeze(1)
    return F.adaptive_max_pool2d(raster, side // 14).flatten(1).bool()


def pooled(tokens, trace):
    cls = tokens[:, 0].float()
    if trace is None:
        return (cls,)
    patches = (tokens[:, 1:].float() * trace.unsqueeze(-1)).sum(dim=1)
    return cls, patches / trace.sum(dim=1, keepdim=True).clamp_min(1)


def prefix(model, inputs):
    tokens = model.prepare_tokens_with_masks(inputs)
    for block in model.blocks[:-2]:
        tokens = block(tokens)
    return tokens.half()


def suffix(model, tokens):
    for block in model.blocks[-2:]:
        tokens = block(tokens)
    return model.norm(tokens)


def verified_caches(data, cohort):
    from .detail_train import DetailBenchmark
    from .detail_data import DETAIL, WIDE_DETAIL
    from .mask_train import verified_mask_cache
    from .train import Benchmark

    cache = data / 'classification-crop-cache'
    main = Benchmark(cohort.pilot, cache / 'crops_512.npy')
    if main.manifest_digest != cohort.digest:
        raise ValueError('The DINOv2 inputs use a different manifest')
    tight, tight_hash, _ = DetailBenchmark.load_detail_cache(main, data / 'classification-detail-staging',
                                                            cache / 'details_256.npy', DETAIL)
    wide, wide_hash, _ = DetailBenchmark.load_detail_cache(main, data / 'classification-multiscale-staging',
                                                          cache / 'details_wide_256.npy', WIDE_DETAIL)
    mask, mask_hash = verified_mask_cache(main, data / 'classification-mask-staging', cache / 'masks_512_packed.npy')
    return {'whole': main.cache, 'tight': tight, 'wide': wide, 'mask': mask}, {
        'tight_sha256': tight_hash, 'wide_sha256': wide_hash, 'mask_sha256': mask_hash,
        'transforms_sha256': main.transforms_digest,
    }


def extract(data, work, cohort):
    caches, hashes = verified_caches(data, cohort)
    model = load_encoder(work)
    n = len(cohort.rows)
    seconds = {}
    for view, (source, side) in VIEWS.items():
        saved = work / f'{view}_features.npz'
        if saved.exists():
            with np.load(saved, allow_pickle=False) as previous:
                if previous['manifest_sha256'].item() != cohort.digest or previous['revision'].item() != REVISION:
                    raise ValueError(f'Cannot resume {view} with different inputs')
                seconds[view] = previous['extract_s'].item()
            continue
        has_trace = source == 'whole'
        arrays = {f'{view}_cls': np.empty((n, WIDTH), dtype=np.float32)}
        if has_trace:
            arrays[f'{view}_trace'] = np.empty((n, WIDTH), dtype=np.float32)
        prefix_cache = None
        if view in ('whole', 'tight'):
            prefix_cache = np.lib.format.open_memmap(work / f'{view}_prefix.npy', mode='w+', dtype=np.float16,
                                                    shape=(n, 1 + (side // 14) ** 2, WIDTH))
        masks = np.empty((n, (side // 14) ** 2), dtype=bool) if view == 'whole' else None
        print(f'{view}: extracting {n} views at {side}px', flush=True)
        began = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', torch.float16):
            for start in range(0, n, BATCH):
                sl = slice(start, min(start + BATCH, n))
                img = pixels(caches[source][sl].copy(), side)
                trace = trace_selection(caches['mask'][sl], side) if has_trace else None
                hidden = prefix(model, img)
                tokens = suffix(model, hidden)
                if start == 0:
                    ref = model.forward_features(img)['x_norm_clstoken'].float()
                    cosine = F.cosine_similarity(ref, tokens[:, 0].float()).min().item()
                    if cosine < .999:
                        raise ValueError(f'Prefix/suffix disagrees with official forward for {view}: {cosine:.6f}')
                for matrix, embedding in zip(arrays.values(), pooled(tokens, trace), strict=True):
                    matrix[sl] = embedding.cpu().numpy()
                if prefix_cache is not None:
                    prefix_cache[sl] = hidden.cpu().numpy()
                if masks is not None:
                    masks[sl] = trace.cpu().numpy()
                if start and start % (BATCH * 100) == 0:
                    print(f'{view}: {sl.stop}/{n}, {time.perf_counter()-began:.1f}s', flush=True)
        if prefix_cache is not None:
            prefix_cache.flush()
        if masks is not None:
            if not masks.any(axis=1).all():
                raise ValueError('A whole crop has no trace patches')
            np.save(work / 'whole_patch_mask.npy', masks)
        elapsed = time.perf_counter() - began
        seconds[view] = elapsed
        tmp = saved.with_suffix('.tmp.npz')
        np.savez(tmp, **arrays, manifest_sha256=cohort.digest, revision=REVISION, extract_s=elapsed)
        tmp.replace(saved)
        print(f'{view}: {elapsed:.1f}s', flush=True)
    write_json(work / 'extraction.json', {'manifest_sha256': cohort.digest, 'revision': REVISION,
                                         'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
                                         'batch': BATCH, 'seconds': seconds, **hashes})


class TwoViewTail(nn.Module):
    def __init__(self, encoder, initial):
        super().__init__()
        from copy import deepcopy

        self.blocks = deepcopy(encoder.blocks[-2:])
        self.norm = deepcopy(encoder.norm)
        self.head = nn.Linear(3 * WIDTH, 1).cuda()
        weight, bias = initial['coef'], initial['intercept']
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(weight))
            self.head.bias.copy_(torch.as_tensor(bias))

    def forward(self, whole, local, trace):
        tokens = suffix(self, torch.cat((whole, local)))
        whole, local = tokens.chunk(2)
        return self.head(torch.cat((*pooled(whole, trace), *pooled(local, None)), dim=1)).squeeze(1).float()


def tail_inputs(caches, ids):
    return [torch.from_numpy(a[ids]).cuda() for a in caches]


@torch.inference_mode()
def tail_scores(tail, caches, ids):
    tail.eval()
    with torch.autocast('cuda', torch.float16):
        return np.concatenate([tail(*tail_inputs(caches, batch)).sigmoid().cpu().numpy()
                               for batch in np.array_split(ids, (len(ids) + 15) // 16)])


def adapt(work, cohort):
    model = load_encoder(work)
    caches = [np.load(work / f'{name}.npy', mmap_mode='r', allow_pickle=False)
              for name in ('whole_prefix', 'tight_prefix', 'whole_patch_mask')]
    for sample, (train, val, test) in leave_sample_out(cohort):
        folder = work / sample
        destination = folder / f'{ADAPTED}.npz'
        if destination.exists():
            with np.load(destination, allow_pickle=False) as previous:
                if previous['manifest_sha256'].item() != cohort.digest or not (folder / f'{ADAPTED}.pt').exists():
                    raise ValueError(f'Incomplete adapted checkpoint for {sample}')
            continue
        print(f'{sample}: adapting final two blocks on {len(train)} candidates', flush=True)
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        with np.load(folder / 'whole_trace_tight.npz', allow_pickle=False) as linear:
            tail = TwoViewTail(model, linear)
            balance = linear['balance'].item()
            probe = tail_scores(tail, caches, val[:128])
            np.testing.assert_allclose(probe, linear['validation'][:len(probe)], atol=.005, rtol=0)
        optimizer = torch.optim.AdamW([{'params': [*tail.blocks.parameters(), *tail.norm.parameters()], 'lr': 1e-5},
                                      {'params': tail.head.parameters(), 'lr': 2e-4}], weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda')
        _, weights = fit_sample(cohort.codes[train], balance, rng)
        y = torch.as_tensor(cohort.y[train], device='cuda', dtype=torch.float32)
        w = torch.as_tensor(weights, device='cuda', dtype=torch.float32)
        start = time.perf_counter()
        best_quality = (-np.inf, -np.inf)
        val_real = ~np.isin(cohort.codes[val], (1, 7, 8))
        val_false = cohort.y[val] == 1
        labeled = val_real | val_false
        for epoch in range(1, 5):
            tail.train()
            for batch in np.array_split(rng.permutation(len(train)), (len(train) + 15) // 16):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', torch.float16):
                    logits = tail(*tail_inputs(caches, train[batch]))
                    loss = F.binary_cross_entropy_with_logits(logits, y[batch], weight=w[batch])
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            pv = tail_scores(tail, caches, val)
            reference = np.sort(pv[val_real])[::-1]
            reject = np.mean([(pv[val_false] > reference[len(reference)*budget//1000]).mean()
                              for budget in (0, 5, 10, 20)])
            target = val_real[labeled]
            order = np.argsort(pv[labeled], kind='stable')
            ranked = target[order]
            ap = np.sum((np.cumsum(ranked) / np.arange(1, len(ranked) + 1)) * ranked) / ranked.sum()
            print(f'{sample}: epoch {epoch}, conservative rejection={reject:.5f}, real AP={ap:.5f}, '
                  f'{time.perf_counter()-start:.1f}s', flush=True)
            if (reject, ap) > best_quality:
                best_quality, best_epoch = (reject, ap), epoch
                best_val = pv
                torch.save(tail.state_dict(), folder / f'{ADAPTED}.pt')
        tail.load_state_dict(torch.load(folder / f'{ADAPTED}.pt', weights_only=True))
        held = tail_scores(tail, caches, test)
        tmp = destination.with_suffix('.tmp.npz')
        np.savez(tmp, validation=best_val, test=held, manifest_sha256=cohort.digest, validation_idx=val, test_idx=test,
                 epoch=best_epoch, balance=balance, val_mean_reject=best_quality[0], val_real_ap=best_quality[1],
                 fit_s=time.perf_counter() - start)
        tmp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'adapt', 'time'))
    args = parser.parse_args()
    data = Path('data')
    work = data / 'dna2graph-dinov2'
    cohort = Cohort(data / 'classification-pilot-staging')
    torch.set_num_threads(2)
    if args.stage == 'time':
        from .dinov2_timing import gpu_timing

        gpu_timing(work, cohort)
    elif args.stage == 'extract':
        extract(data, work, cohort)
    else:
        adapt(work, cohort)


if __name__ == '__main__':
    main()
