import json
import math
import os
import random
import time

import numpy as np
import torch

from evaluation.metrics import quick_cider
from training import checkpoint
from training.losses import caption_loss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


class Trainer:
    """Teacher-forced training; selects the checkpoint by val CIDEr (greedy), not val loss."""

    def __init__(self, model, tok, train_batches, val_batches, val_feats, val_refs, cfg):
        self.m, self.tok, self.cfg = model, tok, cfg
        self.train_b, self.val_b = train_batches, val_batches
        self.val_feats, self.val_refs = val_feats, val_refs
        t = cfg["train"]
        self.out = t["out_dir"]
        os.makedirs(self.out, exist_ok=True)
        groups = []
        for prefix_is_enc, lr in ((False, t["lr"]), (True, t.get("encoder_lr", t["lr"]))):
            ps = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder.") == prefix_is_enc]
            groups += [{"params": [p for p in ps if p.ndim >= 2], "weight_decay": t["weight_decay"], "lr": lr},
                       {"params": [p for p in ps if p.ndim < 2], "weight_decay": 0.0, "lr": lr}]
        self.opt = torch.optim.AdamW([g for g in groups if g["params"]], fused=True)
        total = t["epochs"] * len(train_batches)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: warmup_cosine(s, t["warmup_steps"], total))
        self.amp = getattr(torch, t["amp_dtype"])
        # grouped batches have a varying number of images -> avoid recompiles
        self.step_fn = torch.compile(self._step) if t.get("compile", True) and not train_batches.group else self._step

    def _step(self, x, inv, tokens):
        with torch.autocast("cuda", self.amp):
            logits = self.m(x, tokens[:, :-1], inv)
        return caption_loss(logits, tokens[:, 1:], self.tok.pad_id, self.cfg["train"]["label_smoothing"])

    @torch.no_grad()
    def val_loss(self):
        self.m.eval()
        tot, n = 0.0, 0
        for x, inv, y in self.val_b:
            k = (y[:, 1:] != self.tok.pad_id).sum().item()
            tot += self._step(x, inv, y).item() * k
            n += k
        return tot / n

    @torch.no_grad()
    def val_cider(self, bs=500):
        self.m.eval()
        preds = {}
        ids = list(self.val_refs)
        for s in range(0, len(ids), bs):
            with torch.autocast("cuda", self.amp):
                out = self.m.generate(self.val_feats[s : s + bs], self.tok.start_id, self.tok.end_id,
                                      self.cfg["eval"]["max_gen_len"])
            preds.update({ids[s + i]: self.tok.decode(o) for i, o in enumerate(out)})
        return quick_cider(preds, self.val_refs), preds

    def fit(self):
        t = self.cfg["train"]
        best, bad, log = -1.0, 0, open(os.path.join(self.out, "metrics.jsonl"), "a")
        torch.cuda.reset_peak_memory_stats()
        for ep in range(t["epochs"]):
            self.m.train()
            t0, run, nb = time.time(), 0.0, 0
            for x, inv, y in self.train_b:
                loss = self.step_fn(x, inv, y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.m.parameters(), t["grad_clip"])
                self.opt.step()
                self.sched.step()
                run += loss.detach()
                nb += 1
            train_time = time.time() - t0
            vl = self.val_loss()
            cider, preds = self.val_cider()
            rec = {"epoch": ep + 1, "train_loss": (run / nb).item(), "val_loss": vl, "val_cider_quick": cider,
                   "lr": self.sched.get_last_lr()[0], "grad_norm": gn.item(), "epoch_s": round(train_time, 1),
                   "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            checkpoint.save(os.path.join(self.out, "last.pt"), self.m, self.opt, epoch=ep + 1, cfg=self.cfg)
            if cider > best:
                best, bad = cider, 0
                checkpoint.save(os.path.join(self.out, "best.pt"), self.m, epoch=ep + 1, cfg=self.cfg, val_cider=cider)
                json.dump(dict(list(preds.items())[:200]), open(os.path.join(self.out, "val_samples.json"), "w"), indent=0)
            else:
                bad += 1
                if bad >= t["patience"]:
                    print(f"early stop at epoch {ep + 1}, best quick CIDEr {best:.4f}")
                    break
        return best
