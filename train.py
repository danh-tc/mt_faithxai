import argparse
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.fake_dataset import FakeDataset
from losses.conditional_loss import ConditionalLoss
from models.mt_faithxai import MTFaithXAI


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',       type=str, required=True)
    p.add_argument('--seed',         type=int, default=42)
    p.add_argument('--resume',       type=str, default=None)
    p.add_argument('--epochs',       type=int, default=None)
    p.add_argument('--phase',        type=str, default='train',
                   choices=['train', 'eval_xai', 'eval_cross'])
    p.add_argument('--save_dir',     type=str, default=None)
    p.add_argument('--fast_dev_run', action='store_true',
                   help='Test pipeline voi fake data tren CPU (~30 giay)')
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ts():
    return time.strftime('%H:%M:%S')


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['training']['epochs'] = int(args.epochs)

    # ── fast_dev_run ────────────────────────────────────────────
    if args.fast_dev_run:
        print("=" * 55)
        print("[fast_dev_run] FakeDataset | 2 epochs | CPU | no wandb")
        print("=" * 55)
        cfg['training']['epochs']     = 2
        cfg['training']['batch_size'] = 2
        cfg['data']['num_workers']    = 0
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # ────────────────────────────────────────────────────────────

    set_seed(args.seed)

    # Dataset
    if args.fast_dev_run:
        train_ds = FakeDataset(n=10)
        val_ds   = FakeDataset(n=10)
    else:
        from data.busi_dataset import BUSIDataset
        train_ds = BUSIDataset(cfg['data']['busi_root'], mode='train')
        val_ds   = BUSIDataset(cfg['data']['busi_root'], mode='val')

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['training']['batch_size'],
        num_workers=cfg['data'].get('num_workers', 0),
        pin_memory=cfg['data'].get('pin_memory', False) and device.type == 'cuda',
        shuffle=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg['training']['batch_size'],
        num_workers=cfg['data'].get('num_workers', 0),
        shuffle=False,
    )

    # Model
    model = MTFaithXAI(
        num_classes        = cfg['model']['num_classes'],
        pretrained         = not args.fast_dev_run,
        use_attention_gate = cfg['model'].get('use_attention_gate', True),
        use_decoder        = cfg['model'].get('use_decoder', True),
    ).to(device)

    loss_fn = ConditionalLoss(
        lambda1 = cfg['loss']['lambda1'],
        lambda2 = cfg['loss']['lambda2'],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = cfg['training']['lr'],
        weight_decay = cfg['training']['weight_decay'],
    )

    scheduler = None
    if not args.fast_dev_run and cfg['training'].get('scheduler') == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max   = cfg['training'].get('t_max', cfg['training']['epochs']),
            eta_min = cfg['training'].get('eta_min', 1e-6),
        )

    # ── Resume ──────────────────────────────────────────────────
    start_epoch = 0
    save_dir = args.save_dir or cfg['checkpoint']['save_dir']
    ckpt_path = os.path.join(save_dir, f"seed{args.seed}_last.pth")

    resume_path = args.resume or (
        ckpt_path if (not args.fast_dev_run and os.path.exists(ckpt_path)) else None
    )
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt.get('epoch', 0)
        print(f"[{_ts()}] Resumed from epoch {start_epoch}: {resume_path}")
    # ────────────────────────────────────────────────────────────

    total_epochs = cfg['training']['epochs']

    # Skip nếu đã train đủ
    if start_epoch >= total_epochs:
        print(f"[{_ts()}] Already trained {start_epoch}/{total_epochs} epochs — skip.")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Training loop
    for epoch in range(start_epoch, total_epochs):
        model.train()
        train_loss_sum = 0.0
        n_batches = len(train_loader)

        pbar = tqdm(
            train_loader,
            desc=f"[{_ts()}] Epoch {epoch+1}/{total_epochs} train",
            leave=False,
            ncols=90,
        )
        for batch in pbar:
            images, masks, labels = [b.to(device) for b in batch]
            optimizer.zero_grad()

            if cfg['training'].get('precision') == 'bf16' and device.type == 'cuda':
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    logits, seg_map = model(images)
                    loss = loss_fn(logits, seg_map, labels, masks)
            else:
                logits, seg_map = model(images)
                loss = loss_fn(logits, seg_map, labels, masks)

            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = train_loss_sum / n_batches

        val_loss = 0.0
        if not args.fast_dev_run:
            model.eval()
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"[{_ts()}] Epoch {epoch+1}/{total_epochs} val  ",
                                  leave=False, ncols=90):
                    images, masks, labels = [b.to(device) for b in batch]
                    logits, seg_map = model(images)
                    val_loss += loss_fn(logits, seg_map, labels, masks).item()
            val_loss /= len(val_loader)

        if scheduler is not None:
            scheduler.step()

        # Per-epoch checkpoint
        if not args.fast_dev_run:
            torch.save({
                'epoch':                epoch + 1,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss':             val_loss,
                'config':               cfg,
                'seed':                 args.seed,
            }, ckpt_path)

        if args.fast_dev_run:
            print(f"[{_ts()}] Epoch {epoch+1}/{total_epochs} — train_loss: {train_loss:.4f}")
        else:
            print(f"[{_ts()}] Epoch {epoch+1}/{total_epochs} — train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}")

    if args.fast_dev_run:
        print("\nfast_dev_run PASSED -- pipeline hoat dong dung")
    else:
        print(f"[{_ts()}] Checkpoint saved: {ckpt_path}")


if __name__ == '__main__':
    main()
