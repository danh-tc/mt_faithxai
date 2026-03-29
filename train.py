import argparse
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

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


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg['training']['epochs'] = int(args.epochs)

    # ── fast_dev_run: override tất cả settings ─────────────────────────────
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
    # ───────────────────────────────────────────────────────────────────────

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
        shuffle=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg['training']['batch_size'],
        num_workers=cfg['data'].get('num_workers', 0),
        shuffle=False,
    )

    # Model — fast_dev_run không download pretrained weights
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

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        state = ckpt.get('model_state_dict', ckpt)
        model.load_state_dict(state, strict=False)
        print(f"Resumed checkpoint: {args.resume}")

    # Training loop
    last_loss = 0.0
    for epoch in range(cfg['training']['epochs']):
        model.train()
        for batch in train_loader:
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
            last_loss = loss.item()

        if scheduler is not None:
            scheduler.step()

        val_loss = 0.0
        if not args.fast_dev_run:
            model.eval()
            with torch.no_grad():
                for batch in val_loader:
                    images, masks, labels = [b.to(device) for b in batch]
                    logits, seg_map = model(images)
                    val_loss += loss_fn(logits, seg_map, labels, masks).item()
            val_loss /= len(val_loader)

        if args.fast_dev_run:
            print(f"Epoch {epoch+1}/{cfg['training']['epochs']} -- train_loss: {last_loss:.4f}")
        else:
            print(f"Epoch {epoch+1}/{cfg['training']['epochs']} -- train_loss: {last_loss:.4f}  val_loss: {val_loss:.4f}")

    if args.fast_dev_run:
        print("\nfast_dev_run PASSED -- pipeline hoat dong dung")
        print("   Co the bat RunPod va chay training that.")
    else:
        save_dir = args.save_dir or cfg['checkpoint']['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        ckpt_path = os.path.join(save_dir, f"seed{args.seed}_last.pth")
        torch.save({
            'epoch':             cfg['training']['epochs'],
            'model_state_dict':  model.state_dict(),
        }, ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")


if __name__ == '__main__':
    main()
