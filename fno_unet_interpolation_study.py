"""Does a Fourier Neural Operator really change resolution? (article: report/article_fno_darcy.pdf)

Trains a TFNO and two U-Nets on 16x16 Darcy flow, then predicts on 32x32 in two ways:
  direct        the network receives the 32x32 permeability
  interpolated  the network predicts at 16x16 and the pressure is interpolated linearly
Errors are relative, on the pressure u and on the flux v = -a grad(u), averaged over 50 test cases.

  python fno_unet_interpolation_study.py --budget small            # 256 samples, 10 epochs
  python fno_unet_interpolation_study.py --budget large            # 1000 samples, 50 epochs
  python fno_unet_interpolation_study.py --budget large --modes    # number of Fourier modes
"""
import argparse
import contextlib
import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop import H1Loss
from neuralop.data.datasets import load_darcy_flow_small
from neuralop.models import TFNO
from neuralop.training import Trainer

warnings.filterwarnings("ignore")
torch.set_num_threads(1)      # same numbers as in the article
BUDGETS = {"small": (256, 10), "large": (1000, 50)}


class DoubleConv(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GELU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.GELU())


class UNet(nn.Module):
    def __init__(self, base, depth):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.stem = DoubleConv(1, base)
        self.down = nn.ModuleList(DoubleConv(ch[i], ch[i + 1]) for i in range(depth))
        self.middle = DoubleConv(ch[-1], ch[-1])
        self.up = nn.ModuleList(nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2),
                                               DoubleConv(2 * ch[i], ch[i])]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x, **kwargs):
        x = self.stem(x)
        skips = []
        for block in self.down:
            skips.append(x)
            x = block(F.max_pool2d(x, 2))
        x = self.middle(x)
        for up, dec in self.up:
            x = dec(torch.cat([skips.pop(), up(x)], dim=1))
        return self.head(x)


def tfno(modes=12, width=16):
    return TFNO(n_modes=(modes, modes), in_channels=1, out_channels=1, hidden_channels=width, n_layers=4,
                projection_channel_ratio=128 // width, factorization="tucker",
                implementation="factorized", rank=0.2)


def load_data(n_train):
    with contextlib.redirect_stdout(io.StringIO()):
        return load_darcy_flow_small(n_train=n_train, batch_size=16, n_tests=[50, 50],
                                     test_resolutions=[16, 32], test_batch_sizes=[50, 50])


def train(build, seed, n_train, epochs, lr):
    train_loader, test_loaders, processor = load_data(n_train)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    loss = H1Loss(d=2)
    with contextlib.redirect_stdout(io.StringIO()):
        Trainer(model=model, n_epochs=epochs, device="cpu", verbose=False, data_processor=processor,
                eval_interval=10 ** 6).train(
            train_loader=train_loader, test_loaders=test_loaders, optimizer=optimizer, scheduler=scheduler,
            regularizer=False, training_loss=loss, eval_losses={"h1": loss})
    return model, test_loaders, processor


@torch.no_grad()
def predict(model, loader, processor):
    """Prediction in physical units (the processor undoes the output normalization)."""
    model.eval()
    processor.eval()
    batch = next(iter(loader))
    a, u = batch["x"].float(), batch["y"].float()
    sample = processor.preprocess({k: v.clone() for k, v in batch.items()})
    pred, _ = processor.postprocess(model(**sample), sample)
    return a[:, 0], u[:, 0], pred[:, 0]


def interpolate(u16):
    """16x16 to 32x32. The coarse points are every other fine point, and u = 0 past the last one."""
    padded = F.pad(u16[:, None], (0, 1, 0, 1))
    return F.interpolate(padded, size=(33, 33), mode="bilinear", align_corners=True)[:, 0, :32, :32]


def flux(a, u):
    k = (3 + 9 * a)[:, 1:-1, 1:-1] * u.shape[-1] / 2      # permeability 3 or 12, centred differences
    return torch.stack([-k * (u[:, 2:, 1:-1] - u[:, :-2, 1:-1]), -k * (u[:, 1:-1, 2:] - u[:, 1:-1, :-2])], 1)


def relative_error(pred, true):
    return ((pred - true).flatten(1).norm(dim=1) / true.flatten(1).norm(dim=1)).mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budget", choices=BUDGETS, default="small")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--modes", action="store_true", help="compare 8, 12 and 16 Fourier modes instead of the U-Nets")
    args = p.parse_args()
    n_train, epochs = BUDGETS[args.budget]

    if args.modes:
        configs = {f"TFNO, {m} modes": (lambda m=m: tfno(m), 5e-3) for m in (8, 12, 16)}
    else:
        # At 5e-3 some long trainings of the large U-Net stay stuck, hence the smaller step
        configs = {"TFNO": (tfno, 5e-3),
                   "U-Net": (lambda: UNet(16, 4), 1e-3 if args.budget == "large" else 5e-3),
                   "small U-Net": (lambda: UNet(4, 2), 5e-3)}

    rows = []
    for name, (build, lr) in configs.items():
        for seed in range(args.runs):
            model, loaders, processor = train(build, seed, n_train, epochs, lr)
            a16, u16, p16 = predict(model, loaders[16], processor)
            a32, u32, p32 = predict(model, loaders[32], processor)
            if not torch.allclose(u32[:, ::2, ::2], u16):
                raise SystemExit("The 16x16 and 32x32 test sets do not hold the same cases. Use the files of "
                                 "github.com/neuraloperator/neuraloperator (neuralop/data/datasets/data).")
            for where, a, u, pred in [("16", a16, u16, p16), ("32 direct", a32, u32, p32),
                                      ("32 interpolated", a32, u32, interpolate(p16))]:
                rows.append(dict(model=name, params=sum(q.numel() for q in model.parameters()), seed=seed, grid=where,
                                 pressure=100 * relative_error(pred, u),
                                 flux=100 * relative_error(flux(a, pred), flux(a, u))))
            print(name, "run", seed, {r["grid"]: round(r["pressure"], 1) for r in rows[-3:]}, flush=True)

    df = pd.DataFrame(rows)
    print("\nInterpolating the exact solution: pressure %.1f %%, flux %.1f %%" % (
        100 * relative_error(interpolate(u16), u32), 100 * relative_error(flux(a32, interpolate(u16)), flux(a32, u32))))
    print("\nRelative errors in % (mean and standard deviation)")
    print(df.groupby(["model", "params", "grid"], sort=False)[["pressure", "flux"]].agg(["mean", "std"]).round(1).to_string())

    grids = ["16", "32 direct", "32 interpolated"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for ax, metric in zip(axes, ["pressure", "flux"]):
        for j, (name, d) in enumerate(df.groupby("model", sort=False)):
            ax.plot([grids.index(g) + 0.2 * (j - 1) for g in d.grid], d[metric], "o", ms=4, alpha=0.7, label=name)
        ax.set_yscale("log")
        ax.set_xticks(range(3), grids)
        ax.set_title(f"Relative error on the {metric} (%)")
    axes[0].legend()
    plt.show()


if __name__ == "__main__":
    main()
