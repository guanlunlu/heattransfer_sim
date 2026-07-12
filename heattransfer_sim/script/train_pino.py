"""Train a PINO (physics-informed FNO) for the PCB thin-plate thermal model.

The FNO maps the normalized operating-point channels [q'', h, lx, ly] to the
normalized temperature rise theta. On top of the data loss against the
finite-difference reference solutions, a physics residual of

    k_eff * t * laplacian(theta) - 2 * h(x,y) * theta + q'' = 0

(h includes convection and linearized surface radiation, taken from the
input channel) is evaluated on the network output with finite differences (per-sample grid
spacing, since board size varies), following the structure of the official
darcy_physics_informed example.

Usage (inside the physicsnemo container, from /workspace):
    python heattransfer_sim/script/generate_dataset.py          # once
    python heattransfer_sim/script/train_pino.py --max-epochs 100
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from physicsnemo.models.fno import FNO

try:  # physicsnemo >= 25.08 layout
    from physicsnemo.utils.checkpoint import save_checkpoint
    from physicsnemo.utils.logging import LaunchLogger
except ImportError:  # 25.06 container (physicsnemo 1.1.0)
    from physicsnemo.launch.utils import save_checkpoint
    from physicsnemo.launch.logging import LaunchLogger

from heat_solver import GRID_N, H_REF, Q_REF, THETA_REF


class PlateDataset(Dataset):
    """Map-style dataset over the HDF5 files written by generate_dataset.py."""

    def __init__(self, file_path):
        self.file_path = str(file_path)
        with h5py.File(self.file_path, "r") as f:
            self.n = f["invar"].shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        with h5py.File(self.file_path, "r") as f:
            invar = torch.from_numpy(f["invar"][idx])
            outvar = torch.from_numpy(f["outvar"][idx])
            params = torch.from_numpy(f["params"][idx])
        return invar, outvar, params


def physics_residual(theta_norm, invar, params):
    """Normalized PDE residual on the network output (interior points only).

    theta_norm : (B, 1, N, N) network output
    invar      : (B, 4, N, N) [q_norm, h_norm(x,y), lx_norm, ly_norm]
    params     : (B, 6) physical [lx, ly, thickness, k_eff, h_mean, t_ambient]

    h is taken from the input channel (spatially varying: convection +
    linearized radiation), matching the equation the FD ground truth solved.
    """
    n = theta_norm.shape[-1]
    theta = theta_norm * THETA_REF
    q = invar[:, 0:1] * Q_REF
    lx, ly = params[:, 0], params[:, 1]
    kt = (params[:, 3] * params[:, 2]).view(-1, 1, 1, 1)
    h = invar[:, 1:2] * H_REF
    dx2 = (lx / (n - 1)).view(-1, 1, 1, 1) ** 2
    dy2 = (ly / (n - 1)).view(-1, 1, 1, 1) ** 2

    # tensors are indexed [b, c, j (y), i (x)]
    theta_xx = (theta[..., :, 2:] - 2 * theta[..., :, 1:-1] + theta[..., :, :-2]) / dx2
    theta_yy = (theta[..., 2:, :] - 2 * theta[..., 1:-1, :] + theta[..., :-2, :]) / dy2

    interior = lambda t: t[..., 1:-1, 1:-1]
    res = (
        kt * (theta_xx[..., 1:-1, :] + theta_yy[..., :, 1:-1])
        - 2 * interior(h) * interior(theta)
        + interior(q)
    )
    return res / Q_REF  # O(1) scaling


@torch.no_grad()
def validation_step(model, dataloader, device, epoch, outdir):
    model.eval()
    loss_epoch, n_batches = 0.0, 0
    for invar, outvar, _ in dataloader:
        invar, outvar = invar.to(device), outvar.to(device)
        pred = model(invar)
        loss_epoch += F.mse_loss(outvar, pred).item()
        n_batches += 1

    truth = outvar[0, 0].cpu().numpy() * THETA_REF
    est = pred[0, 0].cpu().numpy() * THETA_REF
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, (img, title) in zip(
        ax,
        [(truth, "FD truth dT [K]"), (est, "PINO dT [K]"), (np.abs(truth - est), "abs error [K]")],
    ):
        im = a.imshow(img, origin="lower", vmin=None if title.startswith("abs") else truth.min(),
                      vmax=None if title.startswith("abs") else truth.max())
        a.set_title(title)
        plt.colorbar(im, ax=a)
    fig.savefig(outdir / f"validation_epoch{epoch:04d}.png", bbox_inches="tight")
    plt.close(fig)

    model.train()
    return loss_epoch / n_batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, default="heattransfer_sim/data")
    parser.add_argument("--outdir", type=str, default="heattransfer_sim/outputs")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--start-lr", type=float, default=1e-3)
    parser.add_argument("--lr-gamma", type=float, default=0.999)
    parser.add_argument("--physics-weight", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.outdir)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    LaunchLogger.initialize()

    train_loader = DataLoader(
        PlateDataset(Path(args.data_dir) / "train.hdf5"),
        batch_size=args.batch_size, shuffle=True, num_workers=2,
    )
    val_loader = DataLoader(
        PlateDataset(Path(args.data_dir) / "validation.hdf5"),
        batch_size=args.batch_size, shuffle=False,
    )

    model = FNO(
        in_channels=4,
        out_channels=1,
        decoder_layers=1,
        decoder_layer_size=32,
        dimension=2,
        latent_channels=32,
        num_fno_layers=4,
        num_fno_modes=16,
        padding=9,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.start_lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)

    for epoch in range(args.max_epochs):
        with LaunchLogger(
            "train", epoch=epoch, num_mini_batch=len(train_loader), epoch_alert_freq=10
        ) as log:
            for invar, outvar, params in train_loader:
                invar = invar.to(device)
                outvar = outvar.to(device)
                params = params.to(device)

                optimizer.zero_grad()
                pred = model(invar)

                loss_data = F.mse_loss(outvar, pred)
                res = physics_residual(pred, invar, params)
                loss_pde = F.l1_loss(res, torch.zeros_like(res))
                loss = loss_data + args.physics_weight * loss_pde

                loss.backward()
                optimizer.step()
                log.log_minibatch(
                    {"loss_data": loss_data.detach(), "loss_pde": loss_pde.detach()}
                )
            scheduler.step()
            log.log_epoch({"Learning Rate": optimizer.param_groups[0]["lr"]})

        with LaunchLogger("valid", epoch=epoch) as log:
            error = validation_step(model, val_loader, device, epoch, outdir / "plots")
            log.log_epoch({"Validation error": error})

        save_checkpoint(
            str(outdir / "checkpoints"),
            models=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
        )


if __name__ == "__main__":
    main()
