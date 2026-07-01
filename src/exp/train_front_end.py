"""Train a plain MSE recon front end (D0) for the generative flow decoder.

Mirrors exp_beam_loss.train_one's config (beam_loss_weight=0 = pure NMSE) so the
resulting checkpoint is config-identical to results/beam_loss/10k_los15/dl_mse.pt,
but on a chosen dataset/scale. Used to produce the 100k-los15 D0 the scaled flow
decoder freezes (exp_flow_decoder.py --front_end ...).

Run from src/ in venv (GPU):
  mamba run -n venv python exp/train_front_end.py \
      --data_dir data/rt_munich_64ant_100000ue_los15 \
      --epochs 150 --save_path checkpoint/recon_mse_100k_los15.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multitask_train import train_multitask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/rt_munich_64ant_100000ue_los15")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--encoded_dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_path", default="checkpoint/recon_mse_100k_los15.pt")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    res = train_multitask(
        data_dir=args.data_dir, task="recon", encoded_dim=args.encoded_dim,
        epochs=args.epochs, batch_size=args.batch_size, warmup_epochs=0, lr=args.lr,
        backbone="csinet", snr_model="uniform", snr_train=(0.0, 20.0), snr_val=10.0,
        use_magnitude=True, angular_dft=True, seed=args.seed, save_path=args.save_path,
        weighting="fixed", beam_loss_weight=0.0)
    print(f"\nDONE -> {args.save_path} | test NMSE = {res['test']['nmse_db']:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
