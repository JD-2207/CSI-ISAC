"""Train the los15 100k joint recon+loc model with the GEOGRAPHIC split, matching the
lrec_0.01 recipe (fixed weighting, lambda_rec=0.01) so the ISAC frontier (exp/isac_frontier.py)
can report the HONEST generalization loc CDF instead of the optimistic random-split number.
Same hyperparams as checkpoint/loc_weight_sweep/lrec_0.01.pt, only split_mode differs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multitask_train import train_multitask

if __name__ == "__main__":
    r = train_multitask(
        data_dir="data/rt_munich_64ant_100000ue_los15", task="joint",
        weighting="fixed", lambda_rec=0.01, training_schedule="joint",
        epochs=120, warmup_epochs=15, backbone="csinet", encoded_dim=256,
        batch_size=32, lr=1e-3, snr_val=10.0, seed=42,
        split_mode="geographic", split_block_m=25.0, split_margin_m=5.0,
        save_path="checkpoint/loc_weight_sweep/lrec_0.01_geo.pt")
    print("GEO JOINT TRAIN DONE:", r["test"])
