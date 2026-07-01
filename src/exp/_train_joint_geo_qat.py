"""Train a QAT (code_bits=3 -> 768 bits) geo-split joint recon+loc model on los15 100k,
matching the lrec_0.01 recipe, for the MATCHED-OVERHEAD DL-ISAC point on the ISAC frontier
(post-hoc quantizing the continuous model is invalid -- the code must be quantization-aware).
Run AFTER exp/_train_joint_geo.py finishes (one GPU job at a time).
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
        batch_size=32, lr=1e-3, snr_val=10.0, seed=42, code_bits=3,
        split_mode="geographic", split_block_m=25.0, split_margin_m=5.0,
        save_path="checkpoint/loc_weight_sweep/lrec_0.01_geo_qat3.pt")
    print("GEO QAT JOINT TRAIN DONE:", r["test"])
