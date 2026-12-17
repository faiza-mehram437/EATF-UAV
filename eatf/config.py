"""All experiment settings live here. Nothing is hard-coded elsewhere.

dataset = "vid" (DEFAULT, answers Reviewer 2 comment 3): VisDrone2019-VID video clips.
    Windows are 10 consecutive (sub-sampled) frames of ONE clip; splits are by CLIP.
dataset = "det": the original VisDrone2019-DET still images (no real temporal order);
    kept only to reproduce the submitted setting.
"""
from dataclasses import dataclass, asdict


@dataclass
class Profile:
    name: str
    dataset: str = "vid"
    # ---- DET (still images): image counts, split by IMAGE
    n_train: int = 1500
    n_cal: int = 300
    n_test: int = 300
    n_zeroday: int = 190
    # ---- VID (video): frames sampled per clip, split by CLIP
    frame_step: int = 5              # keep every 5th frame (~6 fps for 30 fps video)
    frames_per_clip: int = 60        # held-in pool, VisDrone2019-VID-train (56 clips)
    zd_frames_per_clip: int = 45     # zero-day pool, VisDrone2019-VID-val (7 clips)
    cal_clips: int = 8
    test_clips: int = 8              # the rest of the 56 train clips are used for training
    # attacks (pixel space, images in [0,1])
    eps_space: str = "pixel"         # "normalized" = original pipeline's units (eps on ImageNet-normalised input)
    eps: float = 0.03
    pgd_iters: int = 5
    deepfool_iters: int = 200
    square_eps: float = 0.05
    square_iters: int = 300
    cw_iters: int = 200
    cw_norm: str = "l2"              # "l2" (standard C&W) or "linf"
    cw_search_steps: int = 5
    # model / signals
    seq_len: int = 10
    lstm_hidden: int = 128
    lstm_layers: int = 2
    lstm_dropout: float = 0.3
    lstm_epochs: int = 40
    lstm_patience: int = 6
    lstm_lr: float = 1e-3
    lstm_batch: int = 64
    shap_background: int = 50
    shap_nsamples: int = 100
    if_fit_sequences: int = 200
    if_estimators: int = 200
    lid_k: int = 20
    attack_batch: int = 4
    n_classes: int = 10

    def dict(self):
        return asdict(self)


PROFILES = {
    # full-size study on VisDrone-VID (56 + 7 clips)
    "paper": Profile("paper"),
    # CPU-friendly VID study (~3-5 h on a laptop CPU for stage 1)
    "cpu": Profile("cpu", frames_per_clip=40, zd_frames_per_clip=30,
                   deepfool_iters=50, cw_iters=100, cw_search_steps=3, shap_nsamples=50),
    # the submitted manuscript's DET setting (Table 1 sizes), for reference only
    "paper_det": Profile("paper_det", dataset="det"),
    "cpu_det": Profile("cpu_det", dataset="det", n_train=600, n_cal=150, n_test=150, n_zeroday=100,
                       deepfool_iters=50, cw_iters=100, cw_search_steps=3, shap_nsamples=50),
    # what fits the 350 complete image/annotation pairs found on the user's PC (DET stills)
    "staged_det": Profile("staged_det", dataset="det", n_train=190, n_cal=50, n_test=50, n_zeroday=60,
                          deepfool_iters=200, cw_iters=100, cw_search_steps=3, shap_nsamples=50,
                          if_fit_sequences=120, shap_background=40),
    # UAVDT drone video (50 clips: 42 held-in -> 26 train / 8 cal / 8 test, 8 zero-day; 20 frames each)
    "uavdt": Profile("uavdt", dataset="uavdt", cal_clips=8, test_clips=8, if_fit_sequences=150),
    # same settings, eps in the ORIGINAL pipeline's normalised units with true image bounds
    "paper_det_norm": Profile("paper_det_norm", dataset="det", eps_space="normalized"),
    "uavdt_norm": Profile("uavdt_norm", dataset="uavdt", cal_clips=8, test_clips=8, if_fit_sequences=150,
                          eps_space="normalized"),
    # code tests on synthetic data only
    "smoke": Profile("smoke", frames_per_clip=14, zd_frames_per_clip=14, cal_clips=2, test_clips=2,
                     deepfool_iters=3, cw_iters=3, cw_search_steps=1, square_iters=5, pgd_iters=2,
                     lstm_epochs=3, lstm_patience=2, shap_background=8, shap_nsamples=10,
                     if_fit_sequences=20, if_estimators=20, lid_k=5),
    "smoke_det": Profile("smoke_det", dataset="det", n_train=60, n_cal=24, n_test=24, n_zeroday=24,
                         deepfool_iters=3, cw_iters=3, cw_search_steps=1, square_iters=5, pgd_iters=2,
                         lstm_epochs=3, lstm_patience=2, shap_background=8, shap_nsamples=10,
                         if_fit_sequences=20, if_estimators=20, lid_k=5),
}

SEEDS = [42, 123, 456, 789, 1000]   # same list as the original evaluate_eatf.py
POOL_SEED = 42          # fixes WHICH images/frames are in the pool (attacks are generated once)
HEAD_SEED = 42          # fixes the attacker's auxiliary classifier head
ATTACKS_HELD_IN = ["fgsm", "pgd"]
ATTACKS_ZERO_DAY = ["deepfool", "squareattack", "cw"]
