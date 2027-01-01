# E4: bỏ từng loss hoặc module, offline + online từ một lần train, 3 seed

Mỗi biến thể chỉ khác SSM-DAN đầy đủ đúng một thành phần. Stage 1 = `no_tta_acc`, online = `online_test_acc`, offline = `test_acc`. Đối chứng FULL: `ssm_dan-offline_online` (2a: `ssm_dan` và `ssm_dan-online_tta`).

## bcic2a

### `no_adv`: bỏ loss đối kháng

- [bcic2a ssm_dan-no_adv-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_adv-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-no_adv-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_adv-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-no_adv-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_adv-offline_online_seed2.ipynb)

### `no_mmd`: bỏ MMD trên đặc trưng gộp

- [bcic2a ssm_dan-no_mmd-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_mmd-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-no_mmd-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_mmd-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-no_mmd-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_mmd-offline_online_seed2.ipynb)

### `no_tmmd`: bỏ tMMD

- [bcic2a ssm_dan-no_tmmd-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_tmmd-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-no_tmmd-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_tmmd-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-no_tmmd-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_tmmd-offline_online_seed2.ipynb)

### `no_aligner`: bỏ residual aligner

- [bcic2a ssm_dan-no_aligner-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_aligner-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-no_aligner-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_aligner-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-no_aligner-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_aligner-offline_online_seed2.ipynb)

## openbmi

### `no_adv`: bỏ loss đối kháng

- [openbmi ssm_dan-no_adv-offline_online_seed0_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S01-10.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed0_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S11-20.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed0_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S21-30.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed0_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S31-38.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed0_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S39-46.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed0_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed0_S47-54.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S01-10.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S11-20.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S21-30.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S31-38.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S39-46.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed1_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed1_S47-54.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S01-10.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S11-20.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S21-30.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S31-38.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S39-46.ipynb)
- [openbmi ssm_dan-no_adv-offline_online_seed2_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_adv-offline_online_seed2_S47-54.ipynb)

### `no_mmd`: bỏ MMD trên đặc trưng gộp

- [openbmi ssm_dan-no_mmd-offline_online_seed0_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S01-10.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed0_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S11-20.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed0_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S21-30.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed0_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S31-38.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed0_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S39-46.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed0_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed0_S47-54.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S01-10.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S11-20.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S21-30.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S31-38.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S39-46.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed1_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed1_S47-54.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S01-10.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S11-20.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S21-30.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S31-38.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S39-46.ipynb)
- [openbmi ssm_dan-no_mmd-offline_online_seed2_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_mmd-offline_online_seed2_S47-54.ipynb)

### `no_tmmd`: bỏ tMMD

- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S01-10.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S11-20.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S21-30.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S31-38.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S39-46.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed0_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed0_S47-54.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S01-10.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S11-20.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S21-30.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S31-38.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S39-46.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed1_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed1_S47-54.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S01-10.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S11-20.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S21-30.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S31-38.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S39-46.ipynb)
- [openbmi ssm_dan-no_tmmd-offline_online_seed2_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_tmmd-offline_online_seed2_S47-54.ipynb)

### `no_aligner`: bỏ residual aligner

- [openbmi ssm_dan-no_aligner-offline_online_seed0_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S01-10.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed0_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S11-20.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed0_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S21-30.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed0_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S31-38.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed0_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S39-46.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed0_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed0_S47-54.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S01-10.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S11-20.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S21-30.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S31-38.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S39-46.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed1_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed1_S47-54.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S01-10](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S01-10.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S11-20](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S11-20.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S21-30](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S21-30.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S31-38](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S31-38.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S39-46](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S39-46.ipynb)
- [openbmi ssm_dan-no_aligner-offline_online_seed2_S47-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_aligner-offline_online_seed2_S47-54.ipynb)

# E1 nhánh Transformer, offline + online từ một lần train, 3 seed

Backbone Transformer = backbone SSM-DAN với 5 khối SSM thay bằng 5 khối Transformer của TCFormer (như TR-SO). Cùng cách chấm như phần `offline_online` ở dưới: offline giữ tiền xử lý của bài, online trên Zhou/OpenBMI đọc phiên test lọc nhân quả; checkpoint cũ trong input được chấm lại, không train lại.

## TR-DAN (`ssm_dan --variant tr,offline_online`): TR-UDA = `no_tta_acc`, TR-OFF = `test_acc`, TR-ON = `online_test_acc`

- [bcic2a ssm_dan-tr-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-tr-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-tr-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr-offline_online_seed2.ipynb)
- [bcic2b ssm_dan-tr-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr-offline_online_seed0.ipynb)
- [bcic2b ssm_dan-tr-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr-offline_online_seed1.ipynb)
- [bcic2b ssm_dan-tr-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr-offline_online_seed2.ipynb)
- [zhou2016 ssm_dan-tr-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr-offline_online_seed0.ipynb)
- [zhou2016 ssm_dan-tr-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr-offline_online_seed1.ipynb)
- [zhou2016 ssm_dan-tr-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr-offline_online_seed2.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed0_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed0_S01-12.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed0_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed0_S13-24.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed0_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed0_S25-36.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed0_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed0_S37-54.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed1_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed1_S01-12.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed1_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed1_S13-24.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed1_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed1_S25-36.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed1_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed1_S37-54.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed2_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed2_S01-12.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed2_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed2_S13-24.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed2_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed2_S25-36.ipynb)
- [openbmi ssm_dan-tr-offline_online_seed2_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr-offline_online_seed2_S37-54.ipynb)

## TR source-only (`--variant tr_source_only_tta,offline_online`): TR-SO = `no_tta_acc`, TR-ZON = `online_test_acc` (dùng lại checkpoint `ssm_dan-tr_source_only` nếu Add Input)

- [bcic2a ssm_dan-tr_source_only_tta-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0.ipynb)
- [bcic2a ssm_dan-tr_source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-tr_source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2.ipynb)
- [bcic2b ssm_dan-tr_source_only_tta-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0.ipynb)
- [bcic2b ssm_dan-tr_source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1.ipynb)
- [bcic2b ssm_dan-tr_source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2.ipynb)
- [zhou2016 ssm_dan-tr_source_only_tta-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0.ipynb)
- [zhou2016 ssm_dan-tr_source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1.ipynb)
- [zhou2016 ssm_dan-tr_source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed0_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0_S01-14.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed0_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0_S15-28.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed0_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0_S29-41.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed0_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed0_S42-54.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed1_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1_S01-14.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed1_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1_S15-28.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed1_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1_S29-41.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed1_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed1_S42-54.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed2_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2_S01-14.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed2_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2_S15-28.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed2_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2_S29-41.ipynb)
- [openbmi ssm_dan-tr_source_only_tta-offline_online_seed2_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_tta-offline_online_seed2_S42-54.ipynb)

# E1 offline + online từ một lần train (`offline_online`), 3 seed

Mỗi fold train một lần; cùng trọng số Stage 1 được chấm offline (giữ nguyên lọc zero-phase và resample như bài) rồi online. Trên Zhou2016 và OpenBMI, lúc chấm online phiên test được lọc lại theo kiểu nhân quả (bộ lọc của bài ở dạng minimum-phase chạy xuôi, OpenBMI giảm 1000→100 Hz bằng lấy 1/10 mẫu); 2a/2b không lọc nên không đổi. OpenBMI tự tải phiên 2 thô (~0,6 GB/subject) lần đầu để dựng `data/openbmi_causal/`, lưu vào output; lần sau Add Input output đó. Cần GPU (T4 x2) và bật Internet.

Không train lại fold đã có: Add Input dataset checkpoint (`results/<bộ>/<run>/seed<k>/checkpoints` của `ssm_dan`, `ssm_dan-source_only`, `ssm_dan-source_only_tta`), notebook tự tìm, chỉ chấm offline + online bằng checkpoint đó; fold nào không có checkpoint mới train. Không có notebook 2a seed0 source-only: kết quả offline và online đã có (2a không lọc nên điểm online cũ vẫn đúng).

## SSM-DAN (`ssm_dan --variant offline_online`): SSM-UDA = `no_tta_acc`, SSM-OFF = `test_acc`, SSM-ON = `online_test_acc`

- [zhou2016 ssm_dan-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-offline_online_seed0.ipynb)
- [zhou2016 ssm_dan-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-offline_online_seed1.ipynb)
- [zhou2016 ssm_dan-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-offline_online_seed2.ipynb)
- [openbmi ssm_dan-offline_online_seed0_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed0_S01-12.ipynb)
- [openbmi ssm_dan-offline_online_seed0_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed0_S13-24.ipynb)
- [openbmi ssm_dan-offline_online_seed0_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed0_S25-36.ipynb)
- [openbmi ssm_dan-offline_online_seed0_S37-45](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed0_S37-45.ipynb)
- [openbmi ssm_dan-offline_online_seed0_S46-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed0_S46-54.ipynb)
- [openbmi ssm_dan-offline_online_seed1_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed1_S01-12.ipynb)
- [openbmi ssm_dan-offline_online_seed1_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed1_S13-24.ipynb)
- [openbmi ssm_dan-offline_online_seed1_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed1_S25-36.ipynb)
- [openbmi ssm_dan-offline_online_seed1_S37-45](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed1_S37-45.ipynb)
- [openbmi ssm_dan-offline_online_seed1_S46-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed1_S46-54.ipynb)
- [openbmi ssm_dan-offline_online_seed2_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed2_S01-12.ipynb)
- [openbmi ssm_dan-offline_online_seed2_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed2_S13-24.ipynb)
- [openbmi ssm_dan-offline_online_seed2_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed2_S25-36.ipynb)
- [openbmi ssm_dan-offline_online_seed2_S37-45](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed2_S37-45.ipynb)
- [openbmi ssm_dan-offline_online_seed2_S46-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-offline_online_seed2_S46-54.ipynb)

## Source-only (`--variant source_only_tta,offline_online`): SSM-SO = `no_tta_acc`, SSM-ZON = `online_test_acc`

- [bcic2a ssm_dan-source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-source_only_tta-offline_online_seed1.ipynb)
- [bcic2a ssm_dan-source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-source_only_tta-offline_online_seed2.ipynb)
- [bcic2b ssm_dan-source_only_tta-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-source_only_tta-offline_online_seed0.ipynb)
- [bcic2b ssm_dan-source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-source_only_tta-offline_online_seed1.ipynb)
- [bcic2b ssm_dan-source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-source_only_tta-offline_online_seed2.ipynb)
- [zhou2016 ssm_dan-source_only_tta-offline_online_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-source_only_tta-offline_online_seed0.ipynb)
- [zhou2016 ssm_dan-source_only_tta-offline_online_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-source_only_tta-offline_online_seed1.ipynb)
- [zhou2016 ssm_dan-source_only_tta-offline_online_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-source_only_tta-offline_online_seed2.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed0_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed0_S01-14.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed0_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed0_S15-28.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed0_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed0_S29-41.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed0_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed0_S42-54.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed1_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed1_S01-14.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed1_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed1_S15-28.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed1_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed1_S29-41.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed1_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed1_S42-54.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed2_S01-14](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed2_S01-14.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed2_S15-28](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed2_S15-28.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed2_S29-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed2_S29-41.ipynb)
- [openbmi ssm_dan-source_only_tta-offline_online_seed2_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta-offline_online_seed2_S42-54.ipynb)

# E1 TR-SO: Transformer swap, source-only (3 seed)

Backbone source-only của bài (`SSMSourceOnly`) với 5 khối SSM thay bằng 5 khối Transformer của TCFormer (GQA 4/2 head, RoPE, MLP GELU, dropout 0.4, drop-path tới 0.25); stem, TCN, gộp 0.5 × (bước cuối + trung bình), trọng số nhóm, config train giữ nguyên, nên TR-SO chỉ khác SSM-SO ở khối giữa (`ssm_dan --variant tr_source_only`, model `TRSourceOnly`). Không RA, không target, không TTA (G0). Cần GPU (T4 x2) và bật Internet. Kết quả ở `results/<bộ>/ssm_dan-tr_source_only/seed<k>/`.

- [bcic2a ssm_dan-tr_source_only_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_seed0.ipynb)
- [bcic2a ssm_dan-tr_source_only_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_seed1.ipynb)
- [bcic2a ssm_dan-tr_source_only_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-tr_source_only_seed2.ipynb)
- [bcic2b ssm_dan-tr_source_only_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_seed0.ipynb)
- [bcic2b ssm_dan-tr_source_only_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_seed1.ipynb)
- [bcic2b ssm_dan-tr_source_only_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-tr_source_only_seed2.ipynb)
- [zhou2016 ssm_dan-tr_source_only_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_seed0.ipynb)
- [zhou2016 ssm_dan-tr_source_only_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_seed1.ipynb)
- [zhou2016 ssm_dan-tr_source_only_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-tr_source_only_seed2.ipynb)

OpenBMI, mỗi seed chia 4 khoảng subject:

- [openbmi ssm_dan-tr_source_only_seed0_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed0_S01-12.ipynb)
- [openbmi ssm_dan-tr_source_only_seed0_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed0_S13-24.ipynb)
- [openbmi ssm_dan-tr_source_only_seed0_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed0_S25-36.ipynb)
- [openbmi ssm_dan-tr_source_only_seed0_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed0_S37-54.ipynb)
- [openbmi ssm_dan-tr_source_only_seed1_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed1_S01-12.ipynb)
- [openbmi ssm_dan-tr_source_only_seed1_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed1_S13-24.ipynb)
- [openbmi ssm_dan-tr_source_only_seed1_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed1_S25-36.ipynb)
- [openbmi ssm_dan-tr_source_only_seed1_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed1_S37-54.ipynb)
- [openbmi ssm_dan-tr_source_only_seed2_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed2_S01-12.ipynb)
- [openbmi ssm_dan-tr_source_only_seed2_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed2_S13-24.ipynb)
- [openbmi ssm_dan-tr_source_only_seed2_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed2_S25-36.ipynb)
- [openbmi ssm_dan-tr_source_only_seed2_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-tr_source_only_seed2_S37-54.ipynb)

# Source-only backbone + IM-TTA offline và online, seed 0

Mỗi notebook train model source-only của bài (`SSMSourceOnly`: backbone + lớp phân loại, không RA, không head thích nghi; `ssm_dan --variant source_only_tta`) chỉ trên source, rồi chấm cùng trọng số: không TTA (G0), IM-TTA offline trên cả phiên eval (G4), IM-TTA online từng trial (G2, nạp lại checkpoint vừa train). IM-TTA chỉ cập nhật γ/β của BatchNorm, cùng thiết lập với SSM-DAN. Ghi accuracy, kappa, macro-F1, logits từng trial, params, MACs, thời gian train, latency dự đoán CPU/GPU (median, p95), thời gian IM-TTA offline, thời gian dự đoán và cập nhật online (median, p95), bộ nhớ đỉnh, commit. Cần GPU (T4 x2) và bật Internet. Đổi `SEED` trong ô Settings để chạy seed khác.

Tận dụng run cũ: *Add Input* output của notebook `ssm_dan-source_only` cùng bộ dữ liệu và cùng seed. Notebook tự tìm `results/<bộ>/ssm_dan-source_only/seed<k>/checkpoints`, kiểm đó là checkpoint backbone source-only rồi chỉ chấm (không train); cột G0 khi đó trùng số source-only cũ. Fold nào không có checkpoint thì train như thường.

Notebook đầy đủ của từng bộ dữ liệu:

- [bcic2a/ssm_dan-source_only_tta](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a/ssm_dan-source_only_tta.ipynb)
- [bcic2b/ssm_dan-source_only_tta](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b/ssm_dan-source_only_tta.ipynb)
- [zhou2016/ssm_dan-source_only_tta](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016/ssm_dan-source_only_tta.ipynb)
- [openbmi/ssm_dan-source_only_tta](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi/ssm_dan-source_only_tta.ipynb)

OpenBMI chia 3 khoảng subject (cùng thư mục kết quả, gộp được):

- [ssm_dan-source_only_tta_seed0_S01-18](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta_seed0_S01-18.ipynb)
- [ssm_dan-source_only_tta_seed0_S19-37](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta_seed0_S19-37.ipynb)
- [ssm_dan-source_only_tta_seed0_S38-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta_seed0_S38-54.ipynb)
- [ssm_dan-source_only_tta_seed0_S37](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-source_only_tta_seed0_S37.ipynb) (chạy bù S37: bản S19-37 hết giờ trước S37)

# Link Kaggle: online IM-TTA (so sánh với T-TIME, BFT)

Bấm link để Kaggle tạo notebook từ file trên GitHub (nhánh `main`). Mỗi notebook: bật **Internet**, rồi Run All.

Cả hai nhóm dưới đây đều chạy IM-TTA online: từng trial theo thứ tự ghi, cửa sổ 8 trial, 1 bước mỗi trial, như T-TIME và BFT.

**Nạp lại Stage 1 (để chạy được bằng CPU):** *Add Input* output của notebook offline cùng dataset và cùng seed. Ô đầu tiên phải in `Stage 1: /kaggle/input/...`; nếu in `trained in this notebook` thì không có checkpoint, khi đó cần GPU.

| Nhóm | Biến thể | Checkpoint Stage 1 cần gắn |
|---|---|---|
| A | `ssm_dan-no_da-online_tta`: không DA ở Stage 1 + IM-TTA online. Cột SSM-DAN của nhóm TTA. | output `ssm_dan-no_da`, thư mục `results/<dataset>/ssm_dan-no_da/seed<k>/checkpoints` |
| B | `ssm_dan-online_tta`: SSM-DAN đầy đủ (có DA) + IM-TTA online | output `ssm_dan`, thư mục `results/<dataset>/ssm_dan/seed<k>/checkpoints` |

OpenBMI: nhóm A chia 3 khoảng subject mỗi seed (1–18, 19–36, 37–54); nhóm B chia 4 khoảng như lúc train `ssm_dan` (1–12, 13–24, 25–36, 37–54), để khớp với checkpoint của các output đó.

## A. no_da + IM-TTA online

### BCI IV-2a

- [ssm_dan-no_da-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_da-online_tta_seed0.ipynb)
- [ssm_dan-no_da-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_da-online_tta_seed1.ipynb)
- [ssm_dan-no_da-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-no_da-online_tta_seed2.ipynb)

### BCI IV-2b

- [ssm_dan-no_da-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_da-online_tta_seed0.ipynb)
- [ssm_dan-no_da-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_da-online_tta_seed1.ipynb)
- [ssm_dan-no_da-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_da-online_tta_seed2.ipynb)

### Zhou2016

- [ssm_dan-no_da-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-no_da-online_tta_seed0.ipynb)
- [ssm_dan-no_da-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-no_da-online_tta_seed1.ipynb)
- [ssm_dan-no_da-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-no_da-online_tta_seed2.ipynb)

### OpenBMI

- [ssm_dan-no_da-online_tta_seed0_S01-13](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed0_S01-13.ipynb)
- [ssm_dan-no_da-online_tta_seed0_S14-27](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed0_S14-27.ipynb)
- [ssm_dan-no_da-online_tta_seed0_S28-41](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed0_S28-41.ipynb)
- [ssm_dan-no_da-online_tta_seed0_S42-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed0_S42-54.ipynb)
- [ssm_dan-no_da-online_tta_seed1_S01-18](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed1_S01-18.ipynb)
- [ssm_dan-no_da-online_tta_seed1_S19-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed1_S19-36.ipynb)
- [ssm_dan-no_da-online_tta_seed1_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed1_S37-54.ipynb)
- [ssm_dan-no_da-online_tta_seed2_S01-18](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed2_S01-18.ipynb)
- [ssm_dan-no_da-online_tta_seed2_S19-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed2_S19-36.ipynb)
- [ssm_dan-no_da-online_tta_seed2_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-no_da-online_tta_seed2_S37-54.ipynb)

## B. SSM-DAN + IM-TTA online

### BCI IV-2a

- [ssm_dan-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-online_tta_seed0.ipynb)
- [ssm_dan-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-online_tta_seed1.ipynb)
- [ssm_dan-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2a-seeds/ssm_dan-online_tta_seed2.ipynb)

### BCI IV-2b

- [ssm_dan-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-online_tta_seed0.ipynb)
- [ssm_dan-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-online_tta_seed1.ipynb)
- [ssm_dan-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-online_tta_seed2.ipynb)

### Zhou2016

- [ssm_dan-online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-online_tta_seed0.ipynb)
- [ssm_dan-online_tta_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-online_tta_seed1.ipynb)
- [ssm_dan-online_tta_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/zhou2016-seeds/ssm_dan-online_tta_seed2.ipynb)

### OpenBMI

- [ssm_dan-online_tta_seed0_S01-18](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed0_S01-18.ipynb)
- [ssm_dan-online_tta_seed0_S01-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed0_S01-24.ipynb) (gắn cả `openbmi_full_s001-s018` và `openbmi_full_s019-s037`)
- [ssm_dan-online_tta_seed0_S19-37](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed0_S19-37.ipynb)
- [ssm_dan-online_tta_seed0_S38-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed0_S38-54.ipynb)
- [ssm_dan-online_tta_seed1_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S01-12.ipynb)
- [ssm_dan-online_tta_seed1_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S13-24.ipynb)
- [ssm_dan-online_tta_seed1_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S25-36.ipynb)
- [ssm_dan-online_tta_seed1_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S37-54.ipynb)
- [ssm_dan-online_tta_seed1_S49-50](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S49-50.ipynb)
- [ssm_dan-online_tta_seed1_S51-52](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S51-52.ipynb)
- [ssm_dan-online_tta_seed1_S53-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed1_S53-54.ipynb)
- [ssm_dan-online_tta_seed2_S01-12](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed2_S01-12.ipynb)
- [ssm_dan-online_tta_seed2_S13-24](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed2_S13-24.ipynb)
- [ssm_dan-online_tta_seed2_S25-36](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed2_S25-36.ipynb)
- [ssm_dan-online_tta_seed2_S37-54](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/openbmi-seeds/ssm_dan-online_tta_seed2_S37-54.ipynb)

## Thêm

Hai mục dưới cần GPU và không cần gắn input.

### BCI IV-2b seed 0: chạy lại `ssm_dan-no_da` (có `no_tta`), rồi IM-TTA online trên checkpoint vừa tạo

- [ssm_dan-no_da_with_online_tta_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_da_with_online_tta_seed0.ipynb)

### BCI IV-2b: `ssm_dan-no_autodial` (bỏ AutoDIAL ở Stage 1)

- [ssm_dan-no_autodial_seed0](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_autodial_seed0.ipynb)
- [ssm_dan-no_autodial_seed1](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_autodial_seed1.ipynb)
- [ssm_dan-no_autodial_seed2](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/bcic2b-seeds/ssm_dan-no_autodial_seed2.ipynb)

# Kiểm tra protocol (E0)

- [E0_1_target_labels](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/e0/E0_1_target_labels.ipynb): E0.1, xáo nhãn target (y_eval, y_adapt) rồi so checkpoint Stage 1 và logits của 4 cách đánh giá. Bật Internet; accelerator None là đủ (chạy CPU).
- [E0_4_prefix_invariance](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/e0/E0_4_prefix_invariance.ipynb): E0.4, đổi/xáo/bỏ các trial sau trial i rồi so logits của trial 1..i (i = 1, 7, 8, 16 và ranh giới S4→S5 của 2b). Có thể Add Input output `ssm_dan` seed 0 để dùng checkpoint thật; không gắn thì tự train Stage 1 ngắn. Bật Internet; accelerator None là đủ.
- [E0_2_split_manifest](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/e0/E0_2_split_manifest.ipynb): E0.2, không train; chạy datamodule của main cho mọi fold của 2a, 2b, Zhou, OpenBMI, truy từng trial về (subject, phiên, run) để kiểm tra target không lọt vào tập có nhãn, 4 tập không giao nhau, z-score và RA fit trên đâu, ghi loader/epoch/hash và so split qua seed 0/1/2. Gắn dataset OpenBMI như khi train. Bật Internet; accelerator None là đủ.
- [E0_5_6_update_order_cold_start](https://kaggle.com/kernels/welcome?src=https://github.com/CuongDM1806/tcformer-test/blob/main/notebooks/e0/E0_5_6_update_order_cold_start.ipynb): E0.5 + E0.6, chạy nguyên `predict_online` của main trên 2a S1 và 2b S1 (online IM-TTA và chỉ thống kê), ghi theo từng trial: trial nào được đọc, dự đoán trước hay cập nhật trước, BN running hay batch, AutoDIAL Stage 1 hay tích lũy, optimizer/step, tham số nào đổi, dropout, nhãn có bị đụng không, và ranh giới S4→S5 của 2b. Có thể Add Input output `ssm_dan` seed 0; không gắn thì tự train Stage 1 ngắn. Bật Internet; accelerator None là đủ.
