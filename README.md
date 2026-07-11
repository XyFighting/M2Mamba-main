# M2Mamba: A Generalized State Space Model with Moment Matching for Domain Generalization


## Environments for Training

- Python 3.10.13

  - `conda create -n your_env_name python=3.10.13`

- torch 2.1.1 + cu118
  - `pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118`

- Requirements: vim_requirements.txt
  - `pip install -r vim/vim_requirements.txt`

- Install ``causal_conv1d`` and ``mamba``
  - `pip install -e causal_conv1d>=1.1.0`
  - `pip install -e mamba-1p1p1`
 
## DataSets
Please download PACS dataset from [here](https://drive.google.com/drive/folders/0B6x7gtvErXgfUU1WcGY5SzdwZVk?resourcekey=0-2fvpQY_QSyJf2uIECzqPuQ).
Make sure you use the official train/val/test split in [PACS paper](https://openaccess.thecvf.com/content_iccv_2017/html/Li_Deeper_Broader_and_ICCV_2017_paper.html).
Take `/data/DataSets/` as the saved directory for example:
```
images -> /data/DataSets/PACS/kfold/art_painting/dog/pic_001.jpg, ...
splits -> /data/DataSets/PACS/pacs_label/art_painting_crossval_kfold.txt, ...
```
Then set the `"data_root"` as `"/data/DataSets/"` and `"data"` as `"PACS"` in  `"main_dg.py"`. 

You can directly set the `"data_root"` and `"data"` in `"ft-vmamba-t.sh"` for training the model.





## Training 


Firstly download the VMamba-T model pretrained on ImageNet from [here](https://github.com/MzeroMiko/VMamba/releases/download/%2320240218/vssmtiny_dp01_ckpt_epoch_292.pth) and save it to `/pretrained_model`. To train M2Mamba, please change `--data_root` and `--finetune` according to your local dataset and checkpoint paths. The YAML files in `configs/` document the benchmark-specific settings, while the current training entry point receives these settings through command-line arguments.

### Single-GPU training

The following command trains M2Mamba on PACS with Photo (`--target 0`) as the held-out target domain:

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 \
python -m torch.distributed.launch \
--nproc_per_node=1 \
--master_port=29100 \
--use_env main_dg.py \
--model vmamba_tiny \
--batch-size 64 \
--data "PACS" \
--target 0 \
--seed 0 \
--data_root "/data/DataSets" \
--lr 5e-4 \
--min-lr 1e-5 \
--warmup-lr 1e-5 \
--drop-path 0.0 \
--weight-decay 1e-8 \
--num_workers 16 \
--output_dir ./output/vmamba_t \
--epochs 50 \
--finetune "/pretrained_model/vssmtiny_dp01_ckpt_epoch_292.pth" \
--no_amp \
--spatial_aug_flag 1 \
--START_flag 0 \
--START_p 1.0 \
--START_token_prob 0.75 \
--SeqTokenAug_batch_prob 0.5 \
--START_attention_mode 2
```

### Multi-GPU training

The following command uses four GPUs with a per-GPU batch size of 16, resulting in the same global batch size of 64:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
python -m torch.distributed.launch \
--nproc_per_node=4 \
--master_port=29100 \
--use_env main_dg.py \
--model vmamba_tiny \
--batch-size 16 \
--data "PACS" \
--target 0 \
--seed 0 \
--data_root "/data/DataSets" \
--lr 5e-4 \
--min-lr 1e-5 \
--warmup-lr 1e-5 \
--drop-path 0.0 \
--weight-decay 1e-8 \
--num_workers 16 \
--output_dir ./output/vmamba_t \
--epochs 50 \
--finetune "/pretrained_model/vssmtiny_dp01_ckpt_epoch_292.pth" \
--no_amp \
--spatial_aug_flag 1 \
--START_flag 0 \
--START_p 1.0 \
--START_token_prob 0.75 \
--SeqTokenAug_batch_prob 0.5 \
--START_attention_mode 2
```

### Multi-seed training

The following command runs all four PACS target domains with random seeds 0, 1, and 2. Different master ports are assigned automatically to avoid port conflicts:

```bash
for seed in 0 1 2; do
  for tgt in 0 1 2 3; do
    port=$((29100 + seed * 10 + tgt))
    CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 \
    python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --master_port=${port} \
    --use_env main_dg.py \
    --model vmamba_tiny \
    --batch-size 64 \
    --data "PACS" \
    --target ${tgt} \
    --seed ${seed} \
    --data_root "/data/DataSets" \
    --lr 5e-4 \
    --min-lr 1e-5 \
    --warmup-lr 1e-5 \
    --drop-path 0.0 \
    --weight-decay 1e-8 \
    --num_workers 16 \
    --output_dir ./output/vmamba_t \
    --epochs 50 \
    --finetune "/pretrained_model/vssmtiny_dp01_ckpt_epoch_292.pth" \
    --no_amp \
    --spatial_aug_flag 1 \
    --START_flag 0 \
    --START_p 1.0 \
    --START_token_prob 0.75 \
    --SeqTokenAug_batch_prob 0.5 \
    --START_attention_mode 2
  done
done
```


## Evaluation

The training script automatically evaluates the model on the held-out target domain during training. Users can evaluate a locally saved checkpoint by setting 
`--eval 1` and specifying its path through `--resume`. The benchmark, held-out target-domain index, and dataset path are specified using
`--data`, `--target`, and `--data_root`, respectively. The target-domain indices for each benchmark are documented in `configs/`.

## Acknowledgement
Part of our code is derived from the following repository.
* [VMamba](https://github.com/MzeroMiko/VMamba): "Vmamba: Visual state space model", NeurIPS 2024
* [Vim](https://github.com/hustvl/Vim): "Vision mamba: Efficient visual representation learning with bidirectional state space model", ICML 2024


We thank to the authors for releasing their codes. Please also consider citing their work.





