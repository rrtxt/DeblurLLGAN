FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/DeblurLLGAN

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /workspace/DeblurLLGAN/datasets /workspace/DeblurLLGAN/checkpoints

EXPOSE 8097

ENV DATASET_DIR_CONTAINER=/workspace/datasets

CMD python train.py \
    --dataroot ${DATASET_DIR_CONTAINER}/combined_datasets \
    --phase images \
    --name deblurll_experiment_2 \
    --model content_gan \
    --dataset_mode aligned \
    --loadSizeX 286 \
    --loadSizeY 286 \
    --fineSize 256 \
    --input_nc 3 \
    --output_nc 3 \
    --which_model_netDeblurG resnet_9blocks \
    --ngf_deblur 64 \
    --which_model_netLowLightG zero_dce_lowlight \
    --ngf_ll 32 \
    --which_model_netG image_fusion_resnet_9blocks \
    --ngf 64 \
    --input_nc_image 6 \
    --output_nc_image 3 \
    --norm batch \
    --batchSize 1 \
    --lr 0.0001 \
    --niter 100 \
    --niter_decay 100 \
    --lambda_A 100.0 \
    --lambda_DeblurLoss 10.0 \
    --lambda_LLLoss 1.0 \
    --lambda_LL_spa 1.0 \
    --lambda_LL_exp 10.0 \
    --lambda_LL_col 5.0 \
    --lambda_LL_tvA 200.0 \
    --exposure_level_eval 0.6 \
    --gpu_ids 0 \
    --display_freq 50 \
    --print_freq 50 \
    --save_epoch_freq 5 \
    --checkpoints_dir ./checkpoints