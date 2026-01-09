from pathlib import Path
import torch
import argparse
import os
import json
import wandb
from sparsity_bit_diffusion import Unet, Cell_Unet, Trainer, SparseDataDiffusion
from argparse import Namespace


# use seed for reproducability
torch.manual_seed(0)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Analog Bits sampler')
    parser.add_argument('--args_file', type=str,
                        default=None, help='args.json of trained model')
    parser.add_argument('--milestones', nargs='+', type=int,
                        default=None, help='milestones to load')
    parser.add_argument('--num_samples', type=int,
                        default=25, help='number of samples')
    parser.add_argument('--use_ddim', nargs='+')
    parser.add_argument('--sampling_steps', nargs='+', type=int)
    parser.add_argument('--time_difference', nargs='+', type=float)
    parser.add_argument('--log_logit_sparsity', action="store_true")
    parser.add_argument('--log_intermediate', action="store_true")
    parser.add_argument('--scale', default=None, type=float,
                        help='scale for calo images')

    parsed_args = parser.parse_args()

    with open(parsed_args.args_file, "r") as args_file:
        loaded_args = json.load(args_file)

    args = Namespace(**loaded_args)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.input_mode == 'image' or args.input_mode == 'calo_image':
        model = Unet(
            dim=args.init_dim,
            init_dim=args.init_dim,
            dim_mults=args.dim_mults,
            channels=args.channels,
            resnet_block_groups=args.resnet_block_groups,
            with_sparsity_bits=args.with_sparsity_bits,
            analog_bits=args.analog_bits
        )
    elif args.input_mode == 'scrna':
        model = Cell_Unet(input_dim=args.image_size,
                          hidden_dim=args.hidden_dim,
                          with_sparsity_bits=args.with_sparsity_bits)
    model.to(device)

    print(
        f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
    parsed_sampling_methods = []
    if "True" in parsed_args.use_ddim:
        parsed_sampling_methods.append(True)
    if "False" in parsed_args.use_ddim:
        parsed_sampling_methods.append(False)
    parsed_args.use_ddim = parsed_sampling_methods
    for milestone in parsed_args.milestones:
        for sampling_method in parsed_args.use_ddim:
            for sampling_steps in parsed_args.sampling_steps:
                for time_difference in parsed_args.time_difference:
                    param_str = "sampled_"+str(milestone)+"_ddim_" + \
                        str(sampling_method)+"_"+str(sampling_steps) + \
                        "_"+str(time_difference)
                    print("Sampling: "+param_str)
                    bit_diffusion = SparseDataDiffusion(
                        model,
                        image_size=args.image_size,
                        timesteps=sampling_steps,
                        time_difference=time_difference,
                        use_ddim=sampling_method,
                        with_sparsity_bits=args.with_sparsity_bits,
                        input_mode=args.input_mode
                    )
                    bit_diffusion.to(device)

                    trainer = Trainer(
                        bit_diffusion,
                        args.data_path,
                        results_folder=args.output_path,
                        num_samples=args.num_intermediate_samples,
                        train_batch_size=args.batch_size,
                        gradient_accumulate_every=4,
                        train_lr=args.train_lr,
                        save_and_sample_every=1000,
                        train_num_steps=args.train_num_steps,
                        ema_decay=args.ema_decay,
                        pil_img_type='RGB' if args.channels == 3 else 'L',
                        with_sparsity_bits=args.with_sparsity_bits,
                        input_mode=args.input_mode
                    )

                    trainer.load(milestone)
                    trainer.sample(parsed_args.num_samples, param_str, parsed_args.log_logit_sparsity,
                                   parsed_args.scale, parsed_args.log_intermediate)
