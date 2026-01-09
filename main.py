from pathlib import Path
import torch
import argparse
import os
import json
import wandb
from sparsity_bit_diffusion import Unet, Cell_Unet, Trainer, SparseDataDiffusion

# This code is based on https://github.com/lucidrains/bit-diffusion by Lucid Rains

# use seed for reproducability
torch.manual_seed(0)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Sparsity Data Diffusion')
    parser.add_argument('--batch_size', type=int,
                        default=4, help='batch size')
    parser.add_argument('--image_size', type=int,
                        default=64, help='image size or number of genes')
    parser.add_argument('--channels', type=int,
                        default=3, help='number of channels')
    parser.add_argument('--resnet_block_groups', type=int,
                        default=8, help='resnet block groups')
    parser.add_argument('--gradient_accumulate_every', type=int,
                        default=1, help='resnet block groups')
    parser.add_argument('--save_and_sample_every', type=int,
                        default=10000, help='resnet block groups')
    parser.add_argument('--init_dim', type=int,
                        default=32, help='init dim')
    parser.add_argument('--dim_mults', type=int,
                        nargs='+', help='dim mults', default=[1, 2, 4, 8])
    parser.add_argument('--train_num_steps', type=int, default=100000,
                        help='number of steps to train')
    parser.add_argument('--train_lr', type=float,
                        default=1e-4, help='train learning rate')
    parser.add_argument('--ema_decay', type=float,
                        default=0.9999, help='ema decay')
    parser.add_argument('--data_path', type=str,
                        default='./results/', help='data path')
    parser.add_argument('--output_path', type=str,
                        default='./results/', help='output path')
    parser.add_argument('--num_intermediate_samples', type=int, default=25,
                        help='number of intermediate samples to create')
    parser.add_argument('--time_steps', type=int, default=1000,
                        help='number of intermediate samples to create')
    parser.add_argument('--num_samples_after_training', type=int, default=50,
                        help='number of samples after training')
    parser.add_argument('--debug_dataset', action='store_true',
                        help='small dataset for debugging')
    parser.add_argument('--num_workers', type=int, default=-1,
                        help='number of workers for loading the dataset')
    parser.add_argument('--with_sparsity_bits', action='store_true',
                        help='With sparsity bits')
    parser.add_argument('--analog_bits', action='store_true',
                        help='With analog bits')
    parser.add_argument('--wandb_mode', type=str, default='online',
                        help='WANDB mode')
    parser.add_argument('--input_mode', type=str, default=None,
                        help='input mode: image, scrna, calo_image')
    parser.add_argument('--hidden_dim', type=int,
                        nargs='+', help='dim mults', default=[512, 512, 256, 128])
    parser.add_argument('--prepr', type=str,
                        help='scrna prepr', default="highly_var")

    args = parser.parse_args()

    output_path = Path(args.output_path)
    output_path.mkdir(exist_ok=True, parents=True)
    with open(os.path.join(output_path, "args.json"), "w") as outfile:
        json.dump(dict(vars(args)), outfile)

    group_string = args.input_mode
    group_string += "_sb" if args.with_sparsity_bits else "_nosb"
    wandb.login()
    run = wandb.init(project="annotated_diffusion",
                     group=group_string, config=args,
                     mode=args.wandb_mode)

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

    bit_diffusion = SparseDataDiffusion(
        model,
        image_size=args.image_size,
        timesteps=args.time_steps,
        time_difference=0.,
        use_ddim=True,
        with_sparsity_bits=args.with_sparsity_bits,
        analog_bits=args.analog_bits,
        input_mode=args.input_mode
    )
    bit_diffusion.to(device)

    trainer = Trainer(
        bit_diffusion,
        args.data_path,
        results_folder=output_path,
        num_samples=args.num_intermediate_samples,
        train_batch_size=args.batch_size,
        gradient_accumulate_every=args.gradient_accumulate_every,
        train_lr=args.train_lr,
        save_and_sample_every=args.save_and_sample_every,
        train_num_steps=args.train_num_steps,
        ema_decay=args.ema_decay,
        pil_img_type='RGB' if args.channels == 3 else 'L',
        with_sparsity_bits=args.with_sparsity_bits,
        analog_bits=args.analog_bits,
        run=run,
        input_mode=args.input_mode,
        prepr=args.prepr
    )

    trainer.train()
    wandb.finish()
