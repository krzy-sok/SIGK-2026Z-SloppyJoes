import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

from generate_phong import generatePhongImages
from neural_window import run_neural_renderer
from src.PhongDataset import PhongDataset
from src.PhongGAN import PhongGAN
from src.Trainer import Trainer
from src.Validator import Validator


def main(arguments):
    parser = argparse.ArgumentParser(description="SIGK Projekt 3 - Neural Phong Renderer (cGAN)")
    parser.add_argument("-g", "--generate", action="store_true", help="Generate 3000 Phong images in ./output")
    parser.add_argument("--train", action="store_true", help="Train PhongGAN on 80% split (2400 images)")
    parser.add_argument("--eval", action="store_true", help="Evaluate checkpoint on 20% test split (600 images)")
    parser.add_argument("--render", action="store_true", help="Launch side-by-side OpenGL vs Neural renderer window")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for Adam")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes (0 when preloaded)")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_gan.pt", help="Model checkpoint path")
    parser.add_argument("--data_dir", type=str, default="./output", help="Directory with generated Phong PNGs")
    parser.add_argument("--out_dir", type=str, default="./out_images", help="Directory for evaluation plots/metrics")

    args = parser.parse_args(arguments[1:])

    if not any([args.generate, args.train, args.eval, args.render]):
        args.train = True
        args.eval = True

    if args.generate:
        generatePhongImages(limit=3000)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PhongGAN()

    if args.train:
        # 80% dev (2200 train + 200 val), 20% strictly held-out test (600 images)
        train_dataset = PhongDataset(image_path=args.data_dir, offset=0, count=2200, preload=True)
        val_dataset = PhongDataset(image_path=args.data_dir, offset=2200, count=200, preload=True)

        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin,
            persistent_workers=args.num_workers > 0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin,
            persistent_workers=args.num_workers > 0,
        )

        trainer = Trainer(
            model,
            learning_rate=args.lr,
            epochs=args.epochs,
            checkpoint_dir=os.path.dirname(args.checkpoint) or "./checkpoints",
        )
        trainer.train_model(
            train_loader,
            valloader=val_loader,
            plot_path=os.path.join(args.out_dir, "loss_curves.png"),
        )

    if args.eval:
        if os.path.isfile(args.checkpoint):
            state = torch.load(args.checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state)
            print(f"Loaded checkpoint for evaluation: {args.checkpoint}")
        else:
            print(f"WARNING: Checkpoint {args.checkpoint} not found, evaluating current weights.")

        test_dataset = PhongDataset(image_path=args.data_dir, offset=2400, count=600)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

        validator = Validator(model, lpips_net="alex")
        validator.getMetrics(test_loader, images_out=True, out_dir=args.out_dir, method_name="neural_renderer")

    if args.render:
        run_neural_renderer(checkpoint=args.checkpoint)


if __name__ == "__main__":
    main(sys.argv)
