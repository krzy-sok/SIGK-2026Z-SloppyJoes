import argparse
import os
import sys

import torch
from torch_geometric.loader import DataLoader

from src.DatasetDecimator import decimate_dataset
from src.DatasetDownloader import download_modelnet10_small, split_train_val_files
from src.MeshAutoencoder import MeshAutoencoder
from src.MeshDataset import MeshGraphDataset
from src.Trainer import Trainer
from src.Tester import Tester
import tabulate


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested (--device cuda), but torch.cuda.is_available() is False. "
                "Make sure you run via lab4/.venv (uv run python main.py ...)."
            )
        return torch.device("cuda:0")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def prepare_datasets(args, download = False, seed = 42):
    if(download):
        if not os.path.isdir(args.data_dir_original) or not os.path.isdir(args.data_dir_test):
            download_modelnet10_small(train_dir=args.data_dir_original, test_dir=args.data_dir_test)
        elif len(os.listdir(args.data_dir_test)) < 10:
            download_modelnet10_small(train_dir=args.data_dir_original, test_dir=args.data_dir_test)
        decimate_dataset(
            args.data_dir_test,
            "./output/test_normalized",
            "./output/test_decimated",
            ratio=0.10,
            normalize=True,
        )

    train_files, val_files = split_train_val_files(args.data_dir_original, val_per_category=1)
    test_files = sorted(
        os.path.join(args.data_dir_test, f)
        for f in os.listdir(args.data_dir_test)
        if f.lower().endswith((".off", ".obj"))
    )

    train_ds = MeshGraphDataset(
        train_files,
        cache_path=os.path.join(args.cache_dir, "train_graphs.pt"),
        augment=True,
        force_rebuild=args.force_rebuild,
        subdivision_steps=args.subdivide,
        grid_res=args.grid_res,
        seed= seed
    )
    val_ds = MeshGraphDataset(
        val_files,
        cache_path=os.path.join(args.cache_dir, "val_graphs.pt"),
        augment=False,
        force_rebuild=args.force_rebuild,
        subdivision_steps=args.subdivide,
        grid_res=args.grid_res,
        seed= seed
    )
    test_ds = MeshGraphDataset(
        test_files,
        cache_path=os.path.join(args.cache_dir, "test_graphs.pt"),
        augment=False,
        force_rebuild=args.force_rebuild,
        subdivision_steps=args.subdivide,
        grid_res=args.grid_res,
        seed= seed
    )
    print(f"Prepared datasets: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_ds, val_ds, test_ds


def load_model(device, model, path):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    print(f"Initialized weights from {path}")
    return model

def main(arguments):
    parser = argparse.ArgumentParser(description="SIGK Projekt 4 - 3D Mesh Compression Autoencoder")
    parser.add_argument("--prepare", action="store_true", help="Download/decimate ModelNet10_small and build graph/SDF cache")
    parser.add_argument("--train", action="store_true", help="Train MeshAutoencoder")
    parser.add_argument("--eval", action="store_true", help="Evaluate checkpoint on 10 test meshes (Validator)")
    parser.add_argument("--force_rebuild", action="store_true", help="Force rebuilding cached PyG datasets")

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Training batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for AdamW")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")

    parser.add_argument("--grid_res", type=int, default=64, help="Marching cubes grid resolution (n in each dimension)")
    parser.add_argument("--latent_dim", type=int, default=64, help="Latent vector dimension")
    parser.add_argument("--bits", type=int, default=0, help="Quantization bits (0 = no quantization, 8/6/4 = QAT)")
    parser.add_argument("--subdivide", type=int, default=0, help="Number of subdivision steps for each mesh in training and validation datasets, subdivisions are applied before other augmentations")

    parser.add_argument("--hidden_dim", type=int, default=128, help="SDF decoder hidden dimension")
    parser.add_argument("--seed", type=int, default=128, help="RNG seed")

    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint path to initialize weights (e.g. Stage 1 -> QAT)")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints", help="Directory to save model checkpoints")

    parser.add_argument("--data_dir_original", type=str, default="./output/original", help="Directory with 40 train/val meshes")
    parser.add_argument("--data_dir_test", type=str, default="./output/test_original", help="Directory with 10 test meshes")
    parser.add_argument("--cache_dir", type=str, default="./output/processed", help="Directory with cached PyG datasets")
    parser.add_argument("--out_dir", type=str, default="./out_images", help="Directory for loss curves and evaluation plots")

    parser.add_argument("--eval_model", type=str, default="last_lat64_fp32.pt", help="Name of the model used in evaluation")
    parser.add_argument("--eval_no_load",  action="store_true", help="Use the model directly from training")



    args = parser.parse_args(arguments[1:])

    if not any([args.prepare, args.train, args.eval]):
        args.train = True

    device = resolve_device(args.device)
    gpu_info = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    print(f"Using device: {device}{gpu_info}")

    train_ds, val_ds, test_ds = prepare_datasets(args, args.prepare, seed=args.seed)
    quant_bits = None if args.bits == 0 else args.bits
    pin = device.type == "cuda"

    model = MeshAutoencoder(
        latent_dim=args.latent_dim,
        quant_bits=quant_bits,
        decoder_hidden_dim=args.hidden_dim,
    )
    if args.train:
        print(f"Loaded datasets: train={len(train_ds)}, val={len(val_ds)}")
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)

        run_tag = f"lat{args.latent_dim}_fp32" if quant_bits is None else f"lat{args.latent_dim}_q{quant_bits}"



        if args.resume:
            model = load_model(device, model, args.resume)
        

        trainer = Trainer(
            model,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=args.checkpoint_dir,
            run_tag=run_tag,
            device=device,
        )
        trainer.train_model(
            train_loader,
            val_loader=val_loader,
            plot_path=os.path.join(args.out_dir, f"loss_curves_{run_tag}.png"),
        )

    if args.eval:
        if not args.eval_no_load:
            model = load_model(device, model, args.checkpoint_dir+"/" + args.eval_model)
        model.to(device)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=True, pin_memory=pin)

        tester = Tester(model, device)
        results = tester.test(test_loader, grid_res=args.grid_res)

        headers = ["Mesh", "Metoda", "Kątowe RMSE", "Chamfer", "Stopień kompresji"]
        rows = [row for result in results for row in result.to_tabulate()]
        table = tabulate.tabulate(rows, headers)

        print(table)
        with open(f"./{args.eval_model}-evaluation.txt", "w", encoding="utf-8") as f:
            f.write(table)



if __name__ == "__main__":
    main(sys.argv)
