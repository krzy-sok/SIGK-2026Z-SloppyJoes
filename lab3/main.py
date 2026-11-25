import argparse
import sys
import numpy as np
from tabulate import tabulate
from generate_phong import generatePhongImages
from src.PhongDataset import PhongDataset
from src.Trainer import Trainer
from src.Validator import Validator
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

def main(arguments):
    parser = argparse.ArgumentParser()

    parser.add_argument("-g", action="store_true")

    args = parser.parse_args(arguments[1:])

    if(args.g):
        generatePhongImages()

    train_datataset = PhongDataset(count = 200)
    dataLoader = DataLoader(train_datataset, batch_size=32, shuffle=True, num_workers= 8)

    model = None

    trainer = Trainer(model, 0.01, 50)
    losses = trainer.train_model(dataLoader)
    plt.plot([x for x in range(len(losses))], losses)
    plt.savefig("./loss.png")


if __name__ == '__main__':
    main(sys.argv)