import os
import shutil
from collections import defaultdict


REPO_ID = "MichielBontenbal/ModelNet10_small"


def _enable_system_certs():
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass


def _parse_category_and_num(filename: str) -> tuple[str, int]:
    stem = os.path.splitext(os.path.basename(filename))[0]
    parts = stem.split("_")
    category = "_".join(parts[:-1])
    num = int(parts[-1])
    return category, num


def download_modelnet10_small(
    train_dir: str = "./output/original",
    test_dir: str = "./output/test_original",
) -> tuple[list[str], list[str]]:
    """Download ModelNet10_small from HuggingFace and split 4 train / 1 test per category.

    Per project specification:
    - First 4 models (by number) in each of the 10 categories -> train_dir (40 meshes).
    - Last (5th) model (by number) in each category -> test_dir (10 meshes).
    """
    _enable_system_certs()
    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    api = HfApi()
    repo_files = [
        f for f in api.list_repo_files(REPO_ID, repo_type="dataset")
        if f.lower().endswith(".off")
    ]

    by_category: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for rel_path in repo_files:
        cat, num = _parse_category_and_num(rel_path)
        by_category[cat].append((num, rel_path))

    train_paths: list[str] = []
    test_paths: list[str] = []

    for cat in sorted(by_category):
        items = sorted(by_category[cat], key=lambda x: x[0])
        train_items = items[:-1]
        test_items = items[-1:]

        for _, rel_path in train_items:
            dst = os.path.join(train_dir, os.path.basename(rel_path))
            if not os.path.isfile(dst):
                cached = hf_hub_download(REPO_ID, filename=rel_path, repo_type="dataset")
                shutil.copyfile(cached, dst)
            train_paths.append(dst)

        for _, rel_path in test_items:
            dst = os.path.join(test_dir, os.path.basename(rel_path))
            if not os.path.isfile(dst):
                cached = hf_hub_download(REPO_ID, filename=rel_path, repo_type="dataset")
                shutil.copyfile(cached, dst)
            test_paths.append(dst)

    return sorted(train_paths), sorted(test_paths)


def split_train_val_files(
    train_dir: str = "./output/original",
    val_per_category: int = 1,
) -> tuple[list[str], list[str]]:
    """Split the 40 training meshes by original mesh identity (e.g. 30 train / 10 val).

    Keeps all augmented variants of an original object strictly within one split.
    """
    files = sorted(
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.lower().endswith((".off", ".obj")) and os.path.isfile(os.path.join(train_dir, f))
    )
    by_category: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for path in files:
        cat, num = _parse_category_and_num(path)
        by_category[cat].append((num, path))

    train_files: list[str] = []
    val_files: list[str] = []
    for cat in sorted(by_category):
        items = [p for _, p in sorted(by_category[cat], key=lambda x: x[0])]
        val_files.extend(items[-val_per_category:])
        train_files.extend(items[:-val_per_category])

    return sorted(train_files), sorted(val_files)


if __name__ == "__main__":
    tr, te = download_modelnet10_small()
    print(f"Downloaded/verified ModelNet10_small: train={len(tr)}, test={len(te)}")
