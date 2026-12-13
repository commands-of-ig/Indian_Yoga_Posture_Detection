
from pathlib import Path

folders = [
    "dataset/raw",
    "dataset/processed",
    "dataset/custom",
    "data/landmarks",
    "data/features",
    "data/splits",
    "notebooks",
    "models/pretrained",
    "models/trained",
    "src",
    "results/graphs",
    "results/reports",
    "results/confusion_matrices",
    "tests",
    "assets",
    "database",
    "docs"
]

for folder in folders:
    Path(folder).mkdir(
        parents=True,
        exist_ok=True
    )
    print(f"Created: {folder}")

files = [
    "src/__init__.py",
    "app.py",
    "config.py",
    "README.md",
    ".gitignore"
]

for file in files:
    Path(file).touch(exist_ok=True)

print("\nProject structure created successfully!")
