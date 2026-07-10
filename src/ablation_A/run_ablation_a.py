import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)

from src.STING_PUNet.cv_training import run_one


def main():
    return run_one("ablation_A_mint")


if __name__ == "__main__":
    main()
