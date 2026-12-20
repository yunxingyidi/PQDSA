import os
import sys
from pathlib import Path

root = Path(os.getenv("DSA_MODEL", "/mnt/home/ztr/Model/DeepSeek-V2-Lite-DSA"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(root))
import modeling_dots_dsa as native  # noqa: F401
