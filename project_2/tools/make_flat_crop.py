import sys
from pathlib import Path

import numpy as np

ROW, COL, SIZE = 712, 2312, 512

flat_planes = np.load(sys.argv[1])
crop = flat_planes[:, ROW // 2:(ROW + SIZE) // 2, COL // 2:(COL + SIZE) // 2].astype(np.float32)
np.save(sys.argv[2], crop)
print(f"flat field planes {flat_planes.shape} -> crop {crop.shape}, saved {sys.argv[2]}, {Path(sys.argv[2]).stat().st_size / 1e6:.1f} MB")
