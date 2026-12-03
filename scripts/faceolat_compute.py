"""Share the workstation GPU between independently resumable FaceOLAT jobs."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from time import sleep

import torch

SLOTS = Path('work/faceolat/gpu-slots')
LANES = 3


@contextmanager
def gpu_lane():
    SLOTS.mkdir(parents=True, exist_ok=True)
    slots = [(os.getpid()+i) % LANES for i in range(LANES)]
    selected = None
    while selected is None:
        for number in slots:
            handle = (SLOTS/f'lane-{number}.lock').open('a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            selected = handle
            break
        if selected is None:
            sleep(2)
    try:
        yield
    finally:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        finally:
            selected.close()
