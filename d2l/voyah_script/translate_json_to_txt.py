import os
import glob
import json
import logging
import tarfile
from pathlib import Path
from tarfile import TarInfo
from typing import Iterator, Optional, Dict, Any, Tuple

import msgpack
import msgpack_numpy as m
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

filter_label = {
    # "5:mainvehicle-behavior4:go-straight-behavior4:stationary-start": "stationary-start",
    # "5:mainvehicle-behavior4:go-straight-behavior4:lead-vehicle-green-light-start4": "lead-vehicle-green-light-start4",
    # "3:road4:Road-type4:ramp4": "ramp4",
    # "3:static-object4:intersection4:dalu-intersection4": "dalu-intersection4",
    # "3:static-object4:intersection4:symmetric-intersection4": "symmetric-intersection4",
    # "3:static-object4:intersection4:crossroads4": "crossroads4",
    # "3:static-object4:intersection4:t-junction4": "t-junction4",
    # "3:static-object4:intersection4:y-junction4": "y-junction4"，
    # "3:mainvehicle-behavior4:lane-change-behavior4:Change-Lanes4": "Change-Lanes4",
    # "3:mainvehicle-behavior4:obstacle-avoidance-behavior4:bypass4": "bypass4",
    "3:mainvehicle-behavior4:lane-change-behavior4:Borrow-an-Adjacent-Lane4": "Borrow-an-Adjacent-Lane4"
}

if __name__ == '__main__':
    path_file = "/home/cxx/dataset/rule_mining_7_8_3.json"
    with open(path_file, 'r') as f:
        data = json.load(f)
    output_file = "/home/cxx/dataset/output/"
    for key, value in data.items():
        if not value:
            continue
        for label_key, label_value in value.items():
            if label_key not in filter_label:
                continue
            for mem in label_value:
                path_str = output_file + filter_label[label_key] + ".txt"
                with open(path_str, 'a') as f:
                    f.write(f"{key} {mem[0]} {mem[1]}\n")

