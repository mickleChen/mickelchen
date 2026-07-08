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


def proportion():
    file_path_list = ["/home/cxx/dataset/rule_mining_7_8_1.json", "/home/cxx/dataset/rule_mining_7_8_2.json", "/home/cxx/dataset/rule_mining_7_8_3.json"]
    empty_nums = 0
    total_nums = 0
    label_proportion = {}
    for file_path in file_path_list:
        with open(file_path, 'r') as f:
            data = json.load(f)
        total_nums += len(data)
        for key, value in data.items():
            if not value:
                empty_nums += 1
                continue
            if "time_stamp" not in label_proportion:
                label_proportion["time_stamp"] = 0
            label_proportion["time_stamp"] += value["end_time"] - value["start_time"]
            for label_key, label_value in value.items():
                if label_key == "start_time" or label_key == "end_time":
                    continue
                if label_key not in label_proportion:
                    label_proportion[label_key] = 0
                for label_time in label_value:
                    label_proportion[label_key] += label_time[1] - label_time[0]
    
    print("empty:", empty_nums)
    label_proportion = {key: value if key == "time_stamp" else value / label_proportion["time_stamp"] for key, value in label_proportion.items()}

    with open("./label_proportion.json", 'w') as f:
        json.dump(label_proportion, f, indent=4)
    categories = list(label_proportion.keys())
    values = list(label_proportion.values())
    plt.bar(categories, values, color='skyblue')
    plt.xlabel('label')
    plt.ylabel('proportion')
    plt.title('标签占比')
    plt.show()   

if __name__ == '__main__':
    proportion()
    # file_path = "/home/cxx/dataset/rule_mining.json"
    # with open(file_path, 'r') as f:
    #     data = json.load(f)
    # empty_nums = 0
    # total_nums = len(data)
    # label_proportion = {}

    # for key, value in data.items():
    #     if not value:
    #         empty_nums += 1
    #         continue
    #     if "time_stamp" not in label_proportion:
    #         label_proportion["time_stamp"] = 0
    #     label_proportion["time_stamp"] += value["end_time"] - value["start_time"]
    #     for label_key, label_value in value.items():
    #         if label_key == "start_time" or label_key == "end_time":
    #             continue
    #         if label_key not in label_proportion:
    #             label_proportion[label_key] = 0
    #         for label_time in label_value:
    #             label_proportion[label_key] += label_time[1] - label_time[0]
    # print("empty:", empty_nums)
    # label_proportion = {key: value if key == "time_stamp" else value / label_proportion["time_stamp"] for key, value in label_proportion.items()}

    # with open("./label_proportion.json", 'w') as f:
    #     json.dump(label_proportion, f, indent=4)
    # categories = list(label_proportion.keys())
    # values = list(label_proportion.values())
    # plt.bar(categories, values, color='skyblue')
    # plt.xlabel('label')
    # plt.ylabel('proportion')
    # plt.title('标签占比')
    # plt.show()      
