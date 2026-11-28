#!/usr/bin/env python3
"""把 data.yaml 里的 path 改写成 runner 上的绝对路径。

ultralytics 对相对 path 的解析基于 settings 里的 datasets_dir，
不写成绝对路径会在 CI 上找不到数据集。
"""
import pathlib
import sys

import yaml


def main():
    p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'dataset/data.yaml')
    d = yaml.safe_load(p.read_text())
    d['path'] = str(pathlib.Path(d['path']).resolve())
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    print(p.read_text())


if __name__ == '__main__':
    main()
