#!/usr/bin/env python3
"""把 data.yaml 的 path 强制改写成该 yaml 所在目录的绝对路径。

数据集打包时 path 里写的是制作机器上的本地绝对路径（如 /root/.../dataset），
在 runner 上不存在。这里不看原值，一律用 yaml 文件自身所在目录。
"""
import pathlib
import sys

import yaml


def main():
    p = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'dataset/data.yaml').resolve()
    d = yaml.safe_load(p.read_text())
    d['path'] = str(p.parent)
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    print(p.read_text())
    for split in ('train', 'val'):
        rel = d.get(split)
        if rel and not (p.parent / rel).exists():
            sys.exit(f'缺少 {split} 目录: {p.parent / rel}')


if __name__ == '__main__':
    main()
