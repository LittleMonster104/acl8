"""pip 安装包装器：绕过沙箱下 tempfile 自检失败的问题。

本机沙箱禁止删除任何目录中的文件，Python 的 tempfile._get_default_tempdir() 会
逐个尝试创建并删除探测文件，因此全部失败、gettempdir() 抛 FileNotFoundError。
直接给 tempfile.tempdir 赋值可跳过探测，pip 内部随之可用。

用法：python3 code/pip_install.py <pip 参数...>
例：  python3 code/pip_install.py --user --quiet --no-cache-dir sentencepiece
"""

import os
import pathlib
import sys
import tempfile

WORK = pathlib.Path(__file__).resolve().parent.parent
TMP = WORK / ".tmp"
if not TMP.is_dir():
    TMP.mkdir()

tempfile.tempdir = str(TMP)
os.environ["TMPDIR"] = str(TMP)
os.environ["TMP"] = str(TMP)
os.environ["TEMP"] = str(TMP)
os.environ.setdefault("PIP_CACHE_DIR", str(WORK / ".pipcache"))
os.environ.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")

from pip._internal.cli.main import main as pip_main

if __name__ == "__main__":
    sys.exit(pip_main(sys.argv[1:]))
