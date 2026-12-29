"""神经版主实验：预训练编码器 + 标签对比目标（torch + transformers，本机 MPS 可跑）。

    python3 code/train_neural.py --corpus beetle --split test_ua --mode ce
    python3 code/train_neural.py --corpus beetle --split test_ua --mode ce_pair

环境说明（2026-11-07 实测，全部本地）
------------------------------------
本机 Apple M3 Max + 128GB，torch 2.15 的 MPS 后端可用，单步（bs=16）约 0.03s，
一个设定 6 epoch 在 1 分钟内完成，因此无需任何 GPU 服务器。

沙箱禁止删除任何文件，Python 的 tempfile 自检测试会失败，故脚本先接管
tempfile.tempdir。主干从 models/ 本地目录读取（由 fetch_backbones_urllib.py 下载），
避免 hf_hub 缓存的原子重命名问题。

主干选择：transformers 5.x 已移除慢速分词器路径，DeBERTa-v3 的 spm.model 需要
tiktoken 才能转换，本机装不上，因此改用 WordPiece 系列（roberta-base /
allenai/scibert_scivocab_uncased）。这是实现层的替换，不影响研究问题。

两种训练目标
------------
ce       标准 5 类交叉熵（强基线）
ce_pair  交叉熵 + 自然最小对上的 label-contrastive 排序损失

为什么用排序而不是生成
----------------------
v1 的规则生成增广被证伪：生成样本与自然样本的可分性 AUC 达 0.94，
模型学到的是构造痕迹（见 reports/RESULTS_v1.md）。因此改用**真实数据中挖出的
对照对**（同一 question+reference 下标签不同、措辞高度相似的答案），
不引入任何人工文本。

损失
----
L = CE(x_gold) + λ1 * max(0, m - (s_pos[correct] - s_neg[correct]))
                + λ2 * CE(neg -> 其金标 gap 类型)
其中 s[correct] 是 correct 类的 logit：要求正例在该维度上至少高出 margin，
同时负例仍必须被判成它自己的错误类型（incomplete / contradictory）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

# 沙箱禁止删除文件 → tempfile 自检必失败，必须先接管
_TMP = ROOT / ".tmp"
if not _TMP.is_dir():
    _TMP.mkdir()
os.environ.setdefault("TMPDIR", str(_TMP))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
tempfile.tempdir = str(_TMP)

from qba_split import split_source
from cgap.data import SETTINGS, load  # noqa: E402
from eval.metrics import evaluate  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def linear_warmup(opt, warmup: int, total: int):
    """transformers 5.x 的 scheduler 位置不稳定，这里自己实现线性 warmup + 线性衰减。"""

    def fn(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def resolve_model(name: str) -> str:
    """把短名映射到项目内 models/ 下的本地目录，避免联网。"""
    if Path(name).exists():
        return name
    cand = ROOT / "models" / name.replace("/", "__")
    if (cand / "config.json").exists():
        return str(cand)
    cand2 = ROOT / "models" / name
    if (cand2 / "config.json").exists():
        return str(cand2)
    return name


MAX_LEN = 256


def sep_token(tok) -> str:
    return tok.sep_token or "[SEP]"


def make_text(q: str, r: str, a: str, sep: str) -> str:
    return f"{q}{sep}{r}{sep}{a}"


class AnswerDS(Dataset):
    """单条样本按需 tokenize，不在此处补齐；补齐全交给 collator 按 batch 最长。

    实测 token 长度：Beetle p95=60、SciEntsBank p95=172。固定 padding 到 256 会让
    Beetle 每步多算 4 倍无效位置，动态补齐后可省一半以上机时。
    """

    def __init__(self, df: pd.DataFrame, tok, max_len: int = MAX_LEN):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.sep = sep_token(tok)
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        enc = self.tok(
            make_text(r["question"], r["reference"], r["answer"], self.sep),
            truncation=True,
            max_length=self.max_len,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": int(r["label"]),
        }


def collate(batch, pad_id: int) -> dict:
    """把变长样本补到 batch 内最长。"""
    width = max(len(b["input_ids"]) for b in batch)
    ids, mask, labels = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (width - n))
        mask.append(b["attention_mask"] + [0] * (width - n))
        labels.append(b["label"])
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "label": torch.tensor(labels, dtype=torch.long),
    }


def build_context_pools(train: pd.DataFrame, corpus: str = "beetle") -> dict:
    """按题目建立公开训练答案池，用于检索增强上下文（不产生任何新标注）。

    两臂共用：
      by_q     同题带标签的学生答案（第一臂）
      refs_by_q 题目级参考答案（第二臂），来自 nkazi/Beetle 官方
                `all_reference_answers` 配置（已与 HF 原始 parquet 逐行核对：
                242 行、id 与 (id, text) 集合完全一致）。数据集卡片定义
                `standard` 为参考答案质量三档 **best / good / minimal**，
                默认配置只取每题第一条 best；这里取 standard==2（TF-IDF 与
                correct 学生答案余弦 0.665 最高，推断为 best 档）。
                ⚠️ 71 条中 51 条与主 `reference_answer` 完全相同，
                净新增信息有限，这一点必须在结果解释里写明。
    """
    by_q = {}
    for q, sub in train.groupby("question"):
        by_q[q] = {
            **{lab: sub.loc[sub["label"] == lab, "answer"].tolist()
               for lab in (0, 1, 2)},
            "all": sub["answer"].tolist(),
        }
    refs_by_q, refs_all = {}, []
    rp = ROOT / "data" / "public" / "sra" / corpus / "all_refs.parquet"
    if rp.exists():
        rdf = pd.read_parquet(rp)
        good = rdf[rdf["standard"] == 2]
        for q, sub in good.groupby("question"):
            refs_by_q[q] = sub["reference_answer"].astype(str).tolist()
        refs_all = good["reference_answer"].astype(str).tolist()
    return {"by_q": by_q,
            "global": {**{lab: train.loc[train["label"] == lab, "answer"].tolist()
                          for lab in (0, 1, 2)},
                       "all": train["answer"].tolist()},
            "refs_by_q": refs_by_q, "refs_all": refs_all}


class ContextDS(Dataset):
    """检索增强输入：(q, ref, ans) 之后拼接同题带标签的学生答案样例。

    机制假设：incomplete 是相对"完整答案"的缺失，contradictory 是与参考的冲突；
    同题的 correct / incomplete / contradictory 样例让二者成为可比较的量。

    对照模式（全部共享同一 max_len / 检索种子 / 训练超参）：
      labeled      按标签各抽 1 条（目标方法）
      random       不看标签随机抽 3 条，但保留同样的标签符（隔离标签语义）
      only_correct 只给 1 条 correct（隔离负例样例是否必要）
    UQ/UD 中题目不在训练池时返回空上下文，并统计 fallback 比例。
    """
    TAGS = [(0, "CORRECT"), (2, "INCOMPLETE"), (1, "CONTRA")]

    def __init__(self, df: pd.DataFrame, tok, max_len: int, pools: dict,
                 mode: str, sep: str, seed: int = 1234):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.max_len = max_len
        self.sep = sep
        self.mode = mode
        # 固定检索，不随训练 seed 变化，避免额外随机源混淆方法效应
        self.ctx = [self._make_ctx(i, r, pools, seed)
                    for i, r in enumerate(self.df.itertuples(index=False))]
        self.n_fallback = sum(1 for c in self.ctx if not c)

    @staticmethod
    def _pick(pool, exclude: str, rng) -> str | None:
        if not pool:
            return None
        cands = [a for a in pool if a != exclude]   # 排除自身，防止抄答案
        if not cands:
            cands = pool
        return str(rng.choice(cands))

    def _make_ctx(self, i: int, r, pools: dict, seed: int) -> str:
        rng = np.random.default_rng(seed * 1000003 + i)
        if self.mode in ("refs", "refs_shuf"):
            own = pools["refs_by_q"].get(r.question, [])
            if self.mode == "refs":
                chosen = own[:3]
            else:
                # 同样数量、同样文本类型、同样标签符，只换成别的题的要素
                n = min(3, max(1, len(own)))
                pool = [a for a in pools["refs_all"] if a not in own]
                chosen = list(rng.choice(pool, size=min(n, len(pool)), replace=False)) \
                    if pool else []
            return self.sep.join(f"REQUIRED: {a}" for a in chosen)
        p = pools["by_q"].get(r.question)
        if p is None:
            return ""
        parts = []
        if self.mode == "labeled":
            for lab, tag in self.TAGS:
                a = self._pick(p[lab], r.answer, rng)
                if a:
                    parts.append(f"{tag}: {a}")
        elif self.mode == "random":
            for _, tag in self.TAGS:
                a = self._pick(p["all"], r.answer, rng)
                if a:
                    parts.append(f"{tag}: {a}")
        elif self.mode == "only_correct":
            a = self._pick(p[0], r.answer, rng)
            if a:
                parts.append(f"CORRECT: {a}")
        return self.sep.join(parts)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        txt = make_text(r["question"], r["reference"], r["answer"], self.sep)
        if self.ctx[i]:
            txt = f"{txt}{self.sep}{self.ctx[i]}"
        enc = self.tok(txt, truncation=True, max_length=self.max_len)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": int(r["label"]),
        }


class PairDS(Dataset):
    """一对 (pos, neg) 各自按需 tokenize；补齐交给 pair_collate。

    此前固定补齐到 256，使单 run 达 26 分钟；Beetle 的 p95 长度仅 60，
    动态补齐可省 4 倍以上机时。
    """

    def __init__(self, pairs: pd.DataFrame, tok, max_len: int = MAX_LEN):
        self.pairs = pairs.reset_index(drop=True)
        self.tok = tok
        self.sep = sep_token(tok)
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def _enc(self, q, r, a):
        e = self.tok(
            make_text(q, r, a, self.sep),
            truncation=True,
            max_length=self.max_len,
        )
        return e["input_ids"], e["attention_mask"]

    def __getitem__(self, i):
        p = self.pairs.iloc[i]
        pi, pm = self._enc(p["question"], p["reference"], p["pos"])
        ni, nm = self._enc(p["question"], p["reference"], p["neg"])
        neg_label = 1 if p["neg_label"] == "contradictory" else 2
        return {
            "pos_ids": pi, "pos_mask": pm, "neg_ids": ni, "neg_mask": nm,
            "neg_label": int(neg_label),
        }


def pair_collate(batch, pad_id: int) -> dict:
    """pos/neg 两路分别补齐到各自的 batch 内最长。"""
    def pad(seqs, fill):
        width = max(len(s) for s in seqs)
        return torch.tensor([s + [fill] * (width - len(s)) for s in seqs], dtype=torch.long)

    return {
        "pos_ids": pad([b["pos_ids"] for b in batch], pad_id),
        "pos_mask": pad([b["pos_mask"] for b in batch], 0),
        "neg_ids": pad([b["neg_ids"] for b in batch], pad_id),
        "neg_mask": pad([b["neg_mask"] for b in batch], 0),
        "neg_label": torch.tensor([b["neg_label"] for b in batch], dtype=torch.long),
    }


class PolarityDS(Dataset):
    """极性对数据集：同一 (question, reference) 下，incomplete 与 contradictory 两段
    真实学生答案。二者措辞高度相似（常只差一个否定词），但"缺"与"错"的正负极性相反。

    这是本文方法与 v1 的关键区别：v1 用 correct vs 错误的对，塑造的是"对不对"的
    粗边界；极性对塑造的是"缺 vs 错"这条决定 5-way 成败的边界。
    """

    def __init__(self, pairs: pd.DataFrame, tok, max_len: int = MAX_LEN):
        self.pairs = pairs.reset_index(drop=True)
        self.tok = tok
        self.sep = sep_token(tok)
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def _enc(self, q, r, a):
        e = self.tok(make_text(q, r, a, self.sep), truncation=True, max_length=self.max_len)
        return e["input_ids"], e["attention_mask"]

    def __getitem__(self, i):
        p = self.pairs.iloc[i]
        ii, im = self._enc(p["question"], p["reference"], p["incomplete"])
        ci, cm = self._enc(p["question"], p["reference"], p["contradictory"])
        return {"inc_ids": ii, "inc_mask": im, "con_ids": ci, "con_mask": cm}


def polarity_collate(batch, pad_id: int) -> dict:
    def pad(seqs, fill):
        width = max(len(s) for s in seqs)
        return torch.tensor([s + [fill] * (width - len(s)) for s in seqs], dtype=torch.long)

    return {
        "inc_ids": pad([b["inc_ids"] for b in batch], pad_id),
        "inc_mask": pad([b["inc_mask"] for b in batch], 0),
        "con_ids": pad([b["con_ids"] for b in batch], pad_id),
        "con_mask": pad([b["con_mask"] for b in batch], 0),
    }


# ---------------------------------------------------------------- 分解监督 ----
# 5-way 标签被压成一维，但"没说到"与"说错了"其实是两个可独立的判断：
#   cov = 是否覆盖了参考答案的要点；pol = 是否与参考答案矛盾；rel = 是否切题。
# 与其在 logit 上强行拉开两类，不如让编码器显式学这三个维度，再由主头做 5-way。
# 辅助标签完全由 5-way 派生，不引入任何新标注。
AUX = {
    0: (1.0, 0.0, 1.0),  # correct       覆盖=是 矛盾=否 切题=是
    1: (0.0, 1.0, 1.0),  # contradictory 覆盖=否 矛盾=是 切题=是
    2: (0.0, 0.0, 1.0),  # incomplete    覆盖=否 矛盾=否 切题=是
    3: (0.0, 0.0, 0.0),  # irrelevant    覆盖=否 矛盾=否 切题=否
    4: (0.0, 0.0, 0.0),  # non_domain    同上
}
AUX_NAMES = ["cov", "pol", "rel"]


AUX_DIMS = {"full": 3, "random": 3, "no_pol": 2, "only_pol": 1, "fac4": 4}

# 纯分解预测（fac 模式）：4 个因子直接解码成 5 类。
# 加 dom（是否属于本学科）才能让映射成为单射——否则 irrelevant 与 non_domain
# 的因子向量完全相同，模型在结构上无法区分二者。
FAC = {
    0: (1.0, 0.0, 1.0, 1.0),  # correct
    1: (0.0, 1.0, 1.0, 1.0),  # contradictory
    2: (0.0, 0.0, 1.0, 1.0),  # incomplete
    3: (0.0, 0.0, 0.0, 1.0),  # irrelevant
    4: (0.0, 0.0, 0.0, 0.0),  # non_domain
}
FAC_T = np.array([FAC[i] for i in range(5)], dtype=np.float32)  # (5,4)


class MTLDS(AnswerDS):
    """在 AnswerDS 基础上附带辅助维度标签。

    aux_mode 用于消融：
      full      cov/pol/rel 三维（主方法）
      random    打乱辅助标签与样本的对应关系（同分布对照，检验增益是否来自语义结构）
      no_pol    去掉 pol，只留 cov/rel
      only_pol  只留 pol
    """

    def __init__(self, df, tok, max_len=MAX_LEN, aux_mode="full", seed=0):
        super().__init__(df, tok, max_len)
        self.aux_mode = aux_mode
        table = FAC if aux_mode == "fac4" else AUX
        raw = np.array([table[int(l)] for l in self.df["label"]], dtype=np.float32)
        if aux_mode == "random":
            idx = np.random.default_rng(seed + 9973).permutation(len(raw))
            raw = raw[idx]
        self.aux_arr = raw

    def __getitem__(self, i):
        b = super().__getitem__(i)
        a = self.aux_arr[i]
        if self.aux_mode == "no_pol":
            a = a[[0, 2]]
        elif self.aux_mode == "only_pol":
            a = a[[1]]
        b["aux"] = a.tolist()
        return b


def mtl_collate(batch, pad_id: int) -> dict:
    out = collate(batch, pad_id)
    out["aux"] = torch.tensor([b["aux"] for b in batch], dtype=torch.float)
    return out


class _AMPModel:
    """把模型包一层 fp16 autocast，接口与原来一致（参数/状态都委托给内层模块）。

    MPS 上 encoder 前向是瓶颈，fp16 约提速 2x；logits 转回 fp32 再做 CE/BCE，
    避免 fp16 下的数值不稳。开关由 --amp 控制，未开启时为零开销直通。
    """

    def __init__(self, module, device, enabled: bool):
        self._m = module
        self._dev = device
        self._on = bool(enabled and device.type != "cpu")

    def __call__(self, *a, **kw):
        if not self._on:
            return self._m(*a, **kw)
        with torch.autocast(device_type=self._dev.type, dtype=torch.float16):
            out = self._m(*a, **kw)
        out.logits = out.logits.float()
        return out

    def __getattr__(self, name):
        return getattr(self._m, name)


def class_weights(df: pd.DataFrame, device) -> torch.Tensor:
    counts = df["label"].value_counts().reindex(range(5), fill_value=0).to_numpy()
    w = np.where(counts > 0, len(df) / (5 * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float, device=device)


def evaluate_model(model, loader, device, fac: bool = False) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_pred, all_prob = [], []
    T = torch.tensor(FAC_T, dtype=torch.float32, device=device)
    with torch.no_grad():
        for b in loader:
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            if fac:  # 4 个因子 -> 5 类得分：按标签的因子模式算对数似然
                p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
                lp, l1p = torch.log(p).unsqueeze(0), torch.log(1 - p).unsqueeze(0)  # (1,B,4)
                T5 = T.unsqueeze(1)  # (5,1,4)
                score = (T5 * lp + (1 - T5) * l1p).sum(-1).transpose(0, 1)  # (B,5)
                prob = torch.softmax(score, dim=-1).cpu().numpy()
                all_prob.append(prob)
                all_pred.append(prob.argmax(axis=1))
                continue
            if logits.size(-1) > 5:  # 分解监督模式：只取前 5 维做主分类
                logits = logits[:, :5]
            prob = F.softmax(logits, dim=-1).cpu().numpy()
            all_prob.append(prob)
            all_pred.append(prob.argmax(axis=1))
    return np.concatenate(all_pred), np.concatenate(all_prob)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="beetle", choices=["beetle", "scientsbank"])
    ap.add_argument("--split", default="test_ua")
    ap.add_argument("--mode", default="ce", choices=["ce", "ce_pair", "ce_pol", "ce_mtl", "fac"])
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lambda1", type=float, default=1.0)
    ap.add_argument("--lambda2", type=float, default=1.0)
    ap.add_argument("--lambda3", type=float, default=1.0,
                    help="分解监督（ce_mtl）中辅助二分类的权重")
    ap.add_argument("--aux", default="full", choices=list(AUX_DIMS),
                    help="辅助维度配置：full / random / no_pol / only_pol（消融）")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--min_sim", type=float, default=0.3,
                    help="极性对/自然对的最小相似度（随机对消融时置 0）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev_frac", type=float, default=0.1)
    ap.add_argument("--cal_frac", type=float, default=0.,
                    help="Fraction of source question texts reserved for calibration only; 0 reproduces legacy splits")
    ap.add_argument("--split_seed", type=int, default=None,
                    help="Fix question partitions independently of the training seed")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="按题目隔离地保留训练题目的比例，用于容量匹配的弱模型对照")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0,
                    help="CPU 线程数；0 表示用满物理核（Mac 上默认只用约 3 核，需显式设置）")
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    ap.add_argument("--deterministic", action="store_true", default=True,
                    help="强制确定性算法（MPS 上部分算子会退化为 CPU 实现）")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_ckpt", action="store_true",
                    help="保存最优 epoch 的权重，供表示探针分析使用（每个约 500MB）")
    ap.add_argument("--amp", action="store_true",
                    help="MPS 上用 float16 自动混合精度，速度约 2x（数值等价性需在附录说明）")
    ap.add_argument("--save_pred", action="store_true",
                    help="保存逐样本预测，供配对 bootstrap 比较使用")
    ap.add_argument("--context", default="none",
                    choices=["none", "labeled", "random", "only_correct",
                             "refs", "refs_shuf"],
                    help="检索增强输入：none=原基线；labeled=同题三类带标签样例；"
                         "random=随机样例但保留标签符；only_correct=只给正确样例；"
                         "refs=同题正确要素表述；refs_shuf=别题要素表述（隔离题目匹配）")
    ap.add_argument("--ctx_seed", type=int, default=1234,
                    help="上下文检索的独立随机种子（与训练 seed 解耦）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)
    if device.type == "mps":
        torch.mps.manual_seed(args.seed)
    if device.type == "cpu":
        n = args.threads if args.threads > 0 else max(1, os.cpu_count() // 2)
        torch.set_num_threads(n)
        print(f"[cpu] threads={n} (物理核 {os.cpu_count()})")

    train = load(args.corpus, "train")
    test = load(args.corpus, args.split)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.cal_frac and (args.context != "none" or args.mode != "ce"):
        ap.error("Independent calibration requires plain CE without retrieval")
    if args.cal_frac and not args.out:
        ap.error("Specify a separate --out directory for independent calibration")
    tr, dev, cal = split_source(train, test, args.split, split_seed, args.dev_frac, args.cal_frac)
    if args.train_frac < 1.0:
        qtr = tr["question"].unique()
        rng_tr = np.random.default_rng(args.seed + 9173)
        keep = set(rng_tr.choice(
            qtr, max(1, int(len(qtr) * args.train_frac)), replace=False))
        tr = tr[tr["question"].isin(keep)].reset_index(drop=True)
        print(f"[cap] train_frac={args.train_frac} "
              f"questions {len(keep)}/{len(qtr)} rows {len(tr)}", flush=True)

    model_path = resolve_model(args.model)
    print(f"[model] {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    n_out = 4 if args.mode == "fac" else (5 + AUX_DIMS[args.aux] if args.mode == "ce_mtl" else 5)
    model = _AMPModel(
        AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=n_out, ignore_mismatched_sizes=True
        ).to(device),
        device, args.amp,
    )
    sep = sep_token(tok)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cf = lambda b: collate(b, pad_id)  # noqa: E731
    ctx_pools = build_context_pools(train, args.corpus) if args.context != "none" else None

    def make_ds(d):
        if args.context == "none":
            return AnswerDS(d, tok, args.max_len)
        ds = ContextDS(d, tok, args.max_len, ctx_pools,
                       args.context, sep, args.ctx_seed)
        print(f"[ctx] {args.context} n={len(ds)} "
              f"no_same_question={ds.n_fallback} ({ds.n_fallback / max(1, len(ds)):.1%})",
              flush=True)
        return ds

    if args.mode == "ce_mtl":
        tr_dl = DataLoader(
            MTLDS(tr, tok, args.max_len, aux_mode=args.aux, seed=args.seed),
            batch_size=args.bs, shuffle=True,
            collate_fn=lambda b: mtl_collate(b, pad_id),
        )
        print(f"[mtl] aux={args.aux} 维度 {AUX_NAMES if args.aux in ('full','random') else args.aux}，输出 {n_out} 维，lambda3={args.lambda3}")
    elif args.mode == "fac":
        tr_dl = DataLoader(
            MTLDS(tr, tok, args.max_len, aux_mode="fac4", seed=args.seed),
            batch_size=args.bs, shuffle=True,
            collate_fn=lambda b: mtl_collate(b, pad_id),
        )
        print(f"[fac] 4 因子 (cov/pol/rel/dom) 直接解码 5 类，输出 {n_out} 维")
    else:
        tr_dl = DataLoader(make_ds(tr), batch_size=args.bs, shuffle=True, collate_fn=cf)
    dev_dl = DataLoader(make_ds(dev), batch_size=32, collate_fn=cf)
    cal_dl = DataLoader(make_ds(cal), batch_size=32, collate_fn=cf) if args.cal_frac else dev_dl
    test_dl = DataLoader(make_ds(test), batch_size=32, collate_fn=cf)

    pair_dl, pol_dl = None, None
    if args.mode == "ce_pair":
        pf = ROOT / f"data/derived/natural_pairs_{args.corpus}.parquet"
        pairs = pd.read_parquet(pf)
        pairs = pairs[pairs["question"].isin(set(tr["question"]))].reset_index(drop=True)
        pair_dl = DataLoader(
            PairDS(pairs, tok, args.max_len),
            batch_size=args.bs,
            shuffle=True,
            collate_fn=lambda b: pair_collate(b, pad_id),
        )
        print(f"[pair] {len(pairs)} natural minimal pairs")
    elif args.mode == "ce_pol":
        pf = ROOT / f"data/derived/polarity_pairs_{args.corpus}.parquet"
        if not pf.exists():
            raise FileNotFoundError(f"先运行 code/mine_polarity.py 生成 {pf}")
        pol = pd.read_parquet(pf)
        if args.min_sim > 0:
            pol = pol[pol["sim"] >= args.min_sim]
        pol = pol[pol["question"].isin(set(tr["question"]))].reset_index(drop=True)
        pol_dl = DataLoader(
            PolarityDS(pol, tok, args.max_len),
            batch_size=args.bs,
            shuffle=True,
            collate_fn=lambda b: polarity_collate(b, pad_id),
        )
        print(f"[polarity] {len(pol)} polarity pairs (sim>={args.min_sim})")

    aux_dl = pair_dl if pair_dl is not None else pol_dl
    cw = class_weights(tr, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = max(len(tr_dl), len(aux_dl) if aux_dl else 0) * args.epochs
    sched = linear_warmup(opt, int(steps * 0.1), steps)

    best_dev, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        aux_iter = iter(aux_dl) if aux_dl is not None else None
        for b in tr_dl:
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            if args.mode == "ce_mtl":
                loss = F.cross_entropy(logits[:, :5], b["label"].to(device), weight=cw)
                loss = loss + args.lambda3 * F.binary_cross_entropy_with_logits(
                    logits[:, 5:], b["aux"].to(device)
                )
            elif args.mode == "fac":
                loss = F.binary_cross_entropy_with_logits(logits, b["aux"].to(device))
            else:
                loss = F.cross_entropy(logits, b["label"].to(device), weight=cw)
            if aux_iter is not None:
                try:
                    pb = next(aux_iter)
                except StopIteration:
                    aux_iter = iter(aux_dl)
                    pb = next(aux_iter)
                if pair_dl is not None:
                    pos = model(input_ids=pb["pos_ids"].to(device), attention_mask=pb["pos_mask"].to(device)).logits
                    neg = model(input_ids=pb["neg_ids"].to(device), attention_mask=pb["neg_mask"].to(device)).logits
                    rank = F.relu(args.margin - (pos[:, 0] - neg[:, 0])).mean()
                    cls = F.cross_entropy(neg, pb["neg_label"].to(device), weight=cw)
                    loss = loss + args.lambda1 * rank + args.lambda2 * cls
                else:
                    # 极性损失：直接在 incomplete(2) 与 contradictory(1) 两个 logit 之间
                    # 加对称 margin，塑造"缺 vs 错"的决策边界，而不是"对 vs 错"。
                    inc = model(input_ids=pb["inc_ids"].to(device), attention_mask=pb["inc_mask"].to(device)).logits
                    con = model(input_ids=pb["con_ids"].to(device), attention_mask=pb["con_mask"].to(device)).logits
                    pol = F.relu(args.margin - (inc[:, 2] - inc[:, 1])).mean() \
                        + F.relu(args.margin - (con[:, 1] - con[:, 2])).mean()
                    y_inc = torch.full((inc.size(0),), 2, dtype=torch.long, device=device)
                    y_con = torch.full((con.size(0),), 1, dtype=torch.long, device=device)
                    ce_aux = 0.5 * (F.cross_entropy(inc, y_inc, weight=cw) + F.cross_entropy(con, y_con, weight=cw))
                    loss = loss + args.lambda1 * pol + args.lambda2 * ce_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()

        dev_pred, _ = evaluate_model(model, dev_dl, device, fac=(args.mode == "fac"))
        dev_f1 = evaluate(dev["label"].to_numpy(), dev_pred)["macro_f1_5"]
        print(f"epoch {ep + 1}: dev macro-F1={dev_f1:.4f}")
        if dev_f1 > best_dev:
            best_dev = dev_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    pred, prob = evaluate_model(model, test_dl, device, fac=(args.mode == "fac"))
    res = evaluate(test["label"].to_numpy(), pred, prob)
    res.update(
        {"dev_macro_f1_5": round(float(best_dev), 4), "mode": args.mode, "model_name": args.model,
         "corpus": args.corpus, "split": args.split, "seed": args.seed,
         # 可复现性审计：PROTOCOL.md §6 要求每个 run 记录后端与完整超参。
         # 此前缺这些字段，导致"同配置只换主干"无法从产物核验，也不知旧 smoke 的口径。
         "max_len": args.max_len, "epochs": args.epochs, "bs": args.bs, "lr": args.lr,
         "device": device.type, "deterministic": args.deterministic,
         "dev_frac": args.dev_frac, "model_path": str(model_path),
         "train_frac": args.train_frac, "n_train_rows": int(len(tr)),
         "n_dev_rows": int(len(dev)), "n_cal_rows": len(cal), "cal_frac": args.cal_frac,
         "split_seed": split_seed, "independent_calibration": bool(args.cal_frac),
         "lambda3": args.lambda3 if args.mode == "ce_mtl" else None,
         "aux": args.aux if args.mode == "ce_mtl" else None,
         "context": args.context,
         "ctx_seed": args.ctx_seed if args.context != "none" else None,
         "ctx_no_same_question_test": test_dl.dataset.n_fallback
         if args.context != "none" else None}
    )
    out = Path(args.out) if args.out else ROOT / "experiments" / f"neural-{args.corpus}-{args.split}-{args.mode}-s{args.seed}"
    if not out.is_dir():
        out.mkdir(parents=True)
    if args.save_pred:
        cal_pred, cal_prob = evaluate_model(model, cal_dl, device, fac=(args.mode == "fac"))
        partitions = {name: df["uid"].astype(str).tolist() for name, df in
                      [("train", tr), ("validation", dev), ("calibration", cal), ("test", test)]}
        (out / "splits.json").write_text(json.dumps(partitions), encoding="utf-8")
        np.savez_compressed(
            out / "preds.npz",
            y_true=test["label"].to_numpy(), pred=pred, prob=prob,
            question=test["question"].to_numpy().astype(str),
            # Older readers use dev_* for the calibration inputs.
            dev_y_true=cal["label"].to_numpy(), dev_pred=cal_pred, dev_prob=cal_prob,
            cal_question=cal["question"].to_numpy().astype(str),
            cal_uid=cal["uid"].to_numpy().astype(str),
        )
        print(f"[pred] {out / 'preds.npz'}")
    if args.save_ckpt and best_state:
        torch.save(
            {"state_dict": best_state, "n_out": n_out, "model_path": str(model_path),
             "aux": args.aux, "mode": args.mode, "corpus": args.corpus, "split": args.split,
             "seed": args.seed},
            out / "ckpt.pt",
        )
        print(f"[ckpt] {out / 'ckpt.pt'}")
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
