"""Generate report charts (PIL only, no matplotlib)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

NAVY = (23, 43, 77)
BLUE = (37, 99, 235)
BLUE_LIGHT = (147, 178, 235)
GREY = (107, 114, 128)
GREY_LIGHT = (229, 231, 235)
ORANGE = (234, 127, 27)
RED = (192, 57, 43)
GREEN = (22, 129, 99)
TEXT = (31, 41, 55)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


class ScaledDraw:
    def __init__(self, draw, scale):
        self._d = draw
        self._s = scale

    def _p(self, xy):
        return tuple(round(v * self._s) for v in xy)

    def rectangle(self, xy, **kw):
        self._d.rectangle(self._p(xy), **kw)

    def rounded_rectangle(self, xy, radius=0, **kw):
        self._d.rounded_rectangle(self._p(xy), radius=round(radius * self._s), **kw)

    def line(self, xy, **kw):
        self._d.line(self._p(xy), **kw)

    def text(self, xy, value, size=20, color=TEXT, bold=False, anchor="la"):
        self._d.text(self._p(xy), value, font=font(round(size * self._s), bold),
                     fill=color, anchor=anchor)

    def width_of(self, value, size=20, bold=False):
        return self._d.textlength(value, font=font(round(size * self._s), bold)) / self._s


def new_canvas(width, height, scale=2):
    img = Image.new("RGB", (width * scale, height * scale), "white")
    return img, ScaledDraw(ImageDraw.Draw(img), scale)


def save(img, name):
    img.save(OUT / name, dpi=(220, 220))
    print("wrote", OUT / name)


# ---------------------------------------------------------------- chart 1
def chart_code_scale():
    W, H = 1180, 660
    img, d = new_canvas(W, H)
    d.text((40, 26), "图 1  代码规模构成（行，不含三方依赖与生成物）", 23, NAVY, bold=True)

    totals = [
        ("后端 Python（src/）", 11735, BLUE),
        ("前端 TypeScript（frontend/src）", 10155, BLUE_LIGHT),
        ("自动化测试（tests/ + *.test.ts）", 10160, GREEN),
    ]
    x0 = 300
    maxv = 14500
    y = 92
    for label, value, color in totals:
        d.text((40, y + 6), label, 17, TEXT)
        w = (value / maxv) * 620
        d.rounded_rectangle((x0, y, x0 + w, y + 32), radius=4, fill=color)
        d.text((x0 + w + 12, y + 4), f"{value:,}", 17, GREY, bold=True)
        y += 56

    d.text((40, 296), "后端模块分布（行）", 19, NAVY, bold=True)
    modules = [
        ("api（单文件 app.py 2 914 行 / 91 路由）", 3504, RED),
        ("training", 2354, BLUE),
        ("datasets", 1169, BLUE),
        ("models", 879, BLUE),
        ("annotations", 805, BLUE),
        ("frames", 584, BLUE),
        ("operations", 527, BLUE),
        ("inference", 440, BLUE),
        ("migrations", 426, BLUE),
        ("其余 8 个模块", 1049, BLUE_LIGHT),
    ]
    y = 338
    maxm = 3800
    for label, value, color in modules:
        d.text((40, y + 3), label, 15, TEXT)
        w = (value / maxm) * 520
        d.rectangle((420, y, 420 + w, y + 21), fill=color)
        d.text((420 + w + 10, y + 1), f"{value:,}", 14, GREY)
        y += 27

    d.text((40, 618), "注：api 模块占后端 30%，91 个路由集中在单一 create_app 函数内；测试代码量与后端接近 1:1。",
           13, GREY)
    save(img, "fig1-code-scale.png")


# ---------------------------------------------------------------- chart 2
def chart_maturity():
    dims = [
        ("业务闭环完整性", 3.5, 4.5),
        ("数据治理与可追溯", 2.5, 4.5),
        ("模型质量与发布治理", 2.0, 4.5),
        ("架构与可扩展性", 2.0, 4.0),
        ("工程质量与自动化", 2.5, 4.5),
        ("安全合规与可观测", 1.0, 4.5),
    ]
    weights = [0.15, 0.20, 0.20, 0.15, 0.15, 0.15]
    W, H = 1180, 690
    img, d = new_canvas(W, H)
    d.text((40, 24), "图 2  六维能力成熟度：现状 vs 生产级基准（L1–L5）", 22, NAVY, bold=True)

    x0, x1 = 300, 1000
    step = 74
    y = 96
    for idx, (label, cur, base) in enumerate(dims):
        d.text((40, y + 4), label, 16, TEXT)
        d.rectangle((x0, y, x1, y + 26), fill=(246, 247, 249))
        d.rectangle((x0, y, x0 + (cur / 5) * (x1 - x0), y + 26), fill=BLUE)
        d.text((x0 + (cur / 5) * (x1 - x0) + 8, y + 3), f"{cur:.1f}", 14, BLUE, bold=True)

        d.rectangle((x0, y + 30, x1, y + 40), fill=(250, 250, 251))
        d.rectangle((x0, y + 30, x0 + (base / 5) * (x1 - x0), y + 40), fill=ORANGE)
        d.text((x0 + (base / 5) * (x1 - x0) + 8, y + 26), f"基准 {base:.1f}", 12, ORANGE)
        y += step

    for tick in range(0, 6):
        x = x0 + (tick / 5) * (x1 - x0)
        d.text((x, 72), f"L{tick}", 12, GREY, anchor="ma")

    legend_y = 72
    d.rounded_rectangle((600, legend_y - 18, 640, legend_y - 8), radius=2, fill=BLUE)
    d.text((648, legend_y - 20), "现状", 12, GREY)
    d.rounded_rectangle((700, legend_y - 18, 740, legend_y - 8), radius=2, fill=ORANGE)
    d.text((748, legend_y - 20), "生产级基准", 12, GREY)

    current = sum(c * w for (_, c, _), w in zip(dims, weights))
    target = sum(b * w for (_, _, b), w in zip(dims, weights))
    d.rounded_rectangle((40, 528, 570, 646), radius=8, fill=(244, 247, 252))
    d.text((60, 542), f"加权综合：现状 {current:.2f} / 5", 19, NAVY, bold=True)
    d.text((60, 578), "约 L2「可重复级」：能力可跑通，但依赖个人经验与手工把控，", 13, GREY)
    d.text((60, 602), "尚未形成组织级可复制的流程与门禁。", 13, GREY)

    d.rounded_rectangle((596, 528, 1140, 646), radius=8, fill=(252, 247, 242))
    d.text((616, 542), f"目标态 {target:.2f} / 5（L4 生产级）", 17, ORANGE, bold=True)
    d.text((616, 578), "最大短板：安全合规（1.0）与模型发布治理（2.0）。", 13, TEXT)
    d.text((616, 602), "两者均属“有代码、无治理”，补齐成本远低于重构。", 13, TEXT)
    save(img, "fig2-maturity.png")


# ---------------------------------------------------------------- chart 3
def chart_roadmap():
    W, H = 1180, 580
    img, d = new_canvas(W, H)
    d.text((40, 24), "图 3  整改路线图（26 周，三段式）", 22, NAVY, bold=True)

    x0, span = 300, 800
    weeks = 26
    scale = span / weeks
    for w in range(0, weeks + 1, 2):
        x = x0 + w * scale
        d.line((x, 66, x, 476), fill=(243, 245, 248))
        d.text((x, 52), f"W{w}", 11, GREY, anchor="ma")

    y = 86
    for label, start, length, color in [
        ("阶段一 止血（W1–W2）", 0, 2, RED),
        ("阶段二 达标（W3–W10）", 2, 8, ORANGE),
        ("阶段三 平台化（W11–W26）", 10, 16, BLUE),
    ]:
        d.text((40, y + 6), label, 15, TEXT)
        d.rounded_rectangle((x0 + start * scale, y, x0 + (start + length) * scale, y + 28),
                            radius=6, fill=color)
        y += 44

    rows = [
        ("认证 / 授权 / 审计", 0, 2, RED),
        ("文件读取收敛、路径校验", 0, 1, RED),
        ("互斥下沉 DB、心跳自愈", 0, 2, RED),
        ("结构化日志与请求追踪", 0, 2, ORANGE),
        ("质量门禁体系 + 基线对比", 3, 5, ORANGE),
        ("固定测试集与指标看板", 3, 4, ORANGE),
        ("数据血缘 manifest 补全", 6, 4, ORANGE),
        ("CI 门禁 / E2E / 前端分层", 5, 5, ORANGE),
        ("任务队列 + 远程 Worker", 11, 8, BLUE),
        ("对象存储与多租户", 14, 8, BLUE),
        ("可观测平台（指标/告警）", 12, 10, BLUE),
    ]
    y = 242
    for label, start, length, color in rows:
        d.text((40, y + 1), label, 13, TEXT)
        d.rounded_rectangle((x0 + start * scale, y, x0 + (start + length) * scale, y + 17),
                            radius=5, fill=color)
        y += 21

    d.text((40, 500),
           "验收口径：阶段一＝可安全向内网开放；阶段二＝L3，模型发布具备质量证据链；阶段三＝L4，多任务与多租户可运营。",
           13, GREY)
    save(img, "fig3-roadmap.png")


# ---------------------------------------------------------------- chart 4
def chart_funnel():
    W, H = 1180, 710
    img, d = new_canvas(W, H)
    d.text((40, 24), "图 4  生产线实测漏斗（2026-10-22 生产库只读快照）", 22, NAVY, bold=True)

    stages = [
        ("视频归档", 626, "个视频资产 / 3 个采集批次"),
        ("抽帧候选", 4050, "张候选帧（3 个抽帧批次）"),
        ("人工筛选保留", 1476, "张；淘汰 2 154 张，淘汰率 63.6%"),
        ("完成标注", 1477, "张已复核；3 635 个形状，约 2.5 个/张"),
        ("数据集版本", 4, "个不可变版本（10 566 个文件）"),
        ("训练运行", 7, "次；成功 4 / 失败 2 / 中断 1，成功率 57.1%"),
        ("发布模型", 4, "个；published 4，archived 0，淘汰率 0%"),
        ("推理验证", 46, "次异步推理任务"),
    ]
    x0 = 240
    maxv = 4050
    y = 82
    for idx, (label, value, note) in enumerate(stages):
        d.text((40, y + 5), label, 16, TEXT)
        width = 80 + (value / maxv) ** 0.62 * 600
        color = BLUE if idx % 2 == 0 else (58, 122, 226)
        if label == "发布模型":
            color = ORANGE
        d.rounded_rectangle((x0, y, x0 + width, y + 28), radius=5, fill=color)
        d.text((x0 + width + 12, y + 3), f"{value:,}", 17, NAVY, bold=True)
        d.text((x0 + 6, y + 30), note, 12, GREY)
        y += 62

    d.rounded_rectangle((40, 588, 1140, 676), radius=8, fill=(252, 247, 242))
    d.text((58, 602), "关键读数：从 4 050 张候选帧到 4 个发布模型，端到端链路已在真实业务数据上跑通。",
           15, TEXT, bold=True)
    d.text((58, 628), "但 4 个模型 100% 通过发布、0 淘汰 —— 说明“发布”缺少质量筛选语义，而不是模型质量过硬。",
           15, ORANGE, bold=True)
    save(img, "fig4-funnel.png")


if __name__ == "__main__":
    chart_code_scale()
    chart_maturity()
    chart_roadmap()
    chart_funnel()
