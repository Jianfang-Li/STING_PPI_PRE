# -*- coding: utf-8 -*-
"""Generate the Cell-style Results subsection (Chinese) as a Word document."""
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
FIG = os.path.join(ROOT, "output", "figures")

def figpath(sub, name):
    return os.path.join(FIG, sub, name)

doc = Document()

# ---- base style: set East-Asian font ----
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(10.5)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

def set_eastasia(run, font_zh="宋体", font_en="Times New Roman"):
    run.font.name = font_en
    r = run._element
    r.rPr.rFonts.set(qn("w:eastAsia"), font_zh)

def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(14)
    set_eastasia(run, "黑体")
    p.space_after = Pt(6)
    return p

def add_heading(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(11.5)
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    set_eastasia(run, "黑体")
    pf = p.paragraph_format
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    return p

def add_para(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Pt(21)
    pf.line_spacing = 1.5
    pf.space_after = Pt(2)
    run = p.add_run(text)
    set_eastasia(run)
    run.font.size = Pt(10.5)
    return p

def add_figure(path, caption_bold, caption_rest, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Inches(width))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cpf = cp.paragraph_format
    cpf.space_after = Pt(8)
    cpf.line_spacing = 1.3
    r1 = cp.add_run(caption_bold)
    r1.bold = True
    r1.font.size = Pt(9)
    set_eastasia(r1, "黑体")
    r2 = cp.add_run(caption_rest)
    r2.font.size = Pt(9)
    set_eastasia(r2)

def add_table_3col(rows, header):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        run = hdr[i].paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9)
        set_eastasia(run, "黑体")
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
            set_eastasia(run)
    return table

# ============ TITLE ============
add_title("Proteome-wide prediction reveals the structural and spatial landscape of the STING interactome")

# ============ 1. Framework overview ============
add_heading("STING-PUNet：一个面向蛋白质组尺度、严格防泄漏的正无标签互作预测框架")

add_para(
    "STING 被激活后沿内膜系统从内质网（ER）经 ER–高尔基体中间隔室（ERGIC）、顺式高尔基"
    "网络到达反式高尔基网络与内体，并在此过程中完成信号放大。要在整个人类蛋白质组的尺度上"
    "系统刻画哪些蛋白参与这条易位轨迹，必须解决蛋白互作（PPI）预测中固有的负样本缺失困境："
    "一对蛋白“未被记录到互作”既可能是真阴性，也可能只是尚未被检验的潜在阳性，因此未记录"
    "的候选对不能被直接当作监督学习的阴性标签。为此，我们构建了 STING-PUNet——一个面向正无标签"
    "（positive-unlabeled, PU）场景、并通过多层嵌套评估架构消除数据泄漏的计算预测框架。"
)
add_para(
    "该框架以 ESM-2（ESM-2-8M）单链嵌入拼接作为统一特征表征：对 STING 链与每个候选伙伴蛋白链"
    "分别提取 320 维单链嵌入，按固定顺序拼接为 640 维配对特征，并以完全相同的嵌入流程处理全部"
    "8,793 个经 DCA 共进化信号预筛所得的 STING–X 候选对与 59 个高置信已知阳性（8 个 High、"
    "51 个 Standard），从而保证训练阶段与部署打分阶段的特征分布一致、不引入分布偏移。整个流程"
    "分四步完成：（1）候选宇宙界定；（2）ESM-2 单链嵌入特征提取与拼接；（3）嵌套于外层 5 折"
    "同源性控制交叉验证内部的可靠负样本（reliable negative, RN）挖掘；（4）以自助部署集成进行"
    "PPIClassifier 全宇宙推理，产出一张按互作得分由高到低排序的全候选宇宙名单。其核心设计原则是："
    "RN 挖掘严格嵌套于外层 CV 内部——每个外层折仅在该折训练阳性对应的未标注池中独立执行 PU 挖掘，"
    "不使用该折留出阳性的信息，从而彻底消除“训练负样本与评估样本重叠”所致的评估泄漏。同样地，"
    "每折内用于评估的可靠负样本也按同源性（MMseqs2，序列同一性 ≤30%）从该折训练负样本中整簇"
    "留出，避免训练阴性与评估阴性之间的同源对在负样本一侧造成评估泄漏。"
)
add_para(
    "模型评估贯穿采用统一的 K=50 种子集成标准：对每个外层 CV 折，使用相同的 PU 挖掘折数据独立"
    "训练 50 个仅随机种子不同的模型，以 50 个模型原始 sigmoid 得分的逐样本均值作为该折的集成"
    "预测，据此计算全部判别指标——这是本研究报告的所有交叉验证性能的唯一来源，不再单独报告"
    "单次训练结果。这一设计使“交叉验证报告的性能”与最终用于全宇宙推理的部署集成在统计意义上"
    "具有可比性。"
)

# ============ 2. PU mining ============
add_heading("部署规模 PU 挖掘从未标注池中鉴定出 1,154 个高置信可靠负样本")

add_para(
    "用于部署集成与全宇宙推理的可靠负样本集，通过一次独立的部署规模 PU 挖掘获得（交叉验证阶段的"
    "RN 挖掘则嵌套于各外层折内部，二者数据来源互不混用、互不重叠）。该挖掘在全部 59 个已知阳性"
    "与全量挖掘池上进行，ESM-2 嵌入可用的挖掘池共 6,117 个未标注候选对（覆盖率 100%）。"
)
add_para(
    "我们在完整的 640 维 ESM-2 嵌入空间上运行增强版间谍技术（enhanced spy technique），不做任何"
    "降维：带 L2 正则的逻辑回归（岭回归）正则化强度经 3 折嵌套 CV 在候选网格中选定为 C=0.01"
    "（嵌套 CV AUROC=0.7595）；以 spy-fold k=5 将 59 个阳性均匀划分为 5 个间谍子集，使每个阳性"
    "恰好当一次间谍；对“阳性 vs 挖掘池”的决策边界进行 3 轮迭代精炼，候选负样本数依次收紧为"
    "6,117 → 3,848 → 3,793 → 3,660；最终对候选负样本施加 100 轮自助重采样，仅保留稳定性"
    "（被判为 RN 的频率）达到 1.0（即 100 轮全部判为 RN）的样本，得到 1,154 个高置信 RN"
    "（Figure 1A）。敏感性分析（间谍"
    "得分第 5/10/15/20/25/30 百分位、间谍折数 k=3/5/10）显示所选阴性规模随阈值平滑变化，支持"
    "默认参数（第 15 百分位、k=5）的选取。"
)
add_figure(
    figpath("Fig_PU_mining", "Figure_1_PU_mining_panel.png"),
    "Figure 1A. ",
    "部署规模可靠负样本（RN）挖掘诊断。(A) 100 轮自助重采样的 RN 稳定性分布，仅保留稳定性 = 1.0"
    "的样本，最终 N_RN = 1,154；(B) RN 的 PU 得分分布（得分越低越可靠为阴）；(C) k=5 间谍折下"
    "RN 的跨折判阴聚合频率；(D) 分离阈值（间谍得分百分位）敏感性，红线为默认第 15 百分位；"
    "(E) 间谍折数 k=3/5/10 敏感性。",
)

# ============ 3. Architecture search + K=50 CV ============
add_heading("系统化网络结构搜索与 K=50 种子集成实现高判别性能的同源性控制交叉验证")

add_para(
    "围绕 640 维 ESM-2 特征，我们以与正式评估完全一致的协议（外层 CV + 嵌套 PU 挖掘 + 单种子"
    "训练），通过系统化的两阶段网络结构与超参数搜索比较了 17 组配置：第一阶段在 8 个候选结构间"
    "比较隐藏层深度/宽度（256–2048）以及 BatchNorm/LayerNorm，第二阶段围绕选定结构进一步搜索 "
    "dropout∈{0.2–0.5}、pos_weight_cap∈{3–10}、weight_decay∈{1e-5–1e-3}，并以 5 折同源性控制 "
    "CV 的平均 AUPRC 为选优标准。最优配置为 bn_1024_512_128_highreg：LayerNorm(640) → "
    "Linear(640→1024)+BN+GELU+Dropout(0.4) → Linear(1024→512)+BN+GELU+Dropout(0.4) → "
    "Linear(512→128)+GELU+Dropout(0.27) → Linear(128→1)，共约 125 万参数（1,251,329），"
    "最终确定 dropout=0.4、pos_weight_cap=5.0、weight_decay=1e-3、lr=1e-3、batch_size=128，"
    "以最高平均 AUPRC 胜出其余 16 组配置。"
)
add_para(
    "为避免阳性仅 59 个所导致的小样本训练方差，我们在每个外层折内以相同架构与超参数、但 K=50 个"
    "不同随机种子独立训练 50 个模型，取其原始得分逐样本均值作为该折的 K=50 集成 OOF 得分。"
    "K=50 集成将各折预测方差大幅压缩：5 折平均 AUPRC = 0.8843±0.0568，平均 AUROC = 0.9539，"
    "整体（汇总全折）OOF AUPRC = 0.8661（Figure 1C；Figure S2）。各折训练损失在余弦退火学习率"
    "调度下均呈平滑收敛，提示优化过程稳定（Figure 1B）。"
)
add_table_3col(
    [
        ["0", "0.9489", "0.9968", "12 / 496"],
        ["1", "0.8997", "0.9805", "12 / 440"],
        ["2", "0.8785", "0.9513", "12 / 371"],
        ["3", "0.7803", "0.8884", "12 / 280"],
        ["4", "0.9138", "0.9525", "11 / 385"],
        ["均值±SD", "0.8843±0.0568", "0.9539", "—"],
    ],
    ["折", "AUPRC", "AUROC", "验证正/负样本"],
)
add_para(
    "OOF 数据集（汇总全折，59 个阳性 + 1,972 条负样本记录，共 2,031 条记录；评估阴性为各外层折"
    "经嵌套 PU 挖掘所得可靠负样本中按同源性留出的子集——每折用 MMseqs2 在序列同一性 ≤30% 处对"
    "该折所挖 RN 聚类、整簇留出，目标比例 20%、至多 500 个，汇总五折得 1,972 条，均为稳定性 = 1.0"
    "的高置信负样本）的正类先验为 prevalence = 59/2,031 ≈ 0.0290，整体 OOF AUPRC（0.8661）相对"
    "该随机基线富集约 29.8 倍。在精准率最高的头部区间，模型维持了极高的互作特异性："
    "precision@10 = 1.00、@20 = 1.00、@50 = 0.94、@100 = 0.51，相对随机期望分别富集约 34.4 倍、"
    "34.4 倍、32.4 倍、17.6 倍（Figure 1D），表明模型在精准率最高的头部区间维持了极高的互作"
    "特异性。这些指标均直接基于 K=50 集成 OOF 原始得分计算，对任何单调得分变换不变。"
)
add_figure(
    figpath("Fig1B_training_loss", "Figure_1B_training_loss.png"),
    "Figure 1B. ",
    "STING-PUNet 训练动态。左：5 折 CV 各种子的 BCE 训练损失收敛曲线；右：余弦退火学习率调度"
    "（T_max=80, η_min=1e-5）。",
    width=5.6,
)
add_figure(
    figpath("Fig1C_AUPRC_comparison", "Figure_1C_AUPRC_comparison.png"),
    "Figure 1C. ",
    "5 折同源性控制 CV、K=50 种子集成的 OOF AUPRC（主指标）：主方法（0.8843±0.0568）优于"
    "消融 A（MINT 跨链配对嵌入，0.8303±0.1066）与消融 B（朴素随机负样本，0.8307±0.0427）；"
    "灰色虚线为随机基线（prevalence≈0.0290）。",
    width=5.2,
)
add_figure(
    figpath("Fig1D_precision_at_k", "Figure_1D_precision_at_k.png"),
    "Figure 1D. ",
    "K=50 集成 OOF 的 precision@k（左）与 top-k 富集倍数（右），k = 10/20/50/100。主方法在 "
    "top-10/20 取得 precision = 1.00，相对随机富集约 34 倍。",
)
add_figure(
    figpath("Fig_S2_CV_topology", "Figure_S2_CV_topology.png"),
    "Figure S2. ",
    "同源性控制外层 CV 的拓扑与逐折性能。(A) 各折 K=50 集成 AUPRC/AUROC（虚线为均值 AUPRC"
    "=0.8843）；(B) 各折验证集组成（阳性 GT 与该折 PU 挖掘所得可靠负样本的留出子集）。",
    width=5.8,
)

# ============ 4. Deployment ensemble + stability + ranking deliverable ============
add_heading("B=80 自助部署集成的稳定性诊断与名单可信度量化")

add_para(
    "部署集成的训练集为 59 个已知阳性（硬标签 1）与部署规模 PU 挖掘所得 1,154 个可靠负样本"
    "（硬标签 0），不包含任何外部先验知识列表。在此训练集上，我们做 B=80 轮自助"
    "重采样、每轮独立训练一个成员模型（架构与超参数与 K=50 种子集成完全一致），以全部 80 个"
    "成员原始 sigmoid 得分的均值作为部署集成预测。通过“前 m 个成员均值”与“全部 80 个成员均值”"
    "之间的三条收敛曲线——Spearman 秩相关、top-100 名单 Jaccard 重叠、均方根变化 RMSE——"
    "Kneedle 算法定位稳定性拐点，说明集成很早即进入收益平台期（Figure 1E）。该拐点仅用于收敛"
    "诊断；部署推理不截断成员数，而是固定采用全部 80 个成员的集成均值。"
)
add_para(
    "本框架以排序为核心交付物，刻意不设定任何二值“工作阈值”、也不把候选对硬性切分为“预测互作 /"
    " 不互作”两类；得分仅用于排序，名单可信度由排序质量（AUPRC、precision@k、top-k 富集）"
    "量化。当前阶段不进行概率校正。部署集成各成员的 logit 取平均得到 ppi_raw_logit，其 sigmoid "
    "即对外报告的 ppi_confidence。最终交付名单按 ppi_raw_logit 降序排序、而非 ppi_confidence："
    "logit 空间没有 sigmoid 的上限压缩，可避免 sigmoid 高置信区间的精度损失对名单最前列区分度的"
    "抹平；因 logit→confidence 单调，二者给出的排序一致。"
)
add_para(
    "为让每个候选名单的可信度有量化交代，我们在 K=50 OOF 排序上报告任意 top-k 名单的 precision@k "
    "与相对随机基线的富集倍数：top-10 与 top-20 名单的 precision = 1.00，top-50 为 0.94，"
    "top-100 为 0.51；名单越靠前、富集越强、查准率越高（Figure 1F）。研究者可按所需查准率水平"
    "自行截取 top-k 名单，作为后续 AP-MS、近端标记或结构生物学实验优先验证的依据。"
)

# ============ 5. Ablations ============
add_heading("消融研究解析特征表征与 PU 学习策略对预测性能的独立贡献")

add_para(
    "为分别量化 ESM-2 单链拼接特征与 PU 挖掘策略的贡献，我们进行了两项消融，均采用与主方法"
    "完全相同的架构（[1024,512,128]+BN，dropout=0.4）、超参数、5 折同源性控制 CV 折划分与 K=50 "
    "种子集成评估标准，从而保证三种方法严格可比、差异仅来自被消融的单一因素（Figure 1C；"
    "Figure S_ablation）。"
)
add_para(
    "消融 A（特征表征消融）以 MINT 跨链配对嵌入（2,560 维）替代 ESM-2 640 维拼接嵌入作为模型"
    "输入，其余设置（PU 挖掘策略、5 折同源性控制 CV 折划分、K=50 种子集成评估）不变。其取得 "
    "AUPRC = 0.8303±0.1066、AUROC = 0.9066、整体 OOF AUPRC = 0.7916，5 折均值 AUPRC 较主方法"
    "（0.8843±0.0568 / 0.9539 / 0.8661）下降 5.4 个百分点、整体 OOF AUPRC 下降 7.5 个百分点，"
    "在 4/5 折上低于主方法，仅在第 4 折（验证正样本最少的一折）反超。这表明在系统化优化后的"
    "[1024,512,128]+BN 架构与相同 PU 挖掘策略下，ESM-2 640 维单链拼接特征在多数测试折上优于"
    "MINT 2,560 维跨链配对特征。"
)
add_para(
    "消融 B（PU 学习策略消融）将训练负样本改为从全体未标注候选中随机抽取的朴素负样本，抽取数量"
    "与主方法各折 PU 挖掘训练负样本数一致，并在抽样前排除该折验证集中的全部样本以避免评估泄漏；"
    "验证集仍使用主方法各折的留出正样本与留出 RN，保证评估口径一致。其取得 AUPRC = 0.8307±0.0427、"
    "AUROC = 0.9622、整体 OOF AUPRC = 0.4012，5 折均值 AUPRC 较主方法下降 5.4 个百分点。整体 OOF "
    "AUPRC 的降幅远大于折均值降幅（0.8661→0.4012），这一放大效应源于朴素随机负样本在各折间引入了"
    "异质性的得分尺度偏移：各折训练负样本因随机抽取而组成各异，导致模型输出的绝对得分在折间不可"
    "直接比较，汇总后大量负样本记录的得分高于最低正样本得分，OOF AUPRC 被交叉折尺度异质性大幅"
    "拉低；消融 B 的折均值-OOF 偏差本身即为朴素负样本质量不一致性的另一表征，其折均值 AUPRC 才是"
    "与主方法可比的公平指标。在训练负样本数量完全匹配的条件下，该结果直接量化了 PU 挖掘所获 RN "
    "相较朴素随机未标注负样本的样本质量优势：朴素地将未记录"
    "对一概视为阴性会把其中尚未表征的真阳性误标为负，引入标签噪声，显著削弱模型在高精准率区间的判别能力——消融 B 在 "
    "precision@20/50/100 上分别为 0.80/0.42/0.22，明显低于主方法的 1.00/0.94/0.51。"
)
add_table_3col(
    [
        ["主方法", "ESM-2（640 维拼接）/ PU 挖掘 RN", "0.8843±0.0568", "0.9539", "0.8661"],
        ["消融 A", "MINT（2,560 维跨链）/ PU 挖掘 RN", "0.8303±0.1066", "0.9066", "0.7916"],
        ["消融 B", "ESM-2（640 维拼接）/ 朴素随机负样本", "0.8307±0.0427", "0.9622", "0.4012†"],
    ],
    ["方法", "特征 / 负样本来源", "AUPRC（5 折均值±SD）", "AUROC", "整体 OOF AUPRC"],
)
add_para(
    "†消融 B 的整体 OOF AUPRC（0.4012）远低于其折均值（0.8307），原因是朴素随机负样本在各折间"
    "引入了异质性的得分尺度偏移（详见上文），该数值不宜与主方法 OOF（0.8661）直接做差解读；以"
    "折均值做可比比较更为合理。"
)
add_para(
    "两项消融的效应方向一致且互补：固定 PU 挖掘策略、替换特征表征（主方法 vs 消融 A）使 5 折"
    "均值 AUPRC 下降 5.4 个百分点、整体 OOF AUPRC 下降 7.5 个百分点；固定 ESM-2 特征、替换负"
    "样本来源（主方法 vs 消融 B）使 5 折均值 AUPRC 同样下降 5.4 个百分点，且在 precision@k 头部"
    "区间的降幅更为显著。PU 挖掘策略对头部精准率的贡献尤为突出，ESM-2 640 维特征在新架构下仍是"
    "优于 MINT 2,560 维特征的更优选择（Figure S_ablation）。"
)
add_figure(
    figpath("Fig_S_ablation", "Figure_S_ablation.png"),
    "Figure S_ablation. ",
    "消融研究汇总。左：OOF AUPRC；右：OOF AUROC（均为 K=50 种子集成）。三种方法共享 "
    "[1024,512,128]+BatchNorm 架构；消融 A 替换为 MINT 跨链嵌入，消融 B 替换为朴素随机负样本"
    "（无 PU 挖掘）。",
    width=6.4,
)

out = os.path.join(ROOT, "docs", "STING-PUNet_Results_第一小节.docx")
doc.save(out)
print("Saved:", out)
