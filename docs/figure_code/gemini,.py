import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import os

# ─────────────────────────────────────────────────────────────────
# 学术样式全局配置
# ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300
})

COLORS = {
    "llm": "#AEC7E8",       # 浅蓝
    "eval": "#D9D9D9",      # 浅灰
    "retrieval": "#98DF8A", # 浅绿
    "end": "#7F7F7F",       # 深灰
    "input": "#1F77B4",     # 深蓝
    "proc": "#E0E0E0",      # 中灰
    "output": "#98DF8A",    # 绿
    "bg_layer": "#F5F5F5",  # 背景淡灰
    "yes": "#2CA02C",       # 绿
    "no": "#D62728"         # 红
}

# ─────────────────────────────────────────────────────────────────
# 绘图核心工具类
# ─────────────────────────────────────────────────────────────────
class AcademicFlowchart:
    def __init__(self, title, figsize=(12, 7)):
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_xlim(0, 12)
        self.ax.set_ylim(0, 10)
        self.ax.axis('off')
        self.ax.set_title(title, pad=20)

    def draw_node(self, x, y, w, h, text, color, ec='black', lw=1, alpha=1.0, dashed=False):
        ls = '--' if dashed else '-'
        rect = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.1", 
                             ec=ec, fc=color, lw=lw, ls=ls, alpha=alpha)
        self.ax.add_patch(rect)
        self.ax.text(x, y, text, ha='center', va='center', wrap=True, fontweight='bold' if color != '#white' else 'normal')

    def draw_arrow(self, start, end, label=None, color='black', dashed=False, label_color='black', connectionstyle="arc3,rad=0"):
        ls = '--' if dashed else '-'
        arrow = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=15, 
                                lw=1.2, color=color, linestyle=ls, connectionstyle=connectionstyle)
        self.ax.add_patch(arrow)
        if label:
            mid_x = (start[0] + end[0]) / 2
            mid_y = (start[1] + end[1]) / 2
            self.ax.text(mid_x, mid_y + 0.2, label, color=label_color, fontsize=8, fontweight='bold', ha='center')

# ─────────────────────────────────────────────────────────────────
# 1. LangGraph State Diagram
# ─────────────────────────────────────────────────────────────────
def draw_langgraph():
    flow = AcademicFlowchart("LangGraph Multi-Round Reasoning State Diagram", figsize=(11, 6))
    
    # 顶部行 (Y=7.2)
    flow.draw_node(1.0, 7.2, 1.2, 0.8, "START", "white")
    flow.draw_node(3.2, 7.2, 2.0, 0.9, "initial_reasoning\n(LLM: Patient)", COLORS['llm'])
    flow.draw_node(6.0, 7.2, 2.0, 0.9, "evaluate_confidence\n(Extract JSON)", COLORS['eval'])
    flow.draw_node(9.0, 7.2, 2.2, 0.9, "Confidence >= 0.9?", "white", dashed=True)
    flow.draw_node(11.2, 7.2, 1.0, 0.8, "END\n(Complete)", COLORS['end'])

    flow.draw_arrow((1.6, 7.2), (2.2, 7.2))
    flow.draw_arrow((4.2, 7.2), (5.0, 7.2))
    flow.draw_arrow((7.0, 7.2), (7.9, 7.2))
    flow.draw_arrow((10.1, 7.2), (10.7, 7.2), "YES", COLORS['yes'], label_color=COLORS['yes'])

    # 底部行 (Y=4.5)
    flow.draw_node(9.0, 4.5, 2.2, 0.9, "Iteration >= 5?", "white", dashed=True)
    flow.draw_node(11.2, 4.5, 1.2, 0.8, "END\n(Max Iter)", COLORS['end'])
    flow.draw_node(6.5, 4.5, 1.8, 0.9, "retrieve_info\n(ChromaDB MMR)", COLORS['retrieval'])
    flow.draw_node(4.2, 4.5, 1.8, 0.9, "keyword_gen", COLORS['llm'])
    flow.draw_node(1.5, 4.5, 2.0, 0.9, "refined_reasoning\n(LLM+Retrieved)", COLORS['llm'])

    # 连接逻辑
    flow.draw_arrow((9.0, 6.75), (9.0, 4.95), "NO", COLORS['no'], dashed=True, label_color=COLORS['no'])
    flow.draw_arrow((10.1, 4.5), (10.6, 4.5), "YES", COLORS['yes'], label_color=COLORS['yes'])
    flow.draw_arrow((7.9, 4.5), (7.4, 4.5), "NO", COLORS['no'], dashed=True, label_color=COLORS['no'])
    flow.draw_arrow((5.6, 4.5), (5.1, 4.5))
    flow.draw_arrow((3.3, 4.5), (2.5, 4.5))
    
    # 循环回 evaluate_confidence
    flow.draw_arrow((1.5, 4.95), (6.0, 6.75), label="LOOP", color=COLORS['input'], 
                    connectionstyle="arc3,rad=-0.3")

    plt.savefig("fig__langgraph_state.png", bbox_inches='tight')

# ─────────────────────────────────────────────────────────────────
# 2. RAG Workflow
# ─────────────────────────────────────────────────────────────────
def draw_rag_workflow():
    flow = AcademicFlowchart("RAG Module Query-to-Output Workflow", figsize=(12, 6))
    
    # 第一排: 输入与特征提取
    y1 = 8.0
    flow.draw_node(1.0, y1, 1.4, 0.8, "Query\nInput", COLORS['input'])
    dims = ["Vector(7D)", "Semantic", "Texture", "Morphology", "Physical"]
    for i, txt in enumerate(dims):
        flow.draw_node(3.0 + i*1.6, y1, 1.4, 0.8, txt, COLORS['proc'])
        flow.draw_arrow((1.7 if i==0 else 2.2+i*1.6, y1), (2.3+i*1.6, y1))
    
    flow.draw_node(11.0, y1, 1.4, 0.8, "Weighted\nFusion", COLORS['proc'])
    flow.draw_arrow((10.1, y1), (10.3, y1))

    # 第二排: 检索与重排
    y2 = 5.5
    flow.draw_node(1.5, y2, 1.8, 0.8, "BM25\nReranking", COLORS['proc'])
    flow.draw_node(4.0, y2, 1.8, 0.8, "Cross-Encoder", COLORS['proc'])
    flow.draw_node(7.0, y2, 2.2, 0.8, "MMR Diversity\nFiltering (λ=0.7)", COLORS['proc'])
    
    flow.draw_arrow((11.0, 7.6), (11.0, 5.5), connectionstyle="arc3,rad=0")
    flow.draw_arrow((11.0, 5.5), (8.1, 5.5))
    flow.draw_arrow((5.9, 5.5), (4.9, 5.5))
    flow.draw_arrow((3.1, 5.5), (2.4, 5.5))

    # 第三排: 生成
    y3 = 3.0
    flow.draw_node(2.0, y3, 2.2, 0.8, "Contrastive CoT", COLORS['llm'])
    flow.draw_node(5.0, y3, 2.0, 0.8, "LangGraph\nReasoning", COLORS['llm'])
    flow.draw_node(8.5, y3, 2.2, 0.8, "T/N-Stage Output", COLORS['output'])
    
    flow.draw_arrow((1.5, 5.1), (1.5, 3.0), connectionstyle="arc3,rad=0")
    flow.draw_arrow((1.5, 3.0), (0.9, 3.0)) # 修正指向
    flow.draw_arrow((3.1, 3.0), (4.0, 3.0))
    flow.draw_arrow((6.0, 3.0), (7.4, 3.0))

    plt.savefig("fig__rag_workflow.png", bbox_inches='tight')

# ─────────────────────────────────────────────────────────────────
# 3. System Architecture
# ─────────────────────────────────────────────────────────────────
def draw_architecture():
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title("MM-GCS System Architecture Overview", pad=20)

    layers = [
        (8.5, 1.2, "APPLICATION LAYER", "#EAF3FB"),
        (6.8, 1.4, "API LAYER (FastAPI)", "#F5F5F5"),
        (4.8, 1.5, "DATA LAYER (ChromaDB Collections)", "white"),
        (2.8, 1.5, "PROCESSING & LLM LAYER", "#EFEFEF"),
        (0.8, 1.2, "OUTPUT LAYER", "#E8F5E9")
    ]

    for y, h, txt, clr in layers:
        rect = mpatches.Rectangle((0.2, y-h/2), 9.6, h, facecolor=clr, edgecolor='gray', lw=0.5, alpha=0.5)
        ax.add_patch(rect)
        ax.text(0.3, y+h/2-0.3, txt, fontsize=10, fontweight='bold', color='gray')

    # 应用与 API
    ax.add_patch(FancyBboxPatch((4, 8.2), 2, 0.6, boxstyle="round,pad=0.1", fc=COLORS['input'], ec='black'))
    ax.text(5, 8.5, "Frontend Application", color='white', ha='center', fontweight='bold')
    
    ax.add_patch(FancyBboxPatch((4, 6.5), 2, 0.6, boxstyle="round,pad=0.1", fc="#5A9FD4", ec='black'))
    ax.text(5, 6.8, "API Gateway\n(Port 8002)", color='white', ha='center', fontsize=8)

    # 数据层
    col_x = [1.5, 3.25, 5.0, 6.75, 8.5]
    names = ["Numeric", "Semantic", "Texture", "Morphology", "Physical"]
    for x, n in zip(col_x, names):
        ax.add_patch(FancyBboxPatch((x-0.7, 4.5), 1.4, 0.6, boxstyle="round,pad=0.1", fc='white', ec='black'))
        ax.text(x, 4.8, n, ha='center', fontsize=8)

    # 处理层
    ax.add_patch(FancyBboxPatch((1, 2.5), 2, 0.6, boxstyle="round,pad=0.1", fc=COLORS['proc'], ec='black'))
    ax.text(2, 2.8, "BM25 & Rerank", ha='center', fontsize=8)
    ax.add_patch(FancyBboxPatch((4, 2.5), 2, 0.6, boxstyle="round,pad=0.1", fc=COLORS['llm'], ec='black'))
    ax.text(5, 2.8, "Contrastive CoT\n(LangGraph)", ha='center', fontsize=8)
    ax.add_patch(FancyBboxPatch((7, 2.5), 2, 0.6, boxstyle="round,pad=0.1", fc=COLORS['llm'], ec='black'))
    ax.text(8, 2.8, "Report Gen", ha='center', fontsize=8)

    # 输出
    ax.add_patch(FancyBboxPatch((3, 0.5), 4, 0.6, boxstyle="round,pad=0.1", fc=COLORS['output'], ec='black'))
    ax.text(5, 0.8, "Clinically Interpretable TNM Staging Report", ha='center', fontweight='bold')

    plt.savefig("fig__system_architecture.png", bbox_inches='tight')

if __name__ == "__main__":
    draw_langgraph()
    draw_rag_workflow()
    draw_architecture()
    print("Academic figures generated successfully.")