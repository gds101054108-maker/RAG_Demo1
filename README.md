# RAG 简单策略

基于混合检索 + RRF融合 + 重排序的 RAG 系统，在 55 题测试集上达到 **69% 准确率**。

## 核心策略

| 组件 | 配置 |
|------|------|
| 检索 | 混合检索（语义 + 关键词 BM25） |
| 融合 | RRF（Reciprocal Rank Fusion） |
| 重排序 | qwen3-rerank |
| 候选数 | rerank_candidates=50 |
| 最终返回 | top_k=15 |

## 禁用的复杂组件

- ❌ 查询扩展（Query Expansion）
- ❌ 产品过滤（Product Filter）
- ❌ 智能体决策（Agent RAG）
- ❌ 多轮对话上下文（Context）

## 快速开始

### 1. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 运行评测

```bash
python run_hybrid_only_eval.py
```

## 核心文件

- `run_hybrid_only_eval.py` - 评测脚本
- `src/rag_pipeline.py` - RAG 主流程
- `src/vector_store.py` - 向量存储（支持混合检索）
- `src/reranking.py` - 重排序模块
- `config.py` - 配置管理

## 参数说明

```python
# 检索阶段获取的候选数量（给重排序模型充分选择）
rerank_candidates = 50

# 重排序后返回的最终文档数量（用于生成答案）
top_k = 15
```

## 流程

```
查询 → 混合检索(50个候选) → RRF融合 → 重排序 → 取前15个 → 生成答案
```

## 测试结果

- 平均分数：0.69 (69%)
- 完全正确：29/55 (52.7%)
- 部分正确：18/55 (32.7%)
- 错误：8/55 (14.5%)
