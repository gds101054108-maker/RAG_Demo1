#!/usr/bin/env python3
"""
优化后 RAG 系统评测 - 禁用查询扩展和产品过滤
"""

import json
import requests
import os
import re
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_MODEL = "qwen-flash"  # 使用轻量快速模型

# 导入 RAG
from config import settings
from src.rag_pipeline import RAGPipeline


def evaluate_with_llm(question: str, standard_answer: str, rag_answer: str) -> dict:
    """使用大模型进行评分"""
    
    if not rag_answer or not standard_answer:
        return {"score": 0.0, "reason": "答案为空"}
    
    prompt = f"""你是一个公正的评测助手。请对比标准答案和模型答案，给出评分。

【问题】
{question}

【标准答案】
{standard_answer}

【模型答案】
{rag_answer}

【评分标准】
- 1 分：答案完全正确（覆盖了标准答案的核心要点，语义一致）
- 0.5 分：回答部分正确（覆盖了部分要点，或语义基本正确但有遗漏）
- 0 分：回答错误（与标准答案无关或严重偏离）

请只返回 JSON 格式：
{{
    "score": 1.0 或 0.5 或 0.0,
    "reason": "简短的评分理由（50 字以内）"
}}
"""

    try:
        headers = {
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 200
        }
        
        response = requests.post(
            f"{DASHSCOPE_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content'].strip()
            
            json_match = re.search(r'\{[^}]+\}', content, re.DOTALL)
            if json_match:
                eval_result = json.loads(json_match.group())
                return {
                    "score": float(eval_result.get("score", 0)),
                    "reason": eval_result.get("reason", "")
                }
            return {"score": 0, "reason": f"无法解析：{content}"}
        return {"score": 0, "reason": f"API 错误：{response.status_code}"}
    
    except Exception as e:
        return {"score": 0, "reason": f"异常：{str(e)}"}


def main():
    """主函数"""
    
    print("="*60)
    print("优化后 RAG 系统评测（禁用查询扩展和产品过滤）")
    print("="*60)
    
    # 加载原始评测数据
    with open("evaluation_results_20260325_142635.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    original_results = data['results']
    print(f"共 {len(original_results)} 个问题\n")
    
    # 初始化 RAG pipeline（增加候选数 + qwen-flash）
    print("初始化 RAG 系统...")
    pipeline = RAGPipeline(
        api_key=settings.dashscope_api_key,
        llm_model="qwen-flash",  # 使用轻量快速模型
        embedding_model=settings.embedding_model,
        vector_db_path=settings.vector_db_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=15,              # 原始参数
        rerank_candidates=50   # 原始参数
    )
    
    pipeline.clear_history()
    
    # 重新回答并评分
    new_results = []
    score_distribution = {"1.0": 0, "0.5": 0, "0.0": 0}
    total_score = 0
    
    start_time = datetime.now()
    
    for i, r in enumerate(original_results, 1):
        print(f"\n[{i}/{len(original_results)}] {r['question'][:50]}...")
        
        try:
            # 使用 RAG 回答（禁用查询扩展和产品过滤，只用混合检索）
            response = pipeline.query(
                query=r['question'],
                use_expansion=False,      # ❌ 禁用查询扩展
                use_reranking=True,       # ✅ 使用重排序
                use_agent=False,          # ❌ 禁用智能体
                use_context=False,        # ❌ 禁用上下文
                use_hybrid=True,          # ✅ 使用混合检索
                use_product_filter=False  # ❌ 禁用产品过滤
            )
            
            rag_answer = response.answer
            
            # 大模型评分
            eval_result = evaluate_with_llm(
                question=r['question'],
                standard_answer=r['standard_answer'],
                rag_answer=rag_answer
            )
            
            score = eval_result['score']
            total_score += score
            score_distribution[str(score)] += 1
            
            print(f"  得分：{score} - {eval_result['reason']}")
            
            new_results.append({
                "question": r['question'],
                "standard_answer": r['standard_answer'],
                "rag_answer": rag_answer,
                "score": score,
                "old_score": r.get('new_score', r['score']),
                "eval_reason": eval_result['reason'],
                "source_sheet": r['source_sheet'],
                "source_row": r['source_row']
            })
            
        except Exception as e:
            print(f"  错误：{e}")
            new_results.append({
                "question": r['question'],
                "standard_answer": r['standard_answer'],
                "rag_answer": f"错误：{e}",
                "score": 0.0,
                "old_score": r.get('new_score', r['score']),
                "eval_reason": str(e),
                "source_sheet": r['source_sheet'],
                "source_row": r['source_row']
            })
            score_distribution["0.0"] += 1
        
        # 进度
        if i % 10 == 0:
            elapsed = (datetime.now() - start_time).total_seconds()
            avg_time = elapsed / i
            print(f"  → 进度：{i}/{len(original_results)}, 平均：{avg_time:.1f}秒/题")
    
    # 生成报告
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    avg_score = total_score / len(original_results) if original_results else 0
    
    report = {
        "evaluation_time": datetime.now().isoformat(),
        "total_questions": len(original_results),
        "total_score": total_score,
        "average_score": avg_score,
        "accuracy_rate": score_distribution["1.0"] / len(original_results),
        "partial_rate": score_distribution["0.5"] / len(original_results),
        "error_rate": score_distribution["0.0"] / len(original_results),
        "score_distribution": score_distribution,
        "total_time_seconds": total_time,
        "optimization": "混合检索 + 重排序（无查询扩展、无产品过滤）",
        "results": new_results
    }
    
    # 保存
    output_file = f"evaluation_hybrid_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    # 打印总结
    print("\n" + "="*60)
    print("评测完成!")
    print("="*60)
    print(f"总问题数：{len(original_results)}")
    print(f"总得分：{total_score} / {len(original_results)}")
    print(f"平均分：{avg_score:.2f}")
    print(f"完全正确：{score_distribution['1.0']} ({score_distribution['1.0']/len(original_results)*100:.1f}%)")
    print(f"部分正确：{score_distribution['0.5']} ({score_distribution['0.5']/len(original_results)*100:.1f}%)")
    print(f"错误：{score_distribution['0.0']} ({score_distribution['0.0']/len(original_results)*100:.1f}%)")
    print(f"总耗时：{total_time:.2f}秒")
    print(f"\n结果已保存：{output_file}")


if __name__ == "__main__":
    main()
