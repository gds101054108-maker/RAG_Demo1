"""
RAG 主流程 (组合 1: 生产就绪堆栈)

组合策略:
- 策略 1: 上下文感知分块
- 策略 3: 重排序
- 策略 4: 查询扩展
- 策略 6: 智能体 RAG
- 策略 7: 多轮对话上下文管理
- 策略 8: 产品路由 + 混合检索 ⭐ NEW

预期效果：92% 准确率，1.2 秒平均延迟
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import time
import os

from .chunking import ContextAwareChunker, Chunk
from .reranking import HybridReranker, RerankResult
from .query_expansion import QueryExpander, ExpandedQuery
from .agent_rag import AgentRAG, AgentDecision
from .vector_store import VectorStore, Document
from .conversation_manager import ConversationHistory, ContextualQueryRewriter
from .product_router import ProductRouter


@dataclass
class RAGResponse:
    """RAG 响应结果"""
    query: str
    answer: str
    sources: List[Dict]
    metadata: Dict[str, Any]


class RAGPipeline:
    """RAG 流水线"""
    
    def __init__(
        self,
        api_key: str,
        llm_model: str = "qwen-flash",
        embedding_model: str = "text-embedding-v3",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        vector_db_path: str = "./data/chroma_db",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        top_k: int = 15,
        rerank_candidates: int = 50
    ):
        self.api_key = api_key
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.base_url = base_url
        self.top_k = top_k
        self.rerank_candidates = rerank_candidates
        
        # 初始化各组件
        self.chunker = ContextAwareChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # 使用百炼 qwen3-rerank 进行重排序
        self.reranker = HybridReranker(
            api_key=api_key,
            model="qwen3-rerank"
        )
        
        self.query_expander = QueryExpander(
            api_key=api_key,
            model=llm_model,
            base_url=base_url
        )
        
        self.vector_store = VectorStore(
            persist_directory=vector_db_path,
            embedding_model=embedding_model,
            api_key=api_key,
            base_url=base_url
        )
        
        self.agent = AgentRAG(
            api_key=api_key,
            model=llm_model,
            base_url=base_url
        )
        self.agent.set_vector_store(self.vector_store)
        
        # 对话历史管理
        self.conversation_history = ConversationHistory(max_turns=5)
        self.query_rewriter = ContextualQueryRewriter(
            api_key=api_key,
            model=llm_model,
            base_url=base_url
        )
        
        # 产品路由 ⭐ NEW
        self.product_router = ProductRouter()
    
    def ingest_documents(
        self,
        documents: List[Dict],
        show_progress: bool = True
    ) -> int:
        """摄取文档"""
        if show_progress:
            print(f"[摄取] 开始处理 {len(documents)} 个文档...")
        
        all_chunks = self.chunker.chunk_documents(documents)
        
        if show_progress:
            print(f"[分块] 生成 {len(all_chunks)} 个分块")
        
        docs_to_add = [
            Document(
                content=chunk.content,
                metadata=chunk.metadata,
                doc_id=f"chunk_{chunk.chunk_id}_{i}"
            )
            for i, chunk in enumerate(all_chunks)
        ]
        
        added = self.vector_store.add_documents(docs_to_add)
        
        if show_progress:
            print(f"[完成] 成功摄取 {added} 个分块")
        
        return added
    
    def retrieve(
        self,
        query: str,
        use_expansion: bool = True,
        use_reranking: bool = True,
        use_agent: bool = True,
        use_hybrid: bool = True,
        use_product_filter: bool = True
    ) -> List[RerankResult]:
        """
        检索相关文档（支持产品路由和混合检索）
        
        Args:
            query: 查询文本
            use_expansion: 是否使用查询扩展
            use_reranking: 是否使用重排序
            use_agent: 是否使用智能体决策
            use_hybrid: 是否使用混合检索
            use_product_filter: 是否使用产品过滤
        
        Returns:
            检索结果列表
        """
        # 步骤 0: 产品路由 ⭐ NEW
        routing_result = self.product_router.route_query(query)
        
        if use_product_filter and routing_result['needs_filter']:
            print(f"[路由] 产品：{routing_result['product_name'] or '未识别'}")
            print(f"[路由] 文档类型：{routing_result['doc_type'] or '未识别'}")
            print(f"[路由] 意图：{routing_result['intent']}")
        
        # 步骤 1: 智能体分析查询
        if use_agent:
            decision = self.agent.analyze_query(query)
            print(f"[智能体] 选择策略：{decision.tool_name}")
        
        # 步骤 2: 查询扩展
        if use_expansion:
            expanded = self.query_expander.expand_query(query)
            search_query = expanded.expanded
            print(f"[扩展] 原始：{query}")
            print(f"[扩展] 扩展后：{search_query[:100]}...")
        else:
            search_query = query
        
        # 步骤 3: 向量检索（使用产品过滤 + 混合检索）⭐ NEW
        filter_cond = routing_result.get('filter') if use_product_filter else None
        
        candidates = []
        
        # 先尝试使用产品过滤
        if filter_cond:
            print(f"[检索] 使用产品过滤：{filter_cond}")
            candidates = self.vector_store.similarity_search(
                search_query,
                k=self.rerank_candidates,
                filter=filter_cond
            )
            
            # 如果过滤后结果为 0，降级为混合检索
            if len(candidates) == 0:
                print(f"[检索] 过滤后无结果，降级为混合检索")
                candidates = self.vector_store.hybrid_search(
                    search_query,
                    k=self.rerank_candidates,
                    k1=60
                )
        elif use_hybrid:
            # 混合检索（使用 RRF 融合）
            print(f"[检索] 使用混合检索（语义 + 关键词，RRF 融合）")
            candidates = self.vector_store.hybrid_search(
                search_query,
                k=self.rerank_candidates,
                k1=60
            )
        else:
            # 普通语义检索
            candidates = self.vector_store.similarity_search(
                search_query,
                k=self.rerank_candidates
            )
        
        print(f"[检索] 获取 {len(candidates)} 个候选")
        
        # 步骤 4: 重排序
        if use_reranking and candidates:
            results = self.reranker.rerank(
                query,
                candidates,
                top_k=self.top_k
            )
            print(f"[重排序] 返回前 {len(results)} 个结果")
        else:
            results = [
                RerankResult(
                    content=c['content'],
                    score=c.get('score', 0),
                    original_rank=i,
                    metadata=c.get('metadata', {})
                )
                for i, c in enumerate(candidates[:self.top_k])
            ]
        
        return results
    
    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[RerankResult]
    ) -> str:
        """生成答案"""
        import requests
        
        context = "\n\n".join([
            f"[文档 {i+1}: {doc.metadata.get('source', doc.metadata.get('document_title', '未知来源'))}]\n{doc.content}"
            for i, doc in enumerate(retrieved_docs)
        ])
        
        system_prompt = """你是一个专业的知识助手。
基于提供的参考文档回答用户问题。

要求：
1. 只使用参考文档中的信息回答
2. 如果文档中没有相关信息，诚实说明
3. 引用时使用文档名称（如"根据《通义千问认证模型服务接口说明 V1.0》"），不要用"文档 1"这样的编号
4. 保持回答简洁、准确"""
        
        full_query = f"""参考文档:
{context}

用户问题：{query}

请基于参考文档给出详细、准确的回答，并注明引用来源。"""
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_query}
            ],
            "temperature": 0.3,
            "max_tokens": 1000
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
        except Exception as e:
            return f"生成答案时出错：{str(e)}"
    
    def query(
        self,
        query: str,
        use_expansion: bool = True,
        use_reranking: bool = True,
        use_agent: bool = True,
        use_context: bool = True,
        use_hybrid: bool = True,
        use_product_filter: bool = True
    ) -> RAGResponse:
        """
        完整查询流程（支持多轮对话上下文 + 产品路由 + 混合检索）
        
        Args:
            query: 查询文本
            use_expansion: 是否使用查询扩展
            use_reranking: 是否使用重排序
            use_agent: 是否使用智能体决策
            use_context: 是否使用对话上下文
            use_hybrid: 是否使用混合检索
            use_product_filter: 是否使用产品过滤
        
        Returns:
            RAG 响应结果
        """
        start_time = time.time()
        
        # 步骤 0: 查询重写（考虑上下文）
        original_query = query
        if use_context and len(self.conversation_history.messages) > 0:
            if self.query_rewriter.needs_context(query, self.conversation_history):
                rewritten_query = self.query_rewriter.rewrite_query(
                    query, 
                    self.conversation_history
                )
                print(f"\n[上下文] 检测到指代或追问")
                print(f"[上下文] 原始查询：{query}")
                print(f"[上下文] 重写查询：{rewritten_query}")
                query = rewritten_query
            else:
                print(f"\n[上下文] 查询完整，无需重写")
        
        # 添加用户消息到历史
        self.conversation_history.add_user_message(original_query)
        
        print(f"\n{'='*60}")
        print(f"查询：{query}")
        print(f"{'='*60}")
        
        # 检索
        retrieved_docs = self.retrieve(
            query,
            use_expansion=use_expansion,
            use_reranking=use_reranking,
            use_agent=use_agent,
            use_hybrid=use_hybrid,
            use_product_filter=use_product_filter
        )
        
        # 生成答案
        answer = self.generate_answer(query, retrieved_docs)
        
        elapsed_time = time.time() - start_time
        
        # 构建响应
        response = RAGResponse(
            query=original_query,
            answer=answer,
            sources=[
                {
                    "content": doc.content[:200] + "...",
                    "score": doc.score,
                    "metadata": doc.metadata
                }
                for doc in retrieved_docs
            ],
            metadata={
                "elapsed_time": elapsed_time,
                "num_sources": len(retrieved_docs),
                "use_expansion": use_expansion,
                "use_reranking": use_reranking,
                "use_agent": use_agent,
                "use_context": use_context,
                "use_hybrid": use_hybrid,
                "use_product_filter": use_product_filter,
                "rewritten_query": query if query != original_query else None
            }
        )
        
        # 添加助手消息到历史
        self.conversation_history.add_assistant_message(answer, response.sources)
        
        print(f"\n[完成] 耗时：{elapsed_time:.2f}秒")
        
        return response
    
    def get_history(self) -> Dict:
        """获取对话历史"""
        return self.conversation_history.get_history(format="dict")
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history.clear()
        print("[上下文] 对话历史已清空")
    
    def get_stats(self) -> dict:
        """获取系统统计信息"""
        return self.vector_store.get_stats()


# 示例使用
if __name__ == "__main__":
    from dotenv import load_dotenv
    from config import settings
    
    load_dotenv()
    
    pipeline = RAGPipeline(
        api_key=settings.dashscope_api_key,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        vector_db_path=settings.vector_db_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        top_k=settings.top_k,
        rerank_candidates=settings.rerank_candidates
    )
    
    # 测试产品路由
    print("\n" + "="*60)
    print("产品路由测试")
    print("="*60)
    
    test_queries = [
        "灵云智声一体机 V8.5.0 需要部署哪些软件？",
        "模型服务推理平台有什么主要功能？",
        "知识中台的产品定义是什么？",
    ]
    
    for q in test_queries:
        print(f"\n查询：{q}")
        result = pipeline.product_router.route_query(q)
        print(f"  产品：{result['product_name']}")
        print(f"  文档类型：{result['doc_type']}")
        print(f"  意图：{result['intent']}")
