"""
向量存储模块

使用 ChromaDB 作为向量数据库，支持：
- 文档存储和检索
- 语义搜索
- 关键词搜索
- 混合检索（语义 + 关键词）
- 元数据过滤
"""

from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import os
import re


@dataclass
class Document:
    """文档数据结构"""
    content: str
    metadata: dict
    doc_id: Optional[str] = None


class VectorStore:
    """向量存储管理器"""
    
    def __init__(
        self,
        persist_directory: str = "./data/chroma_db",
        collection_name: str = "rag_documents",
        embedding_model: str = "text-embedding-v3",
        api_key: str = "",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.api_key = api_key
        self.base_url = base_url
        
        self.client = None
        self.collection = None
        
        # 延迟初始化
        self._initialized = False
    
    def _ensure_initialized(self):
        """确保数据库已初始化"""
        if not self._initialized:
            self._init_chroma()
            self._initialized = True
    
    def _init_chroma(self):
        """初始化 ChromaDB"""
        try:
            import chromadb
            from chromadb.config import Settings
            
            # 创建持久化目录
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # 初始化客户端
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            
            # 获取或创建集合
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            
            print(f"[向量存储] 初始化完成，集合：{self.collection_name}")
        except Exception as e:
            print(f"[向量存储] 初始化失败：{e}")
            raise
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """获取文本嵌入向量"""
        import requests
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        all_embeddings = []
        
        # 批量处理，阿里云限制每次最多 10 个文本
        batch_size = 10
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            # 阿里云百炼 API 格式
            payload = {
                "model": self.embedding_model,
                "input": batch
            }
            
            response = requests.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            embeddings = [item['embedding'] for item in result['data']]
            # 按原始顺序排序
            embeddings = sorted(embeddings, key=lambda x: x['index'] if isinstance(x, dict) else embeddings.index(x))
            all_embeddings.extend([e['embedding'] if isinstance(e, dict) else e for e in result['data']])
        
        return all_embeddings
    
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> int:
        """
        添加文档到向量数据库
        
        Args:
            documents: 文档列表
            batch_size: 批量大小
        
        Returns:
            成功添加的文档数量
        """
        self._ensure_initialized()
        
        if not documents:
            return 0
        
        # 分批添加
        total_added = 0
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            ids = [doc.doc_id or f"doc_{i}_{j}" for j, doc in enumerate(batch)]
            contents = [doc.content for doc in batch]
            metadatas = [doc.metadata for doc in batch]
            
            # 获取嵌入向量
            embeddings = self._get_embeddings(contents)
            
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=contents,
                metadatas=metadatas
            )
            
            total_added += len(batch)
            
            if hasattr(self, '_show_progress') and self._show_progress:
                print(f"[向量存储] 已添加 {total_added}/{len(documents)} 个文档")
        
        return total_added
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[dict] = None
    ) -> List[Dict]:
        """
        相似度搜索
        
        Args:
            query: 查询文本
            k: 返回结果数量
            filter: 元数据过滤条件
        
        Returns:
            搜索结果列表
        """
        self._ensure_initialized()
        
        # 获取查询向量
        query_embedding = self._get_embeddings([query])[0]
        
        # 执行搜索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=filter
        )
        
        # 格式化结果
        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'score': 1 - results['distances'][0][i] if results['distances'] else 0.5,
                'id': results['ids'][0][i]
            })
        
        return documents
    
    def keyword_search(
        self,
        query: str,
        k: int = 5
    ) -> List[Dict]:
        """
        关键词搜索（使用 jieba 分词 + BM25）
        
        Args:
            query: 查询文本
            k: 返回结果数量
        
        Returns:
            搜索结果列表
        """
        import jieba
        from collections import Counter
        import math
        
        self._ensure_initialized()
        
        # 获取所有文档
        results = self.collection.get(
            include=['documents', 'metadatas']
        )
        
        if not results['documents']:
            return []
        
        # 使用 jieba 分词
        query_tokens = list(jieba.cut_for_search(query))
        query_tokens = [t.lower() for t in query_tokens if len(t.strip()) > 1]
        
        if not query_tokens:
            return []
        
        # 构建文档语料
        documents = []
        for i, content in enumerate(results['documents']):
            tokens = list(jieba.cut_for_search(content.lower()))
            tokens = [t for t in tokens if len(t.strip()) > 1]
            documents.append({
                'id': results['ids'][i],
                'content': content,
                'metadata': results['metadatas'][i],
                'tokens': tokens,
                'token_set': set(tokens)
            })
        
        # 计算 BM25 分数
        # BM25 参数
        k1 = 1.5  # 词频饱和度参数
        b = 0.75  # 长度归一化参数
        
        # 计算平均文档长度
        avg_doc_len = sum(len(doc['tokens']) for doc in documents) / len(documents)
        
        # 计算词频 (TF) 和逆文档频率 (IDF)
        doc_freq = Counter()
        for doc in documents:
            for token in set(doc['tokens']):
                doc_freq[token] += 1
        
        n_docs = len(documents)
        
        scored_docs = []
        
        for doc in documents:
            bm25_score = 0.0
            
            # 计算文档长度归一化因子
            doc_len = len(doc['tokens'])
            length_norm = 1 - b + b * (doc_len / avg_doc_len) if avg_doc_len > 0 else 1
            
            for token in query_tokens:
                # 词频
                tf = doc['tokens'].count(token)
                
                # 逆文档频率
                df = doc_freq.get(token, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1) if df > 0 else 0
                
                # BM25 分数
                if tf > 0:
                    bm25_score += idf * (tf * (k1 + 1)) / (tf + k1 * length_norm)
            
            if bm25_score > 0:
                scored_docs.append({
                    'content': doc['content'],
                    'metadata': doc['metadata'],
                    'score': bm25_score,
                    'id': doc['id']
                })
        
        # 按 BM25 分数排序
        scored_docs.sort(key=lambda x: x['score'], reverse=True)
        
        return scored_docs[:k]
    
    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        k1: int = 60,  # RRF 常数
        filter: Optional[dict] = None
    ) -> List[Dict]:
        """
        混合检索：结合语义相似度和关键词匹配（BM25）
        使用 RRF（Reciprocal Rank Fusion）算法进行结果融合
        
        Args:
            query: 查询文本
            k: 返回结果数量
            k1: RRF 融合常数（默认 60）
            filter: 元数据过滤条件
        
        Returns:
            搜索结果列表
        """
        # 1. 语义搜索
        semantic_results = self.similarity_search(query, k=k*3, filter=filter)
        
        # 2. 关键词搜索（BM25）
        keyword_results = self.keyword_search(query, k=k*3)
        
        # 3. RRF（Reciprocal Rank Fusion）融合
        # RRF 公式：score = Σ 1 / (k + rank_i)
        # 其中 k 是常数（通常设为 60），rank_i 是文档在第 i 个检索结果中的排名
        
        rrf_scores = {}
        
        # 语义搜索结果的 RRF 分数
        for rank, doc in enumerate(semantic_results, 1):
            doc_id = doc['id']
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {
                    'doc': doc,
                    'rrf_score': 0.0,
                    'semantic_rank': rank,
                    'keyword_rank': None
                }
            # RRF 分数累加
            rrf_scores[doc_id]['rrf_score'] += 1.0 / (k1 + rank)
            rrf_scores[doc_id]['semantic_rank'] = rank
        
        # 关键词搜索结果的 RRF 分数
        for rank, doc in enumerate(keyword_results, 1):
            doc_id = doc['id']
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = {
                    'doc': doc,
                    'rrf_score': 0.0,
                    'semantic_rank': None,
                    'keyword_rank': rank
                }
            # RRF 分数累加
            rrf_scores[doc_id]['rrf_score'] += 1.0 / (k1 + rank)
            rrf_scores[doc_id]['keyword_rank'] = rank
        
        # 按 RRF 分数排序
        sorted_docs = sorted(
            rrf_scores.values(),
            key=lambda x: x['rrf_score'],
            reverse=True
        )
        
        # 返回前 k 个
        return [
            {
                **item['doc'],
                'score': item['rrf_score'],
                'semantic_rank': item['semantic_rank'],
                'keyword_rank': item['keyword_rank']
            }
            for item in sorted_docs[:k]
        ]
    

    
    def search_by_metadata(
        self,
        filter: dict,
        k: int = 5
    ) -> List[Dict]:
        """
        根据元数据过滤搜索
        
        Args:
            filter: 过滤条件
            k: 返回结果数量
        
        Returns:
            搜索结果列表
        """
        self._ensure_initialized()
        
        results = self.collection.get(
            where=filter,
            include=['documents', 'metadatas', 'embeddings']
        )
        
        documents = []
        for i in range(len(results['ids'])):
            documents.append({
                'content': results['documents'][i],
                'metadata': results['metadatas'][i],
                'score': 1.0,  # 元数据匹配，分数为 1
                'id': results['ids'][i]
            })
        
        return documents[:k]
    
    def delete_documents(self, ids: List[str]):
        """删除文档"""
        self._ensure_initialized()
        self.collection.delete(ids=ids)
    
    def clear_collection(self):
        """清空集合"""
        self._ensure_initialized()
        
        # 删除并重新创建集合
        try:
            self.client.delete_collection(self.collection_name)
        except:
            pass
        
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[向量存储] 集合已清空：{self.collection_name}")
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        self._ensure_initialized()
        
        # ChromaDB 没有直接的 count API，需要获取所有文档
        try:
            result = self.collection.get(include=[])
            count = len(result['ids']) if result['ids'] else 0
        except:
            count = 0
        
        return {
            'collection_name': self.collection_name,
            'document_count': count,
            'persist_directory': self.persist_directory
        }
