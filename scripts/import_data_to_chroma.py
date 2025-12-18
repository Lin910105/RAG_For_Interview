"""
資料導入腳本
將職業資料切分並導入 ChromaDB
"""
import os
import sys
import pickle
import logging
from tqdm import tqdm

# 將 src 目錄加入 Python 路徑
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, 'src'))

from data_processing.chroma_initializer import ChromaDBInitializer
from data_processing.chunk_builder import ChunkBuilder
from rag.config import RAGConfig

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def batch_insert_to_collection(collection, chunks, batch_size=100):
    """
    批次插入 chunks 到 collection

    Args:
        collection: ChromaDB collection
        chunks: chunk 列表
        batch_size: 批次大小
    """
    total = len(chunks)
    logger.info(f"開始批次插入 {total} 個 documents，batch_size={batch_size}")

    for i in tqdm(range(0, total, batch_size), desc="批次插入"):
        batch = chunks[i:i+batch_size]

        # 準備資料
        ids = [chunk['id'] for chunk in batch]
        documents = [chunk['content'] for chunk in batch]
        metadatas = [chunk['metadata'] for chunk in batch]

        try:
            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
        except Exception as e:
            logger.error(f"批次 {i//batch_size + 1} 插入失敗：{e}")
            # 嘗試逐個插入
            for chunk in batch:
                try:
                    collection.add(
                        ids=[chunk['id']],
                        documents=[chunk['content']],
                        metadatas=[chunk['metadata']]
                    )
                except Exception as e2:
                    logger.error(f"✗ 插入失敗 [{chunk['id']}]: {e2}")

    logger.info(f"✓ 插入完成，共 {total} 個 documents")


def load_career_data(data_file):
    """
    載入職業資料

    Args:
        data_file: pickle 檔案路徑

    Returns:
        List[Dict]: 職業資料列表
    """
    logger.info(f"載入職業資料：{data_file}")

    if not os.path.exists(data_file):
        logger.error(f"檔案不存在：{data_file}")
        return []

    try:
        with open(data_file, 'rb') as f:
            career_data = pickle.load(f)

        logger.info(f"✓ 成功載入 {len(career_data)} 個職業資料")
        return career_data

    except Exception as e:
        logger.error(f"載入失敗：{e}")
        return []


def import_data_to_chroma(reset_collections=False):
    """
    主要導入流程

    Args:
        reset_collections: 是否重置所有 collections（會刪除現有資料）
    """
    print("=" * 70)
    print("RAG 資料導入 - 開始")
    print("=" * 70)
    print()

    # 1. 初始化配置
    config = RAGConfig()

    # 2. 初始化 ChromaDB
    logger.info("[步驟 1/5] 初始化 ChromaDB")
    initializer = ChromaDBInitializer(config)
    initializer.initialize()

    # 3. 是否重置 collections
    if reset_collections:
        logger.warning("重置所有 collections...")
        initializer.reset_all()

    collections = initializer.get_collections()

    # 4. 載入職業資料
    logger.info("[步驟 2/5] 載入職業資料")
    data_file = os.path.join(project_root, 'embeddings', 'career_data.pkl')
    career_data = load_career_data(data_file)

    if not career_data:
        logger.error("無法載入資料，終止導入")
        return

    # 5. 切分資料
    logger.info("[步驟 3/5] 切分職業資料為 chunks")
    chunk_builder = ChunkBuilder(config)
    all_chunks = chunk_builder.chunk_all_careers(career_data)

    # 6. 導入資料到 ChromaDB
    logger.info("[步驟 4/5] 導入 chunks 到 ChromaDB")

    # 導入面試題目
    logger.info("\n[4.1] 導入面試題目...")
    batch_insert_to_collection(
        collections['questions'],
        all_chunks['questions'],
        batch_size=config.batch_size
    )

    # 導入技能組
    logger.info("\n[4.2] 導入技能組...")
    batch_insert_to_collection(
        collections['skills'],
        all_chunks['skills'],
        batch_size=config.batch_size
    )

    # 導入職業描述
    logger.info("\n[4.3] 導入職業描述...")
    batch_insert_to_collection(
        collections['profiles'],
        all_chunks['profiles'],
        batch_size=config.batch_size
    )

    # 7. 驗證導入結果
    logger.info("\n[步驟 5/5] 驗證導入結果")
    stats = initializer.get_collection_stats()

    print("\n" + "=" * 70)
    print("導入結果統計")
    print("=" * 70)
    for key, info in stats.items():
        print(f"\n【{key}】")
        print(f"  Collection 名稱：{info['name']}")
        print(f"  Document 數量：{info['count']}")
        if 'error' in info:
            print(f"  錯誤：{info['error']}")

    total_docs = sum(info['count'] for info in stats.values())
    print(f"\n總計：{total_docs} 個 documents")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("RAG 資料導入 - 完成")
    print("=" * 70)


def test_retrieval():
    """測試檢索功能"""
    print("\n" + "=" * 70)
    print("測試檢索功能")
    print("=" * 70)

    # 初始化
    initializer = ChromaDBInitializer()
    initializer.initialize()
    collections = initializer.get_collections()

    # 測試檢索面試題目
    test_query = "如何處理工作壓力"
    logger.info(f"\n測試查詢：{test_query}")

    results = collections['questions'].query(
        query_texts=[test_query],
        n_results=5
    )

    print("\n檢索結果（前 5 個）：")
    if results['documents'] and len(results['documents'][0]) > 0:
        for i, (doc, metadata, distance) in enumerate(
            zip(results['documents'][0], results['metadatas'][0], results['distances'][0]),
            1
        ):
            print(f"\n{i}. {doc[:80]}...")
            print(f"   職業：{metadata.get('職業名稱', 'N/A')}")
            print(f"   距離：{distance:.4f}")
    else:
        print("沒有檢索到結果")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='導入職業資料到 ChromaDB')
    parser.add_argument(
        '--reset',
        action='store_true',
        help='重置所有 collections（會刪除現有資料）'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='導入後執行檢索測試'
    )

    args = parser.parse_args()

    # 執行導入
    import_data_to_chroma(reset_collections=args.reset)

    # 執行測試
    if args.test:
        test_retrieval()
