import os
# Force Transformers to avoid importing TensorFlow components
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from typing import List, Tuple, Dict, Any
import time

# LangChain imports
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.document_loaders import DataFrameLoader
    from langchain_community.vectorstores import FAISS as LangChainFAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.retrievers import ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import LLMChainExtractor
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("LangChain not available. Install with: pip install langchain")

class AdvancedSemanticSearch:
    """
    Advanced semantic search using Sentence Transformers, FAISS, and LangChain
    for high-performance product recommendations
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize the advanced semantic search system"""
        self.model_name = model_name
        self.model = None
        self.index = None
        self.df_products = None
        self.product_embeddings = None
        self.product_ids = None
        self.is_initialized = False
        
        # Cache system
        self.query_cache = {}
        self.cache_size = 1000
        self.max_cache_size = 1000
        
        # Performance tracking
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_queries = 0
        
        # Batch processing
        self.batch_queries = []
        self.batch_size = 10
        
        # LangChain integration
        self.langchain_available = self._check_langchain_availability()
        self.vectorstore = None
        self.text_splitter = None
        
        # Initialize LangChain components if available
        if self.langchain_available:
            self.setup_langchain()
    
    def _check_langchain_availability(self):
        """Check if LangChain is available and print a message if not."""
        if LANGCHAIN_AVAILABLE:
            print("✅ LangChain is available.")
            return True
        else:
            print("❌ LangChain is not available. LangChain components will not be initialized.")
            return False
    
    def setup_langchain(self):
        """Setup LangChain components"""
        try:
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separators=["\n\n", "\n", " ", ""]
            )
            print("✅ LangChain components initialized")
        except Exception as e:
            print(f"⚠️  LangChain setup failed: {e}")
            self.langchain_available = False
    
    def load_model(self):
        """Load the sentence transformer model"""
        try:
            print(f"Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def prepare_product_features(self, df: pd.DataFrame) -> List[str]:
        """
        Prepare product features for embedding generation
        
        Args:
            df: DataFrame with product information
            
        Returns:
            List of combined product feature strings
        """
        print("Preparing product features...")
        
        # Combine relevant product information
        feature_columns = [
            'Title', 'Manufacturer', 'Model Name', 'Color Category',
            'Internal Memory', 'Screen Size', 'Product_Category'
        ]
        
        # Filter columns that exist in the dataframe
        available_columns = [col for col in feature_columns if col in df.columns]
        
        # Create combined feature strings
        product_features = []
        for _, row in df.iterrows():
            feature_parts = []
            for col in available_columns:
                if pd.notna(row[col]) and str(row[col]).strip():
                    feature_parts.append(str(row[col]).strip())
            
            # Join all features with spaces
            combined_features = ' '.join(feature_parts)
            product_features.append(combined_features)
        
        print(f"Prepared {len(product_features)} product feature strings")
        return product_features
    
    def create_embeddings(self, product_features: List[str]) -> np.ndarray:
        """
        Create embeddings for product features
        
        Args:
            product_features: List of product feature strings
            
        Returns:
            Array of embeddings
        """
        if self.model is None:
            if not self.load_model():
                raise RuntimeError("Model not loaded")
        
        print("Creating embeddings...")
        start_time = time.time()
        
        # Generate embeddings in batches for memory efficiency
        batch_size = 128
        embeddings = []
        
        for i in range(0, len(product_features), batch_size):
            batch = product_features[i:i + batch_size]
            batch_embeddings = self.model.encode(batch, show_progress_bar=False)
            embeddings.append(batch_embeddings)
            
            if i % (batch_size * 10) == 0:
                print(f"Processed {i + len(batch)} products...")
        
        # Concatenate all batches
        all_embeddings = np.vstack(embeddings)
        
        elapsed_time = time.time() - start_time
        print(f"Embeddings created in {elapsed_time:.2f} seconds")
        print(f"Embedding shape: {all_embeddings.shape}")
        
        return all_embeddings
    
    def build_faiss_index(self, embeddings: np.ndarray, index_type: str = 'flat'):
        """
        Build FAISS index for fast similarity search
        
        Args:
            embeddings: Product embeddings
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
        """
        print(f"Building FAISS index (type: {index_type})...")
        
        dimension = embeddings.shape[1]
        
        if index_type == 'flat':
            # Exact search - slower but more accurate
            self.index = faiss.IndexFlatIP(dimension)
        elif index_type == 'ivf':
            # Inverted file index - faster with clustering
            nlist = min(100, len(embeddings) // 30)  # Number of clusters
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            # Train the index
            self.index.train(embeddings.astype('float32'))
        elif index_type == 'hnsw':
            # Hierarchical Navigable Small World - very fast approximate search
            self.index = faiss.IndexHNSWFlat(dimension, 32)  # 32 neighbors
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 100
        
        # Add vectors to index
        self.index.add(embeddings.astype('float32'))
        
        print(f"FAISS index built with {self.index.ntotal} vectors")
    
    def create_langchain_vectorstore(self, df: pd.DataFrame):
        """Create LangChain vector store for advanced retrieval"""
        if not self.langchain_available:
            return None
        
        if self.text_splitter is None:
            print("⚠️ Text splitter not initialized, setting up LangChain components...")
            self.setup_langchain()
            if self.text_splitter is None:
                print("❌ Failed to initialize text splitter")
                return None
        
        try:
            print("Creating LangChain vector store...")
            
            # Create a combined features column from existing data
            df_copy = df.copy()
            df_copy['Combined_Features'] = df_copy.apply(
                lambda row: ' '.join([
                    str(row.get('Title', '')),
                    str(row.get('Manufacturer', '')),
                    str(row.get('Product_Category', '')),
                    str(row.get('Model Name', '')) if 'Model Name' in df_copy.columns else ''
                ]).strip(), axis=1
            )
            
            # Create documents from DataFrame using the combined features
            loader = DataFrameLoader(df_copy, page_content_column="Combined_Features")
            documents = loader.load()
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Create embeddings and vector store
            embeddings = HuggingFaceEmbeddings(model_name=self.model_name)
            self.vectorstore = LangChainFAISS.from_documents(chunks, embeddings)
            
            print(f"✅ LangChain vector store created with {len(chunks)} chunks")
            return self.vectorstore
            
        except Exception as e:
            print(f"❌ LangChain vector store creation failed: {e}")
            return None
    
    def initialize_search_system(self, df: pd.DataFrame, index_type: str = 'flat', index_path: str | None = None):
        """
        Initialize the complete search system
        
        Args:
            df: DataFrame with product information
            index_type: Type of FAISS index to build
        """
        print("Initializing advanced semantic search system...")
        
        # Store product data
        self.df_products = df.copy()
        self.product_ids = df.index.tolist()
        
        # Try load cached index if provided
        loaded_from_cache = False
        if index_path:
            try:
                loaded_from_cache = self.load_index(index_path)
            except Exception as e:
                print(f"⚠️ Failed to load cached index: {e}")
        
        if not loaded_from_cache:
            # Prepare features and create embeddings
            product_features = self.prepare_product_features(df)
            self.product_embeddings = self.create_embeddings(product_features)
            
            # Build FAISS index
            self.build_faiss_index(self.product_embeddings, index_type)
            
            # Save index if path provided
            if index_path:
                try:
                    self.save_index(index_path)
                except Exception as e:
                    print(f"⚠️ Failed to save index: {e}")
        
        # Create LangChain vector store if available
        if self.langchain_available:
            self.create_langchain_vectorstore(df)
        
        self.is_initialized = True
        print("Semantic search system initialized successfully!")
    
    def semantic_search(self, query: str, k: int = 10, threshold: float = 0.3) -> List[Dict[str, Any]]:
        """
        Perform semantic search for a query with caching optimization
        
        Args:
            query: Search query
            k: Number of results to return
            threshold: Minimum similarity score threshold
            
        Returns:
            List of search results with scores
        """
        if not self.is_initialized:
            raise RuntimeError("Search system not initialized")
        
        self.total_queries += 1
        # Check cache first - normalize query for better cache hits
        normalized_query = query.lower().strip()
        cache_key = f"{normalized_query}_{k}_{threshold}"
        
        if cache_key in self.query_cache:
            self.cache_hits += 1
            print(f"📋 Cache hit for query: '{query[:50]}...'")
            return self.query_cache[cache_key]
        
        # Check for similar cached queries to avoid unnecessary embedding generation
        for cached_key in self.query_cache.keys():
            if self._is_similar_query(normalized_query, cached_key.split('_')[0]):
                self.cache_hits += 1
                print(f"🔄 Using cached results for similar query: '{query[:50]}...'")
                return self.query_cache[cached_key]
        
        self.cache_misses += 1
        # Only generate new embedding if query is truly new
        print(f"🆕 New query detected, generating embedding: '{query[:50]}...'")
        query_embedding = self.model.encode([query])
        
        # Search in FAISS index
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Process results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if score >= threshold and idx < len(self.df_products):
                product = self.df_products.iloc[idx]
                results.append({
                    'rank': i + 1,
                    'product_id': idx,
                    'title': product.get('Title', 'Unknown'),
                    'manufacturer': product.get('Manufacturer', 'Unknown'),
                    'price': float(product.get('Price', 0)) if pd.notna(product.get('Price', 0)) else 0.0,
                    'rating': float(product.get('Average Rating', 0)) if pd.notna(product.get('Average Rating', 0)) else 0.0,
                    'similarity_score': float(score),
                    'category': product.get('Product_Category', 'Unknown'),
                    'gaming_score': float(product.get('Gaming_Score', 0)) if 'Gaming_Score' in product and pd.notna(product.get('Gaming_Score', 0)) else 0.0
                })
        
        # Cache the results
        self._add_to_cache(cache_key, results)
        
        return results
    
    def _is_similar_query(self, query1: str, query2: str, similarity_threshold: float = 0.6) -> bool:
        """
        Check if two queries are similar enough to use cached results
        
        Args:
            query1: First query
            query2: Second query
            similarity_threshold: Minimum similarity score (lowered from 0.8 to 0.6)
            
        Returns:
            True if queries are similar enough
        """
        # Simple word overlap similarity
        words1 = set(query1.split())
        words2 = set(query2.split())
        
        if not words1 or not words2:
            return False
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        jaccard_similarity = intersection / union if union > 0 else 0
        
        return jaccard_similarity >= similarity_threshold
    
    def _add_to_cache(self, key: str, results: List[Dict[str, Any]]):
        """Add results to cache with size management"""
        if len(self.query_cache) >= self.max_cache_size:
            # Remove oldest entry (simple LRU)
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
        
        self.query_cache[key] = results
    
    def batch_semantic_search(self, queries: List[str], k: int = 10, threshold: float = 0.3) -> List[List[Dict[str, Any]]]:
        """
        Perform semantic search for multiple queries in batch (more efficient)
        
        Args:
            queries: List of search queries
            k: Number of results to return per query
            threshold: Minimum similarity score threshold
            
        Returns:
            List of search results for each query
        """
        if not self.is_initialized:
            raise RuntimeError("Search system not initialized")
        
        print(f"🚀 Processing {len(queries)} queries in batch...")
        
        # Filter out cached queries
        uncached_queries = []
        uncached_indices = []
        cached_results = []
        
        for i, query in enumerate(queries):
            cache_key = f"{query}_{k}_{threshold}"
            if cache_key in self.query_cache:
                cached_results.append(self.query_cache[cache_key])
            else:
                uncached_queries.append(query)
                uncached_indices.append(i)
        
        if not uncached_queries:
            print("✅ All queries found in cache!")
            return cached_results
        
        # Generate embeddings for uncached queries in batch
        print(f"🔄 Generating embeddings for {len(uncached_queries)} new queries...")
        batch_embeddings = self.model.encode(uncached_queries)
        
        # Process each uncached query
        all_results = [None] * len(queries)
        
        # Fill in cached results
        for i, result in enumerate(cached_results):
            all_results[i] = result
        
        # Process uncached queries
        for i, (query, embedding) in enumerate(zip(uncached_queries, batch_embeddings)):
            # Search in FAISS index
            scores, indices = self.index.search(embedding.reshape(1, -1).astype('float32'), k)
            
            # Process results
            results = []
            for j, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if score >= threshold and idx < len(self.df_products):
                    product = self.df_products.iloc[idx]
                    results.append({
                        'rank': j + 1,
                        'product_id': idx,
                        'title': product.get('Title', 'Unknown'),
                        'manufacturer': product.get('Manufacturer', 'Unknown'),
                        'price': float(product.get('Price', 0)) if pd.notna(product.get('Price', 0)) else 0.0,
                        'rating': float(product.get('Average Rating', 0)) if pd.notna(product.get('Average Rating', 0)) else 0.0,
                        'similarity_score': float(score),
                        'category': product.get('Product_Category', 'Unknown'),
                        'gaming_score': float(product.get('Gaming_Score', 0)) if 'Gaming_Score' in product and pd.notna(product.get('Gaming_Score', 0)) else 0.0
                    })
            
            # Cache the results
            cache_key = f"{query}_{k}_{threshold}"
            self._add_to_cache(cache_key, results)
            
            # Add to all_results
            original_index = uncached_indices[i]
            all_results[original_index] = results
        
        print(f"✅ Batch processing completed!")
        return all_results
    
    def hybrid_search(self, query: str, filters: Dict[str, Any] = None, k: int = 10) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining semantic similarity with filters
        
        Args:
            query: Search query
            filters: Dictionary of filters to apply
            k: Number of results to return
            
        Returns:
            List of filtered search results
        """
        # Get semantic search results
        semantic_results = self.semantic_search(query, k * 2)  # Get more results for filtering
        
        if not filters:
            return semantic_results[:k]
        
        # Apply filters
        filtered_results = []
        for result in semantic_results:
            product_id = result['product_id']
            product = self.df_products.iloc[product_id]
            
            # Check if product passes all filters
            passes_filters = True
            
            if 'max_price' in filters and result['price'] > filters['max_price']:
                passes_filters = False
            
            if 'category' in filters and result['category'] != filters['category']:
                passes_filters = False
            
            if 'min_rating' in filters and result['rating'] < filters['min_rating']:
                passes_filters = False
            
            if 'manufacturer' in filters and result['manufacturer'] != filters['manufacturer']:
                passes_filters = False
            
            if passes_filters:
                filtered_results.append(result)
                if len(filtered_results) >= k:
                    break
        
        return filtered_results
    
    def langchain_semantic_search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        """Advanced semantic search using LangChain"""
        if not self.langchain_available or self.vectorstore is None:
            return self.semantic_search(query, k)
        
        try:
            # Use LangChain vector store for search
            docs = self.vectorstore.similarity_search_with_score(query, k=k)
            
            results = []
            for i, (doc, score) in enumerate(docs):
                # Extract product information from document
                # This would need to be adapted based on your document structure
                results.append({
                    'rank': i + 1,
                    'title': doc.page_content[:100] + "...",
                    'similarity_score': float(score),
                    'source': 'LangChain'
                })
            
            return results
            
        except Exception as e:
            print(f"LangChain search failed: {e}")
            # Fallback to regular semantic search
            return self.semantic_search(query, k)
    
    def get_similar_products(self, product_id: int, k: int = 5) -> List[Dict[str, Any]]:
        """
        Find similar products to a given product
        
        Args:
            product_id: ID of the reference product
            k: Number of similar products to return
            
        Returns:
            List of similar products
        """
        if not self.is_initialized or product_id >= len(self.product_embeddings):
            return []
        
        # Get embedding for the reference product
        product_embedding = self.product_embeddings[product_id:product_id+1]
        
        # Search for similar products
        scores, indices = self.index.search(product_embedding.astype('float32'), k + 1)
        
        # Process results (exclude the product itself)
        results = []
        for score, idx in zip(scores[0][1:], indices[0][1:]):  # Skip first (self)
            if idx < len(self.df_products):
                product = self.df_products.iloc[idx]
                results.append({
                    'product_id': idx,
                    'title': product.get('Title', 'Unknown'),
                    'manufacturer': product.get('Manufacturer', 'Unknown'),
                    'price': float(product.get('Price', 0)) if pd.notna(product.get('Price', 0)) else 0.0,
                    'rating': float(product.get('Average Rating', 0)) if pd.notna(product.get('Average Rating', 0)) else 0.0,
                    'similarity_score': float(score),
                    'category': product.get('Product_Category', 'Unknown')
                })
        
        return results
    
    def save_index(self, filepath: str):
        """Save the FAISS index to disk"""
        if self.index is not None:
            faiss.write_index(self.index, filepath)
            print(f"Index saved to {filepath}")
    
    def load_index(self, filepath: str):
        """Load the FAISS index from disk"""
        if os.path.exists(filepath):
            self.index = faiss.read_index(filepath)
            print(f"Index loaded from {filepath}")
            return True
        return False
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """Get statistics about the search system"""
        if not self.is_initialized:
            return {}
        
        stats = {
            'total_products': len(self.df_products),
            'embedding_dimension': self.product_embeddings.shape[1] if self.product_embeddings is not None else 0,
            'index_type': type(self.index).__name__ if self.index else None,
            'index_size': self.index.ntotal if self.index else 0,
            'model_name': self.model_name,
            'langchain_available': self.langchain_available,
            'total_queries': self.total_queries,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'cache_utilization': f"{(len(self.query_cache) / self.max_cache_size) * 100:.1f}%"
        }
        
        if self.langchain_available and self.vectorstore:
            stats['langchain_vectorstore'] = 'Available'
        
        return stats
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache statistics and information"""
        hit_rate = (self.cache_hits / max(self.total_queries, 1)) * 100 if self.total_queries > 0 else 0
        
        return {
            "cache_size": len(self.query_cache),
            "max_cache_size": self.max_cache_size,
            "cache_utilization": f"{(len(self.query_cache) / self.max_cache_size) * 100:.1f}%",
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cached_queries": list(self.query_cache.keys())[:10]  # Show first 10 cached queries
        }
    
    def clear_cache(self):
        """Clear the query cache"""
        self.query_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        self.total_queries = 0
        print("🗑️ Query cache cleared")
    
    def preload_common_queries(self, common_queries: List[str], k: int = 10):
        """
        Preload cache with common queries for faster response
        
        Args:
            common_queries: List of frequently asked queries
            k: Number of results to cache per query
        """
        print(f"🚀 Preloading cache with {len(common_queries)} common queries...")
        
        # Use batch processing for efficiency
        results = self.batch_semantic_search(common_queries, k)
        
        print(f"✅ Cache preloaded with {len(common_queries)} queries")
        return results

# Example usage and testing
if __name__ == "__main__":
    # Test the semantic search system
    print("Testing Advanced Semantic Search System...")
    
    # This would be used in the main recommendation system
    # search_system = AdvancedSemanticSearch()
    # search_system.initialize_search_system(df_products)
    # results = search_system.semantic_search("gaming smartphone under 500")
    # print(results)
