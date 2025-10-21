import os
from pathlib import Path
# Configure UTF-8 stdout/stderr to avoid Windows console UnicodeEncodeError
try:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
# Silence TensorFlow oneDNN info logs and general TF INFO messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
 
import streamlit as st
import pandas as pd
import numpy as np
import json
from dotenv import load_dotenv
from groq import Groq
import warnings
import logging
import re
import time

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
pd.set_option('future.no_silent_downcasting', True)
# Silence TensorFlow python logger noise
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Load environment variables explicitly from project root
try:
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=str(env_path), override=False)
except Exception:
    load_dotenv()

# Import the advanced semantic search
try:
    from advanced_semantic_search import AdvancedSemanticSearch
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False
    print("Advanced semantic search not available")

# Import robust CSV reader
try:
    from robust_csv_reader import read_csv_robust
    CSV_READER_AVAILABLE = True
except ImportError:
    CSV_READER_AVAILABLE = False
    print("Robust CSV reader not available")

class StreamlinedAIRecommendationSystem:
    """
    Streamlined AI-Enhanced E-commerce Product Recommendation System
    - Combines semantic search with AI recommendations
    - Single AI + Chatbot tab
    - Removes gaming smartphone complexity
    - Focuses on core recommendation functionality
    """
    
    def __init__(self, csv_file: str):
        """Initialize the streamlined system"""
        print("🚀 Initializing Streamlined AI Recommendation System...")
        
        # Load and process data
        self.setup_data(csv_file)
        
        # Initialize AI components
        self.groq_api_key = os.getenv('GROQ_API_KEY')
        self.groq_client = None
        self.ai_enabled = False
        self.semantic_search = None
        self.collaborative_filtering_ready = False
        # Dataset cache key used for persisted indices
        try:
            self.dataset_cache_key = Path(csv_file).name.replace('.', '_')
        except Exception:
            self.dataset_cache_key = "default"
        
        # Do not auto-initialize heavy features at startup. Load on demand.
        if not self.groq_api_key:
            print("⚠️ No GROQ_API_KEY found. AI features will not be available.")
        
        print("✅ System fully initialized!")
    
    def setup_data(self, csv_file: str):
        """Load and prepare data"""
        try:
            if CSV_READER_AVAILABLE:
                self.df_clean = read_csv_robust(csv_file)
            else:
                self.df_clean = pd.read_csv(csv_file, quoting=1, escapechar='\\', on_bad_lines='skip')
            
            print(f"📈 Loaded {len(self.df_clean)} products")
            
            # Optimize data types
            self.optimize_data_types()
            
            # Basic data cleaning
            self.clean_data()
            
            # Add product categorization (vectorized for performance)
            self.categorize_products_vectorized()
            
            print("✅ Data setup complete")
            
        except Exception as e:
            print(f"❌ Data setup failed: {e}")
            raise
    
    def optimize_data_types(self):
        """Optimize data types for memory and performance"""
        # Convert price to float, handling currency symbols
        self.df_clean['Price'] = self.df_clean['Price'].apply(self.safe_price_convert)
        
        # Fill NaN prices with median
        median_price = self.df_clean['Price'].median()
        if pd.isna(median_price) or median_price == 0:
            median_price = 100.0  # Default median
        self.df_clean['Price'] = self.df_clean['Price'].fillna(median_price)
        
        # Convert ratings to float
        self.df_clean['Average Rating'] = pd.to_numeric(self.df_clean['Average Rating'], errors='coerce').fillna(3.0)
        self.df_clean['Number Of Ratings'] = pd.to_numeric(self.df_clean['Number Of Ratings'], errors='coerce').fillna(10)
        
        # Clean manufacturer column
        self.df_clean['Manufacturer'] = self.df_clean['Manufacturer'].apply(self.clean_manufacturer)
        
        print("✅ Data types optimized")
    
    def safe_price_convert(self, price):
        """Safely convert price to float"""
        if pd.isna(price) or price == 'NA' or price == 'Unknown':
            return np.nan
        
        if isinstance(price, str):
            # Remove currency symbols and commas
            price = str(price).replace('$', '').replace(',', '').strip()
            
            # Handle non-numeric strings
            if price.lower() in ['standard', 'unknown', 'na', '']:
                return np.nan
            
            try:
                return float(price)
            except ValueError:
                return np.nan
        
        return float(price)
    
    def clean_manufacturer(self, manufacturer):
        """Clean manufacturer names"""
        if pd.isna(manufacturer) or manufacturer == 'NA':
            return 'Unknown'
        
        manufacturer_str = str(manufacturer).strip()
        
        # If it's too long (likely a product title), mark as unknown
        if len(manufacturer_str) > 50:
            return 'Unknown'
        
        # If it contains product keywords, mark as unknown
        product_keywords = ['phone', 'laptop', 'tablet', 'headphone', 'watch', 'camera']
        if any(keyword in manufacturer_str.lower() for keyword in product_keywords):
            return 'Unknown'
        
        return manufacturer_str
    
    def categorize_product(self, row):
        """Categorize product based on title"""
        title = str(row.get('Title', '')).lower()
        
        if any(keyword in title for keyword in ['smartphone', 'phone', 'mobile', 'iphone', 'galaxy']):
            return 'Smartphone'
        elif any(keyword in title for keyword in ['laptop', 'notebook', 'computer', 'macbook']):
            return 'Laptop'
        elif any(keyword in title for keyword in ['tablet', 'ipad', 'android tablet']):
            return 'Tablet'
        elif any(keyword in title for keyword in ['headphone', 'earphone', 'earbud', 'speaker']):
            return 'Audio'
        elif any(keyword in title for keyword in ['watch', 'smartwatch', 'fitness tracker']):
            return 'Smartwatch'
        else:
            return 'Other'

    def categorize_products_vectorized(self):
        """Vectorized product categorization for performance"""
        titles = self.df_clean.get('Title', pd.Series(index=self.df_clean.index, dtype=str)).fillna('').astype(str).str.lower()
        category = pd.Series(data='Other', index=self.df_clean.index)
        smartphone_mask = titles.str.contains(r"smartphone|\bphone\b|mobile|iphone|galaxy", regex=True)
        laptop_mask = titles.str.contains(r"laptop|notebook|computer|macbook", regex=True)
        tablet_mask = titles.str.contains(r"tablet|ipad|android tablet", regex=True)
        audio_mask = titles.str.contains(r"headphone|earphone|earbud|speaker", regex=True)
        watch_mask = titles.str.contains(r"watch|smartwatch|fitness tracker", regex=True)
        category.loc[smartphone_mask] = 'Smartphone'
        category.loc[laptop_mask] = 'Laptop'
        category.loc[tablet_mask] = 'Tablet'
        category.loc[audio_mask] = 'Audio'
        category.loc[watch_mask] = 'Smartwatch'
        self.df_clean['Product_Category'] = category
    
    def clean_data(self):
        """Clean the dataset"""
        # Remove duplicates
        initial_count = len(self.df_clean)
        self.df_clean = self.df_clean.drop_duplicates(subset=['Title', 'Manufacturer'])
        print(f"🧹 Removed {initial_count - len(self.df_clean)} duplicate products")
        
        # Fill remaining NA values
        self.df_clean = self.df_clean.fillna({
            'Manufacturer': 'Unknown',
            'Model Name': 'Unknown',
            'Color Category': 'Unknown',
            'Internal Memory': 'Unknown',
            'Screen Size': 'Unknown'
        })
        
        print("✅ Data cleaning complete")
    
    def lazy_load_semantic_search(self):
        """Load semantic search only when needed"""
        if self.semantic_search is None and SEMANTIC_AVAILABLE:
            print("🧠 Loading advanced semantic search...")
            try:
                self.semantic_search = AdvancedSemanticSearch()
                # Use a smaller subset for faster initialization
                sample_df = self.df_clean.head(400)
                index_filename = f"semantic_index_{self.dataset_cache_key}.faiss"
                index_path = str((Path(__file__).resolve().parent / index_filename))
                self.semantic_search.initialize_search_system(sample_df, index_type='flat', index_path=index_path)
                
                print("✅ Semantic search ready!")
            except Exception as e:
                print(f"⚠️ Semantic search failed: {e}")
                self.semantic_search = None
        return self.semantic_search is not None
    
    def lazy_load_ai_features(self):
        """Load AI features only when needed"""
        if not self.ai_enabled and self.groq_api_key:
            print("🤖 Initializing AI features...")
            try:
                self.groq_client = Groq(api_key=self.groq_api_key)
                self.ai_enabled = True
                print("✅ AI features ready!")
            except Exception as e:
                print(f"❌ AI initialization failed: {e}")
                self.ai_enabled = False
        return self.ai_enabled
    
    def lazy_load_collaborative_filtering(self):
        """Load collaborative filtering only when needed"""
        if not self.collaborative_filtering_ready:
            print("👥 Setting up collaborative filtering...")
            try:
                # Lazy import heavy dependencies to avoid startup crashes
                from sklearn.decomposition import TruncatedSVD as _TruncatedSVD  # type: ignore
                from scipy.sparse import csr_matrix as _csr_matrix  # type: ignore
                # Stash on instance for later use
                self._TruncatedSVD = _TruncatedSVD
                self._csr_matrix = _csr_matrix
                self.setup_collaborative_filtering()
                self.collaborative_filtering_ready = True
                print("✅ Collaborative filtering ready!")
            except Exception as e:
                print(f"❌ Collaborative filtering failed: {e}")
        return self.collaborative_filtering_ready
    
    def setup_collaborative_filtering(self):
        """Setup collaborative filtering system"""
        self.create_synthetic_user_ratings()
        self.apply_svd()
    
    def create_synthetic_user_ratings(self):
        """Create synthetic user ratings for collaborative filtering"""
        n_users = 100
        n_products = min(1000, len(self.df_clean))
        
        ratings = []
        for user_id in range(n_users):
            for product_id in range(n_products):
                if product_id < len(self.df_clean):
                    product = self.df_clean.iloc[product_id]
                    
                    # Generate rating based on product quality
                    base_rating = product.get('Average Rating', 3.0)
                    price_factor = 1.0 if product.get('Price', 0) < 200 else 0.8
                    
                    rating = min(5.0, base_rating * price_factor)
                    rating += np.random.normal(0, 0.5)
                    rating = max(1.0, min(5.0, rating))
                    
                    ratings.append([user_id, product_id, rating])
        
        # Convert to sparse matrix
        users, products, ratings_list = zip(*ratings)
        # Use lazily imported csr_matrix
        csr_matrix = getattr(self, '_csr_matrix', None)
        if csr_matrix is None:
            raise RuntimeError("scipy.sparse.csr_matrix not available")
        self.user_ratings_matrix = csr_matrix(
            (ratings_list, (users, products)), 
            shape=(n_users, n_products)
        )
    
    def apply_svd(self):
        """Apply SVD for collaborative filtering"""
        try:
            TruncatedSVD = getattr(self, '_TruncatedSVD', None)
            if TruncatedSVD is None:
                raise RuntimeError("sklearn.decomposition.TruncatedSVD not available")
            self.svd_model = TruncatedSVD(n_components=50, random_state=42)
            self.user_ratings_matrix_reduced = self.svd_model.fit_transform(self.user_ratings_matrix)
            print(f"✅ SVD applied: {self.user_ratings_matrix_reduced.shape}")
        except Exception as e:
            print(f"❌ SVD failed: {e}")
    
    def semantic_product_search(self, query: str, n_recommendations: int = 5):
        """Semantic search for products using advanced embeddings"""
        if not self.semantic_search:
            # Attempt lazy initialization on first use
            if not self.lazy_load_semantic_search():
                return pd.DataFrame()
        
        try:
            # Extract price constraints from query
            price_match = re.search(r'under\s*\$?(\d+)', query.lower())
            max_price = float(price_match.group(1)) if price_match else None
            
            # Perform semantic search
            results = self.semantic_search.semantic_search(query, n_recommendations * 2)
            
            if not results:
                return pd.DataFrame()
            
            # Convert to DataFrame
            results_data = []
            for result in results:
                results_data.append({
                    'Title': result['title'],
                    'Manufacturer': result['manufacturer'],
                    'Price': result['price'],
                    'Average Rating': result.get('rating', 3.0),
                    'Similarity': result['similarity_score']
                })
            
            results_df = pd.DataFrame(results_data)
            
            # Apply price filtering if constraint exists
            if max_price is not None:
                results_df = results_df[results_df['Price'] <= max_price]
                if results_df.empty:
                    print(f"⚠️ No products found under ${max_price} in semantic search")
                    return pd.DataFrame()
            
            # Sort by similarity and rating
            results_df = results_df.sort_values(['Similarity', 'Average Rating'], ascending=[False, False])
            
            return results_df.head(n_recommendations)
            
        except Exception as e:
            print(f"❌ Semantic search failed: {e}")
            return pd.DataFrame()
    
    def get_ai_analysis(self, products, query):
        """Get AI analysis for products"""
        if not self.lazy_load_ai_features():
            return "AI features not available. Please check your API key."
        
        try:
            # Prepare product information
            product_info = []
            for _, product in products.iterrows():
                product_info.append({
                    'title': product.get('Title', 'Unknown'),
                    'manufacturer': product.get('Manufacturer', 'Unknown'),
                    'price': product.get('Price', 0),
                    'rating': product.get('Average Rating', 0),
                    'category': product.get('Product_Category', 'Unknown')
                })
            
            prompt = f"""
            Analyze these products for the user query: "{query}"
            
            Products: {json.dumps(product_info, indent=2)}
            
            You are analyzing products from a dataset of 16,585+ items with:
            - Price ranges: $0.01 to $35,900
            - Categories: Smartphones, Laptops, Tablets, Audio, Smartwatches
            - User ratings and manufacturer data
            
            CRITICAL RULES:
            1. Analyze ONLY the products provided in the user's query
            2. Do NOT invent, mention, or reference products that are not in the provided list
            3. Do NOT suggest alternatives that are not explicitly mentioned
            4. Focus on the specific products given and their actual specifications
            5. If you don't have information about a product, say so rather than guessing
            
            Provide analysis:
            1. Why these specific products are recommended (consider specifications, price-value, ratings)
            2. Key differences between the provided products (features, performance, price)
            3. Best choice from the provided products (with reasoning)
            4. What to consider when choosing between these specific products
            
            Format as JSON:
            {{
                "analysis": "Why these specific products are recommended",
                "key_differences": "Main differences between the provided products",
                "best_choice": "Best product from the provided list for the user",
                "alternatives": "What to consider when choosing between these products"
            }}
            
            IMPORTANT: Return ONLY the JSON response. Do NOT mention products not in the provided list.
            """
            
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": """You are an expert e-commerce product analyst with deep knowledge of:
- Smartphone specifications and performance
- Laptop hardware and user needs  
- Price-performance analysis
- Brand reputation and reliability
- User preference patterns

CRITICAL RULES:
1. Analyze ONLY the products provided in the user's query
2. Do NOT invent, mention, or reference products that are not in the provided list
3. Do NOT suggest alternatives that are not explicitly mentioned
4. Focus on the specific products given and their actual specifications
5. If you don't have information about a product, say so rather than guessing

Analyze products considering technical specs, price-value ratio, user reviews, brand reliability, and performance capabilities. Always provide actionable insights and clear recommendations based ONLY on the provided product data."""},
                    {"role": "user", "content": prompt}
                ],
                model="llama3-8b-8192",
                temperature=0.7,
                max_tokens=600
            )
            
            ai_response = response.choices[0].message.content.strip()
            
            try:
                parsed_response = json.loads(ai_response)
                return parsed_response
            except json.JSONDecodeError:
                return {
                    "analysis": "These products match your search criteria",
                    "key_differences": "Consider price, rating, and brand reputation",
                    "best_choice": "Choose based on your budget and specific needs",
                    "alternatives": "Look for products with higher ratings or better features"
                }
                
        except Exception as e:
            return f"AI analysis failed: {str(e)}"
    
    def collaborative_filtering_recommendations(self, user_id: int, n_recommendations: int = 5):
        """Get personalized recommendations using collaborative filtering"""
        if not self.collaborative_filtering_ready:
            return pd.DataFrame()
        
        try:
            # Get user's reduced representation
            if user_id >= self.user_ratings_matrix_reduced.shape[0]:
                return pd.DataFrame()
            
            user_vector = self.user_ratings_matrix_reduced[user_id]
            
            # Find similar users
            similarities = np.dot(self.user_ratings_matrix_reduced, user_vector)
            similar_users = np.argsort(similarities)[::-1][1:6]  # Top 5 similar users
            
            # Get products rated highly by similar users
            recommended_products = set()
            for similar_user in similar_users:
                user_ratings = self.user_ratings_matrix[similar_user].toarray().flatten()
                high_rated_indices = np.where(user_ratings >= 4.0)[0]
                recommended_products.update(high_rated_indices[:10])
            
            # Get product details
            recommendations = []
            for product_idx in list(recommended_products)[:n_recommendations]:
                if product_idx < len(self.df_clean):
                    product = self.df_clean.iloc[product_idx]
                    recommendations.append({
                        'Title': product['Title'],
                        'Manufacturer': product['Manufacturer'],
                        'Price': product['Price'],
                        'Average Rating': product['Average Rating'],
                        'Product_Category': product['Product_Category']
                    })
            
            return pd.DataFrame(recommendations)
            
        except Exception as e:
            print(f"❌ Collaborative filtering failed: {e}")
            return pd.DataFrame()
    
    def get_dataset_stats(self):
        """Get dataset statistics"""
        meaningful_ratings = len(self.df_clean[
            (self.df_clean['Average Rating'] > 0) & 
            (self.df_clean['Number Of Ratings'] > 0)
        ])
        
        valid_prices = self.df_clean[self.df_clean['Price'] > 0]
        avg_price = valid_prices['Price'].mean() if len(valid_prices) > 0 else 0
        
        # Product category distribution
        category_counts = self.df_clean['Product_Category'].value_counts()
        
        # Rating quality statistics
        high_rated_products = len(self.df_clean[self.df_clean['Average Rating'] >= 4.0])
        avg_rating = self.df_clean['Average Rating'].mean()
        
        # Get cache statistics if semantic search is available
        cache_info = {}
        if self.semantic_search:
            try:
                cache_info = self.semantic_search.get_cache_info()
            except:
                cache_info = {}
        
        stats = {
            'Total Products': len(self.df_clean),
            'Total Manufacturers': self.df_clean['Manufacturer'].nunique(),
            'Average Price': f"${avg_price:.2f}",
            'Price Range': f"${self.df_clean['Price'].min():.2f} - ${self.df_clean['Price'].max():.2f}",
            'High Rated Products (4+ Stars)': f"{high_rated_products} ({(high_rated_products/len(self.df_clean)*100):.1f}%)",
            'Average Rating': f"{avg_rating:.2f}/5.0",
            'Products with Any Ratings': f"{meaningful_ratings} ({(meaningful_ratings/len(self.df_clean)*100):.1f}%)",
            'AI Enabled': "✅ Yes" if self.ai_enabled else "❌ No",
            'Semantic Search': "✅ Yes" if self.semantic_search else "❌ No",
            'Collaborative Filtering': "✅ Yes" if self.collaborative_filtering_ready else "❌ No"
        }
        
        # Add category counts
        for category, count in category_counts.head(5).items():
            stats[f'{category}'] = count
        
        # Add cache statistics if available
        if cache_info:
            stats['Query Cache Size'] = cache_info.get('cache_size', 'N/A')
            if 'hit_rate' in cache_info:
                stats['Cache Hit Rate'] = cache_info['hit_rate']
        
        return stats

# Cache the recommendation system
@st.cache_resource
def load_recommendation_system(csv_file: str, version: int = 2):
    """Load and cache the recommendation system"""
    print(f"🚀 Loading recommendation system from cache for: {csv_file}")
    return StreamlinedAIRecommendationSystem(csv_file)

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Streamlined AI E-commerce Recommendation System",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Streamlined AI E-commerce Product Recommendation System")
    st.markdown("**Combined AI Recommendations + Chatbot • Semantic Search • Personalized Recommendations**")
    
    # Initialize system with progress
    with st.spinner("Loading recommendation system..."):
        progress_bar = st.progress(0)
        
        # Step 1: Load basic system
        progress_bar.progress(25)
        rs = load_recommendation_system('ebay_dataset_with_synthetic_ratings.csv', version=2)
        
        # Show cache status
        if hasattr(rs, '_cache_key'):
            st.success(f"✅ Using cached recommendation system (loaded once)")
        else:
            st.info("🔄 Initializing new recommendation system...")
    
    # Sidebar controls: dataset and toggles (now that rs is initialized)
    with st.sidebar:
        st.header("Settings")
        uploaded = st.file_uploader("Upload dataset (CSV)", type=["csv"], accept_multiple_files=False)
        if uploaded is not None:
            try:
                df_new = pd.read_csv(uploaded)
                st.success(f"Loaded uploaded CSV with shape: {df_new.shape}")
                # Replace dataset and reset systems
                rs.df_clean = df_new.copy()
                rs.optimize_data_types()
                rs.clean_data()
                if hasattr(rs, 'categorize_products_vectorized'):
                    rs.categorize_products_vectorized()
                else:
                    # Fallback categorization for older cached instance
                    titles = rs.df_clean.get('Title', pd.Series(index=rs.df_clean.index, dtype=str)).fillna('').astype(str).str.lower()
                    category = pd.Series(data='Other', index=rs.df_clean.index)
                    smartphone_mask = titles.str.contains(r"smartphone|\bphone\b|mobile|iphone|galaxy", regex=True)
                    laptop_mask = titles.str.contains(r"laptop|notebook|computer|macbook", regex=True)
                    tablet_mask = titles.str.contains(r"tablet|ipad|android tablet", regex=True)
                    audio_mask = titles.str.contains(r"headphone|earphone|earbud|speaker", regex=True)
                    watch_mask = titles.str.contains(r"watch|smartwatch|fitness tracker", regex=True)
                    category.loc[smartphone_mask] = 'Smartphone'
                    category.loc[laptop_mask] = 'Laptop'
                    category.loc[tablet_mask] = 'Tablet'
                    category.loc[audio_mask] = 'Audio'
                    category.loc[watch_mask] = 'Smartwatch'
                    rs.df_clean['Product_Category'] = category
                rs.semantic_search = None
                rs.collaborative_filtering_ready = False
                st.info("Dataset replaced. Please enable Semantic Search/Collaborative Filtering again.")
            except Exception as e:
                st.error(f"Failed to load uploaded CSV: {e}")

    # Ensure product categories exist even if coming from a previously cached instance
    if 'Product_Category' not in rs.df_clean.columns:
        if hasattr(rs, 'categorize_products_vectorized'):
            rs.categorize_products_vectorized()
        else:
            titles = rs.df_clean.get('Title', pd.Series(index=rs.df_clean.index, dtype=str)).fillna('').astype(str).str.lower()
            category = pd.Series(data='Other', index=rs.df_clean.index)
            smartphone_mask = titles.str.contains(r"smartphone|\bphone\b|mobile|iphone|galaxy", regex=True)
            laptop_mask = titles.str.contains(r"laptop|notebook|computer|macbook", regex=True)
            tablet_mask = titles.str.contains(r"tablet|ipad|android tablet", regex=True)
            audio_mask = titles.str.contains(r"headphone|earphone|earbud|speaker", regex=True)
            watch_mask = titles.str.contains(r"watch|smartwatch|fitness tracker", regex=True)
            category.loc[smartphone_mask] = 'Smartphone'
            category.loc[laptop_mask] = 'Laptop'
            category.loc[tablet_mask] = 'Tablet'
            category.loc[audio_mask] = 'Audio'
            category.loc[watch_mask] = 'Smartwatch'
            rs.df_clean['Product_Category'] = category

    # Step 2: Show basic stats
    progress_bar.progress(50)
    stats = rs.get_dataset_stats()
    
    # Step 3: Complete load; AI init is deferred to user action
    progress_bar.progress(100)
    st.success("✅ System loaded. Enable AI features from the button when needed.")
    
    # Display statistics
    st.header("📊 Dataset Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Products", stats['Total Products'])
        st.metric("Total Manufacturers", stats['Total Manufacturers'])
    
    with col2:
        st.metric("Average Price", stats['Average Price'])
        st.metric("Price Range", stats['Price Range'])
    
    with col3:
        st.metric("High Rated Products", stats['High Rated Products (4+ Stars)'])
        st.metric("Average Rating", stats['Average Rating'])
    
    with col4:
        st.metric("Smartphones", stats.get('Smartphone', 0))
        st.metric("Laptops", stats.get('Laptop', 0))
    
    # Feature status
    st.subheader("🚀 Feature Status")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"AI Features: {stats['AI Enabled']}")
    
    with col2:
        st.info(f"Semantic Search: {stats['Semantic Search']}")
        if not rs.semantic_search:
            if st.button("Enable Semantic Search"):
                with st.spinner("Initializing semantic search (lightweight subset)..."):
                    if rs.lazy_load_semantic_search():
                        st.success("✅ Semantic search enabled")
                        st.rerun()
                    else:
                        st.error("❌ Failed to enable semantic search")
    
    with col3:
        st.info(f"Collaborative Filtering: {stats['Collaborative Filtering']}")
        if not rs.collaborative_filtering_ready:
            if st.button("Enable Collaborative Filtering"):
                with st.spinner("Initializing collaborative filtering..."):
                    if rs.lazy_load_collaborative_filtering():
                        st.success("✅ Collaborative filtering enabled")
                        st.rerun()
                    else:
                        st.error("❌ Failed to enable collaborative filtering")
    
    # Main content - Combined AI Recommendations + Chatbot
    tab1, tab2, tab3, tab4 = st.tabs([
        "🤖 AI Recommendations + Chatbot", 
        "👤 Personalized Recommendations", 
        "📈 Market Insights",
        "🏆 Popular Products"
    ])
    
    with tab1:
        st.header("🤖 AI Recommendations + Chatbot")
        
        # Show AI status and allow enabling
        if rs.ai_enabled:
            st.success("✅ AI features enabled!")
        else:
            st.warning("⚠️ AI features not enabled. Ensure GROQ_API_KEY is set in .env.")
            if st.button("Enable AI"):
                if rs.lazy_load_ai_features():
                    st.success("✅ AI enabled. You can now use AI features.")
                    st.rerun()
                else:
                    st.error("❌ Failed to enable AI. Check GROQ_API_KEY and internet connectivity.")
            # Continue rendering tab UI even if AI is not yet enabled
        
        # AI Recommendations Section
        st.subheader("🎯 AI-Enhanced Product Search")
        user_query = st.text_input("Describe what you're looking for (e.g., 'gaming laptop under $1000'):")
        if user_query and st.button("Get AI Recommendations"):
            with st.spinner("Generating AI recommendations..."):
                # Get recommendations using semantic search
                recommendations = rs.semantic_product_search(user_query, 5)
                
                if not recommendations.empty:
                    st.subheader("🎯 AI Recommendations")
                    st.dataframe(recommendations, width='stretch')
                    
                    # Get AI analysis
                    ai_analysis = rs.get_ai_analysis(recommendations, user_query)
                    
                    if isinstance(ai_analysis, dict):
                        st.subheader("🧠 AI Analysis")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write("**Analysis:**", ai_analysis.get('analysis', 'N/A'))
                            st.write("**Key Differences:**", ai_analysis.get('key_differences', 'N/A'))
                        
                        with col2:
                            st.write("**Best Choice:**", ai_analysis.get('best_choice', 'N/A'))
                            st.write("**Alternatives:**", ai_analysis.get('alternatives', 'N/A'))
                    else:
                        st.info(ai_analysis)
                else:
                    st.warning("No products found matching your criteria.")
        
        st.markdown("---")
        
        # AI Chatbot Section
        st.subheader("💬 AI Chatbot - Product Assistant")
        st.markdown("Ask me anything about products, recommendations, or get help with your search!")
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask me about products, recommendations, or anything else..."):
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate AI response
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                
                try:
                    # Check if it's a product recommendation query
                    if any(keyword in prompt.lower() for keyword in ['recommend', 'find', 'search', 'smartphone', 'laptop', 'gaming', 'price', 'budget']):
                        # Get product recommendations
                        recommendations = rs.semantic_product_search(prompt, 5)
                        
                        if not recommendations.empty:
                            # Determine category for better response
                            prompt_lower = prompt.lower()
                            if any(keyword in prompt_lower for keyword in ['smartphone', 'phone', 'mobile', 'iphone', 'galaxy']):
                                category = "smartphones"
                            elif any(keyword in prompt_lower for keyword in ['laptop', 'notebook', 'computer', 'macbook']):
                                category = "laptops"
                            elif any(keyword in prompt_lower for keyword in ['gaming', 'gamer', 'game']):
                                category = "gaming products"
                            else:
                                category = "products"
                            
                            response = f"🎯 **{category.title()} Recommendations for: {prompt}**\n\n"
                            response += f"Here are some {category} that match your query:\n\n"
                            
                            for idx, (_, product) in enumerate(recommendations.iterrows(), 1):
                                response += f"**{idx}. {product['Title'][:80]}...**\n"
                                response += f"   • Manufacturer: {product['Manufacturer']}\n"
                                response += f"   • Price: ${product['Price']:.2f}\n"
                                response += f"   • Rating: {product['Average Rating']:.1f}/5.0\n"
                                if 'Similarity' in product:
                                    response += f"   • Relevance: {product['Similarity']:.3f}\n"
                                response += "\n"
                            
                            # Get AI analysis if available
                            if rs.ai_enabled:
                                ai_analysis = rs.get_ai_analysis(recommendations, prompt)
                                if isinstance(ai_analysis, dict):
                                    response += "🧠 **AI Analysis:**\n"
                                    response += f"• **Why Recommended:** {ai_analysis.get('analysis', 'N/A')}\n"
                                    response += f"• **Key Differences:** {ai_analysis.get('key_differences', 'N/A')}\n"
                                    response += f"• **Best Choice:** {ai_analysis.get('best_choice', 'N/A')}\n"
                        else:
                            # Provide category-specific "not found" messages
                            prompt_lower = prompt.lower()
                            if any(keyword in prompt_lower for keyword in ['smartphone', 'phone', 'mobile', 'iphone', 'galaxy']):
                                response = f"📱 **No smartphones found for: {prompt}**\n\n"
                                response += "Currently, we don't have smartphones matching your specific criteria in our dataset.\n\n"
                                response += "**Available smartphone options:**\n"
                                response += f"• Total smartphones in dataset: {len(rs.df_clean[rs.df_clean['Product_Category'] == 'Smartphone'])}\n"
                                response += "• Try: 'Find me any smartphone' or 'Show me budget phones'\n"
                                response += "• Or ask about other categories like laptops, tablets, or gaming products"
                                
                            elif any(keyword in prompt_lower for keyword in ['laptop', 'notebook', 'computer', 'macbook']):
                                response = f"💻 **No laptops found for: {prompt}**\n\n"
                                response += "Currently, we don't have laptops matching your specific criteria in our dataset.\n\n"
                                response += "**Available laptop options:**\n"
                                response += f"• Total laptops in dataset: {len(rs.df_clean[rs.df_clean['Product_Category'] == 'Laptop'])}\n"
                                response += "• Try: 'Find me any laptop' or 'Show me gaming laptops'\n"
                                response += "• Or ask about other categories like smartphones, tablets, or gaming products"
                                
                            elif any(keyword in prompt_lower for keyword in ['gaming', 'gamer', 'game']):
                                response = f"🎮 **No gaming products found for: {prompt}**\n\n"
                                response += "Currently, we don't have gaming products matching your specific criteria in our dataset.\n\n"
                                response += "**Available gaming options:**\n"
                                response += "• Try: 'Find me any gaming product' or 'Show me gaming laptops'\n"
                                response += "• Or ask about other categories like smartphones, laptops, or tablets"
                                
                            else:
                                response = f"❌ **No products found for: {prompt}**\n\n"
                                response += "Try rephrasing your query or be more specific about what you're looking for.\n\n"
                                response += "**Available categories:**\n"
                                response += f"• Smartphones: {len(rs.df_clean[rs.df_clean['Product_Category'] == 'Smartphone'])}\n"
                                response += f"• Laptops: {len(rs.df_clean[rs.df_clean['Product_Category'] == 'Laptop'])}\n"
                                response += f"• Total Products: {len(rs.df_clean)}"
                    else:
                        # General conversation
                        if rs.ai_enabled:
                            # Use Groq for general conversation
                            groq_response = rs.groq_client.chat.completions.create(
                                messages=[
                                    {"role": "system", "content": """You are a data-savvy e-commerce assistant with access to a comprehensive product dataset. You have:

DATASET KNOWLEDGE:
- 16,585+ products with detailed information
- Price ranges: $0.01 to $35,900
- Product categories: Smartphones, Laptops, Tablets, Audio, Smartwatches
- User ratings and manufacturer data
- Product specifications and features

EXPERTISE AREAS:
- Smartphone analysis (RAM, processors, performance)
- Laptop recommendations (performance, price-value, user needs)
- Gaming product assessment (performance, specifications)
- Price optimization and budget advice
- Brand comparison and reliability
- Technical specification interpretation

RESPONSE STYLE:
- Use data-driven insights from the dataset
- Provide specific, actionable recommendations
- Explain technical concepts clearly
- Consider user budget and preferences
- Reference actual product data when possible
- Keep responses helpful and concise"""},
                                    {"role": "user", "content": prompt}
                                ],
                                model="llama3-8b-8192",
                                temperature=0.7,
                                max_tokens=300
                            )
                            response = groq_response.choices[0].message.content.strip()
                        else:
                            response = "🤖 I'm here to help you find products and get recommendations! Try asking me about:\n\n"
                            response += "• **Product searches:** 'Find me a gaming laptop under $1000'\n"
                            response += "• **Recommendations:** 'Recommend smartphones for photography'\n"
                            response += "• **Price queries:** 'What's the best budget option?'\n"
                            response += "• **General help:** 'How do I choose a good product?'"
                    
                    # Display response
                    message_placeholder.markdown(response)
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_response = f"❌ **Error processing your request:** {str(e)}\n\n"
                    error_response += "Please try rephrasing your question or contact support if the issue persists."
                    message_placeholder.markdown(error_response)
                    st.session_state.messages.append({"role": "assistant", "content": error_response})
        
        # Chat controls
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear Chat History"):
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.button("📊 Show Dataset Info"):
                stats = rs.get_dataset_stats()
                info_response = "📊 **Dataset Information:**\n\n"
                for key, value in stats.items():
                    info_response += f"• **{key}:** {value}\n"
                
                st.session_state.messages.append({"role": "assistant", "content": info_response})
                st.rerun()
    
    with tab2:
        st.header("👤 Personalized Recommendations")
        
        # Explanation of Personalized Recommendations
        st.markdown("""
        ### 🎯 **What are Personalized Recommendations?**
        
        **Personalized recommendations** are product suggestions tailored specifically to individual users based on their preferences, behavior, and similar users' choices. Unlike general recommendations that show the same products to everyone, personalized recommendations adapt to each user's unique needs.
        
        ### 🔍 **How Does It Work?**
        
        1. **User Behavior Analysis**: The system learns from your interactions, searches, and preferences
        2. **Collaborative Filtering**: Finds users similar to you and recommends products they liked
        3. **Content-Based Filtering**: Analyzes product features you've shown interest in
        4. **Hybrid Approach**: Combines multiple recommendation strategies for better accuracy
        
        ### 💡 **Why Use Personalized Recommendations?**
        
        - **Save Time**: No more browsing through irrelevant products
        - **Discover Hidden Gems**: Find products you might not have considered
        - **Better Matches**: Products that actually fit your needs and budget
        - **Learning System**: Gets smarter the more you use it
        """)
        
        if rs.collaborative_filtering_ready:
            st.success("✅ Collaborative filtering automatically enabled!")
            
            st.subheader("🎯 Get Your Personalized Recommendations")
            user_id = st.number_input("User ID (0-99):", min_value=0, max_value=99, value=0)
            
            if st.button("Get Personalized Recommendations"):
                with st.spinner("Generating personalized recommendations..."):
                    recommendations = rs.collaborative_filtering_recommendations(user_id, 5)
                    if not recommendations.empty:
                        st.subheader(f"👤 Recommendations for User {user_id}")
                        st.dataframe(recommendations, width='stretch')
                        
                        # Explain the recommendations
                        st.markdown("""
                        ### 📊 **Understanding Your Recommendations**
                        
                        These products were selected because:
                        - **Similar users** with your preferences rated them highly
                        - **Product features** match your search patterns
                        - **Price range** aligns with your typical choices
                        - **Brand preferences** based on your previous interactions
                        
                        The more you interact with the system, the better these recommendations become!
                        """)
                    else:
                        st.warning("No personalized recommendations available for this user ID.")
        else:
            st.warning("⚠️ Collaborative filtering not available.")
            st.info("Personalized recommendations will be available once the system finishes initializing.")
    
    with tab3:
        st.header("📈 Market Insights")
        
        # Price analysis
        st.subheader("💰 Price Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            price_ranges = [
                (0, 100, "Budget ($0-$100)"),
                (100, 300, "Mid-range ($100-$300)"),
                (300, 500, "Premium ($300-$500)"),
                (500, 1000, "High-end ($500-$1000)"),
                (1000, float('inf'), "Luxury ($1000+)")
            ]
            
            for min_price, max_price, label in price_ranges:
                if max_price == float('inf'):
                    count = len(rs.df_clean[rs.df_clean['Price'] >= min_price])
                else:
                    count = len(rs.df_clean[(rs.df_clean['Price'] >= min_price) & (rs.df_clean['Price'] < max_price)])
                
                percentage = (count / len(rs.df_clean)) * 100
                st.metric(label, f"{count} ({percentage:.1f}%)")
        
        with col2:
            # Rating distribution
            rating_ranges = [
                (4.5, 5.0, "Excellent (4.5-5.0)"),
                (4.0, 4.5, "Very Good (4.0-4.5)"),
                (3.5, 4.0, "Good (3.5-4.0)"),
                (3.0, 3.5, "Average (3.0-3.5)"),
                (0.0, 3.0, "Below Average (0.0-3.0)")
            ]
            
            for min_rating, max_rating, label in rating_ranges:
                count = len(rs.df_clean[(rs.df_clean['Average Rating'] >= min_rating) & (rs.df_clean['Average Rating'] < max_rating)])
                percentage = (count / len(rs.df_clean)) * 100
                st.metric(label, f"{count} ({percentage:.1f}%)")
        
        # Category analysis
        st.subheader("📱 Product Category Distribution")
        category_counts = rs.df_clean['Product_Category'].value_counts()
        
        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(category_counts)
        
        with col2:
            for category, count in category_counts.items():
                percentage = (count / len(rs.df_clean)) * 100
                st.metric(f"{category}", f"{count} ({percentage:.1f}%)")
    
    with tab4:
        st.header("🏆 Popular Products")
        
        st.markdown("""
        ### 🎯 **Popular Products vs Personalized Recommendations**
        
        **Popular Products** show items that are generally well-liked by most users, while **Personalized Recommendations** are tailored specifically to your preferences.
        
        - **Popular Products**: Good starting point, generally reliable choices
        - **Personalized**: Better suited to your specific needs and tastes
        """)
        
        n_recommendations = st.slider("Number of recommendations:", 5, 20, 10)
        
        if st.button("Get Popular Products"):
            with st.spinner("Finding popular products..."):
                # Get products with highest ratings and most reviews
                popular_products = rs.df_clean[
                    (rs.df_clean['Average Rating'] >= 4.0) & 
                    (rs.df_clean['Number Of Ratings'] >= 50)
                ].sort_values(['Average Rating', 'Number Of Ratings'], ascending=[False, False])
                
                if not popular_products.empty:
                    st.subheader(f"🏆 Top {n_recommendations} Popular Products")
                    display_products = popular_products[['Title', 'Manufacturer', 'Price', 'Average Rating', 'Number Of Ratings', 'Product_Category']].head(n_recommendations)
                    st.dataframe(display_products, width='stretch')
                    
                    st.info("💡 **Tip**: These are generally well-liked products. For personalized recommendations, try the 'Personalized Recommendations' tab!")
                else:
                    st.warning("No popular products found with the current criteria.")

if __name__ == "__main__":
    main()
