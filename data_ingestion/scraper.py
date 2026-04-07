import os
import json
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables (mostly for USER_AGENT to keep websites happy)
load_dotenv()

# ==========================================
# 1. DEFINE TARGET URLS
# ==========================================
BASE_URL = "https://debales.ai"
BLOG_INDEX_URL = f"{BASE_URL}/blog"

CORE_PAGES = [
    "https://debales.ai/",
    "https://debales.ai/integrations"
    # Individual integration sub-pages omitted to avoid redundant "Book a Demo" forms
]

def get_recent_blog_posts(max_posts: int = 12) -> list:
    """Dynamically fetches the most recent blog post URLs from the blog index."""
    print(f"🔍 Scraping blog index for up to {max_posts} recent posts...")
    
    try:
        response = requests.get(BLOG_INDEX_URL)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        blog_urls = []
        for link in soup.find_all('a', href=True):
            href = link['href']
            
            # Ensure it's a blog post and not just the index page itself
            if '/blog/' in href and href != '/blog' and href != '/blog/':
                # Convert relative URLs (e.g., /blog/my-post) to absolute URLs
                full_url = urljoin(BASE_URL, href)
                
                if full_url not in blog_urls:
                    blog_urls.append(full_url)
                    
            if len(blog_urls) >= max_posts:
                break
                
        print(f"✅ Found {len(blog_urls)} blog posts.")
        return blog_urls
        
    except Exception as e:
        print(f"⚠️ Failed to fetch blog links: {e}")
        # Fallback to just the index if scraping fails
        return [BLOG_INDEX_URL]

# ==========================================
# 2. INGESTION & VECTOR DB PIPELINE
# ==========================================
def build_vector_database():
    print("🚀 Starting Data Ingestion Pipeline...")
    
    # Gather all URLs
    blog_pages = get_recent_blog_posts(max_posts=30)
    all_target_urls = CORE_PAGES + blog_pages
    
    print(f"📄 Total pages to ingest: {len(all_target_urls)}")
    
    # Step 1: Load the content from the web
    print("⏳ Downloading web content (this may take a minute)...")
    loader = WebBaseLoader(all_target_urls)
    docs = loader.load()
    
    print(f"✅ Successfully loaded {len(docs)} pages.")

    # --- NEW STEP: Save a human-readable backup ---
    print("💾 Saving raw scraped data to raw_scraped_data.json for auditing...")
    scraped_data = [{"url": doc.metadata.get('source', 'Unknown'), "content": doc.page_content} for doc in docs]
    with open("raw_scraped_data.json", "w", encoding="utf-8") as f:
        json.dump(scraped_data, f, indent=4, ensure_ascii=False)
    # ----------------------------------------------

    # Step 2: Chunk the text into manageable pieces
    print("🔪 Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        length_function=len
    )
    splits = text_splitter.split_documents(docs)
    
    print(f"✅ Created {len(splits)} text chunks.")

    # Step 3: Embed and store in ChromaDB locally
    print("🧠 Generating HuggingFace local embeddings and saving to Vector DB...")
    
    # Replace OpenAIEmbeddings with HuggingFaceEmbeddings (100% Free)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
        persist_directory="./vector_db" 
    )
    
    print("🎉 Success! The Vector Database is fully built and saved to './vector_db'.")
    print("You can now run your LangGraph agent!")

if __name__ == "__main__":
    build_vector_database()