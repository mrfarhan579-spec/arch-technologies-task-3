import os
import glob
import gc
import numpy as np

# Try importing torch and checking CUDA
try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_CUDA = False

# Try importing FAISS and SentenceTransformers
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    HAS_RETRIEVAL_LIBS = True
except ImportError:
    HAS_RETRIEVAL_LIBS = False

# Try importing Unsloth
try:
    from unsloth import FastLanguageModel
    HAS_UNSLOTH = True
except ImportError:
    HAS_UNSLOTH = False


class DocumentProcessor:
    """Handles loading and chunking of text documents."""
    
    @staticmethod
    def load_documents(directory_path):
        """Loads all .txt files from the specified directory."""
        documents = []
        search_path = os.path.join(directory_path, "**", "*.txt")
        file_paths = glob.glob(search_path, recursive=True)
        
        print(f"[*] Found {len(file_paths)} text files in '{directory_path}'.")
        for path in file_paths:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                    documents.append({
                        "filename": os.path.basename(path),
                        "filepath": path,
                        "content": content
                    })
            except Exception as e:
                print(f"[!] Error reading {path}: {e}")
        return documents

    @staticmethod
    def chunk_text(text, chunk_size=500, chunk_overlap=100):
        """Splits a single text string into overlapping chunks."""
        chunks = []
        words = text.split()
        text_len = len(text)
        
        # If text is smaller than chunk size, return it as a single chunk
        if text_len <= chunk_size:
            return [text.strip()]
            
        start = 0
        while start < text_len:
            end = start + chunk_size
            
            # Adjust end to prevent splitting words in the middle, if possible
            if end < text_len:
                # Find nearest whitespace to split cleanly
                space_idx = text.rfind(' ', start + 1, end)
                if space_idx != -1 and space_idx > start:
                    end = space_idx
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - chunk_overlap
            if start >= text_len or end >= text_len:
                break
                
        return chunks

    def process_directory(self, directory_path, chunk_size=500, chunk_overlap=100):
        """Loads all documents and returns a list of processed chunks with metadata."""
        documents = self.load_documents(directory_path)
        all_chunks = []
        
        for doc in documents:
            chunks = self.chunk_text(doc["content"], chunk_size, chunk_overlap)
            for idx, chunk in enumerate(chunks):
                all_chunks.append({
                    "doc_name": doc["filename"],
                    "chunk_id": idx,
                    "content": chunk
                })
        print(f"[*] Created {len(all_chunks)} total chunks from documents.")
        return all_chunks


class VectorIndex:
    """Manages embedding generation and FAISS vector indexing."""
    
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        if not HAS_RETRIEVAL_LIBS:
            raise ImportError(
                "Please install sentence-transformers and faiss-cpu to run vector search. "
                "Run: pip install sentence-transformers faiss-cpu"
            )
        print(f"[*] Initializing embedding model: {model_name}...")
        # Force model loading onto CPU by default for retrieval to conserve GPU VRAM for the LLM
        self.embedding_model = SentenceTransformer(model_name, device="cpu")
        self.index = None
        self.chunks = []

    def build_index(self, chunks):
        """Generates embeddings for all chunks and indexes them using FAISS."""
        self.chunks = chunks
        if not chunks:
            print("[!] No chunks provided to index.")
            return
            
        texts = [c["content"] for c in chunks]
        print(f"[*] Encoding {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # Convert to float32 numpy array
        embeddings = np.array(embeddings).astype("float32")
        
        # L2-normalize embeddings for cosine similarity (Inner Product on normalized vectors = Cosine Similarity)
        faiss.normalize_L2(embeddings)
        
        # Initialize FAISS IndexFlatIP (Inner Product index)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)
        print(f"[*] FAISS index successfully built. Dimension: {dimension}, Total Vectors: {self.index.ntotal}")

    def query(self, search_query, top_k=3):
        """Retrieves top_k matching chunks for a given query."""
        if self.index is None or not self.chunks:
            print("[!] Vector index is empty. Build index before querying.")
            return []
            
        query_vector = self.embedding_model.encode([search_query]).astype("float32")
        faiss.normalize_L2(query_vector)
        
        # Search index
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # FAISS returns -1 if there are not enough items
                continue
            chunk_info = self.chunks[idx].copy()
            chunk_info["similarity_score"] = float(score)
            chunk_info["rank"] = rank + 1
            results.append(chunk_info)
            
        return results


class RAGGenerator:
    """Manages the Unsloth quantized LLM loading and inference."""
    
    def __init__(self, model_name="unsloth/llama-3.1-8b-instruct-bnb-4bit", max_seq_length=2048):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.model = None
        self.tokenizer = None
        
        if HAS_UNSLOTH and HAS_CUDA:
            self._load_unsloth_model()
        else:
            print(
                "\n[!] WARNING: Unsloth and/or CUDA GPU is not available.\n"
                "    RAGGenerator will run in Dry Run / Mock Mode.\n"
                "    This allows testing RAG retrieval logic locally without a GPU.\n"
            )

    def _load_unsloth_model(self):
        """Loads the model in dynamic 4-bit quantization using Unsloth."""
        print(f"[*] Loading Unsloth dynamic 4-bit model: {self.model_name}...")
        print(f"[*] GPU VRAM before load: {torch.cuda.memory_allocated() / (1024**3):.2f} GB / {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        
        # FastLanguageModel.from_pretrained handles dynamic 4-bit loading (dynamic bitsandbytes double quant NF4)
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            load_in_4bit=True,  # Enables NF4 dynamic 4-bit quantization
            device_map="auto"
        )
        
        # Enable faster inference kernel
        FastLanguageModel.for_inference(self.model)
        
        print("[*] Unsloth model successfully loaded and configured for inference!")
        print(f"[*] GPU VRAM after load: {torch.cuda.memory_allocated() / (1024**3):.2f} GB")

    def generate(self, query, retrieved_chunks):
        """Generates a grounded response based on retrieval context."""
        # Build context string
        context_str = ""
        for i, chunk in enumerate(retrieved_chunks):
            context_str += f"[Context {i+1}] (Source: {chunk['doc_name']})\n{chunk['content']}\n\n"
            
        # Define prompt template
        system_prompt = (
            "You are a helpful and accurate assistant. Answer the user's question "
            "strictly using only the provided context. If the answer cannot be found "
            "in the context, state that you do not know. Do not hallucinate or make up details."
        )
        
        user_prompt = f"Context:\n{context_str.strip()}\n\nQuestion: {query}"
        
        if self.model is None or self.tokenizer is None:
            # Fallback mock response for testing logic on CPU/local machine
            mock_resp = f"[MOCK GENERATION - NO GPU/CUDA]\n"
            mock_resp += f"Prompt System: {system_prompt}\n"
            mock_resp += f"Based on retrieved chunks: {[c['doc_name'] for c in retrieved_chunks]}\n"
            mock_resp += f"Answer Draft: (Simulated response grounding the query: '{query}')"
            return mock_resp
            
        # Format using the conversation chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # Apply tokenization structure
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to("cuda")
        
        # Generate outputs
        outputs = self.model.generate(
            input_ids=inputs,
            max_new_tokens=512,
            use_cache=True, # Optimal KV caching
            temperature=0.1, # Keep temperature low for high grounding / factual precision
            do_sample=False
        )
        
        # Decode the output (slicing out the prompt tokens)
        prompt_len = inputs.shape[1]
        response = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
        return response.strip()

    def cleanup(self):
        """Explicitly cleans up model memory to avoid VRAM leaks."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if HAS_CUDA:
            torch.cuda.empty_cache()
            print("[*] Memory cleared and PyTorch CUDA cache emptied.")


def run_rag_pipeline(docs_dir, query):
    """Convenience helper function to run an end-to-end RAG query."""
    print("=== STARTING RAG PIPELINE ===")
    
    # 1. Process documents
    processor = DocumentProcessor()
    chunks = processor.process_directory(docs_dir)
    if not chunks:
        print("[!] No documents found to process. Please place text files in the documents directory.")
        return
        
    # 2. Build FAISS index
    index = VectorIndex()
    index.build_index(chunks)
    
    # 3. Retrieve matching context chunks
    print(f"\n[*] Querying vector index for: '{query}'...")
    retrieved = index.query(query, top_k=2)
    print("\n--- RETRIEVED CHUNKS ---")
    for r in retrieved:
        print(f"Rank {r['rank']} | File: {r['doc_name']} | Score (similarity): {r['similarity_score']:.4f}")
        print(f"Content snippet: {r['content'][:150]}...\n")
        
    # 4. Generate grounded response
    generator = RAGGenerator()
    try:
        response = generator.generate(query, retrieved)
        print("\n--- GENERATED RESPONSE ---")
        print(response)
    finally:
        generator.cleanup()
    print("=============================")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Unsloth 4-bit Dynamic RAG Pipeline CLI Tool")
    parser.add_argument("--docs-dir", type=str, default="sample_docs", help="Directory containing source text documents")
    parser.add_argument("--query", type=str, default="Explain how Unsloth dynamic quantization saves VRAM.", help="The search/RAG query to run")
    
    args = parser.parse_args()
    
    # Ensure sample docs dir exists for safety
    if not os.path.exists(args.docs_dir):
        os.makedirs(args.docs_dir, exist_ok=True)
        print(f"[!] Created directory '{args.docs_dir}'. Please place text documents there.")
        
    run_rag_pipeline(args.docs_dir, args.query)
