# RAG Pipeline with Unsloth's Dynamic 4-bit Quantization

This workspace contains a complete implementation of a Retrieval-Augmented Generation (RAG) pipeline leveraging **Unsloth's dynamic 4-bit quantized models** (specifically Llama-3.1-8B-Instruct). By combining Unsloth's execution speeds and low VRAM footprint with FAISS vector retrieval, we obtain a fully grounded QA agent capable of running on consumer hardware or free GPU instances (like Google Colab's standard T4 runtime).

---

## 📂 Project Structure

*   [rag_unsloth_4bit.ipynb](file:///e:/genAi_internship_task3/rag_unsloth_4bit.ipynb): Self-contained Jupyter Notebook optimized for Google Colab with rich commentary, step-by-step code blocks, memory monitoring, and multiple verification queries.
*   [rag_pipeline.py](file:///e:/genAi_internship_task3/rag_pipeline.py): Modular Python module implementing the RAG classes (`DocumentProcessor`, `VectorIndex`, and `RAGGenerator`) with CLI compatibility and graceful CPU fallbacks.
*   [sample_docs/](file:///e:/genAi_internship_task3/sample_docs/): Domain knowledge base files used to anchor generated answers.
    *   `unsloth_optimization.txt`: Custom Triton kernel optimizations and backpropagation design.
    *   `dynamic_quantization.txt`: Explanations of NF4 double quantization and outlier preservation.
    *   `rag_fundamentals.txt`: Grounding pipelines, similarity formulas, and context integration.
*   [requirements.txt](file:///e:/genAi_internship_task3/requirements.txt): Python dependencies for local environments.

---

## ⚡ Dynamic 4-bit Quantization Mechanics

A standard 8B parameter model (in 16-bit float) requires approximately **16 GB of VRAM** for weights alone, placing it out of range for standard consumer GPUs or free cloud tiers.

Unsloth's dynamic 4-bit quantization leverages **NormalFloat4 (NF4)** and **double quantization**:
1.  **Block-wise Calibration:** Scaling factors are calculated locally for groups of weights (e.g., block size 64) rather than globally.
2.  **Double Quantization:** The scaling constants themselves are quantized to 8-bit, saving an additional ~0.37 bits/parameter.
3.  **Outlier Protection:** Weight parameters that fall outside standard distributions (which are key to preservation of reasoning capacity) are dynamically retained at higher FP16 precision.
4.  **VRAM Footprint:** Fits the model in **~5.5 GB of VRAM**, allowing the remainder of the T4 GPU's 15 GB VRAM to be allocated to longer context sizes and large inference batches.

---

## 🚀 Usage Instructions

### Option 1: Running in Google Colab (Recommended)

1.  Open [Google Colab](https://colab.research.google.com/).
2.  Select **Upload Notebook** and upload the [rag_unsloth_4bit.ipynb](file:///e:/genAi_internship_task3/rag_unsloth_4bit.ipynb) file.
3.  Change runtime type: Go to **Runtime > Change runtime type** and select **T4 GPU** (under Hardware Accelerator).
4.  Select **Runtime > Run All**.
5.  The notebook will automatically download the documents, configure the FAISS retriever, load the dynamic 4-bit model, run sample tests, and output GPU VRAM usage at each step.

### Option 2: Running Locally (Dry Run / CPU Verification)

You can run the Python script locally to test the RAG logic, document parsing, and FAISS indexing. If you do not have a CUDA-compatible GPU, the generator automatically falls back to a **Mock Generator Mode** displaying simulated grounded outputs.

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Execute the CLI runner:
    ```bash
    python rag_pipeline.py --docs-dir sample_docs --query "Explain how Unsloth dynamic quantization saves VRAM."
    ```

To run the full model locally, ensure you have an NVIDIA GPU (compute capability 7.0+) with CUDA configured, then run:
```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps xformers trl peft accelerate bitsandbytes
python rag_pipeline.py
```
