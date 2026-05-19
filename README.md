# 🎯 AI-Powered B2B Lead Generation Agent

A next-generation B2B lead generation agent built on top of **Streamlit** and powered by the **Qwen Large Language Model** suite. The agent features an intelligent multi-query expansion engine, a highly optimized **3-stage validation pipeline**, generic company name sanitization, and a robust continuous refill mechanism to reliably secure target lead counts with high-fidelity, verified prospects.

---

## 🚀 How It Works

```mermaid
graph TD
    A[User Request] --> B[Search Specification Normalizer]
    B --> C[Multi-Query Search Engine]
    C --> D[Stage 1: broad filter & classification]
    D -->|Deterministic Accept| E[Stage 2: Shortlist Pool]
    D -->|Uncertain for AI| E
    E --> F[Stage 3: Final Verification Qwen 397B]
    F -->|Verify Target Count| G{Target Met?}
    G -->|Yes| H[Generate High-Fidelity Table UI]
    G -->|No| I[Continuous Refill Loop]
    I -->|Deterministic & AI Batches| F
```

1. **Intelligent Normalization:** The user types a simple search request (e.g. `find 20 software companies`). The agent automatically sanitizes and expands it into a target location (defaulting to India), industrial criteria, and a structured search specification.
2. **Multi-Query Web Sourcing:** Generates multiple high-intent search queries and crawls DuckDuckGo to harvest unique candidate websites, bypassing third-party directories or job sites.
3. **Stage 1 (Broad Filter):** Performs high-performance deterministic and regex-based checks to classify candidates into three buckets: *Deterministic Accept*, *Uncertain for AI*, and *Deterministic Reject*.
4. **Stage 2 (Shortlist):** Automatically shortlists deterministic candidates and uses a strict, cost-effective Qwen validation prompt with automatic JSON recovery on uncertain candidates.
5. **Stage 3 (Strict Final Verification):** Leverages Qwen-3.5-397B to rigorously qualify the top candidates and assign a fit score and actionable B2B recommendations.
6. **Continuous Refill Loop:** If the final verified lead count is below the user's target $N$, a batch refill pipeline runs automatically. It pulls remaining deterministic and uncertain candidates until the target lead count is fulfilled or candidates are exhausted.
7. **Premium Custom Dashboard:** Renders qualified leads in a sleek, custom HTML table complete with responsive spacing, HSL chip badges, and ellipsis previews.

---

## ✨ Features

- 🧠 **Search Query Normalizer:** Converts simple prompts into rich search specifications (e.g. extracts categories, locations, target counts).
- 🏆 **3-Stage B2B pipeline:** Ensures premium lead quality through deterministic and deep reasoning checks.
- 🔄 **Verification Refill Mechanism:** Dynamically refills the verified lead queue in batches of 5 to guarantee the target lead count.
- 📛 **Generic Name Sanitization:** Automatically flags and fixes generic company names (e.g. extracting `Web India` or `Techzot` directly from domains).
- 📊 **Detailed Metrics Panel:** Real-time analytics showing search volume, deterministic filter rates, AI API usage, and refill statistics.
- 🎨 **SaaS-Grade UI:** Renders a gorgeous, custom compact dashboard with tag badges and smooth preview triggers.

---

## 🛠 Tech Stack

- **Framework:** [Streamlit](https://streamlit.io/)
- **LLM API Provider:** Qwen (NVIDIA / OpenAI compatible endpoint)
- **Web Crawling:** DuckDuckGo Search API (`duckduckgo-search`)
- **Environment Management:** `python-dotenv`
- **Data Engineering:** `pandas`, `beautifulsoup4`, `requests`
- **Styling:** CSS3, Vanilla HSL palettes

---

## 📋 Required Environment Variables

Keep your API credentials secure. The project expects a `.env` file in the root directory (do not commit this file to GitHub!):

```env
QWEN_API_KEY=YOUR_QWEN_API_KEY_HERE
QWEN_BASE_URL=https://integrate.api.nvidia.com/v1
GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY_HERE
GOOGLE_CSE_ID=YOUR_GOOGLE_CSE_ID_HERE
```

*Note: Streamlit also allows you to configure these credentials directly within the application's sidebar.*

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.9+ installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/Kathi-vel0/ai-powered-b2b-lead-generator.git
cd ai-powered-b2b-lead-generator
```

### 2. Set Up a Virtual Environment
```bash
# Create environment
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Create the Environment File
Create a `.env` file in the root folder from the example template:
```bash
cp .env.example .env
```
Fill in your API keys in the newly created `.env` file.

### 5. Run the Application
```bash
python -m streamlit run app.py
```

---

## ⚠️ Important Security Notice
Never commit your `.env` or any files containing private keys to public Git repositories. The project comes pre-configured with a `.gitignore` to prevent leaks of:
- `.env` files
- `venv/` directories
- `__pycache__/` and build artifacts
- Streamlit secrets (`.streamlit/secrets.toml`)

---

## 🤝 GitHub Portfolio Friendly
This agent showcases state-of-the-art software engineering concepts ideal for B2B tech portfolios:
- **Resilient AI Pipelines:** Handling intermittent JSON schema failures with automated retry prompts.
- **Cost-Optimized Architecture:** Mixing cheap deterministic pre-filtering with powerful LLMs (Qwen 397B) only when necessary.
- **Self-Healing Iterative Loops:** Continuous queue refilling algorithms to ensure predictable application outputs.
- **Polished Custom UIs:** Custom markup rendering inside Streamlit to achieve sleek layouts beyond default platform limitations.

---

*Made with ❤️ for modern sales and marketing teams.*
