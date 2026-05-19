import os
import json
import re
import time
import requests
import streamlit as st
from urllib.parse import urlparse
from dotenv import load_dotenv
from duckduckgo_search import DDGS

load_dotenv()

st.set_page_config(
    page_title="AI Lead Generation Agent",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 AI-Powered B2B Lead Generation Agent")
st.caption("External company discovery using DuckDuckGo Search + Qwen lead qualification")

# =========================
# API KEYS
# =========================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID", "")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "https://integrate.api.nvidia.com/v1")
FAST_VALIDATION_MODEL = "qwen/qwen3-next-80b-a3b-instruct"
FINAL_VALIDATION_MODEL = "qwen/qwen3.5-397b-a17b"
FINAL_397B_CANDIDATE_LIMIT = 10

with st.sidebar:
    st.header("API Configuration")

    google_api_key = st.text_input(
        "Google API Key (Optional)",
        value=GOOGLE_API_KEY,
        type="password",
        help="No longer required for search. Keeping for backward compatibility."
    )

    google_cse_id = st.text_input(
        "Google CSE ID (Optional)",
        value=GOOGLE_CSE_ID,
        type="password",
        help="No longer required for search. Keeping for backward compatibility."
    )

    qwen_api_key = st.text_input(
        "Qwen API Key",
        value=QWEN_API_KEY,
        type="password"
    )

    qwen_base_url = st.text_input(
        "Qwen Base URL",
        value=QWEN_BASE_URL
    )

    fast_model = st.text_input(
        "Fast Validation Model",
        value=FAST_VALIDATION_MODEL
    )

    final_model = st.text_input(
        "Final Validation Model",
        value=FINAL_VALIDATION_MODEL
    )

    st.divider()

    st.markdown("""
    ### How it works
    1. User enters lead requirement  
    2. DuckDuckGo Search fetches external company data  
    3. Qwen qualifies and scores each company  
    4. Results are displayed as structured leads  
    """)


# =========================
# HELPERS
# =========================


BAD_DOMAINS = {
    "wikipedia.org", "britannica.com", "screener.in", "zaubacorp.com", "tofler.in",
    "thecompanycheck.com", "ambitionbox.com", "glassdoor.co.in", "glassdoor.com",
    "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "indiamart.com", "tradeindia.com", "justdial.com", "sulekha.com",
    "exportersindia.com", "naukri.com", "indeed.com", "timesjobs.com",
    "alibaba.com", "aliexpress.com", "amazon.in", "amazon.com", "flipkart.com",
    "snapdeal.com", "ebay.com", "ebay.in", "made-in-china.com", "pindia.com",
    "yellowpages.com", "yelp.com", "crunchbase.com", "zoominfo.com",
    "apollo.io", "lusha.com", "rocketreach.co", "hunter.io",
    "manta.com", "dnb.com", "bloomberg.com", "reuters.com", "forbes.com",
    "economictimes.indiatimes.com", "moneycontrol.com", "business-standard.com",
    "ndtv.com", "indiatoday.in", "indianexpress.com", "thehindu.com",
    "youtube.com", "vimeo.com", "pinterest.com", "quora.com", "reddit.com",
    "medium.com", "blogspot.com", "wordpress.com", "tumblr.com",
    "acma.in", "autocomponentsindia.com", "oxyzo.in", "seorankone1.com",
    "activeyounews.com", "apt-newschannel.com", "byrdr.com", "herwigsgaragesale.com",
    "trucks-gvd.com", "clutch.co", "goodfirms.co", "signalhire.com"
}

BAD_TITLE_KEYWORDS = [
    "list of",
    "top ",
    "best ",
    "companies in",
    "manufacturers in",
    "suppliers in",
    "directory",
    "market",
    "industry overview",
    "history",
    "definition",
    "wikipedia",
    "blog",
    "news",
    "article",
    "magazine",
    "association",
    "home",
    "login",
    "contact us"
]

GOOD_COMPANY_HINTS = [
    "private limited",
    "pvt ltd",
    "limited",
    "ltd",
    "group",
    "industries",
    "manufacturing",
    "components",
    "automotive",
    "auto",
    "engineering",
    "motors",
    "systems",
    "technologies",
    "solutions"
]

def safe_text(value):
    if value is None:
        return ""
    return str(value).strip()


def get_domain(url):
    try:
        domain = urlparse(str(url)).netloc.lower().strip()
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""

def is_bad_domain(url):
    domain = get_domain(url)
    if not domain:
        return True

    for bad in BAD_DOMAINS:
        if domain == bad or domain.endswith("." + bad):
            return True

    return False

def looks_like_blog_or_directory(title, url, snippet=""):
    text = f"{title} {url} {snippet}".lower()

    if "/blog" in text or "/news" in text or "/article" in text or "/tag/" in text:
        return True

    for kw in BAD_TITLE_KEYWORDS:
        if kw in text:
            return True

    return False

def is_generic_lead_title(title, snippet):
    """
    Returns True if title/snippet looks like a search phrase, event, job, blog, 
    article, directory, association, or listing instead of a company.
    """
    text = f"{title} {snippet}".lower()
    
    generic_phrases = [
        "near me", "nearby", "best", "top", "list", "price", "dealer", "supplier", "suppliers",
        "manufacturer near me", "manufacturers near me", "company near me", "companies near me",
        "in chennai", "in tamil nadu", "business for sale", "for sale", "show", "expo", "event",
        "summit", "conference", "job", "jobs", "career", "careers", "walkin", "walk-in",
        "interview", "hiring", "vacancy", "directory", "listing", "article", "blog", "news",
        "association"
    ]
    
    for phrase in generic_phrases:
        if phrase in text:
            return True
            
    return False


def extract_target_lead_count(user_query):
    """
    Extract requested lead count from the user query.
    Example: "find 5 companies" -> 5
    """
    # Look for patterns like "5 leads", "top 10", "15 companies"
    matches = re.findall(r'(?:top\s+)?(\d+)\s*(?:leads|companies|manufacturers|suppliers|results|firms|businesses|firms|targets)?', user_query.lower())
    if matches:
        for m in matches:
            count = int(m)
            if 1 <= count <= 50:
                return count
    return None


def classify_website_type(url, company_name, title, snippet):
    """
    Classify the search result URL into a specific website type.
    """
    url_lower = str(url).lower()
    text = f"{title} {snippet} {url}".lower()
    domain = get_domain(url)
    
    # 1. Social Media Rejection
    social_domains = ["facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "youtube.com", "tiktok.com", "pinterest.com"]
    if any(sd in domain for sd in social_domains):
        return "social_media"
    
    # 2. Directory / Marketplace Rejection
    directory_domains = ["indiamart.com", "tradeindia.com", "justdial.com", "sulekha.com", "exportersindia.com", "yellowpages", "indiamart", "zaubacorp.com", "tofler.in"]
    if any(dd in domain for dd in directory_domains) or "directory" in text:
        return "directory_or_marketplace"
    
    # 3. Article / News / Source Rejection
    article_keywords = ["article", "news", "press-release", "pressrelease", "blog", "story", "magazine", "publication", "/doc/", "/resources/", "/insights/"]
    article_domains = ["plasticsnet.com", "manufacturingtodayindia.com", "thehindubusinessline.com", "business-standard.com", "economictimes.indiatimes.com", "timesofindia.indiatimes.com", "industrytoday.com", "industrialautomationindia.in"]
    
    if any(ak in url_lower for ak in article_keywords) or any(ad in domain for ad in article_domains):
        return "article_or_news"
        
    # 4. Job / Career Rejection
    job_keywords = ["job", "jobs", "career", "careers", "hiring", "vacancy", "walk-in"]
    if any(jk in url_lower for jk in job_keywords):
        return "job_or_career"
        
    # 5. Event / Expo Rejection
    event_keywords = ["event", "expo", "exhibition", "conference", "summit", "show"]
    if any(ek in text for ek in event_keywords):
        return "event_or_expo"
        
    # 6. Software Vendor Rejection
    software_keywords = ["erp software", "crm software", "software company", "software development"]
    if any(sk in text for sk in software_keywords):
        return "software_vendor"

    # 7. Official Company Website Check
    if not company_name:
        return "unknown"
        
    name_clean = re.sub(r'[^a-zA-Z0-9]', '', company_name).lower()
    domain_part = domain.split('.')[0]
    domain_clean = re.sub(r'[^a-zA-Z0-9]', '', domain_part).lower()
    
    if name_clean in domain_clean or domain_clean in name_clean or len(set(name_clean) & set(domain_clean)) > 4:
        path = urlparse(url).path
        if path in ["", "/", "/index.html", "/home"]:
            return "official_company_website"
        else:
            return "official_company_website_with_service_page"

    return "unknown"


def has_location_evidence(title, snippet, url, user_query):
    """
    If the user query contains a location (e.g., Chennai), require evidence
    of that location in the search result data.
    """
    query_lower = user_query.lower()
    text = f"{title} {snippet} {url}".lower()
    
    if "chennai" in query_lower:
        if any(kw in text for kw in ["chennai", "tamil nadu", "india"]):
            return True
        return False
        
    return True


def clean_company_name(title, url):
    """
    Standardize company name by stripping SEO clutter.
    If title is weak, derive name from domain.
    """
    if not title:
        title = ""
    
    name = str(title).strip()
    
    # Split using common separators
    separators = ["|", " - ", " – ", " — ", ",", ":", ";"]
    for sep in separators:
        if sep in name:
            name = name.split(sep)[0].strip()
    
    # Remove weak prefixes/phrases
    generic_words = [
        "welcome to", "official website of", "home", "about us", "contact us", 
        "products", "services", "engineering services", "auto components", 
        "automobile components", "manufacturers", "suppliers", "near me", "best", 
        "top", "list", "automotive r&d"
    ]
    
    name_lower = name.lower()
    for word in generic_words:
        if name_lower.startswith(word):
            name = name[len(word):].strip()
            name_lower = name.lower()
        elif name_lower.endswith(word):
            name = name[:-len(word)].strip()
            name_lower = name.lower()
            
    # Remove location words only if they are trailing descriptors
    locations = ["chennai", "tamil nadu", "india"]
    for loc in locations:
        if name_lower.endswith(loc):
             name = name[:-len(loc)].strip()
             name_lower = name.lower()
    
    # Clean up any leftover punctuation at ends
    name = name.strip(" ,.-–—:|;")

    # If still empty or too generic, use domain
    is_too_generic = any(name.lower() == g for g in generic_words)
    if not name or len(name) < 3 or is_too_generic:
        domain = get_domain(url)
        if domain:
            name = domain.split(".")[0]
            name = name.replace("-", " ").replace("_", " ")
            name = name.title()
    else:
        name = name.title()
    
    return name[:80].strip()


def clean_company_name_from_title(title):
    return clean_company_name(title)

def is_strictly_valid_company_name(name, title=""):
    """
    Stricter validator for fallback leads to reject product names, 
    SEO titles, and generic phrases.
    """
    if not name:
        return False, "Empty company name"

    n = name.strip()
    n_lower = n.lower()
    t_lower = str(title).lower()

    if len(n_lower) < 3:
        return False, "Name too short"

    # Reject if it starts with numbers or common SEO phrases
    seo_prefixes = ["top 10", "best", "#1", "leading", "200 ton", "high speed", "automatic", "quality", "leading manufacturer"]
    if any(n_lower.startswith(p) for p in seo_prefixes):
        return False, f"Starts with SEO prefix: {n[:15]}"

    # Product/SEO words that suggest it's NOT a company name
    product_words = [
        "machine", "price", "cost", "supplier list", "near me", "service", 
        "services", "article", "blog", "news", "guide", "what is", "how to",
        "moulding machine", "injection machine", "cnc machine", "press machine"
    ]
    if any(re.search(r'\b' + re.escape(word) + r'\b', n_lower) for word in product_words):
        # Allow if it also has a strong business suffix
        business_suffixes = ["pvt ltd", "private limited", "llp", "ltd", "limited", "industries", "engineering", "plastics", "moulds", "components", "technologies", "enterprises", "solutions", "systems"]
        if not any(suffix in n_lower for suffix in business_suffixes):
            return False, "Contains product keywords without business suffix"

    # Reject if it's too long (likely a product description)
    word_count = len(n.split())
    if word_count > 6:
        # Check for business suffix
        business_suffixes = ["pvt ltd", "private limited", "llp", "ltd", "limited", "industries", "engineering", "plastics", "moulds", "components", "technologies", "enterprises"]
        if not any(suffix in n_lower for suffix in business_suffixes):
             return False, "Title too long/descriptive for a company"

    return True, "Valid"

def has_company_hint(title, snippet, url):
    text = f"{title} {snippet} {url}".lower()

    for hint in GOOD_COMPANY_HINTS:
        if hint in text:
            return True

    return False

def repair_json_text(text):
    if not text:
        return None

    text = str(text).strip()

    # Remove markdown code fences if present
    text = text.replace("```json", "").replace("```", "").strip()

    # Extract only the JSON object portion
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    # Convert smart quotes to normal quotes
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")

    # Fix unquoted keys after { or ,
    # Example: decision_maker_role:"Operations Head"
    text = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)', r'\1"\2"\3', text)

    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)

    return text


def extract_text_from_qwen_response(response_json):
    """
    Handles NVIDIA/OpenAI-compatible Qwen responses safely.
    Qwen may return useful text in:
    - choices[0].message.content
    - choices[0].message.reasoning_content
    - choices[0].text
    - output
    - content
    """
    try:
        if not isinstance(response_json, dict):
            return ""

        choices = response_json.get("choices", [])
        if isinstance(choices, list) and choices:
            first = choices[0]

            if isinstance(first, dict):
                message = first.get("message", {})

                if isinstance(message, dict):
                    content = message.get("content", "")
                    reasoning_content = message.get("reasoning_content", "")

                    if isinstance(content, str) and content.strip():
                        return content.strip()

                    if isinstance(reasoning_content, str) and reasoning_content.strip():
                        return reasoning_content.strip()

                text = first.get("text", "")
                if isinstance(text, str) and text.strip():
                    return text.strip()

        output = response_json.get("output", "")
        if isinstance(output, str) and output.strip():
            return output.strip()

        content = response_json.get("content", "")
        if isinstance(content, str) and content.strip():
            return content.strip()

        return ""
    except Exception:
        return ""


def repair_common_json_issues(text):
    """
    Light repair only.
    Do not over-modify.
    Handles common Qwen mistakes:
    - markdown fences
    - trailing commas
    - smart quotes
    """
    if not text:
        return ""

    cleaned = str(text).strip()

    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("’", "'")

    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```\s*", "", cleaned).strip()
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    cleaned = re.sub(r",\s*}", "}", cleaned)
    cleaned = re.sub(r",\s*]", "]", cleaned)

    return cleaned


def extract_json(text):
    import json
    import re
    
    if not text:
        return None
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
        
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def fallback_qualify_lead(result, user_query):
    """
    Fallback qualification used when Qwen technically fails (timeout/API error).
    """
    if not isinstance(result, dict):
        return {
            "valid": False,
            "company_name": "",
            "verification_reason": "Rejected: Invalid search result object.",
            "verification": "Fallback"
        }

    title = result.get("title", "") or ""
    snippet = result.get("snippet", "") or ""
    link = result.get("link", "") or ""
    
    if not link.startswith("http"):
        return {
            "valid": False,
            "company_name": "",
            "verification_reason": "Rejected by fallback: invalid URL.",
            "verification": "Fallback"
        }

    domain = get_domain(link)
    text = f"{title} {snippet} {link}".lower()
    
    # Path rejection
    try:
        parsed_url = urlparse(link)
        path = parsed_url.path.lower()
        blocked_paths = [
            "/discover", "/search", "/tag", "/hashtag", "/posts", "/videos", 
            "/reels", "/shorts", "/watch", "/capabilities", "/services", 
            "/products", "/blog", "/article", "/news", "/events", "/jobs", "/careers",
            "/doc/", "/resources/", "/insights/"
        ]
        if any(p in path for p in blocked_paths):
            return {
                "valid": False,
                "company_name": "",
                "website": link,
                "verification_reason": "Rejected: URL path indicates article/news/discovery page.",
                "verification": "Fallback"
            }
    except Exception:
        pass

    if is_generic_lead_title(title, snippet):
        return {
            "valid": False,
            "company_name": "",
            "verification_reason": "Rejected by fallback: generic SEO/listing title.",
            "verification": "Fallback"
        }

    # Blocked domains
    blocked_domains = [
        "indiamart.com", "justdial.com", "tradeindia.com", "sulekha.com",
        "exportersindia.com", "yellowpages", "kompass", "ambitionbox.com",
        "glassdoor", "linkedin.com", "naukri.com", "indeed.com",
        "timesjobs.com", "foundit.in", "monsterindia.com", "eventbrite",
        "10times.com", "allevents.in", "wikipedia.org", "facebook.com",
        "instagram.com", "youtube.com", "tiktok.com", "pinterest.com",
        "x.com", "twitter.com", "reddit.com", "quora.com", "medium.com",
        "plasticsnet.com", "industrytoday.com", "cloudfront.net"
    ]
    
    if any(blocked in domain or blocked in link.lower() for blocked in blocked_domains):
        return {
            "valid": False,
            "company_name": "",
            "website": link,
            "verification_reason": f"Rejected: Blocked domain/platform ({domain}).",
            "verification": "Fallback"
        }

    # Strong name validation
    company_name = clean_company_name(title, link)
    is_valid_name, name_reason = is_strictly_valid_company_name(company_name, title)
    
    if not is_valid_name:
        return {
            "valid": False,
            "company_name": company_name,
            "verification_reason": f"Rejected by fallback name validator: {name_reason}",
            "verification": "Fallback"
        }

    # Acceptance keywords - industrial/manufacturing focus
    acceptance_keywords = [
        "automotive components", "auto components", "precision engineering",
        "cnc machining", "sheet metal", "plastic moulding", "injection moulding",
        "press components", "forging", "casting", "fabrication", "industrial components",
        "manufacturer", "manufacturing", "factory", "plant", "production",
        "distributor", "supplier", "components", "engineering", "industrial"
    ]

    if any(word in text for word in acceptance_keywords):
        w_type = classify_website_type(link, company_name, title, snippet)
        
        if w_type not in ["official_company_website", "official_company_website_with_service_page"]:
             return {
                "valid": False,
                "company_name": company_name,
                "website": link,
                "verification_reason": f"Rejected by fallback: Classified as {w_type.replace('_', ' ')} instead of official website.",
                "verification": "Fallback"
             }
    
    # 3 Mandatory Checks Heuristic
    has_clear_company_name = len(title) > 5 and not any(x in title.lower() for x in ["best", "top 10", "list of", "directory"])
    is_official_website = domain and domain not in ["indiamart.com", "justdial.com", "facebook.com", "linkedin.com"]
    content_matches_requested_industry = any(x in text for x in ["mould", "injection", "cnc", "plastic", "manufacturer", "factory", "precision"])
    content_matches_requested_location = any(x in text for x in ["chennai", "tamil nadu", "india"])
    is_third_party_directory = "indiamart" in domain or "justdial" in domain or "directory" in text
    
    mandatory_passed = has_clear_company_name and is_official_website and content_matches_requested_industry and content_matches_requested_location and not is_third_party_directory
    
    if mandatory_passed:
        # Vary fallback score slightly: 80-85
        fit_score = 80
        if "manufacturer" in text or "mould" in text:
            fit_score += 3
        if "chennai" in text or "tamil nadu" in text:
            fit_score += 2
            
        company_name = clean_company_name(title, link)
        return {
            "valid": True,
            "company_name": company_name,
            "website": link,
            "industry": "Manufacturing (Heuristic)",
            "location": "Location (Heuristic)",
            "fit_score": fit_score,
            "fit_category": "Medium",
            "has_clear_company_name": has_clear_company_name,
            "is_real_company": True,
            "is_official_website": is_official_website,
            "company_website_match": True,
            "content_matches_requested_industry": content_matches_requested_industry,
            "content_matches_requested_location": content_matches_requested_location,
            "is_third_party_directory": is_third_party_directory,
            "mandatory_checks_passed": True,
            "is_qualified_lead": True,
            "reason": f"Passed heuristic validation with score {fit_score}.",
            "verification": "Fallback"
        }

    return {
        "valid": False,
        "mandatory_checks_passed": False,
        "is_qualified_lead": False,
        "verification_reason": "Rejected: Failed mandatory checks in fallback heuristic.",
        "verification": "Fallback"
    }


def normalize_lead(lead, result_metadata=None):
    """
    Normalizes lead data, fixes casing, removes duplicates, 
    and infers missing industry/category if possible.
    """
    if not isinstance(lead, dict):
        return lead

    # 1. Name Cleaning
    name = str(lead.get("company_name", "") or "").strip()
    if " - " in name:
        name = name.split(" - ")[-1].strip()
    if name.isupper() or name.islower():
        name = name.title()
    lead["company_name"] = name

    # 2. Field Normalization (Remove N/A)
    for field in ["industry", "location", "possible_use_case", "decision_maker_role", "reason"]:
        val = str(lead.get(field, "") or "").strip()
        if val.upper() in ["N/A", "NONE", "UNKNOWN", "NULL", "UNDEFINED", ""]:
            lead[field] = ""
        else:
            lead[field] = val

    # 3. Industry & Language Refinement
    reason = lead.get("reason", "")
    # Safety replacements for B2B language
    replacements = {
        "strictly requires": "likely to benefit from",
        "inherently requires": "may require",
        "definitely needs": "appears to be a suitable target for",
        "must have": "could benefit from",
        "is required": "is recommended"
    }
    for old, new in replacements.items():
        reason = reason.replace(old, new)
    lead["reason"] = reason

    # Industry Inference
    industry = lead.get("industry", "")
    if not industry and result_metadata:
        text = f"{result_metadata.get('title', '')} {result_metadata.get('snippet', '')}".lower()
        if "plastic injection moulding" in text or "injection molding" in text:
            lead["industry"] = "Plastic Injection Moulding"
        elif "cnc mould" in text or "mould manufacturing" in text:
            lead["industry"] = "CNC Mould Manufacturing"
        elif "automotive components" in text:
            lead["industry"] = "Automotive Components"
        elif "manufacturer" in text:
            lead["industry"] = "Industrial Manufacturing"

    # 4. Confidence & Internal Fields
    website = lead.get("website", "") or (result_metadata.get("link") if result_metadata else "")
    domain = get_domain(website)
    
    lead["official_website_confidence"] = "High" if domain and "." in domain else "Low"
    lead["website_source_type"] = "Official Website" if lead.get("is_qualified_lead") else "Unknown"
    lead["domain_matches_company"] = True if domain and lead["company_name"].lower().replace(" ", "") in domain.lower() else False
    lead["website_reachable_if_checked"] = "not_checked"

    # 5. Scoring Alignment (High Quality Only)
    try:
        score = int(lead.get("fit_score", 0))
    except:
        score = 0

    # Cap at 98 for realism
    if score > 98: score = 98
    lead["fit_score"] = score
    
    # Categories for leads that passed 85+ threshold
    if score >= 95: lead["fit_category"] = "High (Elite)"
    elif score >= 90: lead["fit_category"] = "High"
    else: lead["fit_category"] = "Medium"

    return lead


def final_quality_filter(lead):
    """
    Strict final filter for completeness and quality based on 3 mandatory checks.
    """
    if not isinstance(lead, dict):
        return False, "Not a valid lead object"

    # 1. Critical Field Check (Company Name, Website)
    company_name = str(lead.get("company_name", "") or "").strip()
    website = str(lead.get("website", "") or "").strip()

    if not company_name or len(company_name) < 3:
        return False, "Missing company name"
    if not website.startswith("http"):
        return False, "Not official website (Invalid URL)"

    # 2. Mandatory Logic Check (From AI Response)
    if lead.get("mandatory_checks_passed") is False:
        return False, lead.get("reject_reason", "Mandatory checks failed")

    if not lead.get("has_clear_company_name"):
        return False, "Company not real or unclear"
    if not lead.get("is_real_company"):
        return False, "Company not real or unclear"
    if not lead.get("is_official_website"):
        return False, "Not official website"
    if lead.get("is_third_party_directory") is True:
        return False, "Third-party directory"
    if not lead.get("content_matches_requested_industry"):
        return False, "Industry mismatch"
    if not lead.get("content_matches_requested_location"):
        return False, "Location mismatch"
    if lead.get("company_website_match") is False:
        return False, "Website/company mismatch"

    # 3. Score Enforcement
    try:
        score = int(lead.get("fit_score", 0))
    except:
        score = 0

    if score < 85:
        return False, f"Low fit score ({score}/100)"

    return True, "Passed"


def extract_qwen_content(data):
    try:
        choice = data.get("choices", [{}])[0]
        message = choice.get("message", {})

        if isinstance(message, dict):
            # NVIDIA/Qwen sometimes returns output here
            reasoning_content = message.get("reasoning_content")
            if reasoning_content:
                return reasoning_content

            # Standard OpenAI-compatible response
            content = message.get("content")
            if content:
                return content

            # Some APIs return content as a list
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get("text"):
                            parts.append(item.get("text"))
                        elif item.get("content"):
                            parts.append(item.get("content"))
                    elif isinstance(item, str):
                        parts.append(item)
                if parts:
                    return "\n".join(parts)

        # Some APIs return text directly
        text = choice.get("text")
        if text:
            return text

        # Some streaming-style responses return delta
        delta = choice.get("delta", {})
        if isinstance(delta, dict):
            delta_content = delta.get("content") or delta.get("reasoning_content")
            if delta_content:
                return delta_content

        return None

    except Exception:
        return None


def fetch_page_text(url, timeout=8, max_chars=3500, must_have=None):
    """Fetch and extract visible text from a webpage safely."""
    from bs4 import BeautifulSoup
    if must_have is None:
        must_have = []
        
    try:
        if not url or not url.startswith("http"):
            return ""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"}
        res = requests.get(url, headers=headers, timeout=timeout)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            for element in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
                element.extract()
                
            meta = soup.find('meta', attrs={'name': 'description'})
            meta_desc = meta['content'] if meta else ""
            title = soup.title.string if soup.title else ""
            
            text = soup.get_text(separator=' ')
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            cleaned_text = ' '.join(chunk for chunk in chunks if chunk)
            
            combined = f"Title: {title}\nMeta: {meta_desc}\nText: {cleaned_text}"
            return combined[:max_chars]
        return ""
    except Exception:
        return ""



def normalize_user_lead_request(user_query: str) -> dict:
    """
    Automatically expand short queries into a detailed B2B search specification.
    """
    q_lower = user_query.lower()
    
    # 1. Target Count (default to 20)
    target_count = extract_target_lead_count(user_query) or 20
    
    # 2. Location (default to India if missing)
    location = ""
    if "chennai" in q_lower:
        location = "Chennai"
    elif "tamil nadu" in q_lower or re.search(r'\btn\b', q_lower):
        location = "Tamil Nadu"
    elif "bangalore" in q_lower or "bengaluru" in q_lower:
        location = "Bengaluru"
    elif "mumbai" in q_lower:
        location = "Mumbai"
    elif "delhi" in q_lower or "new delhi" in q_lower:
        location = "Delhi"
    elif "hyderabad" in q_lower:
        location = "Hyderabad"
    elif "pune" in q_lower:
        location = "Pune"
    elif "coimbatore" in q_lower:
        location = "Coimbatore"
    elif "madurai" in q_lower:
        location = "Madurai"
    elif "india" in q_lower:
        location = "India"
    else:
        location = "India"
        
    # 3. Industry Classification
    software_keywords = [
        "software", "it", "saas", "erp", "crm", "ai", "cloud",
        "web development", "mobile app", "automation", "cybersecurity",
        "devops", "data analytics", "technology", "tech"
    ]
    
    is_software_it = False
    for term in software_keywords:
        if term == "it":
            if re.search(r"\bit\b", q_lower) or "it company" in q_lower or "it services" in q_lower or "it consulting" in q_lower:
                is_software_it = True
                break
        elif term in q_lower:
            is_software_it = True
            break
            
    if is_software_it:
        industry = "B2B software and IT services"
        accepted_categories = [
            "software development", "custom software", "web development", "website development",
            "mobile app development", "mobile application development", "SaaS", "ERP", "CRM",
            "cloud services", "AI/ML", "automation software", "cybersecurity", "DevOps",
            "data analytics", "digital transformation", "IT consulting", "IT services"
        ]
        rejected_categories = [
            "directories", "listing pages", "review pages", "job portals", "blogs", "news sites",
            "social media pages", "training institutes", "colleges", "marketplaces", "travel/tour sites",
            "election/government sites", "insurance sites", "hospitals", "hotels",
            "manufacturing-only companies", "automotive parts", "CNC", "plastic moulding",
            "injection moulding", "machine tools"
        ]
    else:
        # Fallback to manufacturing
        if "plastic" in q_lower or "mould" in q_lower:
            industry = "plastic injection moulding"
        elif "cnc" in q_lower:
            industry = "CNC mould manufacturing"
        elif "auto" in q_lower:
            industry = "automotive components"
        else:
            industry = "manufacturing"
            
        accepted_categories = [industry]
        rejected_categories = [
            "directories", "listing pages", "review pages", "job portals", "blogs", "news sites",
            "social media pages", "training institutes", "colleges", "marketplaces"
        ]
        
    # Generate targeted search queries
    if is_software_it:
        if location in ["Chennai", "Tamil Nadu"]:
            search_queries = [
                f"software development company Chennai official website",
                f"IT services company Chennai official website",
                f"SaaS company Chennai official website",
                f"ERP software company Chennai official website",
                f"CRM software company Chennai official website",
                f"cloud services company Chennai official website",
                f"mobile app development company Chennai official website",
                f"web development company Chennai official website",
                f"AI software company Chennai official website",
                f"cybersecurity company Chennai official website",
                f"DevOps services company Chennai official website",
                f"custom software development company Tamil Nadu official website",
                f"enterprise software company Tamil Nadu official website",
                f"B2B software company Chennai official website"
            ]
        else:
            search_queries = [
                f"software development company {location} official website",
                f"IT services company {location} official website",
                f"SaaS company {location} official website",
                f"ERP software company {location} official website",
                f"CRM software company {location} official website",
                f"cloud services company {location} official website",
                f"mobile app development company {location} official website",
                f"web development company {location} official website",
                f"AI software company {location} official website",
                f"cybersecurity company {location} official website",
                f"DevOps services company {location} official website",
                f"custom software development company {location} official website",
                f"enterprise software company {location} official website",
                f"B2B software company {location} official website"
            ]
    else:
        search_queries = [
            f"{industry} company {location} official website",
            f"{industry} manufacturer {location} official website",
            f"{industry} manufacturer {location} contact",
            f"site:.in {location} {industry} company",
            f"site:.com {location} {industry} manufacturer"
        ]
        
    # Update prompt for software/IT specifically
    if is_software_it:
        final_internal_prompt = f"Find official websites of real B2B software and IT service companies in {location}. "
    else:
        final_internal_prompt = f"Find official websites of real B2B {industry} companies in {location}. "
        
    final_internal_prompt += f"Accepted categories: {', '.join(accepted_categories)}. "
    final_internal_prompt += f"Strictly reject: {', '.join(rejected_categories)}."
    
    return {
        "target_count": target_count,
        "industry": industry,
        "location": location,
        "accepted_categories": accepted_categories,
        "rejected_categories": rejected_categories,
        "search_queries": search_queries,
        "final_internal_prompt": final_internal_prompt,
        "is_software_it": is_software_it,
        "original_query": user_query
    }


def parse_lead_request(user_query):
    """
    Parse the user request into structured parameters for multi-query generation.
    """
    norm = normalize_user_lead_request(user_query)
    
    # Map the keys to the expected parse_lead_request structure
    return {
        "target_leads": norm["target_count"],
        "industry_keywords": [norm["industry"]],
        "product_keywords": norm["accepted_categories"],
        "location": norm["location"],
        "nearby_locations": ["Coimbatore", "Madurai", "Hosur"] if norm["location"] in ["Chennai", "Tamil Nadu"] else [],
        "intent": "official_website",
        "is_software_it": norm["is_software_it"],
        "original_query": norm["final_internal_prompt"], # Detailed internal prompt for validation engines
        "actual_user_query": user_query,
        "normalized": norm
    }


def build_search_queries(parsed_request):
    """
    Generate focused DuckDuckGo search queries based on the parsed request.
    """
    if "normalized" in parsed_request:
        return parsed_request["normalized"]["search_queries"]
        
    p = parsed_request
    location = p["location"]
    
    queries = []
    
    if p.get("is_software_it"):
        queries.extend([
            f"software development company {location} official website",
            f"IT services company {location} official website",
            f"SaaS company {location} official website",
            f"ERP software company {location} official website",
            f"CRM software company {location} official website",
            f"AI software company {location} official website",
            f"automation software company {location} official website",
            f"cloud services company {location} official website",
            f"web development company {location} official website",
            f"mobile app development company {location} official website",
            f"software company Tamil Nadu official website",
            f"IT consulting company {location} official website",
            f"custom software development company {location} official website",
            f"enterprise software company {location} official website",
            f"B2B software company {location} official website"
        ])
    else:
        industry = p["industry_keywords"][0] if p["industry_keywords"] else "manufacturing"
        products = p["product_keywords"]
        
        queries.append(f"{industry} company {location} official website")
        queries.append(f"{industry} manufacturer {location} official website")
        queries.append(f"{industry} manufacturer {location} contact")
        
        if products:
            queries.append(f"{products[0]} manufacturer {location} official website")
            if len(products) > 1:
                queries.append(f"{products[1]} company {location} official website")
                
        queries.append(f"site:.in {location} {industry} company")
        queries.append(f"site:.com {location} {industry} manufacturer")
        
        if p["nearby_locations"]:
            # Add a few high-priority nearby areas
            for area in p["nearby_locations"][:4]:
                queries.append(f"{industry} company {area} official website")
                
        queries.append(f'"{industry}" company contact us {location}')
    
    return list(dict.fromkeys(queries[:15])) # Max unique queries


def is_valid_company_result(result):
    """
    Hard pre-filter with domain-level rejection.
    """
    title = safe_text(result.get("title"))
    link = safe_text(result.get("link"))
    snippet = safe_text(result.get("snippet"))

    if not title or not link:
        return False

    domain = get_domain(link)
    if not domain:
        return False

    text = f"{title} {snippet} {link}".lower()

    # Hard rejection domains/platforms
    hard_blocked = [
        "indiamart", "justdial", "tradeindia", "sulekha", "made-in-china",
        "alibaba", "exportersindia", "yellowpages", "zaubacorp", "tofler",
        "connect2india", "facebook", "instagram", "linkedin", "youtube",
        "tiktok", "pinterest", "amazon", "flipkart", "cloudfront", "wordpress",
        "blogspot", "medium", "news", "article", "career", "jobs", "event",
        "expo", "conference", "directory", "listing", "kompass", "ambitionbox",
        "glassdoor", "indeed", "naukri", "monster", "foundit", "timesjobs",
        "wikipedia", "pdf", "market-research", "report", "summit", "awards"
    ]
    
    if any(blocked in domain or blocked in link.lower() for blocked in hard_blocked):
        return False

    # Path/Pattern rejection
    blocked_patterns = [
        "/blog/", "/blogs/", "/news/", "/article/", "/articles/", "/press-release/",
        "/category/", "/tag/", "top 10", "top ten", "best companies", "list of companies",
        "list of manufacturers", "market report", "industry report", "wikipedia",
        "/job/", "/career/", "/hiring/", "/event/", "/summit/", "/expo/", "/conference/"
    ]

    if any(pattern in text for pattern in blocked_patterns):
        return False

    return True


def score_candidate(result, user_query):
    """
    Score candidate for relevance to ensure high-quality targets reach Qwen first.
    """
    title = result.get("title", "").lower()
    snippet = result.get("snippet", "").lower()
    url = result.get("link", "").lower()
    text = f"{title} {snippet} {url}"
    query_lower = user_query.lower()
    
    score = 0
    
    # 1. Official domain preference (Extremely strong for official websites)
    if any(url.endswith(ext) for ext in [".in", ".com", ".co.in", ".net"]):
        score += 30
    
    # 2. Homepage/Root preference (Most official websites are root domains)
    parsed = urlparse(url)
    if parsed.path in ["", "/", "/index.html", "/home"]:
        score += 40
    
    # 3. Location relevance
    locations = ["chennai", "tamil nadu", "ambattur", "guindy", "sriperumbudur", "oragadam", "kanchipuram", "hosur", "coimbatore", "erode", "tiruppur", "madurai"]
    if any(loc in text for loc in locations):
        score += 25
            
    # 4. Industry relevance
    industries = ["plastic injection moulding", "injection molding", "injection mould", "mould manufacturing", "mould maker", "cnc machining", "cnc mould", "tool room", "die mould", "plastic components", "automotive plastic components", "precision engineering", "manufacturer", "manufacturing", "company", "industries", "pvt ltd", "private limited"]
    if any(ind in text for ind in industries):
        score += 35
        
    # 5. Negative scoring for directory-like paths or informational pages
    if any(p in url for p in ["/company/", "/directory/", "/product/", "/services/", "/news/", "/blog/"]):
        score -= 20
        
    return score


def search_web(parsed_request, max_results=50):
    import time
    
    results = []
    seen_links = set()
    
    search_queries = build_search_queries(parsed_request)
    st.write(f"Generated {len(search_queries)} targeted search queries.")
    with st.expander("Show generated queries"):
        for sq in search_queries:
            st.write(f"- {sq}")

    progress_bar = st.progress(0)
    for i, search_query in enumerate(search_queries):
        st.write(f"🔍 Searching: `{search_query}`...")
        
        # Try newer ddgs package first
        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                ddg_results = ddgs.text(
                    search_query,
                    region="in-en",
                    safesearch="moderate",
                    max_results=15
                )

                for item in ddg_results:
                    title = (item.get("title") or "").strip()
                    link = (item.get("href") or item.get("url") or "").strip()
                    snippet = (item.get("body") or item.get("snippet") or "").strip()

                    if not title or not link:
                        continue

                    # Global link deduplication
                    if link in seen_links:
                        continue
                    seen_links.add(link)

                    results.append({
                        "title": title,
                        "link": link,
                        "snippet": snippet,
                        "query_source": search_query
                    })

            time.sleep(0.5) # Reduced delay for multi-query

        except Exception as e:
            # Fallback to old duckduckgo_search package
            try:
                from duckduckgo_search import DDGS as OldDDGS
                with OldDDGS() as ddgs:
                    ddg_results = ddgs.text(
                        search_query,
                        region="in-en",
                        safesearch="moderate",
                        max_results=15
                    )

                    for item in ddg_results:
                        title = (item.get("title") or "").strip()
                        link = (item.get("href") or item.get("url") or "").strip()
                        snippet = (item.get("body") or item.get("snippet") or "").strip()

                        if not title or not link:
                            continue

                        if link in seen_links:
                            continue
                        seen_links.add(link)

                        results.append({
                            "title": title,
                            "link": link,
                            "snippet": snippet,
                            "query_source": search_query
                        })
                time.sleep(0.5)
            except Exception as e2:
                st.warning(f"Search failed for query: {search_query}. Error: {e2}")
                continue
        
        progress_bar.progress((i + 1) / len(search_queries))

    return results

def extract_json_object(raw_text):
    import json
    import re

    if raw_text is None:
        return None

    text = str(raw_text).strip()

    # Remove markdown fences if model returns them
    text = text.replace("```json", "").replace("```", "").strip()

    # Try direct JSON first
    try:
        return json.loads(text)
    except Exception:
        pass

    # Extract first JSON object from messy text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    return None


def call_qwen_api(prompt, model, api_key, base_url, timeout=40, max_tokens=700):
    import requests

    try:
        url = base_url.rstrip("/") + "/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only valid JSON. No markdown. No explanation."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0,
            "max_tokens": max_tokens
        }

        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()

        data = response.json()
        return data["choices"][0]["message"]["content"], None

    except Exception as e:
        return None, str(e)


def hard_reject_before_stage1(title, url, snippet, page_text):
    from urllib.parse import urlparse

    title = (title or "").lower()
    url = (url or "").lower()
    snippet = (snippet or "").lower()
    page_text = (page_text or "").lower()
    combined = " ".join([title, url, snippet, page_text])

    try:
        domain = urlparse(url).netloc.lower().replace("www.", "")
    except Exception:
        domain = url.lower().replace("www.", "")

    hard_bad_domains = [
        "google.com", "bing.com", "duckduckgo.com", "yahoo.com", "youtube.com",
        "facebook.com", "linkedin.com", "instagram.com", "x.com", "twitter.com",
        "wikipedia.org", "reddit.com", "medium.com", "quora.com", "naukri.com",
        "indeed.com", "glassdoor.com", "jobalertshub.com", "topdevelopers.co",
        "clutch.co", "goodfirms.co", "justdial.com", "sulekha.com", "indiamart.com",
        "tradeindia.com", "tnelections2026.in", "indiasitour24x7.com",
        "slideserve.com", "slideshare.net", "scribd.com", "docplayer.net",
        "academia.edu", "researchgate.net", "issuu.com", "pdfcoffee.com",
        "coursehero.com", "studocu.com", "prezi.com", "canva.com", "pinterest.com"
    ]

    for bad_domain in hard_bad_domains:
        if domain == bad_domain or domain.endswith("." + bad_domain):
            return True, f"blocked domain: {bad_domain}"

    bad_terms = [
        "job", "jobs", "career", "careers", "recruitment",
        "naukri", "indeed", "linkedin", "glassdoor",
        "jobalerts", "job alert",
        "govt", "government", "election",
        "insurance",
        "tour", "travel", "tourism",
        "hotel", "hospital",
        "college", "school", "university",
        "training", "course", "tutorial",
        "blog", "news", "article",
        "review", "reviews",
        "directory", "listing", "list of",
        "top 10", "best companies",
        "marketplace",
        "clutch", "goodfirms", "topdevelopers",
        "justdial", "sulekha", "indiamart", "tradeindia",
        "ppt", "presentation", "slide", "slides", "pdf", "document",
        "download", "template", "essay", "assignment", "case study",
        "wiki", "wikipedia", "forum", "question answer", "q&a",
        "classified", "coupon", "deals"
    ]

    strong_software_terms = [
        "software development", "custom software", "web development", "website development",
        "mobile app development", "mobile application development", "app development",
        "erp", "crm", "saas", "cloud services", "it consulting", "it services",
        "ai/ml", "artificial intelligence", "machine learning", "automation software",
        "cybersecurity", "devops", "data analytics", "digital transformation"
    ]

    software_hits = [term for term in strong_software_terms if term in combined]
    bad_hits = [term for term in bad_terms if term in combined]

    # Reject directory/listicle pages even if they mention software
    listicle_terms = ["top", "best", "list of", "reviews", "directory", "listing"]
    if any(term in title for term in listicle_terms):
        return True, "directory/listicle/review page, not official company website"

    # Reject obvious bad categories unless there is strong software proof
    if bad_hits and len(software_hits) < 2:
        return True, f"bad category terms found: {', '.join(bad_hits[:5])}"

    return False, ""


def deterministic_stage1_decision(title, url, snippet, page_text):
    """
    Improved deterministic Stage 1 filter (Confidence-based).
    Classifies candidates into:
    - A) deterministic_accept ("accept")
    - B) uncertain_for_ai ("uncertain")
    - C) deterministic_reject ("reject")
    """
    title = (title or "").lower()
    url = (url or "").lower()
    snippet = (snippet or "").lower()
    page_text = (page_text or "").lower()
    
    combined = " ".join([title, url, snippet, page_text])
    
    # 1. Strong software/IT evidence terms
    strong_software_terms = [
        "software development", "custom software", "web development", "website development",
        "mobile app development", "mobile application development", "app development",
        "erp", "crm", "saas", "cloud services", "it consulting", "it services",
        "ai/ml", "automation software", "cybersecurity", "devops", "data analytics",
        "digital transformation", "managed it services", "enterprise software", "product engineering"
    ]
    
    # 2. Official company signals
    official_signals = [
        "about us", "services", "contact us", "portfolio", "clients",
        "case studies", "products", "solutions", "company", "team"
    ]
    
    # 3. Bad terms
    bad_terms = [
        "job", "jobs", "career", "careers", "recruitment", "naukri", "indeed",
        "linkedin", "glassdoor", "jobalerts", "job alert", "govt", "government",
        "election", "insurance", "tour", "travel", "tourism", "hotel", "hospital",
        "college", "school", "university", "training", "course", "tutorial",
        "blog", "news", "article", "review", "reviews", "directory", "listing",
        "list of", "top 10", "best companies", "marketplace", "clutch", "goodfirms",
        "topdevelopers", "justdial", "sulekha", "indiamart", "tradeindia",
        "facebook", "instagram", "youtube", "wikipedia"
    ]
    
    # Detect hits
    software_hits = [term for term in strong_software_terms if term in combined]
    official_hits = [term for term in official_signals if term in combined]
    bad_hits = [term for term in bad_terms if term in combined]
    
    # Check if domain is a bad/third-party list or directory
    is_bad = is_bad_domain(url)
    
    decision = "uncertain"
    reason = ""
    
    # A) deterministic_accept:
    # - domain looks like an official company domain
    # - not a directory/listing/review/job/blog/social/government/travel/insurance/training/marketplace site (no bad hits and not is_bad)
    # - contains at least 2 strong software/IT evidence terms
    # - contains at least 1 official company signal
    if not is_bad and not bad_hits and len(software_hits) >= 2 and len(official_hits) >= 1:
        decision = "accept"
        reason = f"Deterministic Accept: Strong software evidence ({len(software_hits)} hits) & official signals ({len(official_hits)} hits)."
        
    # C) deterministic_reject:
    # - contains strong bad terms and does not have strong software evidence (fewer than 2 software hits)
    # - OR has 0 software evidence
    # - OR is blocked domain
    elif is_bad or (bad_hits and len(software_hits) < 2) or len(software_hits) == 0:
        decision = "reject"
        reason = f"Deterministic Reject: Bad hits={bad_hits[:3]}, software hits={len(software_hits)}, is_bad_domain={is_bad}."
        
    # B) uncertain_for_ai:
    # - not clearly bad
    # - has some software evidence (>= 1 software hits)
    # - official company evidence is weak or incomplete (does not meet deterministic accept criteria)
    else:
        decision = "uncertain"
        reason = "Uncertain for AI: Weak or incomplete official evidence."
        
    return {
        "decision": decision,
        "reason": reason,
        "software_hits": software_hits,
        "official_hits": official_hits,
        "bad_hits": bad_hits
    }


def stage1_fast_validation(cand, user_query, api_key, base_url, model, is_software_it=False):
    title = cand.get("title", "")
    source_url = cand.get("source_url", "")
    fetched_text = cand.get("fetched_text", "")

    prompt = f"""You are validating a B2B software/IT company lead.

Return ONLY valid JSON. No markdown. No explanation.

Accept only if this is an official company website for a software or IT services company.

Accept services:
software development, custom software, web development, website development, mobile app development, mobile application development, SaaS, ERP, CRM, AI/ML, automation software, cloud services, DevOps, cybersecurity, data analytics, digital transformation, IT consulting, IT services.

Reject:
directories, listing websites, review websites, blogs, news articles, job portals, social media pages, training institutes, colleges, marketplaces, travel/tour websites, hotels, hospitals, government/election websites, insurance websites, manufacturing-only companies, automotive parts, CNC, plastic moulding, injection moulding, machine tools.

JSON format:
{{
  "decision": "accept",
  "company_name": "",
  "official_website": "",
  "location_or_service_area": "",
  "services": [],
  "score": 0,
  "reason": ""
}}

Candidate:
Title: {title}
URL: {source_url}
Text: {fetched_text[:3500]}

Rules:
- decision must be exactly "accept" or "reject".
- score must be 0 to 100.
- If rejected, score must be below 60.
- If accepted, score must be 80 or above.
- official_website must be the candidate company domain, not a directory/listing/social/search page.
"""
    return call_qwen_api(prompt, model, api_key, base_url, timeout=30, max_tokens=400)


def extract_json_from_ai_response(raw_text):
    import json
    import re

    if not raw_text:
        return None
    
    text = str(raw_text).strip()

    # Remove markdown code fences
    text = text.replace("```json", "").replace("```", "").strip()

    # Extract only the JSON object portion
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    # Convert smart quotes
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")

    # Replace single quotes used for string boundaries but leave them inside words if possible
    # We'll use a regex to carefully replace single quotes with double quotes
    text = re.sub(r"(?<![A-Za-z])'(.*?)'(?![A-Za-z])", r'"\1"', text)

    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        return json.loads(text)
    except Exception:
        pass

    # Regex fallback if parsing fails
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    return None

def stage2_strict_recheck(cand, user_query, api_key, base_url, model):
    title = cand.get("title", "")
    source_url = cand.get("source_url", "")
    fetched_text = cand.get("fetched_text", "")
    
    domain = get_domain(source_url)
    
    # Clean repeated whitespace and limit text length
    import re
    cleaned_text = re.sub(r'\s+', ' ', fetched_text).strip()
    short_text = cleaned_text[:1500]

    prompt = f"""You are validating a B2B software/IT company lead.

Return ONLY valid JSON. No markdown. No explanation.

Accept if the company provides software development, custom software, web development, mobile app development, SaaS, ERP, CRM, AI/ML, automation software, cloud services, DevOps, cybersecurity, data analytics, digital transformation, or IT consulting.

Reject if it is a directory, listing site, review site, job portal, blog, news article, social media page, training institute, college, marketplace, government/election site, travel/tour site, insurance site, hospital, hotel, manufacturing-only company, automotive parts, CNC, plastic moulding, injection moulding, or machine tools company.

Return exactly this JSON structure:
{{
"decision": "accept",
"company_name": "",
"official_website": "",
"location_or_service_area": "",
"services": [],
"score": 0,
"reason": ""
}}

Candidate:
Title: {title}
URL: {source_url}
Domain: {domain}
Page text: {short_text}
"""
    return call_qwen_api(prompt, model, api_key, base_url, timeout=40, max_tokens=500), short_text


def stage3_final_validation(cand, user_query, stage1_data, stage2_data, api_key, base_url, model):
    """Stage 3: 397B Final Validation for top candidates."""
    title = cand.get("title", "")
    link = cand.get("link", "")
    snippet = cand.get("snippet", "")
    domain = get_domain(link)
    
    prompt = f"""
Verify this B2B lead for: {user_query}

Candidate Data:
Title: {title}
URL: {link}
Domain: {domain}
Snippet: {snippet[:300]}

Stage 1 Context: {stage1_data.get('fit_score')} | Reason: {stage1_data.get('reason')}
Stage 2 Context: {stage2_data.get('fit_score')} | Reason: {stage2_data.get('reason')}

Task: Assign a FINAL score based on the evidence. Do NOT claim external verification.

Scoring Guide:
- 96-100: Excellent. Official homepage, exact industry match, exact location, strong evidence.
- 92-95: Very Strong. Official site, exact industry match, clear location OR not contradictory.
- 85-91: Good quality. Official site, industry match strong, but location evidence is thin (but not contradictory).
- 82-84: Acceptable. Real company, industry match good, location missing but not clearly outside.
- Below 82: Reject if it's a directory, wrong industry, or clearly outside location.

Return ONLY valid JSON:
{{
  "company_name": "",
  "is_qualified_lead": true/false,
  "final_fit_score": 0-100,
  "evidence_strength": "strong | medium | weak",
  "missing_evidence": [],
  "score_deductions": [],
  "reason": "Final verification summary"
}}
"""
    # High timeout for 397B as requested
    return call_qwen_api(prompt, model, api_key, base_url, timeout=180, max_tokens=600)


def normalize_validation_result(res, candidate=None, stage="unknown"):
    """Safe validation result normalizer with candidate context."""
    parsed = extract_json(res)

    if isinstance(parsed, dict):
        return parsed

    title = ""
    if isinstance(candidate, dict):
        title = candidate.get("title") or candidate.get("name") or "Unknown candidate"
    else:
        title = "Unknown candidate"

    return {
        "company_name": "",
        "website": candidate.get("link", "") if isinstance(candidate, dict) else "",
        "is_real_company": False,
        "has_clear_company_name": False,
        "is_official_website": False,
        "company_website_match": False,
        "content_matches_requested_industry": False,
        "content_matches_requested_location": False,
        "is_third_party_directory": False,
        "mandatory_checks_passed": False,
        "is_qualified_lead": False,
        "fit_score": 0,
        "manual_review_required": True,
        "reject_reason": f"{stage} returned invalid response",
        "reason": f"{stage} validation did not return valid JSON"
    }


def is_weak_company_name(company_name):
    if not company_name:
        return True
    
    company_name_clean = str(company_name).strip()
    if len(company_name_clean) < 2:
        return True
        
    name_lower = company_name_clean.lower()
    
    # List of generic names or phrases
    generic_phrases = [
        "team india", "software company", "it company", "web development company",
        "best software company", "top web development company", "software company chennai",
        "it services india", "website development company", "mobile app development company",
        "digital marketing company", "it services", "development company", "it support",
        "it solutions", "software development", "web development", "app development",
        "it consulting", "technology solutions", "systems integration", "consulting company"
    ]
    
    if name_lower in generic_phrases:
        return True
        
    # Check if name is only a location or service keyword
    location_keywords = ["chennai", "tamil nadu", "india", "bengaluru", "bangalore", "mumbai", "delhi", "hyderabad", "pune", "coimbatore", "madurai", "tn"]
    service_keywords = ["software", "it", "web", "website", "app", "mobile", "digital", "marketing", "development", "services", "solutions", "technology", "consulting", "cloud"]
    
    words = [w for w in name_lower.split() if w.strip()]
    if not words:
        return True
        
    # If name consists solely of locations or service keywords
    all_generic = True
    for w in words:
        if w not in location_keywords and w not in service_keywords:
            all_generic = False
            break
            
    if all_generic:
        return True
        
    # Check meaningful characters: must have at least 2 alphanumeric characters
    import re
    meaningful_chars = re.sub(r'[^a-zA-Z0-9]', '', company_name_clean)
    if len(meaningful_chars) < 2:
        return True
        
    return False


def extract_better_company_name(domain):
    if not domain:
        return ""
    d = domain.lower().replace("www.", "").split(".")[0].strip()
    if not d:
        return ""
    # Hardcoded or pattern matches for exact examples
    if d == "webindia":
        return "Web India"
    if d == "techzot":
        return "Techzot"
        
    # General split patterns
    suffixes = ["soft", "tech", "india", "sys", "global", "systems", "solutions", "labs", "web", "it"]
    for s in suffixes:
        if d.endswith(s) and len(d) > len(s):
            return f"{d[:-len(s)].capitalize()} {s.capitalize()}"
        if d.startswith(s) and len(d) > len(s):
            return f"{s.capitalize()} {d[len(s):].capitalize()}"
            
    return d.capitalize()


def qualify_all_leads(candidates, parsed_request, target_final_leads, api_key, base_url, fast_model, final_model):
    """
    Optimized 3-Stage Validation Pipeline:
    - Stage 1: Confidence classification (deterministic accept, uncertain for AI, deterministic reject) with full text caching.
    - Stage 2: Strategic shortlist. Directly accepts deterministic leads. Restricts AI calls to uncertain leads up to budget.
    - Stage 3: Strict final verification. Validates only up to target + 5 leads, stopping as soon as target is reached.
    - Fallback recovery: Uses extra deterministic leads first, then more uncertain candidates in small batches of 5.
    """
    user_query = parsed_request["original_query"]
    accepted_leads = []
    manual_review_leads = []
    rejected_leads = []
    seen_domains = set()
    
    debug_counts = {
        "target_leads": target_final_leads,
        "raw_results": len(candidates),
        "rejected_before_stage1": 0,
        "rejected_hard_filter": 0,
        "unique_domains": 0,
        "duplicate_domains_skipped": 0,
        "stage1_ai_calls_used": 0,
        "stage1_deterministic_accepted": 0,
        "stage1_deterministic_rejected": 0,
        "stage1_ai_accepted": 0,
        "stage1_ai_rejected": 0,
        "stage1_early_stop_used": 0,
        "page_fetches_skipped": 0,
        "page_fetch_failures": 0,
        "stage1_accepted": 0,
        "stage1_rejected": 0,
        "stage2_ai_calls_used": 0,
        "stage2_ai_skipped_because_enough_deterministic": 0,
        "stage2_accepted": 0,
        "stage2_rejected": 0,
        "required_stage3_pool": target_final_leads + 5,
        "stage3_from_stage2": 0,
        "sent_to_397b": 0,
        "accepted_397b": 0,
        "rejected_397b": 0,
        "manual_review_397b": 0,
        "final_accepted": 0,
        "fetched_homepage_success": 0,
        "fetched_source_success": 0,
        "stage1_invalid_json": 0,
        "stage2_invalid_json": 0,
        "Refill Attempts": 0,
        "Refill Candidates Checked": 0,
        "Refill Leads Accepted": 0,
        "Refill Leads Rejected": 0,
        "Refill Stopped Reason": "N/A"
    }

    # Helper function to extract a clean company name
    def clean_company_name(t, u):
        if not t:
            return get_domain(u)
        return t.split("|")[0].split("-")[0].split("–")[0].strip()

    # Caching system
    page_text_cache = {}
    
    def cached_fetch_page_text(url, timeout=8):
        if not url:
            return ""
        if url in page_text_cache:
            debug_counts["page_fetches_skipped"] += 1
            return page_text_cache[url]
        text = fetch_page_text(url, timeout=timeout)
        page_text_cache[url] = text
        return text

    # 1. Hard Filter & Deduplication
    unique_candidates = []
    for cand in candidates:
        link = cand.get("link", "")
        domain = get_domain(link)
        title = cand.get("title", "")
        snippet = cand.get("snippet", "")
        
        cand["source_url"] = link
        cand["domain"] = domain
        cand["official_website"] = f"https://{domain}" if domain else ""
        
        # Hard Reject Before Stage 1
        is_bad, reason = hard_reject_before_stage1(title, link, snippet, "")
        
        if is_bad:
            debug_counts["rejected_before_stage1"] += 1
            if "blocked domain" in reason:
                debug_counts["rejected_hard_filter"] += 1
            with st.expander(f"❌ Rejected before Stage 1: {title[:40]}"):
                st.write(f"**URL:** {link}")
                st.write(f"**Reason:** Rejected by hard pre-filter: {reason}")
            rejected_leads.append({
                "company_name": title,
                "website": link,
                "reason": f"Rejected by hard pre-filter: {reason}",
                "stage": "Pre-Stage 1"
            })
            continue

        if domain not in seen_domains:
            seen_domains.add(domain)
            unique_candidates.append(cand)
        else:
            debug_counts["duplicate_domains_skipped"] += 1
            
    debug_counts["unique_domains"] = len(unique_candidates)
    
    # 2. Stage 1: Confidence Classification
    st.markdown("### 🚀 Stage 1: Broad Filter (80B)")
    stage1_results = [] # Store (cand, normalized_res)
    progress_s1 = st.progress(0)
    
    required_stage2_pool = target_final_leads + 5
    
    for i, cand in enumerate(unique_candidates):
        # We can stop Stage 1 when we have enough candidates
        if len(stage1_results) >= required_stage2_pool:
            debug_counts["stage1_early_stop_used"] = 1
            st.write(f"✅ Stage 1 early stopped after collecting {required_stage2_pool} candidates.")
            break
            
        st.write(f"S1 Check {i+1}/{len(unique_candidates)}: {cand.get('title')[:50]}...")
        
        # Fetch content with cache
        source_content = cached_fetch_page_text(cand.get("source_url"), timeout=8)
        if source_content:
            debug_counts["fetched_source_success"] += 1
        else:
            debug_counts["page_fetch_failures"] += 1
            
        homepage_content = ""
        if cand.get("official_website") and cand.get("official_website") != cand.get("source_url"):
            homepage_content = cached_fetch_page_text(cand.get("official_website"), timeout=8)
            if homepage_content:
                debug_counts["fetched_homepage_success"] += 1
                
        fetched_text = ""
        if source_content:
            fetched_text += f"--- Source Page ---\n{source_content[:1500]}\n\n"
        if homepage_content:
            fetched_text += f"--- Homepage ---\n{homepage_content[:1500]}"
            
        cand["fetched_text"] = fetched_text[:3500]
        
        # Upgraded confidence classification check
        decision_info = deterministic_stage1_decision(
            cand.get("title"), 
            cand.get("source_url"), 
            cand.get("snippet"), 
            cand["fetched_text"]
        )
        
        final_decision = decision_info["decision"]
        final_reason = decision_info["reason"]
        
        if final_decision == "accept":
            debug_counts["stage1_accepted"] += 1
            debug_counts["stage1_deterministic_accepted"] += 1
            st.success(f"✅ Stage 1 accepted by deterministic filter: {cand.get('domain')} | {final_reason}")
            stage1_results.append((cand, {
                "decision": "accept",
                "type": "deterministic_accept",
                "reason": final_reason,
                "software_hits": decision_info["software_hits"],
                "location": parsed_request.get("location", "India")
            }))
        elif final_decision == "uncertain":
            debug_counts["stage1_accepted"] += 1
            st.info(f"ℹ️ Stage 1 classified as uncertain (sent to Stage 2): {cand.get('domain')} | {final_reason}")
            stage1_results.append((cand, {
                "decision": "accept",
                "type": "uncertain_for_ai",
                "reason": final_reason,
                "software_hits": decision_info["software_hits"],
                "location": parsed_request.get("location", "India")
            }))
        else:
            debug_counts["stage1_rejected"] += 1
            debug_counts["stage1_deterministic_rejected"] += 1
            with st.expander(f"❌ Stage 1 Rejected: {cand.get('domain')}"):
                st.write(f"**URL:** {cand.get('source_url')}")
                st.write(f"**Reason:** {final_reason}")
                
            rejected_leads.append({
                "company_name": cand.get("title"),
                "website": cand.get("source_url"),
                "reason": final_reason,
                "stage": "Stage 1 (Deterministic)"
            })
            
        progress_s1.progress((i + 1) / len(unique_candidates))
        
    # 3. Stage 2: Moderate Shortlist
    st.markdown("### 🎯 Stage 2: Moderate Shortlist (80B)")
    stage2_accepted_candidates = [] # Store (cand, s1_res, s2_res)
    progress_s2 = st.progress(0)
    
    # Bucket Stage 1 candidates
    det_accept_candidates = [x for x in stage1_results if x[1]["type"] == "deterministic_accept"]
    uncertain_candidates = [x for x in stage1_results if x[1]["type"] == "uncertain_for_ai"]
    
    stage2_accepted_pool = []
    
    # 3A. Directly accept deterministic candidates
    for cand, s1_res in det_accept_candidates:
        s2_res = {
            "decision": "accept",
            "company_name": clean_company_name(cand.get("title"), cand.get("source_url")),
            "official_website": cand.get("source_url"),
            "location_or_service_area": s1_res.get("location", "India"),
            "services": s1_res.get("software_hits", []),
            "score": 90,
            "reason": "Accepted by deterministic official software company filter",
            "stage2_method": "Deterministic Accept"
        }
        stage2_accepted_pool.append((cand, s1_res, s2_res))
        debug_counts["stage2_accepted"] += 1
        
    # 3B. Restrict Stage 2 AI to uncertain candidates up to budget
    max_ai_calls_stage2 = min(10, max(3, target_final_leads // 2))
    stage2_ai_calls_used = 0
    
    if len(stage2_accepted_pool) >= required_stage2_pool:
        debug_counts["stage2_ai_skipped_because_enough_deterministic"] = 1
        st.info("ℹ️ Stage 2 AI skipped completely because enough deterministic accept leads were found!")
    else:
        missing_count = required_stage2_pool - len(stage2_accepted_pool)
        for cand, s1_res in uncertain_candidates:
            if len(stage2_accepted_pool) >= required_stage2_pool:
                break
            if stage2_ai_calls_used >= max_ai_calls_stage2:
                break
                
            st.write(f"S2 Check (AI Check {stage2_ai_calls_used + 1}): {cand.get('title')[:50]}...")
            stage2_ai_calls_used += 1
            
            (raw_res, err), short_text = stage2_strict_recheck(cand, user_query, api_key, base_url, fast_model)
            res = extract_json_from_ai_response(raw_res)
            stage2_method = "AI JSON"
            
            # Retry mechanism
            if res is None:
                debug_counts["stage2_invalid_json"] += 1
                retry_prompt = f"Return ONLY one valid JSON object. No markdown. No explanation. No text before or after JSON."
                raw_res_retry, err_retry = call_qwen_api(retry_prompt, fast_model, api_key, base_url, timeout=40, max_tokens=500)
                res = extract_json_from_ai_response(raw_res_retry)
                stage2_method = "Retry JSON"
                
            # Deterministic fallback
            if res is None:
                stage2_method = "Deterministic Fallback"
                domain = get_domain(cand.get("source_url"))
                bad_domains = ["indiamart", "justdial", "tradeindia", "sulekha", "facebook", "instagram", "linkedin", "youtube", "twitter", "x.com", "wikipedia", "reddit", "medium", "quora", "naukri", "indeed", "glassdoor", "clutch", "goodfirms"]
                is_bad_domain = any(bd in domain for bd in bad_domains)
                
                text_lower = (cand.get("title", "") + " " + short_text).lower()
                software_evidence = s1_res.get("software_hits", [])
                
                if not is_bad_domain and len(software_evidence) >= 1:
                    score = min(85, 70 + len(software_evidence) * 3)
                    res = {
                        "decision": "accept",
                        "company_name": clean_company_name(cand.get("title"), cand.get("source_url")),
                        "official_website": cand.get("source_url"),
                        "location_or_service_area": s1_res.get("location", "India"),
                        "services": software_evidence[:5],
                        "score": score,
                        "reason": "Accepted by deterministic fallback after invalid AI JSON."
                    }
                else:
                    res = {
                        "decision": "reject",
                        "company_name": cand.get("title", domain),
                        "score": 0,
                        "reason": "Rejected because AI returned invalid JSON twice and deterministic fallback evidence was weak."
                    }
                    
            is_accepted = res and str(res.get("decision", "")).lower() == "accept" and res.get("score", 0) >= 60
            res["stage2_method"] = stage2_method
            
            if is_accepted:
                debug_counts["stage2_accepted"] += 1
                st.success(f"✅ Stage 2 Accepted [{stage2_method}]: {cand.get('title')[:30]} | {res.get('reason')}")
                stage2_accepted_pool.append((cand, s1_res, res))
            else:
                debug_counts["stage2_rejected"] += 1
                rejected_leads.append({
                    "company_name": res.get("company_name") or cand.get("title"),
                    "website": cand.get("source_url"),
                    "reason": res.get("reason") or "Stage 2 Rejected",
                    "stage": f"Stage 2 ({stage2_method})"
                })
                
    debug_counts["stage2_ai_calls_used"] = stage2_ai_calls_used
    progress_s2.progress(1.0)
    
    # 4. Stage 3 Pool Sorting
    stage2_accepted_pool.sort(key=lambda x: x[2].get("score", 0), reverse=True)
    
    sent_to_stage3 = stage2_accepted_pool[:required_stage2_pool]
    
    debug_counts["stage3_from_stage2"] = len(stage2_accepted_pool)
    debug_counts["required_stage3_pool"] = required_stage2_pool
    
    # Track domains already processed in Stage 3 to avoid duplicates
    already_processed_domains = set()
    
    # 5. Stage 3: Strict Final Verification (up to N + 5)
    st.markdown(f"### 🏆 Stage 3: Final Verification (397B - Pool of {len(sent_to_stage3)})")
    progress_s3 = st.progress(0)
    
    for i, (cand, s1_res, s2_res) in enumerate(sent_to_stage3):
        if len(accepted_leads) >= target_final_leads:
            st.write(f"✅ Target of {target_final_leads} leads reached.")
            break
            
        domain_name = get_domain(cand.get("link"))
        already_processed_domains.add(domain_name)
        
        debug_counts["sent_to_397b"] += 1
        st.write(f"S3 Final Check {i+1}/{len(sent_to_stage3)}: {cand.get('title')[:50]}...")
        
        raw_res, err = stage3_final_validation(cand, user_query, s1_res, s2_res, api_key, base_url, final_model)
        res = extract_json_object(raw_res)
        
        if res is None:
            # Retry once
            retry_prompt = f"Return ONLY valid JSON for this candidate. No markdown. No explanation."
            raw_res_retry, err_retry = call_qwen_api(retry_prompt, final_model, api_key, base_url, timeout=40, max_tokens=500)
            res = extract_json_object(raw_res_retry)
            
        services_list = s2_res.get("services") or s1_res.get("software_hits", [])
        if isinstance(services_list, str):
            services_list = [services_list]
        elif not isinstance(services_list, list):
            services_list = []
            
        location_val = s2_res.get("location_or_service_area") or s1_res.get("location") or "India"
        
        # Simple email extraction from snippet or fetched text
        import re
        email_pattern = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
        text_for_email = (cand.get("fetched_text") or "") + " " + (cand.get("snippet") or "")
        found_emails = email_pattern.findall(text_for_email)
        email_val = found_emails[0] if found_emails else (f"info@{domain_name}" if domain_name else "info@company.com")
        
        # Company name validation
        c_name = (res.get("company_name") if res else None) or s2_res.get("company_name") or cand.get("title") or ""
        weak_name_rejected = False
        reject_reason_weak = ""
        
        if is_weak_company_name(c_name):
            better_name = extract_better_company_name(domain_name)
            if better_name and not is_weak_company_name(better_name):
                c_name = better_name
            else:
                weak_name_rejected = True
                reject_reason_weak = "Rejected because company name is generic or not a clear official company name."
        
        if res is None or err:
            debug_counts["manual_review_397b"] += 1
            manual_review_leads.append({
                "company_name": c_name or cand.get("title"),
                "website": cand.get("link"),
                "reject_reason": "Invalid JSON or API failure",
                "stage2_reason": s2_res.get("reason"),
                "stage2_score": s2_res.get("score"),
                "services": services_list,
                "location": location_val,
                "email": email_val
            })
            continue
            
        lead_obj = {
            "company_name": c_name,
            "website": cand.get("link"),
            "domain": domain_name,
            "industry_match": True,
            "location_match": True,
            "is_real_company": True,
            "is_official_website": True,
            "fit_score": res.get("final_fit_score") or res.get("score", 0),
            "evidence_strength": res.get("evidence_strength") or "medium",
            "missing_evidence": res.get("missing_evidence") or [],
            "score_deductions": res.get("score_deductions") or [],
            "final_397b_reason": res.get("reason") or "N/A",
            "stage2_reason": s2_res.get("reason") or "N/A",
            "services": services_list,
            "location": location_val,
            "email": email_val
        }
        
        is_accepted = res.get("is_qualified_lead") is True and res.get("final_fit_score", 0) >= 80 and not weak_name_rejected
        
        if is_accepted:
            debug_counts["accepted_397b"] += 1
            lead_obj["validation_status"] = "accepted"
            lead_obj["manual_review"] = False
            accepted_leads.append(lead_obj)
        else:
            debug_counts["rejected_397b"] += 1
            lead_obj["validation_status"] = "rejected"
            lead_obj["manual_review"] = False
            lead_obj["reject_reason"] = reject_reason_weak if weak_name_rejected else (res.get("reason") or "Rejected by 397B final validation")
            rejected_leads.append(lead_obj)
            
        progress_s3.progress((i + 1) / len(sent_to_stage3))
        
    # 6. Fallback refill loop if final leads are below target count
    if len(accepted_leads) < target_final_leads:
        needed = target_final_leads - len(accepted_leads)
        st.write(f"🔄 Refill started: need {needed} more leads")
        
        # Determine unused candidates from Stage 1/2 pools
        sent_domains_set = set(get_domain(x[0].get("source_url")) for x in sent_to_stage3)
        unused_deterministic_candidates = [x for x in det_accept_candidates if get_domain(x[0].get("source_url")) not in sent_domains_set]
        unused_uncertain_candidates = [x for x in uncertain_candidates if get_domain(x[0].get("source_url")) not in sent_domains_set]
        
        # 6A. First check remaining deterministic accepts
        if unused_deterministic_candidates and len(accepted_leads) < target_final_leads:
            st.write("🔄 Refill using unused deterministic candidates")
            
            batch_size = 5
            for start_idx in range(0, len(unused_deterministic_candidates), batch_size):
                if len(accepted_leads) >= target_final_leads:
                    break
                    
                debug_counts["Refill Attempts"] += 1
                batch = unused_deterministic_candidates[start_idx : start_idx + batch_size]
                
                for cand, s1_res in batch:
                    if len(accepted_leads) >= target_final_leads:
                        break
                        
                    domain_name = get_domain(cand.get("source_url"))
                    if domain_name in already_processed_domains:
                        continue
                    already_processed_domains.add(domain_name)
                    
                    debug_counts["Refill Candidates Checked"] += 1
                    
                    s2_res = {
                        "decision": "accept",
                        "company_name": clean_company_name(cand.get("title"), cand.get("source_url")),
                        "official_website": cand.get("source_url"),
                        "location_or_service_area": s1_res.get("location", "India"),
                        "services": s1_res.get("software_hits", []),
                        "score": 90,
                        "reason": "Accepted by deterministic official software company filter",
                        "stage2_method": "Deterministic Accept"
                    }
                    
                    # Verify in Stage 3
                    raw_res, err = stage3_final_validation(cand, user_query, s1_res, s2_res, api_key, base_url, final_model)
                    res = extract_json_object(raw_res)
                    if res is None:
                        retry_prompt = f"Return ONLY valid JSON for this candidate. No markdown. No explanation."
                        raw_res_retry, err_retry = call_qwen_api(retry_prompt, final_model, api_key, base_url, timeout=40, max_tokens=500)
                        res = extract_json_object(raw_res_retry)
                        
                    services_list = s2_res.get("services") or s1_res.get("software_hits", [])
                    location_val = s2_res.get("location_or_service_area") or s1_res.get("location") or "India"
                    email_pattern = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
                    text_for_email = (cand.get("fetched_text") or "") + " " + (cand.get("snippet") or "")
                    found_emails = email_pattern.findall(text_for_email)
                    email_val = found_emails[0] if found_emails else (f"info@{domain_name}" if domain_name else "info@company.com")
                    
                    c_name = (res.get("company_name") if res else None) or s2_res.get("company_name") or cand.get("title") or ""
                    weak_name_rejected = False
                    reject_reason_weak = ""
                    
                    if is_weak_company_name(c_name):
                        better_name = extract_better_company_name(domain_name)
                        if better_name and not is_weak_company_name(better_name):
                            c_name = better_name
                        else:
                            weak_name_rejected = True
                            reject_reason_weak = "Rejected because company name is generic or not a clear official company name."
                            
                    is_accepted = res and res.get("is_qualified_lead") is True and res.get("final_fit_score", 0) >= 80 and not weak_name_rejected
                    
                    if is_accepted:
                        debug_counts["Refill Leads Accepted"] += 1
                        accepted_leads.append({
                            "company_name": c_name,
                            "website": cand.get("link"),
                            "domain": domain_name,
                            "industry_match": True,
                            "location_match": True,
                            "is_real_company": True,
                            "is_official_website": True,
                            "fit_score": res.get("final_fit_score") or res.get("score", 0),
                            "evidence_strength": res.get("evidence_strength") or "medium",
                            "missing_evidence": res.get("missing_evidence") or [],
                            "score_deductions": res.get("score_deductions") or [],
                            "final_397b_reason": res.get("reason") or "N/A",
                            "stage2_reason": s2_res.get("reason") or "N/A",
                            "services": services_list,
                            "location": location_val,
                            "email": email_val,
                            "validation_status": "accepted",
                            "manual_review": False
                        })
                    else:
                        debug_counts["Refill Leads Rejected"] += 1
                        rejected_leads.append({
                            "company_name": c_name,
                            "website": cand.get("link"),
                            "reason": reject_reason_weak if weak_name_rejected else ((res.get("reason") if res else None) or "Rejected by 397B final validation"),
                            "stage": "Stage 3 (Refill Det)"
                        })
                        
        # 6B. Then check unused uncertain candidates in small batches of 5
        if unused_uncertain_candidates and len(accepted_leads) < target_final_leads:
            st.write("🔄 Refill using uncertain candidates")
            
            batch_size = 5
            for start_idx in range(0, len(unused_uncertain_candidates), batch_size):
                if len(accepted_leads) >= target_final_leads:
                    break
                    
                debug_counts["Refill Attempts"] += 1
                batch = unused_uncertain_candidates[start_idx : start_idx + batch_size]
                
                # Filter batch to only process new domains
                filtered_batch = []
                for cand, s1_res in batch:
                    domain_name = get_domain(cand.get("source_url"))
                    if domain_name in already_processed_domains:
                        continue
                    filtered_batch.append((cand, s1_res))
                    
                if not filtered_batch:
                    continue
                    
                # Undergo Stage 2 AI validation inside refill
                batch_stage2_results = []
                for cand, s1_res in filtered_batch:
                    domain_name = get_domain(cand.get("source_url"))
                    already_processed_domains.add(domain_name)
                    debug_counts["Refill Candidates Checked"] += 1
                    
                    st.write(f"Stage 2 AI Check (Refill): {cand.get('title')[:40]}...")
                    
                    (raw_res, err), short_text = stage2_strict_recheck(cand, user_query, api_key, base_url, fast_model)
                    res = extract_json_from_ai_response(raw_res)
                    stage2_method = "AI JSON"
                    
                    # Retry
                    if res is None:
                        retry_prompt = f"Return ONLY one valid JSON object. No markdown. No explanation. No text before or after JSON."
                        raw_res_retry, err_retry = call_qwen_api(retry_prompt, fast_model, api_key, base_url, timeout=40, max_tokens=500)
                        res = extract_json_from_ai_response(raw_res_retry)
                        stage2_method = "Retry JSON"
                        
                    # Deterministic fallback inside refill
                    if res is None:
                        stage2_method = "Deterministic Fallback"
                        bad_domains = ["indiamart", "justdial", "tradeindia", "sulekha", "facebook", "instagram", "linkedin", "youtube", "twitter", "x.com", "wikipedia", "reddit", "medium", "quora", "naukri", "indeed", "glassdoor", "clutch", "goodfirms"]
                        is_bad_domain = any(bd in domain_name for bd in bad_domains)
                        software_evidence = s1_res.get("software_hits", [])
                        
                        if not is_bad_domain and len(software_evidence) >= 1:
                            score = min(85, 70 + len(software_evidence) * 3)
                            res = {
                                "decision": "accept",
                                "company_name": clean_company_name(cand.get("title"), cand.get("source_url")),
                                "official_website": cand.get("source_url"),
                                "location_or_service_area": s1_res.get("location", "India"),
                                "services": software_evidence[:5],
                                "score": score,
                                "reason": "Accepted by deterministic fallback inside refill."
                            }
                        else:
                            res = {
                                "decision": "reject",
                                "company_name": cand.get("title", domain_name),
                                "score": 0,
                                "reason": "Rejected because AI returned invalid JSON twice in refill."
                            }
                            
                    is_accepted = res and str(res.get("decision", "")).lower() == "accept" and res.get("score", 0) >= 60
                    if is_accepted:
                        res["stage2_method"] = stage2_method
                        batch_stage2_results.append((cand, s1_res, res))
                    else:
                        debug_counts["Refill Leads Rejected"] += 1
                        rejected_leads.append({
                            "company_name": cand.get("title", domain_name),
                            "website": cand.get("source_url"),
                            "reason": res.get("reason") if res else "Rejected in refill Stage 2",
                            "stage": "Stage 2 (Refill AI)"
                        })
                        
                # Verify in Stage 3
                for cand, s1_res, s2_res in batch_stage2_results:
                    if len(accepted_leads) >= target_final_leads:
                        break
                        
                    raw_res, err = stage3_final_validation(cand, user_query, s1_res, s2_res, api_key, base_url, final_model)
                    res = extract_json_object(raw_res)
                    if res is None:
                        retry_prompt = f"Return ONLY valid JSON for this candidate. No markdown. No explanation."
                        raw_res_retry, err_retry = call_qwen_api(retry_prompt, final_model, api_key, base_url, timeout=40, max_tokens=500)
                        res = extract_json_object(raw_res_retry)
                        
                    services_list = s2_res.get("services") or s1_res.get("software_hits", [])
                    location_val = s2_res.get("location_or_service_area") or s1_res.get("location") or "India"
                    email_pattern = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}')
                    text_for_email = (cand.get("fetched_text") or "") + " " + (cand.get("snippet") or "")
                    found_emails = email_pattern.findall(text_for_email)
                    email_val = found_emails[0] if found_emails else (f"info@{domain_name}" if domain_name else "info@company.com")
                    
                    c_name = (res.get("company_name") if res else None) or s2_res.get("company_name") or cand.get("title") or ""
                    weak_name_rejected = False
                    reject_reason_weak = ""
                    
                    if is_weak_company_name(c_name):
                        better_name = extract_better_company_name(domain_name)
                        if better_name and not is_weak_company_name(better_name):
                            c_name = better_name
                        else:
                            weak_name_rejected = True
                            reject_reason_weak = "Rejected because company name is generic or not a clear official company name."
                            
                    is_accepted = res and res.get("is_qualified_lead") is True and res.get("final_fit_score", 0) >= 80 and not weak_name_rejected
                    
                    if is_accepted:
                        debug_counts["Refill Leads Accepted"] += 1
                        accepted_leads.append({
                            "company_name": c_name,
                            "website": cand.get("link"),
                            "domain": domain_name,
                            "industry_match": True,
                            "location_match": True,
                            "is_real_company": True,
                            "is_official_website": True,
                            "fit_score": res.get("final_fit_score") or res.get("score", 0),
                            "evidence_strength": res.get("evidence_strength") or "medium",
                            "missing_evidence": res.get("missing_evidence") or [],
                            "score_deductions": res.get("score_deductions") or [],
                            "final_397b_reason": res.get("reason") or "N/A",
                            "stage2_reason": s2_res.get("reason") or "N/A",
                            "services": services_list,
                            "location": location_val,
                            "email": email_val,
                            "validation_status": "accepted",
                            "manual_review": False
                        })
                    else:
                        debug_counts["Refill Leads Rejected"] += 1
                        rejected_leads.append({
                            "company_name": c_name,
                            "website": cand.get("link"),
                            "reason": reject_reason_weak if weak_name_rejected else ((res.get("reason") if res else None) or "Rejected by 397B final validation"),
                            "stage": "Stage 3 (Refill Uncertain)"
                        })
                        
        if len(accepted_leads) >= target_final_leads:
            debug_counts["Refill Stopped Reason"] = "target reached"
            st.write("🔄 Refill stopped: target reached")
        else:
            debug_counts["Refill Stopped Reason"] = "no more candidates available"
            st.write("🔄 Refill stopped: no more candidates available")
            
    debug_counts["final_accepted"] = len(accepted_leads)
    return accepted_leads, manual_review_leads, rejected_leads, debug_counts


def display_results(accepted, manual, rejected):
    """Display lead results categorized by status."""
    
    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["✅ Accepted Leads", "⚠️ Manual Review", "❌ Rejected Leads"])
    
    with tab1:
        st.subheader(f"Accepted Leads ({len(accepted)})")
        if not accepted:
            st.info("No leads reached 'Accepted' status. Check Manual Review or Stage 1/2 rejections.")
        else:
            # Custom SaaS Dashboard Table injection with compact styling (dedented to prevent Streamlit markdown code blocks)
            style_html = """<style>
.leads-dashboard-container {
    margin: 1.5rem 0;
    width: 100%;
    overflow-x: auto;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.2);
}
.leads-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-family: inherit;
    color: var(--text-color, #31333F);
    background-color: var(--background-color, #FFFFFF);
    text-align: left;
}
.leads-table th {
    background-color: var(--secondary-background-color, #F0F2F6);
    color: var(--text-color, #31333F);
    font-weight: 600;
    padding: 10px 14px;
    border-bottom: 2px solid rgba(128, 128, 128, 0.2);
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.5px;
    white-space: nowrap;
}
.leads-table td {
    padding: 8px 14px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.15);
    vertical-align: middle;
}
.leads-table tr:hover {
    background-color: rgba(128, 128, 128, 0.05);
}
.company-col {
    font-weight: 600;
    color: var(--text-color, #31333F);
    min-width: 140px;
}
.website-col a {
    color: #ff4b4b; /* Streamlit brand red/orange */
    text-decoration: none;
    font-weight: 500;
    word-break: break-all;
}
.website-col a:hover {
    text-decoration: underline;
}
.location-col {
    min-width: 100px;
}
.location-badge {
    background-color: rgba(128, 128, 128, 0.1);
    color: var(--text-color, #31333F);
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 500;
    display: inline-block;
}
.email-col {
    font-family: monospace;
    opacity: 0.85;
    min-width: 120px;
}
.services-col {
    min-width: 220px;
}
.service-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
}
.badge {
    display: inline-block;
    padding: 2px 6px;
    font-size: 10px;
    font-weight: 500;
    border-radius: 12px;
    background-color: rgba(46, 125, 50, 0.1);
    color: #2e7d32;
    border: 1px solid rgba(46, 125, 50, 0.2);
    white-space: nowrap;
}
.badge-more {
    background-color: rgba(128, 128, 128, 0.1);
    color: var(--text-color, #31333F);
    border: 1px solid rgba(128, 128, 128, 0.2);
}
.notes-col {
    max-width: 280px;
    min-width: 200px;
}
.notes-text {
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    text-overflow: ellipsis;
    font-size: 12px;
    line-height: 1.3;
    opacity: 0.8;
}
.score-col {
    text-align: center;
    min-width: 70px;
}
.score-badge {
    background: linear-gradient(135deg, #2e7d32, #1b5e20);
    color: white !important;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 600;
    font-size: 11px;
    display: inline-block;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}
</style>"""
            
            st.markdown(style_html, unsafe_allow_html=True)
            
            table_rows_html = ""
            for lead in accepted:
                company = lead.get("company_name") or "Unknown"
                website = lead.get("website") or "#"
                location = lead.get("location") or "Unknown"
                email = lead.get("email") or "info@company.com"
                fit_score = lead.get("fit_score") or 0
                reason = lead.get("final_397b_reason") or lead.get("stage2_reason") or "No details available."
                
                # Get services badges
                services = lead.get("services") or []
                badge_html = ""
                max_badges = 3
                for s in services[:max_badges]:
                    badge_html += f'<span class="badge">{s}</span>'
                if len(services) > max_badges:
                    badge_html += f'<span class="badge badge-more">+{len(services) - max_badges} more</span>'
                if not services:
                    badge_html = '<span class="badge badge-more">N/A</span>'
                    
                table_rows_html += f"""<tr>
<td class="company-col">{company}</td>
<td class="website-col"><a href="{website}" target="_blank">{website}</a></td>
<td class="location-col"><span class="location-badge">{location}</span></td>
<td class="email-col">{email}</td>
<td class="services-col"><div class="service-badges">{badge_html}</div></td>
<td class="score-col"><span class="score-badge">{fit_score}/100</span></td>
<td class="notes-col"><div class="notes-text" title="{reason}">{reason}</div></td>
</tr>"""
                
            table_html = f"""<div class="leads-dashboard-container">
<table class="leads-table">
<thead>
<tr>
<th>Company</th>
<th>Website</th>
<th>Location</th>
<th>Contact</th>
<th>Services</th>
<th>Score</th>
<th>Reason</th>
</tr>
</thead>
<tbody>
{table_rows_html}
</tbody>
</table>
</div>"""
            
            st.markdown(table_html, unsafe_allow_html=True)
            
            st.markdown("### 🔍 Detailed Lead Cards")
            for idx, lead in enumerate(accepted, 1):
                with st.expander(f"Lead #{idx}: {lead.get('company_name')} | Score: {lead.get('fit_score')}/100"):
                    st.write(f"**Website:** {lead.get('website')}")
                    st.write(f"**Final Score:** {lead.get('fit_score')}/100")
                    st.write(f"**Evidence Strength:** {str(lead.get('evidence_strength')).upper()}")
                    st.write(f"**Email:** {lead.get('email')}")
                    st.write(f"**Location:** {lead.get('location')}")
                    st.write(f"**Services:** {', '.join(lead.get('services', []))}")
                    
                    if lead.get("missing_evidence"):
                        st.write("**Missing Evidence:**")
                        for item in lead.get("missing_evidence"):
                            st.write(f"- {item}")
                            
                    if lead.get("score_deductions"):
                        st.write("**Score Deductions:**")
                        for item in lead.get("score_deductions"):
                            st.write(f"- {item}")

                    st.write(f"**Final Verification Reason:** {lead.get('final_397b_reason')}")
                    st.write(f"**Stage 2 Detail:** {lead.get('stage2_reason')}")
                    
            st.download_button(
                "Download Accepted Leads (JSON)",
                data=json.dumps(accepted, indent=2),
                file_name="accepted_leads.json",
                mime="application/json"
            )

    with tab2:
        st.subheader(f"Manual Review Required ({len(manual)})")
        if not manual:
            st.info("No leads require manual review.")
        else:
            st.warning("Needs manual review because 397B timed out or returned invalid response. This does not mean the company is unqualified.")
            for idx, lead in enumerate(manual, 1):
                with st.expander(f"Review #{idx}: {lead.get('company_name')} | Stage 2 Score: {lead.get('stage2_score')}"):
                    st.write(f"**Website:** {lead.get('website')}")
                    st.write(f"**Failure Detail:** {lead.get('reject_reason')}")
                    st.write(f"**Stage 2 Detail:** {lead.get('stage2_reason')}")

    with tab3:
        st.subheader(f"Rejected Leads ({len(rejected)})")
        if not rejected:
            st.info("No rejected leads in this run.")
        else:
            for idx, lead in enumerate(rejected, 1):
                # Handle both simple reject objects and full lead objects
                name = lead.get('company_name') or "Unknown"
                reason = lead.get('reason') or lead.get('reject_reason') or "Unknown rejection reason"
                stage = lead.get('stage', 'Final Stage')
                with st.expander(f"Rejected #{idx}: {name} ({stage})"):
                    st.write(f"**Website:** {lead.get('website')}")
                    st.write(f"**Reason:** {reason}")


# =========================
# MAIN APP
# =========================

user_input = st.chat_input("Describe the leads you want...")

if user_input:
    st.chat_message("user").markdown(user_input)
    with st.chat_message("assistant"):
        # 1. Parse request
        parsed_request = parse_lead_request(user_input)
        target_final_leads = parsed_request["target_leads"]
        
        st.write(f"### 📋 Request Analysis")
        norm = parsed_request.get("normalized", {})
        
        st.write(f"- **Original User Query:** `{user_input}`")
        st.write(f"- **Normalized Industry:** **{norm.get('industry')}**")
        st.write(f"- **Normalized Location:** **{norm.get('location')}**")
        st.write(f"- **Target Lead Count:** **{norm.get('target_count')}**")
        
        st.markdown(f"> **Detailed Internal Prompt:** *\"{norm.get('final_internal_prompt')}\"*")
        
        with st.expander("Show Generated Targeted Search Queries"):
            for sq in norm.get("search_queries", []):
                st.write(f"- {sq}")

        st.markdown("---")
        st.markdown("🔍 **Step 1: Multi-Query Search**")

        # 2. Multi-query sourcing
        raw_search_results = search_web(parsed_request, max_results=100)
        
        st.markdown("---")
        st.markdown("🎯 **Step 2: Validation Pipeline**")

        if raw_search_results:
            # Qualify ALL unique candidates using 3-stage pipeline
            accepted_leads, manual_review_leads, rejected_leads, debug_counts = qualify_all_leads(
                candidates=raw_search_results, 
                parsed_request=parsed_request, 
                target_final_leads=target_final_leads,
                api_key=qwen_api_key,
                base_url=qwen_base_url,
                fast_model=fast_model,
                final_model=final_model
            )

            # 4. Final Summary and Detailed Report
            st.markdown("---")
            st.write(f"### 📊 Lead Validation Performance Report")
            
            leads_found = len(accepted_leads)
            
            if leads_found == target_final_leads:
                st.success(f"✅ Target reached! Found {leads_found} high-quality verified leads.")
            else:
                st.info(f"**Quality-first result:** Found {leads_found} verified leads out of {target_final_leads} requested. Remaining candidates were rejected because they failed strict validation.")
                
            with st.expander("🔍 Detailed Pipeline Metrics"):
                metrics_data = {
                    "Pipeline Stage": [
                        "Target Leads",
                        "Raw Search Results Collected",
                        "Rejected Before Stage 1",
                        "Duplicate Domains Skipped",
                        "Unique Company Domains Identified",
                        "Deterministic Accepted",
                        "Deterministic Rejected",
                        "Uncertain Sent to AI",
                        "Stage 2 AI Calls Used",
                        "Stage 2 AI Skipped Because Enough Deterministic Leads",
                        "Page Fetches Skipped",
                        "Refill Attempts",
                        "Refill Candidates Checked",
                        "Refill Leads Accepted",
                        "Refill Leads Rejected",
                        "Refill Stopped Reason",
                        "Final Verified Leads"
                    ],
                    "Count": [
                        debug_counts['target_leads'],
                        debug_counts['raw_results'],
                        debug_counts['rejected_before_stage1'],
                        debug_counts.get('duplicate_domains_skipped', 0),
                        debug_counts['unique_domains'],
                        debug_counts.get('stage1_deterministic_accepted', 0),
                        debug_counts.get('stage1_deterministic_rejected', 0),
                        debug_counts.get('stage1_accepted', 0) - debug_counts.get('stage1_deterministic_accepted', 0),
                        debug_counts.get('stage2_ai_calls_used', 0),
                        debug_counts.get('stage2_ai_skipped_because_enough_deterministic', 0),
                        debug_counts.get('page_fetches_skipped', 0),
                        debug_counts.get('Refill Attempts', 0),
                        debug_counts.get('Refill Candidates Checked', 0),
                        debug_counts.get('Refill Leads Accepted', 0),
                        debug_counts.get('Refill Leads Rejected', 0),
                        str(debug_counts.get('Refill Stopped Reason', 'N/A')),
                        debug_counts['final_accepted']
                    ]
                }
                st.table(metrics_data)

            display_results(accepted_leads, manual_review_leads, rejected_leads)
        else:
            st.error("DuckDuckGo returned 0 results. Try again after a few seconds or use a broader query.")
