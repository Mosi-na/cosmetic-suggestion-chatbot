import os
import json
import requests
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
from flask_cors import CORS
CORS(app)

# Configuration
from dotenv import load_dotenv
load_dotenv()
API_KEY = os.getenv("API_KEY")
if not API_KEY:
    print("WARNING: API_KEY not found in environment!", flush=True)
else:
    print(f"API_KEY loaded: {API_KEY[:5]}...", flush=True)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load Data
def load_products():
    path = os.path.join(BASE_DIR, 'data', 'products.json')
    with open(path, 'r') as f:
        return json.load(f)

PRODUCTS = load_products()

# Load System Prompt
def load_system_prompt():
    path = os.path.join(BASE_DIR, 'cosmetic_system_prompt.md')
    with open(path, 'r') as f:
        return f.read()

SYSTEM_PROMPT = load_system_prompt()

class RAGEngine:
    @staticmethod
    def retrieve(query):
        """Simple keyword-based retrieval for prototype."""
        query = query.lower()
        results = []
        for p in PRODUCTS:
            # Search in name, type, or ingredients
            content = f"{p['name']} {p['type']} {' '.join(p['ingredients'])}".lower()
            if any(term in content for term in query.split()):
                results.append(p)
        
        # If no direct match, return best sellers (first 3) to provide some context
        if not results:
            return PRODUCTS[:3]
        return results[:5] 

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    state = data.get('state', {})

    # 1. Retrieve Context
    print(f"Received message: {user_message}", flush=True)
    retrieved_items = RAGEngine.retrieve(user_message)
    context_str = json.dumps(retrieved_items, indent=2)

    # 2. specific user context string
    user_context = f"""
    USER PROFILE (State):
    - Skin Type: {state.get('skin_type', 'Unknown')}
    - Concerns: {state.get('concerns', 'None')}
    - Allergies: {state.get('allergies', 'None')}
    
    RETRIEVED CONTEXT (Source of Truth):
    {context_str}
    
    USER QUERY:
    {user_message}
    """

    # 3. Call LLM
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:5000", 
        "X-Title": "CosmeticAdvisor"
    }
    
    payload = {
        "model": "deepseek/deepseek-chat", # Efficient model for this task
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_context}
        ]
    }

    try:
        print("Calling OpenRouter...", flush=True)
        response = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=30)
        print(f"OpenRouter response status: {response.status_code}", flush=True)
        response.raise_for_status()
        llm_data = response.json()
        reply = llm_data['choices'][0]['message']['content']
        return jsonify({"reply": reply})
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return jsonify({"reply": "I'm having trouble connecting to the cosmetic knowledge base. Please try again."}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001)
