from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from llama_cpp import Llama
from typing import Optional
import json

app = FastAPI(title="Health Advisor API")

# Configuración de modelos
MODELS_PATH = "./models/"  # Ajusta a tu ruta

# Cargar modelos (lazy loading para ahorrar memoria)
class ModelManager:
    def __init__(self):
        self.bio_model = None
        self.mistral_model = None
    
    def load_bio_model(self):
        if not self.bio_model:
            self.bio_model = Llama(
                model_path=f"{MODELS_PATH}biomistral-7b.Q4_K_M.gguf",
                n_ctx=2048,  # Contexto
                n_threads=4,  # Threads CPU
                n_gpu_layers=0  # 0 = solo CPU, aumenta si tienes GPU
            )
        return self.bio_model
    
    def load_mistral_model(self):
        if not self.mistral_model:
            self.mistral_model = Llama(
                model_path=f"{MODELS_PATH}mistral-7b-instruct-v0.2.Q4_K_M.gguf",
                n_ctx=4096,
                n_threads=4,
                n_gpu_layers=0
            )
        return self.mistral_model

models = ModelManager()

# Esquemas de datos
class HealthQuery(BaseModel):
    symptoms: str
    age: Optional[int] = None
    medical_history: Optional[str] = None
    context: Optional[str] = None

class HealthResponse(BaseModel):
    analysis: str
    recommendations: str
    urgency_level: str
    disclaimer: str

# Pipeline de procesamiento
class HealthAdvisorPipeline:
    
    def extract_medical_entities(self, query: HealthQuery) -> dict:
        """Paso 1: Extraer entidades médicas con BioMistral"""
        bio_model = models.load_bio_model()
        
        prompt = f"""Analyze the following medical query and extract:
1. Main symptoms
2. Body systems involved
3. Urgency level (low/medium/high)
4. Key medical terms

Query: {query.symptoms}
Age: {query.age or 'Not specified'}
History: {query.medical_history or 'None'}

Respond in JSON format."""

        response = bio_model(
            prompt,
            max_tokens=512,
            temperature=0.3,  # Baja temperatura para análisis preciso
            stop=["</s>", "User:"]
        )
        
        # Extraer texto de respuesta
        analysis_text = response['choices'][0]['text'].strip()
        
        try:
            # Intentar parsear JSON
            return json.loads(analysis_text)
        except:
            # Fallback si no es JSON válido
            return {
                "raw_analysis": analysis_text,
                "symptoms": query.symptoms
            }
    
    def generate_recommendations(self, analysis: dict, query: HealthQuery) -> dict:
        """Paso 2: Generar recomendaciones con Mistral"""
        mistral_model = models.load_mistral_model()
        
        prompt = f"""[INST] You are a health information assistant. Based on this analysis, provide:

1. Educational information about the symptoms
2. General wellness recommendations
3. When to seek professional medical care

Analysis: {json.dumps(analysis, indent=2)}
Original query: {query.symptoms}

IMPORTANT: 
- Do not diagnose
- Recommend professional consultation for serious symptoms
- Provide general health education only
[/INST]"""

        response = mistral_model(
            prompt,
            max_tokens=1024,
            temperature=0.7,
            stop=["[INST]", "</s>"]
        )
        
        recommendations = response['choices'][0]['text'].strip()
        
        # Determinar nivel de urgencia
        urgency_keywords = {
            "high": ["emergency", "urgent", "immediately", "911"],
            "medium": ["soon", "doctor", "medical attention"],
            "low": ["monitor", "rest", "hydration"]
        }
        
        urgency_level = "medium"  # Default
        rec_lower = recommendations.lower()
        
        if any(kw in rec_lower for kw in urgency_keywords["high"]):
            urgency_level = "high"
        elif any(kw in rec_lower for kw in urgency_keywords["low"]):
            urgency_level = "low"
        
        return {
            "recommendations": recommendations,
            "urgency_level": urgency_level
        }
    
    def process(self, query: HealthQuery) -> HealthResponse:
        """Pipeline completo"""
        # Paso 1: Análisis médico
        analysis = self.extract_medical_entities(query)
        
        # Paso 2: Recomendaciones
        result = self.generate_recommendations(analysis, query)
        
        return HealthResponse(
            analysis=json.dumps(analysis, indent=2),
            recommendations=result["recommendations"],
            urgency_level=result["urgency_level"],
            disclaimer="⚠️ Esta información es solo educativa y no sustituye una consulta médica profesional. Siempre consulte con un profesional de la salud para diagnóstico y tratamiento."
        )

pipeline = HealthAdvisorPipeline()

# Endpoints
@app.post("/analyze", response_model=HealthResponse)
async def analyze_health_query(query: HealthQuery):
    """
    Analiza una consulta de salud y retorna recomendaciones
    """
    try:
        response = pipeline.process(query)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": {
            "bio_model": models.bio_model is not None,
            "mistral_model": models.mistral_model is not None
        }
    }

@app.get("/")
async def root():
    return {
        "message": "Health Advisor API",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "/analyze (POST)",
            "health": "/health (GET)"
        }
    }

# Para correr: uvicorn main:app --reload --host 0.0.0.0 --port 8000